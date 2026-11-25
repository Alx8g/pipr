#!/usr/bin/env python3
"""Tiny causal-transformer training throughput benchmark for CPU and Apple MPS."""

import argparse
import gc
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


CONFIGS = {
    "a": {"n_layer": 4, "d_model": 256, "n_head": 4, "ctx": 512},
    "b": {"n_layer": 6, "d_model": 384, "n_head": 6, "ctx": 512},
    "c": {"n_layer": 8, "d_model": 512, "n_head": 8, "ctx": 512},
}


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.up = nn.Linear(d_model, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ManualCausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, d_model = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, seq, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, seq, d_model)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, mlp_hidden_dim: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = ManualCausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int, n_layer: int, d_model: int, n_head: int, ctx: int):
        super().__init__()
        self.ctx = ctx
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx, d_model)
        mlp_hidden_dim = 4 * d_model
        self.blocks = nn.ModuleList(Block(d_model, n_head, mlp_hidden_dim) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.mlp_hidden_dim = mlp_hidden_dim
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        seq = idx.shape[1]
        if seq > self.ctx:
            raise ValueError(f"sequence length {seq} exceeds context {self.ctx}")
        pos = torch.arange(seq, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


@dataclass
class BenchResult:
    config: str
    device: str
    precision: str
    batch: int
    seq: int
    tokens_per_step: int
    warmup_steps: int
    timed_steps: int
    median_sec_per_step: float
    mean_sec_per_step: float
    min_sec_per_step: float
    max_sec_per_step: float
    stdev_sec_per_step: float
    median_tokens_per_sec: float
    mean_tokens_per_sec: float
    final_loss: float
    parameters: int
    mlp_hidden_dim: int
    torch_num_threads: int
    timing_mode: str
    wall_sec_total: float
    wall_sec_per_step: float
    wall_tokens_per_sec: float
    step_times: list[float]
    final_grad_scale: float | None


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def autocast_context(device: torch.device, precision: str):
    if precision == "fp16":
        return torch.autocast(device_type=device.type, dtype=torch.float16)
    if precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return torch.autocast(device_type=device.type, enabled=False)


def benchmark_config(
    name: str,
    cfg: dict[str, int],
    device: torch.device,
    precision: str,
    batch: int,
    warmup: int,
    steps: int,
    vocab_size: int,
    seed: int,
    use_grad_scaler: bool,
    data_batches: int,
    timing_mode: str,
) -> BenchResult:
    torch.manual_seed(seed)
    model = TinyLM(vocab_size=vocab_size, **cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = (
        torch.amp.GradScaler(device.type, init_scale=1024.0)
        if use_grad_scaler and precision == "fp16"
        else None
    )

    seq = cfg["ctx"]
    # Generate enough distinct token sequences to cover warmup and measured steps. Data
    # generation/transfer is outside the timing loop and sequences are not repeated in
    # normal use, avoiding trivial memorisation of one fixed batch during the benchmark.
    source = torch.randint(0, vocab_size, (data_batches, batch, seq + 1), dtype=torch.long)
    inputs = source[:, :, :-1].contiguous().to(device)
    targets = source[:, :, 1:].contiguous().to(device)
    data_index = 0

    def train_step() -> torch.Tensor:
        nonlocal data_index
        batch_inputs = inputs[data_index]
        batch_targets = targets[data_index]
        data_index = (data_index + 1) % data_batches
        opt.zero_grad(set_to_none=True)
        with autocast_context(device, precision):
            logits = model(batch_inputs)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), batch_targets.reshape(-1))
        if scaler is None:
            loss.backward()
            opt.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        return loss.detach()

    loss = None
    for _ in range(warmup):
        loss = train_step()
    synchronize(device)

    step_times: list[float] = []
    use_mps_events = timing_mode == "events" and device.type == "mps"
    effective_timing_mode = "mps-events" if use_mps_events else "synchronized-wall"
    if use_mps_events:
        start_events = [torch.mps.Event(enable_timing=True) for _ in range(steps)]
        end_events = [torch.mps.Event(enable_timing=True) for _ in range(steps)]
    synchronize(device)
    wall_start = time.perf_counter()
    if use_mps_events:
        for step in range(steps):
            start_events[step].record()
            loss = train_step()
            end_events[step].record()
        synchronize(device)
        wall_sec_total = time.perf_counter() - wall_start
        step_times = [
            start_events[step].elapsed_time(end_events[step]) / 1000.0 for step in range(steps)
        ]
    else:
        for _ in range(steps):
            synchronize(device)
            start = time.perf_counter()
            loss = train_step()
            synchronize(device)
            step_times.append(time.perf_counter() - start)
        wall_sec_total = time.perf_counter() - wall_start

    if loss is None:
        raise RuntimeError("benchmark did not execute a training step")
    synchronize(device)
    final_grad_scale = float(scaler.get_scale()) if scaler is not None else None
    final_loss = float(loss.float().cpu())
    parameters = sum(p.numel() for p in model.parameters())
    median_sec = statistics.median(step_times)
    mean_sec = statistics.mean(step_times)
    tokens_per_step = batch * seq
    result = BenchResult(
        config=name,
        device=device.type,
        precision=precision,
        batch=batch,
        seq=seq,
        tokens_per_step=tokens_per_step,
        warmup_steps=warmup,
        timed_steps=steps,
        median_sec_per_step=median_sec,
        mean_sec_per_step=mean_sec,
        min_sec_per_step=min(step_times),
        max_sec_per_step=max(step_times),
        stdev_sec_per_step=statistics.stdev(step_times) if len(step_times) > 1 else 0.0,
        median_tokens_per_sec=tokens_per_step / median_sec,
        mean_tokens_per_sec=tokens_per_step / mean_sec,
        final_loss=final_loss,
        parameters=parameters,
        mlp_hidden_dim=model.mlp_hidden_dim,
        torch_num_threads=torch.get_num_threads(),
        timing_mode=effective_timing_mode,
        wall_sec_total=wall_sec_total,
        wall_sec_per_step=wall_sec_total / steps,
        wall_tokens_per_sec=(batch * seq) / (wall_sec_total / steps),
        step_times=step_times,
        final_grad_scale=final_grad_scale,
    )

    del model, opt, scaler, source, inputs, targets, loss
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["mps", "cpu"], required=True)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], required=True)
    parser.add_argument("--configs", default="a,b,c")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--data-batches", type=int, default=64)
    parser.add_argument("--timing-mode", choices=["auto", "events", "sync"], default="auto")
    parser.add_argument("--no-grad-scaler", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    timing_mode = args.timing_mode
    if timing_mode == "auto":
        timing_mode = "events" if device.type == "mps" else "sync"
    results = []
    for name in [part.strip() for part in args.configs.split(",") if part.strip()]:
        if name not in CONFIGS:
            raise ValueError(f"unknown config {name!r}; choose from {sorted(CONFIGS)}")
        print(
            f"running config {name} on {args.device} ({args.precision})",
            flush=True,
        )
        result = benchmark_config(
            name=name,
            cfg=CONFIGS[name],
            device=device,
            precision=args.precision,
            batch=args.batch,
            warmup=args.warmup,
            steps=args.steps,
            vocab_size=args.vocab_size,
            seed=args.seed,
            use_grad_scaler=not args.no_grad_scaler,
            data_batches=args.data_batches,
            timing_mode=timing_mode,
        )
        print(
            f"  median {result.median_sec_per_step:.4f} s/step, "
            f"{result.median_tokens_per_sec:,.0f} tokens/s "
            f"({result.timing_mode}; wall average {result.wall_tokens_per_sec:,.0f} tokens/s)",
            flush=True,
        )
        results.append(asdict(result))

    payload = {
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "torch_num_threads": torch.get_num_threads(),
        },
        "model": {
            "attention": "manual causal F.scaled_dot_product_attention",
            "mlp": "SwiGLU with hidden_dim=4*d_model",
            "positional_information": "learned absolute position embeddings; no RoPE",
            "vocab_size": args.vocab_size,
            "weight_tying": False,
            "dropout": 0.0,
        },
        "training": {
            "optimizer": "AdamW(lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)",
            "grad_scaler_for_fp16": not args.no_grad_scaler,
            "grad_scaler_init_scale": 1024.0,
            "loss": "cross_entropy over all next-token positions",
            "data": f"{args.data_batches} pregenerated random next-token batches; generation/transfer outside timing",
            "timing_mode": timing_mode,
        },
        "results": results,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
