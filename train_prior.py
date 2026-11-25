"""Offline prior training for nzip.

Trains the byte transformer on corpus-shaped BOS-prefixed windows, then writes:
  1. an exact fp32 reference artifact (for later requantization/quality ablation)
  2. the requested quantized artifact whose file size counts in compression accounting.

Offline training is not part of the online encoder/decoder numerical replay.  Only
the serialized quantized weights must load bit-identically in the two processes.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import ByteTransformer, param_count
from nzipcore import BOS_PAD
from weightio import save_prior, snapshot_state


def build(args):
    torch.manual_seed(args.seed)
    maxlen = args.ctx + args.block + 2
    return ByteTransformer(256, args.layers, args.dmodel, args.heads, ctx_len=maxlen)


def make_batch(data, starts, length, device):
    """BOS + length target bytes, exactly matching the online codec's window form."""
    B = len(starts)
    inp = np.zeros((B, length + 1), dtype=np.int64)
    tgt = np.empty((B, length), dtype=np.int64)
    inp[:, 0] = BOS_PAD
    for k, st in enumerate(starts):
        row = data[st:st + length]
        inp[k, 1:] = row
        tgt[k] = row
    return torch.from_numpy(inp).to(device), torch.from_numpy(tgt).to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("out")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--dmodel", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--minutes", type=float, default=0.0, help="stop after this many minutes (0=use only --steps)")
    p.add_argument("--train-bytes", type=int, default=0, help="use only first N corpus bytes (0=all)")
    p.add_argument("--mode", default="int8", choices=["fp32", "fp16", "int8", "int4", "delta8", "delta4", "delta16"])
    p.add_argument("--raw-out", default="", help="exact fp32 artifact output (default OUT.fp32.nzw)")
    p.add_argument("--log-every", type=int, default=25)
    args = p.parse_args()

    data = open(args.corpus, "rb").read()
    if args.train_bytes:
        data = data[:args.train_bytes]
    length = args.ctx + args.block
    if len(data) <= length + 1:
        raise ValueError("training slice too short")

    device = args.device
    model = build(args).to(device)
    initial = snapshot_state(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed ^ 0x5EED)

    print(f"training prior: params={param_count(model)} data={len(data)} length={length} "
          f"batch={args.batch} device={device}", flush=True)
    t0 = time.time()
    tokens = 0
    lossval = float("nan")
    maxstart = len(data) - length
    deadline = t0 + args.minutes * 60.0 if args.minutes else None
    step = 0
    while step < args.steps:
        # Random independent windows.  They use the same BOS+target layout as the
        # online codec; training itself need not mirror online batch shapes.
        starts = rng.integers(0, maxstart, size=args.batch)
        inp, tgt = make_batch(data, starts, length, device)
        logits = model(inp)
        loss = F.cross_entropy(logits[:, :length].reshape(-1, 256).float(), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lossval = float(loss.detach().cpu())
        step += 1
        tokens += args.batch * length
        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            print(f"step {step}/{args.steps} loss {lossval:.4f} "
                  f"{tokens/max(el,1e-9)/1e3:.1f} kt/s elapsed {el:.0f}s", flush=True)
        if deadline is not None and time.time() >= deadline:
            break

    el = time.time() - t0
    meta = {
        "layers": args.layers,
        "dmodel": args.dmodel,
        "heads": args.heads,
        "ctx": args.ctx,
        "block": args.block,
        "seed": args.seed,
        "train_corpus_bytes": len(data),
        "offline_steps": step,
        "offline_loss": lossval,
    }
    raw_out = args.raw_out or (args.out + ".fp32.nzw")
    raw_size, raw_err = save_prior(model, raw_out, mode="fp32", initial_state=initial, meta=meta)
    qsize, qerr = save_prior(model, args.out, mode=args.mode, initial_state=initial, meta=meta)
    print(f"done steps={step} time={el:.1f}s final_loss={lossval:.4f}", file=sys.stderr)
    print(f"raw_fp32_artifact={raw_out} bytes={raw_size} err={raw_err}", file=sys.stderr)
    print(f"quantized_artifact={args.out} mode={args.mode} bytes={qsize} max_reconstruction_err={qerr:.6g}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
