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
from weightio import save_prior, snapshot_state, load_prior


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
        row = np.frombuffer(data[st:st + length], dtype=np.uint8).astype(np.int64)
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
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--minutes", type=float, default=0.0, help="stop after this many minutes (0=use only --steps)")
    p.add_argument("--train-bytes", type=int, default=0, help="use only first N corpus bytes (0=all)")
    p.add_argument("--sampling", choices=["random", "sequential"], default="random")
    p.add_argument("--sample-stride", type=int, default=256,
                   help="sequential window stride; 256 mirrors online overlap, 512 is nonoverlapping")
    p.add_argument("--mode", default="int8", choices=["fp32", "fp16", "int8", "int4", "int3", "int2", "int5", "int6", "int7", "delta8", "delta4", "delta3", "delta2", "delta5", "delta6", "delta7", "delta16", "mix43", "mix42", "mix32", "mix82", "mixf2", "dmix43", "dmix53", "dmix54", "dmix64"])
    p.add_argument("--init-prior", default="", help="optional exact prior artifact to continue offline training from")
    p.add_argument("--raw-out", default="", help="exact fp32 artifact output (default OUT.fp32.nzw)")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--snapshot-minutes", type=float, default=0.0,
                   help="write exact fp32 snapshots OUT.snapN.fp32.nzw at this interval")
    p.add_argument("--loss-tail", type=int, default=0,
                   help="train only the final N target positions of each window (normally block)")
    args = p.parse_args()

    data = open(args.corpus, "rb").read()
    if args.train_bytes:
        data = data[:args.train_bytes]
    length = args.ctx + args.block
    if len(data) <= length + 1:
        raise ValueError("training slice too short")

    device = args.device
    model = build(args).to(device)
    initial = snapshot_state(model)  # deterministic random init; used only for delta encodings
    if args.init_prior:
        payload = load_prior(model, args.init_prior)
        print(f"continuing from prior {args.init_prior} mode={payload.get('mode')}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2),
                            weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed ^ 0x5EED)

    print(f"training prior: params={param_count(model)} data={len(data)} length={length} "
          f"batch={args.batch} device={device}", flush=True)
    t0 = time.time()
    tokens = 0
    lossval = float("nan")
    maxstart = len(data) - length
    deadline = t0 + args.minutes * 60.0 if args.minutes else None
    next_snapshot = t0 + args.snapshot_minutes * 60.0 if args.snapshot_minutes else None
    snap_index = 0

    def current_meta(step_count, loss_value):
        return {
            "layers": args.layers,
            "dmodel": args.dmodel,
            "heads": args.heads,
            "ctx": args.ctx,
            "block": args.block,
            "seed": args.seed,
            "train_corpus_bytes": len(data),
            "offline_steps": step_count,
            "offline_loss": loss_value,
        }

    seq_order = None
    seq_pos = 0
    if args.sampling == "sequential":
        seq_order = rng.permutation(np.arange(0, maxstart, max(1, args.sample_stride)))

    def next_starts():
        nonlocal seq_order, seq_pos
        if args.sampling == "random":
            return rng.integers(0, maxstart, size=args.batch)
        if seq_pos + args.batch > len(seq_order):
            # A fresh permutation each epoch: full coverage with no repeated-window
            # Poisson noise, but no fixed pathological ordering within an epoch.
            seq_order = rng.permutation(np.arange(0, maxstart, max(1, args.sample_stride)))
            seq_pos = 0
        out = seq_order[seq_pos:seq_pos + args.batch]
        seq_pos += args.batch
        return out

    step = 0
    while step < args.steps:
        # Windows use the same BOS+target layout as the online codec; training
        # itself need not mirror online batch shapes.
        starts = next_starts()
        inp, tgt = make_batch(data, starts, length, device)
        logits = model(inp)
        loss_start = max(0, length - args.loss_tail) if args.loss_tail else 0
        loss = F.cross_entropy(logits[:, loss_start:length].reshape(-1, 256).float(),
                               tgt[:, loss_start:length].reshape(-1))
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
        now = time.time()
        if next_snapshot is not None and now >= next_snapshot:
            snap_index += 1
            snap = f"{args.out}.snap{snap_index}.fp32.nzw"
            ssz, _ = save_prior(model, snap, mode="fp32", initial_state=initial,
                                meta=current_meta(step, lossval))
            print(f"snapshot {snap_index} at {now-t0:.0f}s step {step}: {snap} bytes={ssz}", flush=True)
            next_snapshot += args.snapshot_minutes * 60.0
        if deadline is not None and now >= deadline:
            break

    el = time.time() - t0
    meta = current_meta(step, lossval)
    raw_out = args.raw_out or (args.out + ".fp32.nzw")
    raw_size, raw_err = save_prior(model, raw_out, mode="fp32", initial_state=initial, meta=meta)
    qsize, qerr = save_prior(model, args.out, mode=args.mode, initial_state=initial, meta=meta)
    print(f"done steps={step} time={el:.1f}s final_loss={lossval:.4f}", file=sys.stderr)
    print(f"raw_fp32_artifact={raw_out} bytes={raw_size} err={raw_err}", file=sys.stderr)
    print(f"quantized_artifact={args.out} mode={args.mode} bytes={qsize} max_reconstruction_err={qerr:.6g}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
