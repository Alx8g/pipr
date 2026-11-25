"""nzip driver: compress/decompress with the online-learning codec.

Stream format: 8-byte big-endian original length, then arithmetic-coded bytes.
The model is never transmitted: both sides seed identically, train identically
on the already-coded prefix.

Windowing (encode and decode must agree exactly):
  chunk t..t+blk-1 of a segment; window start wstart = max(0, t-ctx);
  input row = [BOS_PAD] + seg[wstart : t+blk];  logits[i] predicts the byte
  at position wstart+i, so chunk position t+j is predicted by logits[t+j-wstart].
  Training loss covers logits[0 : t+blk-wstart] vs targets seg[wstart : t+blk]
  — never the prediction of the not-yet-coded next chunk byte.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import ByteTransformer, param_count
from nzipcore import make_tables, BOS_PAD
from weightio import load_prior, artifact_size

import codec as acodec


def build_model(args):
    torch.manual_seed(args.seed)
    maxlen = args.ctx + args.block + 2
    return ByteTransformer(256, args.layers, args.dmodel, args.heads, ctx_len=maxlen)


def init_model(args):
    """Construct the deterministic initial model and, optionally, load the exact
    quantized offline prior.  Encode and decode perform precisely the same load,
    so subsequent online AdamW replay starts from bitwise-identical weights."""
    model = build_model(args)
    if args.prior:
        meta = {
            "layers": args.layers,
            "dmodel": args.dmodel,
            "heads": args.heads,
            "ctx": args.ctx,
            "block": args.block,
            "seed": args.seed,
        }
        payload = load_prior(model, args.prior, expected_meta=meta)
        print(f"loaded prior {args.prior}: mode={payload.get('mode')} "
              f"artifact_bytes={artifact_size(args.prior)}", file=sys.stderr)
    return model


def make_optimizer(model, args):
    """Construct the online optimizer.  Both sides build it identically so the
    replayed update math is bitwise identical.  Defaults match torch.optim.AdamW
    exactly, so the legacy invocation (no new flags) is unchanged."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )


def total_train_steps(n, args):
    """Total number of optimizer steps for a file of n bytes.  Both sides run
    the same nested loops (every segment is padded to full seglen, every chunk
    gets args.steps steps), so this count is exact on encode and decode."""
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    chunks_per_seg = (seg + args.block - 1) // args.block
    return nsegs * chunks_per_seg * args.steps


def set_lr(opt, lr):
    for group in opt.param_groups:
        group["lr"] = lr


class LrSchedule:
    """Optional linear decay of the base lr across the file's training steps:
    lr_i = base * (1 - i / total).  The step index is a pure integer counter
    advanced once per optimizer step on both sides, so the schedule is exactly
    reproducible in the decoder.  With lr_decay off, lr stays constant."""

    def __init__(self, base_lr, total, enabled):
        self.base_lr = base_lr
        self.total = max(1, total)
        self.enabled = enabled
        self.i = 0

    def lr_now(self):
        if not self.enabled:
            return self.base_lr
        return self.base_lr * (1.0 - self.i / self.total)

    def advance(self):
        self.i += 1


def compress(data, outpath, args):
    device = args.device
    model = init_model(args).to(device)
    opt = make_optimizer(model, args)
    sched = LrSchedule(args.lr, total_train_steps(len(data), args), args.lr_decay)
    n = len(data)
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    padded = bytearray(data) + bytearray(nsegs * seg - n)

    fh = open(outpath, "wb")
    fh.write(n.to_bytes(8, "big"))
    bitout = acodec.BitOutputStream(fh)
    enc = acodec.ArithmeticEncoder(32, bitout)

    t0 = time.time()
    done = 0
    B = args.batch
    for sb in range(0, nsegs, B):
        rows = list(range(sb, min(sb + B, nsegs)))
        for t in range(0, seg, args.block):
            blk = min(args.block, seg - t)
            wstart = max(0, t - args.ctx)
            winlen = (t + blk) - wstart  # bytes in window (excl. BOS)
            inp = np.zeros((len(rows), winlen + 1), dtype=np.int64)
            inp[:, 0] = BOS_PAD
            for k, r in enumerate(rows):
                lo = r * seg
                inp[k, 1:] = padded[lo + wstart: lo + t + blk]
            inp_t = torch.from_numpy(inp).to(device)
            # coding forward in no_grad on BOTH sides: MPS grad-mode forwards are
            # not bitwise identical to no_grad forwards (different kernels), so the
            # autograd mode must match exactly between encoder and decoder.
            with torch.no_grad():
                logits = model(inp_t)  # [rows, winlen+1, 256]; logits[i] predicts seg pos wstart+i
            base = t - wstart
            # symbol order in the arithmetic stream is position-major across rows:
            # (row0,t), (row1,t), ..., (row0,t+1), (row1,t+1), ... — the decoder
            # must (and does) consume the stream in exactly the same order.
            tb_rows = []
            for k, r in enumerate(rows):
                tb_rows.append(make_tables(logits[k:k + 1, base:base + blk, :])[0])
            for j in range(blk):
                for k, r in enumerate(rows):
                    lo = r * seg
                    enc.write(tb_rows[k][j], padded[lo + t + j])
            # training: positions wstart .. t+blk-1 (all known both sides)
            tgt = np.empty((len(rows), winlen), dtype=np.int64)
            for k, r in enumerate(rows):
                lo = r * seg
                tgt[k] = padded[lo + wstart: lo + t + blk]
            tgt_t = torch.from_numpy(tgt).to(device)
            for si in range(args.steps):
                # always a fresh grad-mode forward (mirrors the decoder exactly)
                logits = model(inp_t)
                loss = F.cross_entropy(logits[:, :winlen].reshape(-1, 256).float(),
                                       tgt_t.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                set_lr(opt, sched.lr_now())
                opt.step()
                sched.advance()
            done += blk * len(rows)
        if (sb // B) % 4 == 0:
            el = time.time() - t0
            print(f"  sb {sb//B}: {done/1e3:.0f} kB {done/max(el,1e-9)/1e3:.1f} kB/s"
                  f" loss {loss.item():.3f}", flush=True)
    enc.finish()
    bitout.finish()
    fh.close()
    comp = os.path.getsize(outpath)
    print(f"raw={n} compressed={comp} ratio={comp/n:.4f} "
          f"({8*comp/n:.3f} bits/byte) time={time.time()-t0:.0f}s", file=sys.stderr)
    return comp


def decompress(inpath, outpath, args):
    device = args.device
    model = init_model(args).to(device)
    fh = open(inpath, "rb")
    n = int.from_bytes(fh.read(8), "big")
    opt = make_optimizer(model, args)
    sched = LrSchedule(args.lr, total_train_steps(n, args), args.lr_decay)
    bitin = acodec.BitInputStream(fh)
    dec = acodec.ArithmeticDecoder(32, bitin)

    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    padded = bytearray(nsegs * seg)
    t0 = time.time()
    B = args.batch
    for sb in range(0, nsegs, B):
        rows = list(range(sb, min(sb + B, nsegs)))
        for t in range(0, seg, args.block):
            blk = min(args.block, seg - t)
            wstart = max(0, t - args.ctx)
            winlen = (t + blk) - wstart
            base = t - wstart
            # decode byte-by-byte; all rows of the batch advance in lockstep so one
            # forward per position has the encoder's exact batch shape.  The input
            # mirrors the encoder's window up to the byte before pos; positions
            # after it are zero-padded to the encoder's exact window shape:
            # causality makes the fill irrelevant (verified bitwise), and identical
            # shapes -> identical kernel selection.
            for j in range(blk):
                pos = t + j
                plen = pos - wstart  # bytes of context in window coords
                inp = np.zeros((len(rows), winlen + 1), dtype=np.int64)
                inp[:, 0] = BOS_PAD
                if plen:
                    for k, r in enumerate(rows):
                        lo = r * seg
                        inp[k, 1:plen + 1] = padded[lo + wstart: lo + pos]
                inp_t = torch.from_numpy(inp).to(device)
                with torch.no_grad():
                    lg = model(inp_t)[:, base + j, :]
                tb_all = make_tables(lg[:, None, :])
                for k, r in enumerate(rows):
                    lo = r * seg
                    padded[lo + pos] = dec.read(tb_all[k, 0])
            # training identical to encoder
            inp = np.zeros((len(rows), winlen + 1), dtype=np.int64)
            inp[:, 0] = BOS_PAD
            tgt = np.empty((len(rows), winlen), dtype=np.int64)
            for k, r in enumerate(rows):
                lo = r * seg
                inp[k, 1:] = padded[lo + wstart: lo + t + blk]
                tgt[k] = padded[lo + wstart: lo + t + blk]
            inp_t = torch.from_numpy(inp).to(device)
            tgt_t = torch.from_numpy(tgt).to(device)
            for si in range(args.steps):
                logits = model(inp_t)
                loss = F.cross_entropy(logits[:, :winlen].reshape(-1, 256).float(),
                                       tgt_t.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                set_lr(opt, sched.lr_now())
                opt.step()
                sched.advance()
        el = time.time() - t0
        done = min((sb + B) * seg, nsegs * seg)
        print(f"  decode sb {sb//B}: {done/1e3:.0f} kB {done/max(el,1e-9)/1e3:.1f} kB/s",
              flush=True)
    fh.close()
    open(outpath, "wb").write(bytes(padded[:n]))
    print(f"decoded {n} bytes in {time.time()-t0:.0f}s", file=sys.stderr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["c", "d"])
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--dmodel", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--block", "--inc", dest="block", type=int, default=256,
                   help="bytes coded per chunk before each training increment "
                        "(smaller = more frequent online updates)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seglen", type=int, default=4096)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1 (default 0.9)")
    p.add_argument("--beta2", type=float, default=0.999, help="AdamW beta2 (default 0.999)")
    p.add_argument("--eps", type=float, default=1e-8, help="AdamW epsilon (default 1e-8)")
    p.add_argument("--weight-decay", type=float, default=0.01,
                   help="AdamW decoupled weight decay (default 0.01)")
    p.add_argument("--lr-decay", action="store_true",
                   help="linearly decay lr to zero across the file's training steps")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--prior", default="", help="quantized offline-prior artifact; its file size counts as weight bytes")
    p.add_argument("--max-bytes", type=int, default=0)
    args = p.parse_args()
    print(f"device {args.device}", file=sys.stderr)

    if args.mode == "c":
        data = open(args.inp, "rb").read()
        if args.max_bytes:
            data = data[: args.max_bytes]
        compress(data, args.out, args)
    else:
        decompress(args.inp, args.out, args)


if __name__ == "__main__":
    main()
