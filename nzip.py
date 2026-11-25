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

The default --incremental mode uses the same KV-cached step sequence on both
sides: a parallel prefill of context positions, then one single-position
coding step per byte.  --no-incremental retains the original chunked-encode /
full-window-per-byte-decode implementation for comparison.  An optional
--cpu-coding mode places only the no-grad incremental coding replica on CPU;
grad-mode online training remains on --device and weights are copied back to
the replica after every chunk on both sides.
"""

import argparse
import copy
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
    """Construct the online optimizer identically on encoder and decoder."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )


def total_train_steps(n, args):
    if args.steps == 0:
        return 0
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    chunks_per_seg = (seg + args.block - 1) // args.block
    return nsegs * chunks_per_seg * args.steps


def set_lr(opt, lr):
    for group in opt.param_groups:
        group["lr"] = lr


class LrSchedule:
    """Integer-replayable optional linear decay across all training steps."""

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


def build_train_tensors(padded, rows, seg, wstart, t, blk, winlen, device):
    """Build the exact teacher-forced training tensors shared by both sides."""
    inp = np.zeros((len(rows), winlen + 1), dtype=np.int64)
    inp[:, 0] = BOS_PAD
    tgt = np.empty((len(rows), winlen), dtype=np.int64)
    for k, r in enumerate(rows):
        lo = r * seg
        inp[k, 1:] = padded[lo + wstart: lo + t + blk]
        tgt[k] = padded[lo + wstart: lo + t + blk]
    inp_t = torch.from_numpy(inp).to(device)
    tgt_t = torch.from_numpy(tgt).to(device)
    return inp_t, tgt_t


def train_chunk(model, opt, inp_t, tgt_t, winlen, steps, sched=None):
    """Replay the online training steps for one coded chunk.

    This intentionally remains a full grad-mode forward/backward per step:
    online weight updates are part of the bitstream contract and must be
    operationally identical on the encode and decode sides.
    """
    loss = None
    for si in range(steps):
        logits = model(inp_t)
        loss = F.cross_entropy(logits[:, :winlen].reshape(-1, 256).float(),
                               tgt_t.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if sched is not None:
            set_lr(opt, sched.lr_now())
        opt.step()
        if sched is not None:
            sched.advance()
    return loss


def cached_coding_tables(logits, host):
    """Copy one coding step's logits to reusable CPU memory and quantize.

    This avoids allocating a fresh host tensor for every byte position.  The
    copied bits are identical to logits.detach().cpu(), and make_tables still
    performs its required row-by-row float64 conversion.
    """
    if logits.device.type == "cpu":
        return make_tables(logits)
    host.copy_(logits)
    return make_tables(host.numpy())


def begin_incremental_chunk(model, cache, cur_host, cur_dev, padded, rows, seg,
                            t, blk, ctx, device):
    """Prefill context and initialise the first token for KV-cached coding.

    Window positions are zero-based within the current chunk window.  Position
    ``base`` is the first query position: its input token is the byte just
    before the chunk (or BOS when the window has no prior byte).  The prefill
    covers positions 0..base-1 only; positions base..winlen-1 are then written
    by the byte-at-a-time steps.  Consequently no future byte is ever present
    in the cache, and the large trailing input position used by the training
    window is not needed for coding.
    """
    wstart = max(0, t - ctx)
    winlen = (t + blk) - wstart
    base = t - wstart

    if base:
        pinp = np.zeros((len(rows), base), dtype=np.int64)
        pinp[:, 0] = BOS_PAD
        for k, r in enumerate(rows):
            lo = r * seg
            # input positions 1..base-1 hold bytes wstart..t-2; byte t-1 is
            # the first stepped query token, not part of the prefill prompt.
            pinp[k, 1:] = padded[lo + wstart: lo + t - 1]
        pinp_t = torch.from_numpy(pinp).to(device)
        with torch.no_grad():
            model.prefill(pinp_t, cache)

    for k, r in enumerate(rows):
        lo = r * seg
        cur_host[k, 0] = BOS_PAD if base == 0 else padded[lo + t - 1]
    cur_dev.copy_(cur_host)
    return wstart, winlen, base


def sync_coding_model(coding_model, train_model):
    """Copy updated training weights into the CPU coding replica bitwise."""
    with torch.no_grad():
        for dst, src in zip(coding_model.parameters(), train_model.parameters()):
            dst.copy_(src.detach().cpu())


def compress(data, outpath, args):
    device = args.device
    model = init_model(args).to(device)
    opt = make_optimizer(model, args)
    sched = LrSchedule(args.lr, total_train_steps(len(data), args), args.lr_decay)
    use_cpu_coding = args.incremental and args.cpu_coding
    coding_model = copy.deepcopy(model).to("cpu") if use_cpu_coding else model
    coding_device = "cpu" if use_cpu_coding else device
    n = len(data)
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    padded = bytearray(data) + bytearray(nsegs * seg - n)

    fh = open(outpath, "wb")
    fh.write(n.to_bytes(8, "big"))
    bitout = acodec.FastBitOutputStream(fh)
    enc = acodec.FastArithmeticEncoder(32, bitout)

    t0 = time.time()
    done = 0
    B = args.batch
    coding_step = (torch.compile(coding_model.step, dynamic=True)
                   if args.incremental and args.compile_coding else coding_model.step)
    for sb in range(0, nsegs, B):
        rows = list(range(sb, min(sb + B, nsegs)))
        if args.incremental:
            cache_len = args.ctx + args.block + 1
            inc_cache = coding_model.init_cache(len(rows), cache_len, device=coding_device)
            inc_host = torch.empty((len(rows), 1), dtype=torch.int64)
            inc_dev = torch.empty((len(rows), 1), dtype=torch.int64, device=coding_device)
            inc_logits_host = torch.empty((len(rows), 1, 256), dtype=torch.float32)
        else:
            inc_cache = inc_host = inc_dev = inc_logits_host = None
        for t in range(0, seg, args.block):
            blk = min(args.block, seg - t)
            if args.incremental:
                wstart, winlen, base = begin_incremental_chunk(
                    coding_model, inc_cache, inc_host, inc_dev, padded, rows, seg,
                    t, blk, args.ctx, coding_device)
                # symbol order in the arithmetic stream is position-major across rows:
                # (row0,t), (row1,t), ..., (row0,t+1), (row1,t+1), ... — the decoder
                # must (and does) consume the stream in exactly the same order.
                for j in range(blk):
                    # coding forward in no_grad on BOTH sides: MPS grad-mode forwards
                    # are not bitwise identical to no_grad forwards (different kernels),
                    # so the autograd mode must match exactly between encoder/decoder.
                    with torch.no_grad():
                        lg = coding_step(inc_dev, inc_cache, base + j)
                    tb_all = cached_coding_tables(lg, inc_logits_host)
                    pos = t + j
                    for k, r in enumerate(rows):
                        lo = r * seg
                        sym = padded[lo + pos]
                        enc.write(tb_all[k, 0], sym)
                        # input position base+j+1 holds the byte just coded at pos.
                        inc_host[k, 0] = sym
                    if j + 1 < blk:
                        inc_dev.copy_(inc_host)
            else:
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
            inp_t, tgt_t = build_train_tensors(padded, rows, seg, wstart, t, blk,
                                               winlen, device)
            loss = train_chunk(model, opt, inp_t, tgt_t, winlen, args.steps, sched)
            if use_cpu_coding:
                sync_coding_model(coding_model, model)
            done += blk * len(rows)
        if (sb // B) % 4 == 0:
            el = time.time() - t0
            extra = f" loss {loss.item():.3f}" if loss is not None else ""
            print(f"  sb {sb//B}: {done/1e3:.0f} kB {done/max(el,1e-9)/1e3:.1f} kB/s"
                  + extra, flush=True)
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
    opt = make_optimizer(model, args)
    use_cpu_coding = args.incremental and args.cpu_coding
    coding_model = copy.deepcopy(model).to("cpu") if use_cpu_coding else model
    coding_device = "cpu" if use_cpu_coding else device
    fh = open(inpath, "rb")
    n = int.from_bytes(fh.read(8), "big")
    sched = LrSchedule(args.lr, total_train_steps(n, args), args.lr_decay)
    bitin = acodec.FastBitInputStream(fh)
    dec = acodec.FastArithmeticDecoder(32, bitin)

    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    padded = bytearray(nsegs * seg)
    t0 = time.time()
    B = args.batch
    coding_step = (torch.compile(coding_model.step, dynamic=True)
                   if args.incremental and args.compile_coding else coding_model.step)
    for sb in range(0, nsegs, B):
        rows = list(range(sb, min(sb + B, nsegs)))
        if args.incremental:
            cache_len = args.ctx + args.block + 1
            inc_cache = coding_model.init_cache(len(rows), cache_len, device=coding_device)
            inc_host = torch.empty((len(rows), 1), dtype=torch.int64)
            inc_dev = torch.empty((len(rows), 1), dtype=torch.int64, device=coding_device)
            inc_logits_host = torch.empty((len(rows), 1, 256), dtype=torch.float32)
        else:
            inc_cache = inc_host = inc_dev = inc_logits_host = None
        for t in range(0, seg, args.block):
            blk = min(args.block, seg - t)
            if args.incremental:
                wstart, winlen, base = begin_incremental_chunk(
                    coding_model, inc_cache, inc_host, inc_dev, padded, rows, seg,
                    t, blk, args.ctx, coding_device)
                # Decode byte-by-byte; all rows of the batch advance in lockstep so
                # one step per position has the encoder's exact batch shape.  The
                # cache prefix contains only positions already coded in this window.
                for j in range(blk):
                    pos = t + j
                    with torch.no_grad():
                        lg = coding_step(inc_dev, inc_cache, base + j)
                    tb_all = cached_coding_tables(lg, inc_logits_host)
                    for k, r in enumerate(rows):
                        lo = r * seg
                        sym = dec.read(tb_all[k, 0])
                        padded[lo + pos] = sym
                        # input position base+j+1 holds the byte just decoded at pos.
                        inc_host[k, 0] = sym
                    if j + 1 < blk:
                        inc_dev.copy_(inc_host)
            else:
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
            inp_t, tgt_t = build_train_tensors(padded, rows, seg, wstart, t, blk,
                                               winlen, device)
            train_chunk(model, opt, inp_t, tgt_t, winlen, args.steps, sched)
            if use_cpu_coding:
                sync_coding_model(coding_model, model)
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
    p.add_argument("--block", "--inc", dest="block", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seglen", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--beta1", type=float, default=0.0)
    p.add_argument("--beta2", type=float, default=0.9999)
    p.add_argument("--eps", type=float, default=1e-9)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lr-decay", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--prior", default="", help="quantized offline-prior artifact; its file size counts as weight bytes")
    p.add_argument("--max-bytes", type=int, default=0)
    p.add_argument("--incremental", action=argparse.BooleanOptionalAction, default=True,
                   help="use symmetric KV-cached coding on both sides (default; "
                        "--no-incremental selects the original full-window-per-byte decode)")
    p.add_argument("--compile-coding", action="store_true",
                   help="torch.compile the incremental coding step (experimental; "
                        "use only with bitwise-verified roundtrips)")
    p.add_argument("--cpu-coding", action="store_true",
                   help="run incremental coding forwards in a CPU weight replica while "
                        "keeping grad-mode online training on --device; encode/decode "
                        "use identical replicas and copies")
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
