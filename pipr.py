"""pipr — unified bit-exact neural/context-mixing compressor.

One codec, three operationally symmetric modes:

* ``--codec neural``: pure online-learning transformer.  Weights are never
  transmitted; encoder and decoder seed identically and replay identical AdamW
  updates on the already-coded prefix.
* ``--codec mixer``: PAQ/cmix-style adaptive byte-context experts only.
* ``--codec hybrid``: a frozen (by default) neural prior distribution supplied
  as one external expert to the adaptive context mixer.  ``--prior`` is
  required and its artifact size is reported as weight bytes.

Stream format is deliberately minimal: an 8-byte big-endian original length,
then one arithmetic-coded byte stream.  Final-segment zero padding is implicit
in both sides and is used for model updates but is not transmitted.  The mode
and hyperparameters are part of the invocation, as in the original nzip drivers.

Bit-exactness contract
----------------------
* embedding/training use one-hot matmul, never gather backward;
* coding forwards are no-grad on both sides and use the same prefill+KV-step
  operation sequence on both sides;
* training forwards are grad-mode on both sides with identical batch shapes;
* neural probability quantization is row-by-row float64 numpy on CPU;
* mixer probability quantization is deterministic float64 numpy;
* all arithmetic-coded frequency tables total exactly FREQ_TOTAL = 2^24.
"""

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import codec as acodec
from matcher import Mixer, prob_to_cumulative
from model import ByteTransformer
from nzipcore import BOS_PAD, FREQ_TOTAL, make_tables
from weightio import artifact_size, load_prior


# ---------------------------------------------------------------------------
# Configuration and model construction
# ---------------------------------------------------------------------------


def resolve_args(args):
    """Resolve mode-dependent defaults and validate the invocation.

    The verified pure-neural online recipe is block64/steps1/lr3e-4/beta1=0/
    beta2=0.9999/eps1e-9/wd0.  Hybrid instead defaults to block256/steps0
    because the reference frozen-prior architecture and all existing prior
    artifacts were trained/evaluated in that windowing.  Both can still be
    overridden explicitly, provided the prior metadata accepts the windowing.
    """
    if args.block is None:
        args.block = 256 if args.codec in ("mixer", "hybrid") else 64
    if args.steps is None:
        args.steps = 0 if args.codec in ("mixer", "hybrid") else 1

    if args.codec == "hybrid" and not args.prior:
        raise ValueError("hybrid mode requires --prior (the artifact bytes are part of the format accounting)")
    if args.codec == "mixer" and args.prior:
        raise ValueError("mixer-only mode does not use a neural prior; omit --prior")
    if args.layers < 1 or args.dmodel < 1 or args.heads < 1:
        raise ValueError("layers/dmodel/heads must be positive")
    if args.dmodel % args.heads:
        raise ValueError("dmodel must be divisible by heads")
    if args.ctx < 1 or args.block < 1 or args.batch < 1 or args.seglen < 1:
        raise ValueError("ctx/block/batch/seglen must be positive")
    if args.steps < 0:
        raise ValueError("steps must be nonnegative")
    return args


def build_model(args):
    torch.manual_seed(args.seed)
    maxlen = args.ctx + args.block + 2
    return ByteTransformer(256, args.layers, args.dmodel, args.heads, ctx_len=maxlen)


def init_model(args):
    """Construct the deterministic initial model and optionally load a prior.

    Encode and decode perform precisely the same construction/load, so any
    subsequent online training starts from bitwise-identical weights.
    """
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
    """Construct the online optimizer identically on both sides."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )


def total_train_steps(n, args):
    """Exact number of replayed optimizer steps for this file and invocation."""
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
    """Optional integer-replayable linear decay across all training steps."""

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


# ---------------------------------------------------------------------------
# Shared neural training and KV-cached coding helpers
# ---------------------------------------------------------------------------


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
    """Replay online training for one coded chunk on both sides."""
    loss = None
    for _ in range(steps):
        logits = model(inp_t)
        loss = F.cross_entropy(
            logits[:, :winlen].reshape(-1, 256).float(),
            tgt_t.reshape(-1),
        )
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
    """Copy one coding step's logits to reusable CPU memory and quantize."""
    if logits.device.type == "cpu":
        return make_tables(logits)
    host.copy_(logits)
    return make_tables(host.numpy())


def begin_incremental_chunk(model, cache, cur_host, cur_dev, padded, rows, seg,
                            t, blk, ctx, device):
    """Prefill context and initialise the first token for KV-cached coding.

    Position ``base`` is the first query position.  Its input token is the byte
    immediately before the chunk (or BOS at the window start).  Prefill covers
    only positions before that token; the token itself is appended by the first
    single-position step.  Encoder and decoder therefore execute exactly the
    same no-grad kernel sequence.
    """
    wstart = max(0, t - ctx)
    winlen = (t + blk) - wstart
    base = t - wstart

    if base:
        pinp = np.zeros((len(rows), base), dtype=np.int64)
        pinp[:, 0] = BOS_PAD
        for k, r in enumerate(rows):
            lo = r * seg
            # Positions 1..base-1 hold bytes wstart..t-2.  Byte t-1 is the
            # first stepped query token rather than part of the parallel prompt.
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
    """Copy updated training weights into a CPU coding replica bitwise."""
    with torch.no_grad():
        for dst, src in zip(coding_model.parameters(), train_model.parameters()):
            dst.copy_(src.detach().cpu())


def transmitted(n, r, seg, pos):
    """Whether this padded-stream position is real input and must be coded.

    Positions at or after n are zero padding.  Both sides know them from the
    length header, so they are replayed through the models but not arithmetic
    coded.  This keeps the model contract unchanged without paying stream bytes
    for deterministic padding.
    """
    return r * seg + pos < n


def softmax_rows_inplace(logits, host, out):
    """Convert [batch,1,256] logits to row-wise float64 softmaxes in ``out``.

    Conversion and normalization are done independently row by row on CPU.  The
    result depends only on each row's input bits, not on device kernel shape or
    batched numpy reduction order.
    """
    if logits.device.type == "cpu":
        arr = logits.detach().numpy()
    else:
        host.copy_(logits)
        arr = host.numpy()
    arr = arr.reshape(-1, 256)
    for i in range(arr.shape[0]):
        row = out[i]
        np.copyto(row, arr[i], casting="same_kind")
        row -= row.max()
        np.exp(row, out=row)
        row /= row.sum()
    return out


def make_mixer(args, external):
    return Mixer(
        eta=args.eta,
        weight_floor=args.mixer_weight_floor,
        external=external,
        sparse_alpha=args.sparse_alpha,
    )


def open_encoder(outpath, n):
    fh = open(outpath, "wb")
    fh.write(n.to_bytes(8, "big"))
    bitout = acodec.FastBitOutputStream(fh)
    enc = acodec.FastArithmeticEncoder(32, bitout)
    return fh, bitout, enc


def open_decoder(inpath):
    fh = open(inpath, "rb")
    n = int.from_bytes(fh.read(8), "big")
    bitin = acodec.FastBitInputStream(fh)
    dec = acodec.FastArithmeticDecoder(32, bitin)
    return fh, bitin, dec, n


def print_encode_accounting(args, n, outpath, elapsed):
    stream_bytes = os.path.getsize(outpath)
    weight_bytes = artifact_size(args.prior) if args.prior else 0
    total_bytes = stream_bytes + weight_bytes
    print(
        f"codec={args.codec} raw={n} stream_bytes={stream_bytes} "
        f"weight_bytes={weight_bytes} total_bytes={total_bytes} "
        f"stream_bits_per_byte={8.0 * stream_bytes / max(n, 1):.6f} "
        f"total_bits_per_byte={8.0 * total_bytes / max(n, 1):.6f} "
        f"time={elapsed:.1f}s",
        file=sys.stderr,
    )
    return stream_bytes, weight_bytes, total_bytes


# ---------------------------------------------------------------------------
# Mixer-only mode
# ---------------------------------------------------------------------------


def compress_mixer(data, outpath, args):
    n = len(data)
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    padded = bytearray(data) + bytearray(nsegs * seg - n)
    fh, bitout, enc = open_encoder(outpath, n)
    t0 = time.time()
    done = 0

    for sb in range(0, nsegs, args.batch):
        rows = list(range(sb, min(sb + args.batch, nsegs)))
        mixers = [make_mixer(args, external=False) for _ in rows]
        for t in range(0, seg, args.block):
            blk = min(args.block, seg - t)
            # Position-major row order exactly matches the decoder (and the
            # neural modes), even though row mixer states are independent.
            for j in range(blk):
                pos = t + j
                for k, r in enumerate(rows):
                    mix = mixers[k]
                    table = prob_to_cumulative(mix.prob(), total=FREQ_TOTAL)
                    lo = r * seg
                    sym = padded[lo + pos]
                    if transmitted(n, r, seg, pos):
                        enc.write(table, sym)
                    mix.update(sym)
                    done += 1
        if not args.quiet and (sb // args.batch) % 4 == 0:
            el = time.time() - t0
            print(f"  sb {sb//args.batch}: {done/1e3:.0f} kB "
                  f"{done/max(el,1e-9)/1e3:.1f} kB/s", flush=True)

    enc.finish()
    bitout.finish()
    fh.close()
    print_encode_accounting(args, n, outpath, time.time() - t0)


def decompress_mixer(inpath, outpath, args):
    fh, bitin, dec, n = open_decoder(inpath)
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    padded = bytearray(nsegs * seg)
    t0 = time.time()
    done = 0

    for sb in range(0, nsegs, args.batch):
        rows = list(range(sb, min(sb + args.batch, nsegs)))
        mixers = [make_mixer(args, external=False) for _ in rows]
        for t in range(0, seg, args.block):
            blk = min(args.block, seg - t)
            for j in range(blk):
                pos = t + j
                for k, r in enumerate(rows):
                    mix = mixers[k]
                    table = prob_to_cumulative(mix.prob(), total=FREQ_TOTAL)
                    sym = dec.read(table) if transmitted(n, r, seg, pos) else 0
                    lo = r * seg
                    padded[lo + pos] = sym
                    mix.update(sym)
                    done += 1
        if not args.quiet:
            el = time.time() - t0
            print(f"  decode sb {sb//args.batch}: {done/1e3:.0f} kB "
                  f"{done/max(el,1e-9)/1e3:.1f} kB/s", flush=True)

    fh.close()
    open(outpath, "wb").write(bytes(padded[:n]))
    print(f"decoded {n} bytes in {time.time()-t0:.1f}s", file=sys.stderr)


# ---------------------------------------------------------------------------
# Neural and hybrid neural+mixer modes
# ---------------------------------------------------------------------------


def compress_neural(data, outpath, args):
    """Compress with pure neural tables or neural-expert/mixer hybrid tables."""
    device = args.device
    hybrid = args.codec == "hybrid"
    model = init_model(args).to(device)
    opt = make_optimizer(model, args)
    sched = LrSchedule(args.lr, total_train_steps(len(data), args), args.lr_decay)

    use_cpu_coding = args.cpu_coding
    coding_model = copy.deepcopy(model).to("cpu") if use_cpu_coding else model
    coding_device = "cpu" if use_cpu_coding else device

    n = len(data)
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    padded = bytearray(data) + bytearray(nsegs * seg - n)
    fh, bitout, enc = open_encoder(outpath, n)

    t0 = time.time()
    done = 0
    loss = None
    for sb in range(0, nsegs, args.batch):
        rows = list(range(sb, min(sb + args.batch, nsegs)))
        mixers = [make_mixer(args, external=True) for _ in rows] if hybrid else None
        cache_len = args.ctx + args.block + 1
        inc_cache = coding_model.init_cache(len(rows), cache_len, device=coding_device)
        inc_host = torch.empty((len(rows), 1), dtype=torch.int64)
        inc_dev = torch.empty((len(rows), 1), dtype=torch.int64, device=coding_device)
        inc_logits_host = torch.empty((len(rows), 1, 256), dtype=torch.float32)
        ext_probs = np.empty((len(rows), 256), dtype=np.float64) if hybrid else None

        for t in range(0, seg, args.block):
            blk = min(args.block, seg - t)
            wstart, winlen, base = begin_incremental_chunk(
                coding_model, inc_cache, inc_host, inc_dev, padded, rows, seg,
                t, blk, args.ctx, coding_device)

            # Position-major row order: (row0,t), (row1,t), ..., then t+1.
            for j in range(blk):
                pos = t + j
                with torch.no_grad():
                    lg = coding_model.step(inc_dev, inc_cache, base + j)

                if hybrid:
                    softmax_rows_inplace(lg, inc_logits_host, ext_probs)
                    for k, r in enumerate(rows):
                        mix = mixers[k]
                        table = prob_to_cumulative(
                            mix.prob(external=ext_probs[k]), total=FREQ_TOTAL)
                        lo = r * seg
                        sym = padded[lo + pos]
                        if transmitted(n, r, seg, pos):
                            enc.write(table, sym)
                        mix.update(sym)
                        # Position base+j+1 holds the byte just coded at pos.
                        inc_host[k, 0] = sym
                        done += 1
                else:
                    tb_all = cached_coding_tables(lg, inc_logits_host)
                    for k, r in enumerate(rows):
                        lo = r * seg
                        sym = padded[lo + pos]
                        if transmitted(n, r, seg, pos):
                            enc.write(tb_all[k, 0], sym)
                        inc_host[k, 0] = sym
                        done += 1

                if j + 1 < blk:
                    inc_dev.copy_(inc_host)

            # Online neural training is part of the bitstream contract when
            # steps > 0.  Hybrid defaults to steps=0 (frozen prior), but the
            # same symmetric path is used if experimentally enabled.
            if args.steps:
                inp_t, tgt_t = build_train_tensors(
                    padded, rows, seg, wstart, t, blk, winlen, device)
                loss = train_chunk(model, opt, inp_t, tgt_t, winlen,
                                   args.steps, sched)
                if use_cpu_coding:
                    sync_coding_model(coding_model, model)

        if not args.quiet and (sb // args.batch) % 4 == 0:
            el = time.time() - t0
            extra = f" loss {loss.item():.3f}" if loss is not None else ""
            print(f"  sb {sb//args.batch}: {done/1e3:.0f} kB "
                  f"{done/max(el,1e-9)/1e3:.1f} kB/s" + extra, flush=True)

    enc.finish()
    bitout.finish()
    fh.close()
    print_encode_accounting(args, n, outpath, time.time() - t0)


def decompress_neural(inpath, outpath, args):
    """Decode pure-neural or hybrid streams with the encoder's exact op order."""
    device = args.device
    hybrid = args.codec == "hybrid"
    model = init_model(args).to(device)
    opt = make_optimizer(model, args)

    use_cpu_coding = args.cpu_coding
    coding_model = copy.deepcopy(model).to("cpu") if use_cpu_coding else model
    coding_device = "cpu" if use_cpu_coding else device

    fh, bitin, dec, n = open_decoder(inpath)
    sched = LrSchedule(args.lr, total_train_steps(n, args), args.lr_decay)
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    padded = bytearray(nsegs * seg)

    t0 = time.time()
    done = 0
    for sb in range(0, nsegs, args.batch):
        rows = list(range(sb, min(sb + args.batch, nsegs)))
        mixers = [make_mixer(args, external=True) for _ in rows] if hybrid else None
        cache_len = args.ctx + args.block + 1
        inc_cache = coding_model.init_cache(len(rows), cache_len, device=coding_device)
        inc_host = torch.empty((len(rows), 1), dtype=torch.int64)
        inc_dev = torch.empty((len(rows), 1), dtype=torch.int64, device=coding_device)
        inc_logits_host = torch.empty((len(rows), 1, 256), dtype=torch.float32)
        ext_probs = np.empty((len(rows), 256), dtype=np.float64) if hybrid else None

        for t in range(0, seg, args.block):
            blk = min(args.block, seg - t)
            wstart, winlen, base = begin_incremental_chunk(
                coding_model, inc_cache, inc_host, inc_dev, padded, rows, seg,
                t, blk, args.ctx, coding_device)

            for j in range(blk):
                pos = t + j
                with torch.no_grad():
                    lg = coding_model.step(inc_dev, inc_cache, base + j)

                if hybrid:
                    softmax_rows_inplace(lg, inc_logits_host, ext_probs)
                    for k, r in enumerate(rows):
                        mix = mixers[k]
                        table = prob_to_cumulative(
                            mix.prob(external=ext_probs[k]), total=FREQ_TOTAL)
                        sym = dec.read(table) if transmitted(n, r, seg, pos) else 0
                        lo = r * seg
                        padded[lo + pos] = sym
                        mix.update(sym)
                        inc_host[k, 0] = sym
                        done += 1
                else:
                    tb_all = cached_coding_tables(lg, inc_logits_host)
                    for k, r in enumerate(rows):
                        sym = dec.read(tb_all[k, 0]) if transmitted(n, r, seg, pos) else 0
                        lo = r * seg
                        padded[lo + pos] = sym
                        inc_host[k, 0] = sym
                        done += 1

                if j + 1 < blk:
                    inc_dev.copy_(inc_host)

            if args.steps:
                inp_t, tgt_t = build_train_tensors(
                    padded, rows, seg, wstart, t, blk, winlen, device)
                train_chunk(model, opt, inp_t, tgt_t, winlen, args.steps, sched)
                if use_cpu_coding:
                    sync_coding_model(coding_model, model)

        if not args.quiet:
            el = time.time() - t0
            print(f"  decode sb {sb//args.batch}: {done/1e3:.0f} kB "
                  f"{done/max(el,1e-9)/1e3:.1f} kB/s", flush=True)

    fh.close()
    open(outpath, "wb").write(bytes(padded[:n]))
    print(f"decoded {n} bytes in {time.time()-t0:.1f}s", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def compress(data, outpath, args):
    if args.codec == "mixer":
        return compress_mixer(data, outpath, args)
    return compress_neural(data, outpath, args)


def decompress(inpath, outpath, args):
    if args.codec == "mixer":
        return decompress_mixer(inpath, outpath, args)
    return decompress_neural(inpath, outpath, args)


def build_parser():
    p = argparse.ArgumentParser(
        description="bit-exact unified neural/context-mixing compressor")
    p.add_argument("mode", choices=["c", "d"], help="c=compress, d=decompress")
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--codec", choices=["neural", "mixer", "hybrid"], default="neural",
                   help="compression mode (default: neural online)")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--dmodel", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--block", "--inc", dest="block", type=int, default=None,
                   help="bytes per chunk; default 64 in neural mode, 256 in mixer/hybrid")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seglen", type=int, default=4096)
    p.add_argument("--steps", type=int, default=None,
                   help="online neural AdamW steps per chunk; default 1 neural, 0 hybrid")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta1", type=float, default=0.0)
    p.add_argument("--beta2", type=float, default=0.9999)
    p.add_argument("--eps", type=float, default=1e-9)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lr-decay", action="store_true",
                   help="linearly decay lr to zero across the file's training steps")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--prior", default="",
                   help="quantized neural prior artifact (required in hybrid mode); "
                        "its file size counts as weight bytes")
    p.add_argument("--cpu-coding", action="store_true",
                   help="run no-grad KV coding in a CPU replica while training stays on --device")
    p.add_argument("--eta", type=float, default=0.7,
                   help="mixer exponentiated-weights learning rate")
    p.add_argument("--mixer-weight-floor", type=float, default=0.02,
                   help="mixer expert weight floor")
    p.add_argument("--sparse-alpha", type=float, default=0.0005,
                   help="sparse n-gram add-alpha smoothing")
    p.add_argument("--max-bytes", type=int, default=0)
    p.add_argument("--quiet", action="store_true", help="suppress per-segment progress")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        resolve_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"device {args.device} codec {args.codec} block {args.block} steps {args.steps}",
          file=sys.stderr)
    if args.mode == "c":
        data = open(args.inp, "rb").read()
        if args.max_bytes:
            data = data[:args.max_bytes]
        compress(data, args.out, args)
    else:
        decompress(args.inp, args.out, args)


if __name__ == "__main__":
    main()
