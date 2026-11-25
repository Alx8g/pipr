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
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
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
        args.block = 256 if args.codec in ("mixer", "hybrid", "fixed-hybrid") else 64
    if args.steps is None:
        args.steps = 0 if args.codec in ("mixer", "hybrid", "fixed-hybrid") else 1

    if args.codec in ("hybrid", "fixed-hybrid") and not args.prior:
        raise ValueError("hybrid modes require --prior (the artifact bytes are part of the format accounting)")
    if args.codec == "mixer" and args.prior:
        raise ValueError("mixer-only mode does not use a neural prior; omit --prior")
    if args.layers < 1 or args.dmodel < 1 or args.heads < 1:
        raise ValueError("layers/dmodel/heads must be positive")
    if args.dmodel % args.heads:
        raise ValueError("dmodel must be divisible by heads")
    if args.ctx < 1 or args.block < 1 or args.batch < 1 or args.seglen < 1:
        raise ValueError("ctx/block/batch/seglen must be positive")
    if getattr(args, "neural_streams", 64) < 1:
        raise ValueError("neural-streams must be positive")
    if getattr(args, "neural_workers", 4) < 1:
        raise ValueError("neural-workers must be positive")
    if getattr(args, "neural_worker_threads", 1) < 1:
        raise ValueError("neural-worker-threads must be positive")
    if args.codec == "mixer" and getattr(args, "level", None) is not None and not args.zoo32:
        raise ValueError("--level is a complete curated fixed-mixer composition and cannot be combined with --no-zoo32")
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
        if not getattr(args, "quiet", False):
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


def make_mixer_batch(rows, args):
    """Construct the hybrid row mixer backend.

    The Rust backend is bit-compatible with ``Mixer(external=True)`` and is
    used whenever available.  ``python`` and ``rust`` are explicit escape
    hatches for debugging; both produce the same tables bitwise.
    """
    backend = getattr(args, "mixer_backend", "auto")
    default_hparams = (
        float(args.eta) == 0.7
        and float(args.mixer_weight_floor) == 0.02
        and float(args.sparse_alpha) == 0.0005
    )
    if backend == "rust" and not default_hparams:
        raise ValueError(
            "rust mixer backend currently implements the default eta/floor/alpha; "
            "use --mixer-backend python for non-default mixer hyperparameters")
    if backend in ("auto", "rust") and default_hparams:
        try:
            from rustbridge import RustMixerBatch
            return RustMixerBatch(rows)
        except Exception:
            if backend == "rust":
                raise
    if backend in ("auto", "python"):
        return [make_mixer(args, external=True) for _ in range(rows)]
    raise ValueError(f"unknown mixer backend {backend!r}")


def fast_chunk_plan(rows, seg, block, ctx, max_streams):
    """Group independent same-geometry chunks for frozen-prior encode batching.

    Each item is ``(chunk_indices, base, max_block)``.  The first few chunks of
    a row can have a shorter context and therefore a different absolute base;
    they are never mixed with later full-context chunks.  Within a group every
    unit is an independent (row, chunk) stream at the same step positions, so
    widening the torch batch does not alter the per-stream bit results on CPU
    (verified by probe_hybrid_widths.py and end-to-end cmp tests).
    """
    nrows = len(rows)
    nchunks = (seg + block - 1) // block
    width_in_chunks = max(1, int(max_streams) // nrows)
    groups = []
    c = 0
    while c < nchunks:
        t = c * block
        base = t - max(0, t - ctx)
        chunks = []
        while c < nchunks and len(chunks) < width_in_chunks:
            t = c * block
            this_base = t - max(0, t - ctx)
            if chunks and this_base != base:
                break
            blk = min(block, seg - t)
            chunks.append((c, blk))
            c += 1
        maxblk = max(blk for _, blk in chunks)
        groups.append((chunks, base, maxblk))
    return groups


def precompute_frozen_neural_group(coding_model, padded, rows, seg, args,
                                   chunks, base, maxblk, coding_device):
    """Precompute exact hybrid external distributions for independent chunks.

    This is an encode-only reordering made valid by ``steps=0``: the frozen
    neural model never observes mixer output, so all row/chunk streams are
    independent.  Every stream still uses the same prefill+single-position KV
    step positions as the serial implementation.  Only the batch width changes;
    CPU GEMM/SDPA row results are bitwise stable across the widths used here
    (batch >= 4), which is verified before this path is enabled.
    """
    nrows = len(rows)
    nchunks = len(chunks)
    width = nrows * nchunks
    cache_len = args.ctx + args.block + 1
    inc_cache = coding_model.init_cache(width, cache_len, device=coding_device)
    inc_host = torch.empty((width, 1), dtype=torch.int64)
    inc_dev = torch.empty((width, 1), dtype=torch.int64, device=coding_device)
    inc_logits_host = torch.empty((width, 1, 256), dtype=torch.float32)

    # unit index u = chunk_index_in_group * nrows + row_index.  The first
    # dimension of the result is chunk, then position, then row, so the coding
    # loop's externals slice ``out[ci, j]`` is already contiguous [rows,256].
    out = np.empty((nchunks, maxblk, nrows, 256), dtype=np.float64)

    if base:
        pinp = np.zeros((width, base), dtype=np.int64)
        pinp[:, 0] = BOS_PAD
        for u in range(width):
            ci, k = divmod(u, nrows)
            c, _blk = chunks[ci]
            r = rows[k]
            t = c * args.block
            wstart = t - base
            lo = r * seg
            pinp[u, 1:] = padded[lo + wstart: lo + t - 1]
        pinp_t = torch.from_numpy(pinp).to(coding_device)
        with torch.no_grad():
            coding_model.prefill(pinp_t, inc_cache)

    for u in range(width):
        ci, k = divmod(u, nrows)
        c, _blk = chunks[ci]
        r = rows[k]
        t = c * args.block
        lo = r * seg
        inc_host[u, 0] = BOS_PAD if base == 0 else padded[lo + t - 1]
    inc_dev.copy_(inc_host)
    batch_probs = np.empty((width, 256), dtype=np.float64)

    for j in range(maxblk):
        with torch.no_grad():
            lg = coding_model.step(inc_dev, inc_cache, base + j)
        if lg.device.type == "cpu":
            arr = lg.detach().numpy()
        else:
            inc_logits_host.copy_(lg)
            arr = inc_logits_host.numpy()
        arr = arr.reshape(-1, 256)

        # Vectorized form of the serial row-wise softmax.  Max is exact, exp
        # is elementwise, and NumPy uses the same per-row pairwise sum order
        # for contiguous rows; randomized probes and end-to-end cmp streams
        # are bitwise identical to the explicit per-row loop.
        np.copyto(batch_probs, arr, casting="same_kind")
        batch_probs -= batch_probs.max(axis=1)[:, None]
        np.exp(batch_probs, out=batch_probs)
        batch_probs /= batch_probs.sum(axis=1)[:, None]

        for u in range(width):
            ci, k = divmod(u, nrows)
            c, blk = chunks[ci]
            r = rows[k]
            t = c * args.block
            lo = r * seg
            if j < blk:
                # Preserve the exact float64 probabilities computed above;
                # this is only a bit-preserving relocation into chunk order.
                out[ci, j, k] = batch_probs[u]
            if j + 1 < blk:
                inc_host[u, 0] = padded[lo + t + j]
            else:
                # Completed streams are inert padding.  Their future values do
                # not affect any independent real stream in the batch.
                inc_host[u, 0] = 0
        if j + 1 < maxblk:
            inc_dev.copy_(inc_host)
    return out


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


def rust_mixer_binary():
    """Return the fixed-point mixer binary, building the Rust crate if needed."""
    root = os.path.dirname(os.path.abspath(__file__))
    exe = os.path.join(root, "rustmixer", "target", "release", "pipr")
    if not os.path.exists(exe):
        from rustbridge import build_rust_mixer
        build_rust_mixer(verbose=False)
    if not os.path.exists(exe):
        raise RuntimeError("Rust fixed-point mixer binary is missing")
    return exe


def compress_mixer(data, outpath, args):
    """Compress with the canonical fixed-point memory-dieted Rust mixer.

    The Python driver is a thin canonical-CLI wrapper around the native codec;
    no Python floating-point or mixer state enters the bitstream.  Files are
    self-describing PIPR fixeddirect streams.  sparse32qs is enabled by default
    (``--no-zoo32`` selects the memory-minimal ablation configuration).
    """
    n = len(data)
    exe = rust_mixer_binary()
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="pipr-fixed-mixer-") as td:
        inp = os.path.join(td, "input.bin")
        with open(inp, "wb") as fh:
            fh.write(data)
        cmd = [exe, "c"]
        if getattr(args, "level", None) is not None:
            cmd.extend(["--level", str(args.level)])
        elif not args.zoo32:
            cmd.append("--no-zoo32")
        if not getattr(args, "ppmd", True):
            cmd.append("--no-ppmd")
        cmd.extend([inp, outpath])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode:
            sys.stderr.write(proc.stderr.decode("utf-8", "replace"))
            raise RuntimeError(f"Rust fixed mixer encode failed with status {proc.returncode}")
        if not args.quiet:
            sys.stderr.write(proc.stderr.decode("utf-8", "replace"))
    elapsed = time.time() - t0
    print_encode_accounting(args, n, outpath, elapsed)


def decompress_mixer(inpath, outpath, args):
    """Decode a self-describing fixed-point memory-dieted Rust mixer stream."""
    exe = rust_mixer_binary()
    cmd = [exe, "d", inpath, outpath]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        sys.stderr.write(proc.stderr.decode("utf-8", "replace"))
        raise RuntimeError(f"Rust fixed mixer decode failed with status {proc.returncode}")
    if not args.quiet:
        sys.stderr.write(proc.stderr.decode("utf-8", "replace"))


# ---------------------------------------------------------------------------
# Neural and hybrid neural+mixer modes
# ---------------------------------------------------------------------------


_NEURAL_MP = {}


def _frozen_worker_init(padded_bytes, args):
    """Initialize one frozen model replica in a spawned neural worker."""
    torch.set_num_threads(max(1, int(getattr(args, "neural_worker_threads", 1))))
    model = init_model(args).to("cpu")
    _NEURAL_MP["model"] = model
    _NEURAL_MP["padded"] = bytearray(padded_bytes)
    _NEURAL_MP["args"] = args


def _frozen_worker_job(task):
    """Evaluate one independent chunk group in a worker process.

    Every task uses batch width at least four in the fast path.  Widths in
    that regime were probed bitwise row-stable, so splitting a wide chunk
    group across worker processes does not change any emitted distribution.
    """
    group_index, rows, chunks, base, maxblk = task
    out = precompute_frozen_neural_group(
        _NEURAL_MP["model"], _NEURAL_MP["padded"], list(rows),
        _NEURAL_MP["args"].seglen, _NEURAL_MP["args"], chunks, base, maxblk,
        "cpu")
    return group_index, out


def compress_hybrid_fast(data, outpath, args):
    """Frozen-prior hybrid encoder with chunk-parallel neural evaluation.

    The emitted byte stream is intentionally identical to ``compress_neural``:
    the arithmetic encoder still consumes tables in position-major row order,
    each row mixer advances byte-for-byte in the same sequence, and every real
    neural stream uses the same prefill/KV-step positions.  Only independent
    computations are batched or moved into the bit-compatible Rust mixer.
    """
    from rustbridge import RustMixerBatch

    device = args.device
    model = init_model(args).to(device)
    # Keep construction symmetric with the serial path even though no training
    # steps are replayed in the frozen-prior fast path.
    opt = make_optimizer(model, args)
    del opt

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
    for sb in range(0, nsegs, args.batch):
        rows = list(range(sb, min(sb + args.batch, nsegs)))
        nrows = len(rows)
        syms = np.empty(nrows, dtype=np.uint8)
        with RustMixerBatch(nrows) as mixers:
            groups = fast_chunk_plan(
                rows, seg, args.block, args.ctx, args.neural_streams)

            def encode_group(chunks, ext):
                nonlocal done
                for ci, (c, blk) in enumerate(chunks):
                    t = c * args.block
                    for j in range(blk):
                        pos = t + j
                        for k, r in enumerate(rows):
                            syms[k] = padded[r * seg + pos]
                        tables = mixers.tables_update(
                            ext[ci, j], syms, FREQ_TOTAL)
                        for k, r in enumerate(rows):
                            if transmitted(n, r, seg, pos):
                                enc.write(tables[k], int(syms[k]))
                        done += nrows

            nworkers = max(1, int(getattr(args, "neural_workers", 1)))
            if nworkers > 1 and len(groups) > 1:
                tasks = [
                    (gi, tuple(rows), tuple(chunks), base, maxblk)
                    for gi, (chunks, base, maxblk) in enumerate(groups)
                ]
                ctx = mp.get_context("spawn")
                # Spawned workers each own one torch interpreter/model replica
                # and compute disjoint independent chunk groups.  Results are
                # consumed in stream order; only arithmetic coding must remain
                # serial, and it is a small fraction of total encode cost.
                with ctx.Pool(
                        nworkers, initializer=_frozen_worker_init,
                        initargs=(bytes(padded), args)) as pool:
                    result_iter = pool.imap(_frozen_worker_job, tasks, chunksize=1)
                    for expect, (chunks, _base, _maxblk) in enumerate(groups):
                        got, ext = next(result_iter)
                        if got != expect:
                            raise RuntimeError("neural worker results out of order")
                        encode_group(chunks, ext)
            else:
                for chunks, base, maxblk in groups:
                    ext = precompute_frozen_neural_group(
                        coding_model, padded, rows, seg, args,
                        chunks, base, maxblk, coding_device)
                    encode_group(chunks, ext)
        if not args.quiet and (sb // args.batch) % 4 == 0:
            el = time.time() - t0
            print(f"  sb {sb//args.batch}: {done/1e3:.0f} kB "
                  f"{done/max(el,1e-9)/1e3:.1f} kB/s", flush=True)

    enc.finish()
    bitout.finish()
    fh.close()
    print_encode_accounting(args, n, outpath, time.time() - t0)


def compress_neural(data, outpath, args):
    """Compress with pure neural tables or neural-expert/mixer hybrid tables."""
    device = args.device
    hybrid = args.codec in ("hybrid", "fixed-hybrid")
    fixed_hybrid = args.codec == "fixed-hybrid"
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
        if fixed_hybrid:
            from rustfixedbridge import RustFixedMixerBatch
            mixers = RustFixedMixerBatch(len(rows), zoo32=args.zoo32)
        else:
            mixers = make_mixer_batch(len(rows), args) if hybrid else None
        cache_len = args.ctx + args.block + 1
        inc_cache = coding_model.init_cache(len(rows), cache_len, device=coding_device)
        inc_host = torch.empty((len(rows), 1), dtype=torch.int64)
        inc_dev = torch.empty((len(rows), 1), dtype=torch.int64, device=coding_device)
        inc_logits_host = torch.empty((len(rows), 1, 256), dtype=torch.float32)
        ext_probs = np.empty((len(rows), 256), dtype=np.float64) if hybrid else None
        hybrid_syms = np.empty(len(rows), dtype=np.uint8) if hybrid else None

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
                    if fixed_hybrid:
                        # Fixed-point hybrid: neural softmax is one byte expert;
                        # coding is eight MSB-first binary decisions at total 4096.
                        # Rows remain position-major; within a position bits are
                        # interleaved bitpos-major deterministically on both sides.
                        mixers.set_externals(ext_probs)
                        bitrow = np.empty(len(rows), dtype=np.uint8)
                        syms = np.empty(len(rows), dtype=np.uint8)
                        for k, r in enumerate(rows):
                            syms[k] = padded[r * seg + pos]
                        for bitpos in range(8):
                            p1s = mixers.bit_probs()
                            shift = 7 - bitpos
                            for k, r in enumerate(rows):
                                bit = int((int(syms[k]) >> shift) & 1)
                                bitrow[k] = bit
                                if transmitted(n, r, seg, pos):
                                    p1 = int(p1s[k])
                                    enc.write([4096 - p1, 4096], bit)
                            mixers.update_bits(bitrow)
                        for k, r in enumerate(rows):
                            sym = int(syms[k])
                            inc_host[k, 0] = sym
                            done += 1
                    elif hasattr(mixers, "tables_update"):
                        for k, r in enumerate(rows):
                            hybrid_syms[k] = padded[r * seg + pos]
                        tables = mixers.tables_update(ext_probs, hybrid_syms, FREQ_TOTAL)
                        for k, r in enumerate(rows):
                            sym = int(hybrid_syms[k])
                            if transmitted(n, r, seg, pos):
                                enc.write(tables[k], sym)
                            # Position base+j+1 holds the byte just coded at pos.
                            inc_host[k, 0] = sym
                            done += 1
                    else:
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
    hybrid = args.codec in ("hybrid", "fixed-hybrid")
    fixed_hybrid = args.codec == "fixed-hybrid"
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
        if fixed_hybrid:
            from rustfixedbridge import RustFixedMixerBatch
            mixers = RustFixedMixerBatch(len(rows), zoo32=args.zoo32)
        else:
            mixers = make_mixer_batch(len(rows), args) if hybrid else None
        cache_len = args.ctx + args.block + 1
        inc_cache = coding_model.init_cache(len(rows), cache_len, device=coding_device)
        inc_host = torch.empty((len(rows), 1), dtype=torch.int64)
        inc_dev = torch.empty((len(rows), 1), dtype=torch.int64, device=coding_device)
        inc_logits_host = torch.empty((len(rows), 1, 256), dtype=torch.float32)
        ext_probs = np.empty((len(rows), 256), dtype=np.float64) if hybrid else None
        hybrid_syms = np.empty(len(rows), dtype=np.uint8) if hybrid else None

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
                    if fixed_hybrid:
                        mixers.set_externals(ext_probs)
                        bitrow = np.empty(len(rows), dtype=np.uint8)
                        bytevals = np.zeros(len(rows), dtype=np.uint8)
                        for bitpos in range(8):
                            p1s = mixers.bit_probs()
                            shift = 7 - bitpos
                            for k, r in enumerate(rows):
                                if transmitted(n, r, seg, pos):
                                    p1 = int(p1s[k])
                                    bit = dec.read([4096 - p1, 4096])
                                else:
                                    bit = 0
                                bitrow[k] = bit
                                bytevals[k] |= np.uint8(bit << shift)
                            mixers.update_bits(bitrow)
                        for k, r in enumerate(rows):
                            sym = int(bytevals[k])
                            lo = r * seg
                            padded[lo + pos] = sym
                            inc_host[k, 0] = sym
                            done += 1
                    elif hasattr(mixers, "tables"):
                        tables = mixers.tables(ext_probs, FREQ_TOTAL)
                        for k, r in enumerate(rows):
                            sym = dec.read(tables[k]) if transmitted(n, r, seg, pos) else 0
                            lo = r * seg
                            padded[lo + pos] = sym
                            hybrid_syms[k] = sym
                            inc_host[k, 0] = sym
                            done += 1
                        mixers.update(hybrid_syms)
                    else:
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


def fast_hybrid_encode_eligible(n, args):
    """Whether the bit-identical chunk-parallel frozen hybrid encode applies."""
    if args.codec != "hybrid" or args.steps != 0:
        return False
    if not getattr(args, "fast_encode", True):
        return False
    if getattr(args, "mixer_backend", "auto") == "python":
        return False
    # The native mixer fast path is currently compiled for the canonical
    # hybrid hyperparameters.  Non-default experiments deliberately use the
    # serial Python-mixer path rather than silently changing the bitstream.
    if not (float(args.eta) == 0.7 and float(args.mixer_weight_floor) == 0.02
            and float(args.sparse_alpha) == 0.0005):
        return False
    coding_device = "cpu" if args.cpu_coding else args.device
    if coding_device != "cpu":
        return False
    seg = args.seglen
    nsegs = (n + seg - 1) // seg
    if nsegs < 4:
        return False
    group_sizes = []
    for sb in range(0, nsegs, args.batch):
        group_sizes.append(min(args.batch, nsegs - sb))
    # Batch widths one to three use different CPU GEMM/vector code paths in
    # torch.  Width four and wider are bitwise row-stable, so only then may
    # independent chunks be widened without changing the emitted stream.
    return min(group_sizes) >= 4


def compress(data, outpath, args):
    if args.codec == "mixer":
        return compress_mixer(data, outpath, args)
    if fast_hybrid_encode_eligible(len(data), args):
        return compress_hybrid_fast(data, outpath, args)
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
    p.add_argument("--codec", choices=["neural", "mixer", "hybrid", "fixed-hybrid"], default="neural",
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
    p.add_argument("--mixer-backend", choices=["auto", "rust", "python"], default="auto",
                   help="legacy hybrid mixer implementation; rust is bit-compatible and default when available")
    p.add_argument("--ppmd", dest="ppmd", action="store_true", default=True,
                   help="enable the grand-v3 PPMD escape-cascade mixer input (default)")
    p.add_argument("--no-ppmd", dest="ppmd", action="store_false",
                   help="disable the PPMD escape-cascade mixer input")
    p.add_argument("--level", type=int, choices=range(1, 10), default=None,
                   help="fixed-mixer legacy speed/ratio level 1..9; omit for the canonical grand-v4 stream")
    p.add_argument("--zoo32", dest="zoo32", action="store_true", default=True,
                   help="enable sleeping sparse32qs in the fixed-point mixer (default)")
    p.add_argument("--no-zoo32", dest="zoo32", action="store_false",
                   help="disable sleeping sparse32qs in the fixed-point mixer")
    p.add_argument("--neural-streams", type=int, default=64,
                   help="independent frozen-hybrid chunk streams batched in one encode forward")
    p.add_argument("--neural-workers", type=int, default=4,
                   help="spawned processes used for independent frozen-hybrid neural groups")
    p.add_argument("--neural-worker-threads", type=int, default=1,
                   help="torch CPU threads inside each spawned neural worker")
    p.add_argument("--no-fast-encode", dest="fast_encode", action="store_false",
                   help="disable bit-identical chunk-parallel frozen hybrid encode")
    p.set_defaults(fast_encode=True)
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
