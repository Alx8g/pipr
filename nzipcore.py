"""nzip core v2: chunked-parallel online-learning neural codec.

Design:
  - input split into independent segments of length seg_len
  - batch of segments processed in lockstep rows
  - within a segment: chunks of `block` bytes, each conditioned on up to
    `ctx` preceding bytes of the same segment
  - per chunk: ONE forward over the window [ctx|chunk]; causal attention
    means chunk-position logits depend only on preceding bytes, so encode
    (parallel) and decode (sequential) see identical distributions
  - after coding each chunk: one teacher-forced training step on the window
  - both sides replay identical updates -> weights never transmitted
"""

import time

import numpy as np
import torch
import torch.nn.functional as F

# Frequency-table total for the arithmetic coder.  codec.py uses 32-bit
# low/high state; its Nayuki-derived maximum_total is minimum_range =
# quarter_range + 2 = 2^30 + 2, so any power-of-two total up to 2^30 is legal
# (and power-of-two totals keep the fast backend's shift division exact).
# 2^24 raises the maximum representable probability to (T-255)/T = 99.9985%
# (from 96.89% at T=8192), which costs only ~2.2e-5 bits on a near-certain
# byte instead of ~0.045 bits, while the per-symbol range-quantization noise
# (proportional to T/rng, rng >= 2^30) stays below ~0.01 bits even for the
# rarest frequency-1 symbols.  All arithmetic inside the coder is exact
# integer math, so encode/decode bit-exactness is unaffected.
FREQ_TOTAL = 1 << 24
VOCAB = 256
BOS_PAD = 0


def _row_table(row):
    """One logits row (fp64 numpy, shape [vocab]) -> cumulative int64 table with
    exact total FREQ_TOTAL.  Plain serial numpy ops: bitwise reproducible across
    processes and independent of any batched tensor shape.

    Quantization rule (largest-remainder-to-argmax variant):
        f_v = 1 + floor(p_v * (FREQ_TOTAL - VOCAB))
    then the deficit FREQ_TOTAL - sum(f) is added to the argmax-probability
    symbol.  Every frequency stays >= 1 (the arithmetic coder can never hit a
    zero-frequency symbol), the total is exact, and the maximum representable
    probability is (FREQ_TOTAL - VOCAB + 1) / FREQ_TOTAL.
    """
    e = np.exp(row - row.max())
    p = e / e.sum()
    freq = 1.0 + np.floor(p * (FREQ_TOTAL - VOCAB))
    # sum floor(x_v) <= floor(sum x_v) <= sum x_v ~= (T - VOCAB), and the fp64
    # rounding of sum(p) away from 1.0 is far below 1/(T-VOCAB), so the deficit
    # is always >= 0; the assert guards that reasoning cheaply, once per row.
    deficit = FREQ_TOTAL - int(freq.sum())
    assert deficit >= 0, "frequency quantization overshot the total"
    freq[int(p.argmax())] += deficit
    assert int(freq.sum()) == FREQ_TOTAL, "frequency total adjustment failed"
    return np.cumsum(freq).astype(np.int64)


def quantize_tables(probs):
    """[..., vocab] probabilities (or logits — only row-wise relative values
    matter) -> cumulative int64 tables with EXACT total FREQ_TOTAL per row."""
    if torch.is_tensor(probs):
        arr = probs.detach().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(probs, dtype=np.float64)
    flat = arr.reshape(-1, arr.shape[-1])
    out = np.empty((flat.shape[0], flat.shape[1]), dtype=np.int64)
    for i in range(flat.shape[0]):
        out[i] = _row_table(flat[i])
    return out.reshape(arr.shape)


def make_tables(logits):
    """[..., vocab] logits -> cumulative tables.

    Computed row-by-row in float64 numpy on CPU so the result depends ONLY on
    the input bits of each row — never on the batched tensor shape or device
    kernel selection (encode uses wide chunks, decode single positions)."""
    if torch.is_tensor(logits):
        arr = logits.detach().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(logits, dtype=np.float64)
    flat = arr.reshape(-1, arr.shape[-1])
    out = np.empty((flat.shape[0], flat.shape[1]), dtype=np.int64)
    for i in range(flat.shape[0]):
        out[i] = _row_table(flat[i])
    return out.reshape(arr.shape)


class OnlineCodec:
    def __init__(self, model, device, lr=5e-4, ctx=512, block=512, batch=32,
                 clip=1.0, epochs=1):
        self.model = model.to(device)
        self.device = device
        self.ctx = ctx
        self.block = block
        self.batch = batch
        self.epochs = epochs
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr)
        self.clip = clip

    def windows(self, data, rows, t, blk):
        """Build batched input/target windows for coding chunk [t, t+blk) of each row.
        Returns inp [n, win], off (int), where chunk positions in the window
        start at index off."""
        inps = []
        offs = []
        for (lo, hi) in rows:
            end = min(hi, lo + t + blk)
            start = max(lo, lo + t - self.ctx)
            inps.append(data[start:end])
            offs.append((lo + t) - start)
        maxlen = max(len(x) for x in inps)
        # left-pad short windows with BOS so positions align across rows
        inp = np.zeros((len(rows), maxlen), dtype=np.int64)
        off = np.zeros(len(rows), dtype=np.int64)
        for k, x in enumerate(inps):
            pad = maxlen - len(x)
            inp[k, pad:] = x
            off[k] = offs[k] + pad
        return inp, off, maxlen

    def process_encode(self, data, stream_len, seg_len, encode_syms, log_every=4):
        """encode_syms(tables[blk,vocab], bytes_list) — encodes the chunk bytes
        using per-position tables. Returns nothing."""
        n_segs = (stream_len + seg_len - 1) // seg_len
        t0 = time.time()
        done = 0
        nsteps = 0
        sb = 0
        while sb * self.batch < n_segs:
            rows = []
            for r in range(self.batch):
                seg = sb * self.batch + r
                if seg >= n_segs:
                    break
                lo = seg * seg_len
                hi = min(stream_len, lo + seg_len)
                rows.append((lo, hi))
            seg_maxlen = max(hi - lo for lo, hi in rows)
            t = 0
            while t < seg_maxlen:
                blk = self.block
                # rows where chunk is empty are still batched (harmless padding)
                inp, off, maxlen = self.windows(data, rows, t, blk)
                inp_t = torch.from_numpy(inp).to(self.device)
                logits = self.model(inp_t)  # [n, win, 256] with grad
                # collect coding logits/targets per row
                tables_all = []
                bytes_all = []
                lens = []
                for k, (lo, hi) in enumerate(rows):
                    avail = max(0, min(hi, lo + t + blk) - (lo + t))
                    lens.append(avail)
                    if avail:
                        o = int(off[k])
                        tables_all.append(make_tables(logits[k:k+1, o-1:o-1+avail, :])[0])
                        bytes_all.append(bytes(data[lo+t: lo+t+avail]))
                for tb, bt in zip(tables_all, bytes_all):
                    encode_syms(tb, bt)
                # training: full-window teacher-forced CE
                tgt = np.empty((len(rows), maxlen - 1), dtype=np.int64)
                valid = np.zeros((len(rows), maxlen - 1), dtype=bool)
                for k, (lo, hi) in enumerate(rows):
                    end = min(hi, lo + t + blk)
                    start = max(lo, lo + t - self.ctx)
                    pad = maxlen - (end - start)
                    seq = data[start + 1:end]
                    tgt[k, pad - 1:pad - 1 + len(seq)] = seq
                    valid[k, pad - 1:pad - 1 + len(seq)] = True
                tgt_t = torch.from_numpy(tgt).to(self.device)
                msk_t = torch.from_numpy(valid).to(self.device)
                for _ in range(self.epochs):
                    lg = logits[:, :-1].reshape(-1, 256) if nsteps or True else None
                    # recompute? no — reuse same graph once; epochs>1 needs recomputation
                    loss_all = F.cross_entropy(
                        logits[:, :-1].reshape(-1, 256).float(), tgt_t.reshape(-1),
                        reduction="none")
                    loss = (loss_all * msk_t.reshape(-1).float()).sum() / msk_t.sum()
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
                    self.opt.step()
                    nsteps += 1
                    if self.epochs > 1:
                        logits = self.model(inp_t)
                done += sum(lens)
                t += blk
            sb += 1
            if sb % log_every == 0:
                el = time.time() - t0
                print(f"sb {sb}: {done/1e3:.0f} kB, {done/max(el,1e-9)/1e3:.1f} kB/s",
                      flush=True)
        return done
