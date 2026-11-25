# nzip continuous-improvement lab notebook

Mandate: improve compression ratio and decode/encode speed without breaking bit-exact roundtrip correctness. zstd-19 full-corpus baseline: **4,445,815 bytes** for 34,170,744 input bytes (**1.041 bits/byte**).

## Hard correctness constraints carried forward

- Embedding stays one-hot matmul (`model.py`) because MPS gather backward is nondeterministic.
- Coding forwards are `torch.no_grad()` on both encode and decode; training forwards are grad-mode on both sides.
- Encode/decode batch shapes and training shapes must match exactly.
- Probability/logit-to-table quantization stays row-by-row float64 numpy on CPU (`nzipcore.make_tables`).
- After numerics changes: run `probe_ab.py` and a real encode/decode/cmp roundtrip.

## Experiment log

| id | status | config/change | slice | stream bytes | weights bytes | total/projected | bits/byte | time | notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| zstd19 | reference | zstd -19 full corpus | 34,170,744 | 4,445,815 | 0 | 4,445,815 | 1.041 | - | external baseline |
| zstd19-64k | reference | zstd -19 first 64KiB | 65,536 | 13,775 | 0 | 13,775 | 1.682 | - | slice baseline |
| zstd19-256k | reference | zstd -19 first 256KiB | 262,144 | 42,114 | 0 | 42,114 | 1.285 | - | slice baseline |
| zstd19-1m | reference | zstd -19 first 1MiB | 1,048,576 | 159,061 | 0 | 159,061 | 1.214 | - | slice baseline |

## Initial observations

- Existing full-corpus encode is still running in the background and must not be killed. Early throughput reported about 6.2 kB/s.
- Small-slice zstd is much worse than full-corpus zstd because cross-file redundancy helps zstd on the full 34MB corpus. Therefore slice wins over zstd do **not** directly imply a full-corpus win; projections must account for weight bytes and preferably use marginal compression.
- Current model parameter counts and uncompressed int8 weight footprint:
  - 4L d256 h4: 3,213,568 params (~3.21MB at int8, ~6.43MB fp16)
  - 4L d192 h4: 1,820,352 params (~1.82MB int8)
  - 4L d128 h4: 820,352 params (~0.82MB int8)
  - 3L d128 h4: 623,488 params (~0.62MB int8)
  - 2L d128 h4: 426,624 params (~0.43MB int8)


## 2026-11-25 — quant-fix branch: arithmetic-coder quantization ceiling + optimizer/cadence sweep

### Task 1: frequency-total quantization ceiling fix

**Problem.** `nzipcore.make_tables` used total T=8192 (vocab 256) with a
round/clamp/iterative-adjust rule. Since every symbol must keep frequency
>= 1, the maximum representable probability was (T-255)/T = 96.89%, so even a
near-certain byte cost -log2(0.9689) ~ 0.046 bits — a ceiling hit by nearly
every byte of predictable text.

**Coder limits checked (codec.py).** The Nayuki-derived 32-bit coder has
`maximum_total = minimum_range = quarter_range + 2 = 2^30 + 2`
(`ArithmeticCoderBase.__init__`, `_check_total`). Any power-of-two total up to
2^30 is legal; powers of two keep the fast backend's shift-division exact, and
all range updates are exact integer arithmetic in both backends, so raising T
cannot affect roundtrip bit-exactness. T=2^24 sits far below the limit (64x
safety factor on Nayuki's `total <= minimum_range` invariant).

**Fix.** T = 2^24 = 16,777,216; quantization rule
`f_v = 1 + floor(p_v * (T - 256))` with the exact-total deficit added to the
argmax-p symbol (deterministic: `np.argmax` first-maximum tiebreak; fp64 numpy
row-by-row on CPU exactly as before — depends only on input bits, never on
batch shape or device). Min frequency 1, exact total per row, max representable
probability (T-255)/T = 99.9985%: near-certain byte cost falls 0.046 -> 2.2e-5
bits (~2000x lower ceiling loss). The price of finer T — range-quantization
noise ~ T/rng with rng >= 2^30 — is < 0.011 bits worst-case per frequency-1
symbol, and those are rare by definition; the dominant-term math favors 2^24
over 2^20 (2.2e-5 vs 3.5e-4 bits per near-certain byte) on predictable text.

**Verification (all bit-exact).**
- `codec_test.py`: all 10 roundtrip tests pass; fast == reference bitstreams.
- Extra fuzz at T=2^24: 30/30 random skewed-table roundtrips, fast/reference
  byte-identical; extreme-skew winner-takes-(T-255) roundtrip OK.
- `make_tables` unit checks: exact total per row, min freq 1, deterministic,
  identical bits for the same row in any batch shape.
- `probe_ab.py mps 1024 2`: no encode/decode divergence (logits, tables,
  weights bitwise equal at every chunk).
- 8 KiB roundtrip cmp clean (seglen 4096 batch 2, lr 1e-3 steps 3).
- 2 KiB roundtrip cmp clean with exotic flags (block 64, beta1 0,
  beta2 0.9999, eps 1e-9, wd 0, lr-decay, lr 3e-3) — exercises every new code
  path in one pass.

### Task 2: optimizer/cadence experiments — 256 KiB slice of ns_corpus, stream-only bits/byte

Setup: 4L d256 h4, ctx 256, batch 8, seglen 65536, seed 1234, no prior artifact
(seed-initialized weights cost zero bytes, so stream bits/byte is the honest
total for this slice). New CLI flags: `--beta1 --beta2 --eps --weight-decay
--lr-decay`, plus `--inc` as an alias for `--block`; defaults exactly reproduce
prior AdamW behavior. bits/byte numbers are exact; every re-run reproduced its
stream byte-for-byte. Wall times: encode wall seconds on MPS. The first-pass
measurements were contaminated by two heavy background jobs; the table uses
clean serial re-measurements under one constant background job (full-corpus
encode) where available, else "same compute as" the structurally identical
config. Records in bench/evals.jsonl.

| experiment | bits/byte | vs baseline | enc wall s | config |
|---|---:|---:|---:|---|
| base_a | 2.8649 | — | 94 | (a) baseline AdamW lr 1e-3, 3 steps/256B chunk |
| adamB_b | 2.8215 | -0.043 | =base | (b) beta1 0, beta2 0.9999, eps 1e-9, wd 0 |
| blk64s1_c | 2.7913 | -0.074 | 109 | (c) chunk 64B, 1 step (16 updates/KB) |
| blk128s1_c | 3.3618 | +0.497 | 92 | (c) chunk 128B, 1 step (8 updates/KB) |
| blk64s1_lr3e4 | 2.4439 | -0.421 | =blk64s1 | (d) lr 3e-4 on best cadence |
| blk64s1_lr3e3 | 3.5669 | +0.702 | =blk64s1 | (d) lr 3e-3 on best cadence |
| blk64s1_lr1e4 | 2.8777 | +0.013 | =blk64s1 | bonus: lr 1e-4 (under-trains) |
| blk64s1_lrdecay | 2.7943 | -0.071 | =blk64s1 | (e) linear lr decay, base 1e-3 |
| blk64s1_adamB | 2.4790 | -0.386 | =blk64s1 | combo: blk64s1 + adamB |
| **blk64s1_adamB_lr3e4** | **2.1874** | **-0.678** | **93** | **BEST: blk64s1 + adamB + lr 3e-4** |
| blk64s1_adamB_lr1e4 | 2.5959 | -0.269 | =blk64s1 | bonus: combo at lr 1e-4 (under-trains) |

**Findings.**
- (b) beta1=0/beta2=0.9999/eps 1e-9/wd 0 helps (-0.043) at identical compute —
  consistent with NNCP-style online adaptation: momentum smears updates across
  a nonstationary stream, and zero weight decay removes the pull back toward
  the random init. Strictly dominant; adopted.
- (c) Cadence: blk64s1 -0.074 bits/byte for +16% encode wall; blk128s1 much
  worse (8 updates/KB starves adaptation). Note blk64 windows are smaller, so
  total training FLOPs per byte barely move — the cost is mostly per-chunk
  fixed overheads. End-of-slice train losses corroborate the adaptation story:
  best config 0.52 vs baseline 1.32; lr 3e-3 unstable at 2.14; lr 1e-4
  under-trained at 1.37.
- (d) lr interacts strongly with cadence. At blk64s1: 3e-4 -> 2.444, 1e-3 ->
  2.791, 3e-3 -> 3.567, 1e-4 -> 2.878. Optimum near 3e-4; same ordering with
  adamB (1e-4: 2.596 vs 3e-4: 2.187).
- (e) Linear lr decay to zero across the file is neutral (2.794 vs 2.791 flat):
  sustained plasticity matters more than end-of-file stabilization on a stream
  that keeps shifting. Not adopted.
- The axes stack: blk64s1 + adamB + lr 3e-4 = **2.1874 bits/byte, -0.678 vs
  baseline (-23.6%) at equal-or-better encode wall time (93s vs 94s)** — a
  pareto win, not a compute-for-ratio trade. Slice reference point:
  zstd-19 gets 1.285 bits/byte on the same 256 KiB, so the from-scratch online
  model still trails zstd on small slices; closing that gap is prior/offline-
  training work, not optimizer work.
- Caveat: batch 8 is underfilled on a 256 KiB slice (4 segments of 65536), so
  absolute numbers don't extrapolate to the full corpus; cadence/lr/optimizer
  directions should transfer.

**Final config:** `--block 64 --steps 1 --lr 3e-4 --beta1 0 --beta2 0.9999
--eps 1e-9 --weight-decay 0` (no lr decay).

**Final verification:** 16 KiB, batch 4, seglen 4096, exact final flags —
separate-process encode (19s) then decode (197s), `cmp` clean, md5 both sides
`f08acb53ae24805272f96de07c0b75f4`. Roundtrip bit-exact. Determinism spot-
check: independent re-encodes of base/blk64s1/blk128s1/final at 256 KiB each
reproduced their compressed streams byte-for-byte (93876 / 91465 / 110161 /
71676 bytes).
