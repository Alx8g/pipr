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

## Experiment: symmetric KV-cache decode (branch `decode-speed`)

**Implementation.**

- `model.py` adds positional per-layer K/V caches.  Each chunk is prefilled once
  over the already-known context positions, then coding advances one token at
  the absolute-in-window RoPE position.  The final query writes its own K/V
  before attending to exactly the valid prefix, so causality is preserved and
  window-relative RoPE indexing is unchanged.  Caches are allocated once per
  segment batch and stale entries beyond the valid prefix are never read.
- `--incremental` is the default and is symmetric: encode and decode perform
  the same prefill/step sequence, batch shapes, and no-grad coding forwards.
  `--no-incremental` preserves the original full-window-per-byte decode for
  comparison.  Training remains a full grad-mode teacher-forced forward and
  AdamW replay after each chunk on both sides.
- Per-byte 513-token numpy input construction is gone.  Only a `[batch,1]`
  token tensor is updated per step; logits are copied into reusable host
  storage before the unchanged row-by-row float64 `make_tables` quantization.
- Coding-path kernel count was reduced with fused RMSNorm and a pre-signed
  RoPE table.  The same fused RMSNorm / signed-RoPE implementation is used in
  training on both sides.  This is mathematically the same model but not
  bitwise the old kernel sequence; symmetry, not old-kernel identity, is the
  correctness contract.  A 20-step A/B training measurement at batch 8,
  seqlen 513 improved from ~229 ms to ~150-160 ms per AdamW step.
- Optional `--cpu-coding` keeps a bitwise CPU replica for no-grad incremental
  coding while training stays on MPS.  After every training chunk both sides
  copy the updated weights to the replica.  Weight tying survives the deepcopy
  and was explicitly checked.  This avoids MPS host-sync latency at small
  batch sizes.
- `codec.py` now uses exact shift arithmetic for power-of-two frequency totals
  and `bisect_right` in the streaming decoder.  These are exact integer
  identities, not approximations.  Microbenchmark: reference-object encode
  ~5.02 -> ~4.21 us/symbol, decode ~6.32 -> ~5.44 us/symbol; all 10
  `codec_test.py` roundtrip tests pass.

**32KiB decode measurements (M1 Pro, 32GB, torch 2.15, MPS; first 32KiB of
`data/ns_corpus.bin`).**  Times below are the codec's internal decode time,
excluding only process startup; compressed sizes include the 8-byte length
header.

| config | stream bytes | decode time | decode throughput | notes |
|---|---:|---:|---:|---|
| original `--no-incremental`, batch 8, seglen 4096 | 24,966 | 257 s | **0.127 kB/s** | serial rerun; output cmp passed |
| incremental MPS, batch 8, seglen 4096 | 24,967 | 41 s | **0.80 kB/s** | 6.3x vs original; cmp passed |
| incremental `--cpu-coding`, batch 8, seglen 4096 | 24,967 | 16 s | **2.0 kB/s** | 16.1x vs original; cmp passed |
| original `--no-incremental`, batch 64, seglen 512 | 30,411 | 90 s | **0.36 kB/s** | same-shape control; cmp passed |
| incremental MPS, batch 64, seglen 512 | 30,411 | 9 s | **3.6 kB/s** | 10x same-shape, 28.6x vs original default; cmp passed |
| incremental+`--compile-coding`, batch 64, seglen 512 | 30,411 | 11 s | **3.0 kB/s** | roundtrip passed but slower; compile remains opt-in/off |

The batch-64/seglen-512 setting exists to expose enough independent rows in a
32KiB benchmark.  It is not a compression-ratio recommendation: resetting
segments every 512 bytes cost 7.425 bits/byte versus 6.095 bits/byte for the
default shape on this slice.  The full corpus has thousands of 4096-byte
segments, so batch 64 can be used there without reducing `seglen`.

**Projection.**  At the measured 3.6 kB/s batch-64 incremental rate, decoding
the 34,170,744-byte corpus projects to about **9,400 s (2.6 h)**.  This is
**28.6x** the serially measured original default-host baseline (about 74.5 h
projected at 0.127 kB/s), and about **121x** the ~30 B/s baseline quoted in
the task.  The same-batch/same-seglen control isolates the KV-cache algorithm
itself at about **10x**; the remaining gain comes from using the now-much-cheaper
per-position steps at larger row batches and from CPU-coding at small batch.

**Correctness evidence.**

- `probe_train_det.py mps`: logits bitwise SAME and post-step weights bitwise
  SAME for six consecutive training steps after the fused RMSNorm/RoPE changes.
- `probe_incremental.py mps 512 1 1 64 64 256 2 64 2`: no divergence; logits,
  tables, training inputs, and post-step weights bitwise equal at every step.
- 32KiB cmp roundtrips passed for all configurations in the measurement table
  above, including the compiled-coding negative control.
- 8KiB cmp roundtrips, batch 4, seglen 1024: PASS for `--incremental` and
  `--no-incremental` (both truly exercise four rows).
- 8KiB cmp roundtrips, batch 1, seglen 1024: PASS for `--incremental` and
  `--no-incremental`.
- Two-process encode determinism, 4KiB batch 4 seglen 1024 incremental: PASS;
  both compressed files had SHA-256
  `f88e3335bf0d9e719e1eaf32295e274c42bc1c6f1fdf9a6b4b91ec79aa772664`
  and `cmp` exited 0.  The two encoders were run concurrently, so this also
  shows that GPU scheduling contention does not alter the produced bitstream.


| matcher-1m | completed | pure-Python PAQ/cmix-style adaptive byte-expert mixer, arithmetic coded with total 8192 | 1,048,576 | 154,839 | 0 | 154,839 | 1.181 | 82.6s encode | matcher.py; ideal mixture cost 1.213 bits/byte; model-only 13,039 B/s in 80.4s, arithmetic-coded pass 12,694 B/s; zstd-19 same slice 159,061 bytes (1.214 bits/byte); final weights concentrated in sparse16 (0.862); RSS about 163MB; repetitive Lean-like synthetic roundtrip 347 bytes for 4,160 input bytes (0.667 bits/byte); strict >50kB/s mixer speed target not met |

### matcher.py mixer notes

- `matcher.py` is dependency-light (numpy plus `codec.py`) and keeps exact four-/eight-byte context keys; 16-/32-byte contexts use deterministic polynomial rolling-hash fingerprints modulo 2^64.
- Exact-match experts (orders 4/8/16/32), sparse continuation-count experts (orders 2/4/8/16), and a Jelinek-Mercer order-1..4 backoff expert are combined with exponentiated weights and a small weight floor.  Order 2 uses a dense perfect-index count table shared by the sparse and backoff components; higher sparse orders use fixed-size open-addressed tables.
- The mixer validates causal adaptive decoding by feeding only already-decoded bytes back into the model.  `matcher_test.py` passes 7/7 tests, including bitwise determinism and exact arithmetic-codec roundtrips.
- Compression on the first 1MiB beat the zstd slice baseline, but throughput did not meet the requested >50kB/s target.  Profiling shows the remaining cost is Python-level per-byte expert preparation/probing/count updates rather than the arithmetic codec itself.
