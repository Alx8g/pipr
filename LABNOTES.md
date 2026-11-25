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

## Integration: unified `pipr.py` codec (branch `integration`)

**Implementation.**

- `pipr.py` is now the canonical codec driver.  It exposes one positional CLI
  (`pipr.py c|d inp out`) with three modes: `--codec neural` (pure online
  neural compression), `--codec mixer` (context experts only), and
  `--codec hybrid` (neural distribution as an external mixer expert).
  `nzip.py` is only a backward-compatible neural-mode entry point; the hybrid
  reference script `nzipmix.py` was not carried forward as a second codec.
- The hybrid path follows the verified reference design: frozen prior by
  default (`steps=0`), KV-cached neural probabilities converted row-by-row to
  float64 softmaxes, supplied as the mixer's external expert, mixed with the
  exact-match/sparse/backoff experts, and arithmetic-coded.  Encode and decode
  use the same segment batching, position-major row interleaving, chunking,
  padding, and optimizer-replay rules.
- The verified quant-fix online recipe is the neural default: block 64,
  steps 1, lr 3e-4, beta1 0, beta2 0.9999, eps 1e-9, weight decay 0.  Mixer
  and hybrid default to block 256; hybrid requires `--prior`.
- **All arithmetic-coded frequency tables in both neural and mixer paths use
  `FREQ_TOTAL = 2^24`**.  `matcher.py` now exports the same constant and its
  adaptive helper functions use it by default.  Exact-total/positive-frequency
  invariants were checked directly for randomized neural rows and adaptive
  mixer rows.  The earlier matcher-1m table entry above was a historical
  8192-total branch measurement, not the integrated quantization.
- The fast streaming bit I/O and arithmetic coder are shared by all modes.
  Final-segment zero padding is implicit from the length header: it is fed to
  the models/mixers for symmetric state updates but is not arithmetic-coded.
- `weightio.py`, `train_prior.py`, and `requantize_prior.py` carry the weight
  artifact support needed for quantized delta priors.  The small d128 delta4
  artifact used below is included at `priors/d128_15m.delta4.nzw` (381,641
  bytes, SHA-256 `e7ae3ce7933dc6a2c39b429e3a166e27b9d8210e2131d506255f962f6f931826`).
  Its metadata is 4 layers, dmodel 128, heads 4, ctx 256, block 256, seed 1234;
  invoke hybrid with at least `--dmodel 128` (the other architecture defaults
  already match).

**Correctness probes.**

- `codec_test.py`: PASS (10/10).
- `matcher_test.py`: PASS (7/7) after the 2^24 quantization change.
- Thirty randomized streaming arithmetic roundtrips were byte-identical to the
  batch fast encoder.
- `probe_incremental.py cpu 256 1 1 64 64 256 2 64 2`: PASS; coding logits,
  quantized tables, training tensors, and post-step weights bitwise equal at
  every chunk.  The batch-2 variant (`probe_incremental.py cpu 512 2 1 64 64
  256 2 64 2`) also passed.  `probe_ab.py` is now a small compatibility wrapper
  around this incremental probe rather than the obsolete non-cache comparison.
- Non-multiple padding smokes (1500 input bytes, seglen 1024): mixer-only,
  hybrid d128, and pure-neural roundtrips all passed `cmp` exactly.
- Weight-artifact support check: deterministic save/load reconstruction passed
  for all 26 serialized weight modes exposed by `weightio.py`/`requantize_prior.py`.

**Required 16 KiB verification matrix.**  Input was the first 16,384 bytes of
`data/ns_corpus.bin` (SHA-256
`d1eb3b6ccb5e8df475546437ea5f14ebd57550de533a5bcef7080540a89f98e9`), with
`--seglen 4096` so batch 4 truly exercises four rows.  For every cell, two
separate encoder processes were run concurrently and their compressed outputs
compared byte-for-byte; the first stream was then decoded and `cmp`ed against
the original.  Neural used `--device mps` and the default online recipe.
Mixer used `--device cpu`.  Hybrid used `--device cpu`, the d128 delta4 prior,
and `--dmodel 128`; all other prior-matched architecture/window flags were the
defaults above.  Wall times in the harness are omitted here because the machine
was simultaneously running several unrelated heavy benchmarks; they are not a
clean performance measurement.  Correctness and bitstreams are unaffected.

| mode | batch | stream bytes | encode determinism | decode roundtrip | compressed SHA-256 |
|---|---:|---:|---|---|---|
| neural | 1 | 8,326 | PASS | PASS | `df21515f70bb7d7fb82ea305c0439d197e684619692c8f20d330e0570c1ee832` |
| neural | 4 | 10,489 | PASS | PASS | `04a2a559a3200606ed640217c4212be76947184cfb7c2918fd99323a7f3ac948` |
| mixer | 1 | 5,631 | PASS | PASS | `b0c0dd6351f72a26db8366c53cea028760b8d7591810cce01e49da13b7e01135` |
| mixer | 4 | 5,631 | PASS | PASS | `b1b5c9d65b57bc5933ebf2d9135f659474c286fc6e771199cca3abda35e91161` |
| hybrid | 1 | 2,644 | PASS | PASS | `cc5f5d9a1259fd4e1036999827e04d062eb19ae4181ec68cd6f50bebd6fcf0f9` |
| hybrid | 4 | 2,644 | PASS | PASS | `dbea3cb3fd3e11aa3ea2711621cab55214c10d926e5163888fe502ba901a1374` |

Thus the required bit-exact 16 KiB batch-1/batch-4 roundtrips and cross-process
encode determinism checks pass in every mode.  Stream-size differences between
neural batch shapes are expected: the batched floating-point operation shapes
and row interleaving are part of the invocation, not portable across different
`--batch` values.

**Integrated hybrid 1 MiB benchmark.**  Input was the first 1,048,576 bytes of
`data/ns_corpus.bin` (SHA-256
`f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6`).  zstd-19
was produced with `zstd -19 -q -f` and is 159,061 bytes (1.213539 bits/byte),
matching the earlier slice reference.  The integrated command was equivalent to:

```sh
/tmp/nzip/venv/bin/python pipr.py c in1m.bin hyb1m.nz \
  --codec hybrid --batch 4 --seglen 262144 --device cpu \
  --prior priors/d128_15m.delta4.nzw --dmodel 128 --quiet
```

(The measured run used the byte-identical `/tmp/exp_prior_d128_15m.delta4.nzw`
before that artifact was copied into `priors/`; SHA-256 is the same.)  The
geometry is four independent 262,144-byte rows processed position-major in one
batch.  This keeps mixer segments long while exposing row parallelism, but it
still resets mixer and neural context at three row boundaries; zstd sees the
slice continuously.

| compressor | stream bytes | weight bytes | total bytes | stream bits/byte | total bits/byte |
|---|---:|---:|---:|---:|---:|
| zstd-19 | 159,061 | 0 | 159,061 | 1.213539 | 1.213539 |
| pipr hybrid d128 delta4 | **133,237** | 381,641 | 514,878 | **1.016518** | 3.928207 |

The hybrid stream is therefore **25,824 bytes (16.24%) smaller than zstd-19**
on the same 1 MiB slice.  Compressed-stream SHA-256:
`1345be750714fda3778cad33f3246f5c381277ff938e50fbf67eaaa1c79e9cf2`.
Honest total accounting is much less favorable on this small slice: the
381,641-byte prior artifact alone is 2.911690 bits/byte at 1 MiB, already more
than zstd's entire 1.213539 bits/byte, so no stream size whatsoever could have
won the stream+weights comparison here.  The measured total is 514,878 bytes
(3.928207 bits/byte, 3.24x zstd).  The artifact metadata says it was trained on
all 34,170,744 corpus bytes; because its bytes are counted in full this is
honest two-part/self-model compression accounting, but the stream win is not
evidence of out-of-sample generalization.

Benchmark timing: internal codec time 1883.3 s; `/usr/bin/time` real 1895.0 s,
user 752.9 s, sys 159.0 s.  The machine was simultaneously running several
heavy unrelated codec/training jobs (including the pre-existing full-corpus
hybrid encode, which was not killed), so this wall time is only a completion
record, not a clean throughput claim.  A full 1 MiB decode timing was not used
for the benchmark; bit-exact hybrid decode correctness is established by the
16 KiB batch-1/batch-4 matrix above and the independent padding roundtrip.

## p13 hybrid encode-speed branch (`p13-hybrid-speed`, 2026-11-25)

### Goal and result

This branch attacks the emergency encode-speed target for the canonical frozen-prior hybrid command without changing the emitted compressed stream.  The target command remains exactly:

```sh
/tmp/nzip/venv/bin/python pipr.py c in1m.bin hyb1m.nz \
  --codec hybrid --batch 4 --seglen 262144 --device cpu \
  --prior priors/d128_15m.delta4.nzw --dmodel 128 --quiet
```

The optimized 1 MiB encode completed in **71.4 s internal codec time** versus the integration baseline's **1883.3 s internal codec time**, a **26.38x speedup** (about 14.69 kB/s versus 0.557 kB/s by internal time).  `/usr/bin/time` for the optimized run was real 74.69 s, user 145.17 s, sys 14.92 s.  User time exceeds wall time because the frozen neural evaluation is intentionally distributed over spawned CPU workers.  The machine was still heavily loaded with unrelated codec/training jobs, so wall/user times are noisy; the decisive correctness result is not timing-dependent.

The optimized 1 MiB output is **byte-identical** to the integration reference:

```text
stream bytes: 133237
SHA-256:      1345be750714fda3778cad33f3246f5c381277ff938e50fbf67eaaa1c79e9cf2
cmp:          PASS
```

The unchanged stream accounting is therefore still 1.016518 stream bits/byte; the separately counted 381,641-byte prior artifact gives the same honest total of 514,878 bytes (3.928207 total bits/byte) as in the integration section above.

### Profile evidence

A cProfile of the original 16 KiB batch-4 hybrid encode (`prof16k.pstats`) showed that the arithmetic coder was not the bottleneck:

* `model.step`/`forward_step`: about 24.1 s cumulative of a 34.2 s encode;
* `torch._C._nn.scaled_dot_product_attention`: 12.29 s internal;
* torch linear: 3.78 s internal;
* RMS norm: 2.15 s internal;
* Python mixer `prob`+`update`: roughly 5.7 s cumulative;
* mixer quantization: roughly 1.6 s cumulative;
* arithmetic-encoder `write`: only about 0.16 s.

Thus the dominant cost was thousands of tiny one-position CPU transformer calls and their kernel/dispatch overhead, exactly the suspected batching problem.  Arithmetic coding would only become important after removing much of the neural and mixer cost.

### Bitwise-safe optimization design

The fast path is implemented in `compress_hybrid_fast` and is used only for the frozen-prior hybrid case (`--codec hybrid`, `steps == 0`), CPU coding, at least four independent rows, canonical mixer hyperparameters, and batch widths of at least four.  `--no-fast-encode` forces the original serial implementation; `--mixer-backend python` forces the reference Python mixer.

1. **Independent chunk batching.**  In frozen-prior mode the neural network never depends on mixer output, so independent `(row, chunk)` streams can be evaluated together.  `fast_chunk_plan` groups only chunks with identical context geometry; the short-context initial chunks are never mixed with later full-context chunks.  `precompute_frozen_neural_group` still performs the same prefill and single-position KV-step operation sequence for every stream, merely at larger batch width.  Widths one to three are rejected because torch CPU GEMM/vector paths can differ there; widths four and above were bitwise row-stable in `probe_hybrid_widths.py` and in end-to-end streams.
2. **Spawned neural workers.**  The groups are independent, so the encoder distributes them over `--neural-workers` spawned processes (default 4), each with its own model replica and `--neural-worker-threads` torch threads (default 1).  Results are consumed strictly in stream order.  This is process parallelism over independent work, not a change to the compression model.
3. **Bit-compatible Rust mixer.**  `rustmixer/` is a ctypes-accessible Rust implementation of the hybrid external-expert mixer and deterministic largest-remainder quantizer.  It reproduces the Python floating-point operation order, including NumPy-compatible pairwise summation, exponentiated-weight update, flooring, renormalization, and quantization tie behavior.  `probe_rustbridge.py` passes exact probability/table equality for 4 rows x 1000 steps.  Rows are batched only because they are independent; position-major arithmetic-coder order is unchanged in Python.
4. **No change to arithmetic coding or decode format.**  The same `FastArithmeticEncoder` consumes the same integer cumulative tables in the same logical order.  Decode remains operationally serial; because the compressed bytes are identical, the existing decoder is unchanged.

The Rust backend currently implements the canonical mixer hyperparameters (`eta=0.7`, weight floor `0.02`, sparse alpha `0.0005`).  Non-default mixer experiments deliberately fall back to the Python mixer/serial path rather than silently producing a different stream.  Explicit `--mixer-backend rust` with non-default hyperparameters is rejected.

### Verification performed on this branch

* 1 MiB canonical hybrid fast encode: **cmp PASS** against `/private/tmp/piprtest/hyb1m_integ.nz`; matching SHA-256 above.
* 16 KiB batch-4 fast encode in repeated separate processes, including the multiprocess path: **cmp PASS**; SHA-256 `dbea3cb3fd3e11aa3ea2711621cab55214c10d926e5163888fe502ba901a1374`.
* 16 KiB fast-stream decode roundtrip: **cmp PASS** against the original input (decode internal time 17.2 s in a noisy run).
* `probe_hybrid_widths.py`: **PASS width row-stable** for grouped widths 8, 16, 32, and 64 versus width-4 references.
* `probe_rustbridge.py`: **PASS exact probs+tables rows 4 steps 1000 seed 0**.
* `codec_test.py`: all tests pass.
* `matcher_test.py`: all 7 tests pass.
* `probe_incremental.py`: no divergence; incremental encode/decode bitwise equal for 4096 coded row-positions.

The full 1 MiB decode was not rerun solely to save another long serial decode: the optimized encoder's stream is byte-identical to the already documented integration stream, and the decode path consumes bytes deterministically.  The 16 KiB fast-stream roundtrip plus incremental bitwise probe cover the decoder-side correctness risk introduced by this branch.

### Caveats and build notes

* This is an **encode-only frozen-prior fast path**.  Online-training hybrid (`steps > 0`), non-CPU neural coding, tiny/under-width inputs, and non-default mixer hyperparameters use the original path.
* `rustmixer/target/` is ignored.  Build the native library with:

  ```sh
  cd rustmixer && cargo build --release
  ```

  `rustbridge.py` also invokes that build automatically if the shared library is absent.
* The parallel encoder can use roughly 1.5-2 GB RSS on the canonical 1 MiB geometry because each worker owns a batch width of up to 64 KV-cached streams.  Reduce `--neural-workers` and/or `--neural-streams` on memory-constrained machines.
* The remaining bottleneck is still exact CPU transformer evaluation.  Further large speedups would require either a bit-faithful reimplementation of torch's CPU SDPA/GEMM operation ordering or a controlled change to the bitstream contract; neither is claimed here.

## final-merge capstone (`final-merge`, 2026-11-25)

### Integration result

`final-merge` combines the p9 memory-dieted context state, the p10 paq8l-style
fixed-point mixer, the p5 sleeping quantized sparse32qs experiment, the p8
quantized-prior infrastructure, and the p13 verified legacy hybrid machinery
into one tree.  The canonical mixer-only codec is a new self-describing Rust
`fixeddirect` bitstream (`PIPR`, version 1, codec id 1).  It is intentionally
not compatible with the older p9/p10 proof streams or the legacy hybrid streams.

The final expert configuration is exact4/8/16, sparse2/4/8/16, interpolated
backoff orders 1..4, and default-on sleeping power-of-two-quantized sparse32qs.
There is no exact order32 point-match expert.  Bytes are coded MSB-first as an
eight-level binary tree.  Expert interval masses are evaluated directly on the
coded path; conditional ratios are quantized to the 12-bit paq scale, stretched
to integer logits, mixed by an integer logistic mixer with eight bit-position
contexts (initial weight 128, rate 7), and arithmetic-coded at total 4096.
The memory-diet coefficient/mass arithmetic remains deterministic IEEE-754
`f64`; the mixing/coding/count-update portion is integer.  This caveat is part
of the format documentation, not hidden.

### Corpus measurements

Canonical corpus SHA-256:
`f4dcb46bf6336950920cf0d72455dfa2943d3e405a6fac759d91073980a36b51`.
Complete-container measurements (fixeddirect payload is 16 bytes smaller):

| input | codec | bytes | bits/byte |
|---|---|---:|---:|
| 1 MiB | fixeddirect final zoo32 | 135,541 | 1.034096 |
| 1 MiB | fixeddirect `--no-zoo32` | 136,703 | 1.042961 |
| 1 MiB | xz -9e | 155,720 | 1.188049 |
| 1 MiB | zstd -19 | 159,061 | 1.213539 |
| 10 MiB | fixeddirect final zoo32 | 1,127,361 | 0.860108 |
| 10 MiB | fixeddirect `--no-zoo32` | 1,143,181 | 0.872178 |
| 10 MiB | xz -9e | 1,184,588 | 0.903769 |
| 10 MiB | zstd -19 | 1,215,930 | 0.927681 |

Container hashes:

* 1 MiB zoo32: `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700`
* 1 MiB no-zoo32: `a41f801d302f31ddb2801922fa6d59054ad458b371e4865754f30638f215cec3`
* 10 MiB zoo32: `d6d8cfea8ffe15907cca61a318ac90c08b3969447c30104e8b58965943d0d002`
* 10 MiB no-zoo32: `72ba64654dfc68be5baf1efb202c78cd0734088e1da3a64c279aacbb65c332ad`

`sparse32qs` saves 1,162 bytes at 1 MiB and 15,820 bytes at 10 MiB in identical
fixed-point memory-diet configurations.  This directly resolves the old p5/p9
tension in favor of the sleeping quantized expert; exact order32 remains
rejected.  At 10 MiB the final codec is 57,227 bytes smaller than xz -9e and
88,569 bytes smaller than zstd -19 on this corpus prefix.

Representative encode/decode times on the loaded development machine were about
2.3/2.5 s at 1 MiB and 30/31 s at 10 MiB for zoo32; no-zoo32 was about 1.7/1.9
s and 25/26 s.  These are single noisy runs, not tuned throughput claims.

Logical table-memory sums from `memory_report()` were about 24.74 MiB after the
1 MiB zoo32 encode and 33.29 MiB after 10 MiB.  These exclude process/input/
output/allocator memory and include input-dependent overflow/full-index side
storage, so they are measured corpus values rather than adversarial hard caps.

### Correctness evidence

* `cargo test --release`: 8/8 pass.
* CLI `cmp` roundtrips passed for zoo32 and no-zoo32 on empty, one-byte, text,
  zero-filled, ramp, 64 KiB random, and 128 KiB repetitive inputs.
* Separate-process decode/cmp passed at both 1 MiB and 10 MiB for both zoo32
  and no-zoo32 configurations.
* Two independent cross-process 1 MiB encodes produced byte-identical files
  with hash `5013d7...29b700`.
* Python `--codec mixer` wraps the same native binary and roundtrips the PIPR
  container.
* `codec_test.py` + `matcher_test.py`: 17 tests pass.
* `probe_rustbridge.py`: exact legacy-hybrid probabilities/tables rows 4,
  steps 1000, seed 0.
* `probe_incremental.py`: no encode/decode divergence over 4096 coded row
  positions.

### Neural hybrid hook and prior merge

The p8 enhanced `weightio.py` and best artifact
`artifacts/p8/d128_drow3e4_sc8_ref4.nzw` (279,474 bytes, mode `drow3e4`) are
merged.  The artifact loads with the canonical seed-1234 dmodel-128 model.

A new `fixed-hybrid` mode inserts the frozen neural softmax through an external
byte-expert slot in the fixed-point mixer.  Rust owns context tables and integer
logit mixing; Python owns transformer evaluation and arithmetic-coder ordering.
Validation:

* 512-byte batch-1 fixed-hybrid encode/decode: cmp PASS;
* repeated independent 512-byte batch-1 encodes: byte-identical PASS;
* 1 KiB batch-4 fixed-hybrid encode/decode: cmp PASS;
* 16 KiB batch-4 fixed-hybrid encode/decode: cmp PASS.

Fixed-hybrid stream sizes were 390 bytes at 1 KiB and 2,820 bytes at 16 KiB,
versus 472 and 4,524 bytes for fixeddirect alone.  These stream comparisons
exclude the 279,474-byte prior artifact; honest total accounting must include
it.  The mode uses the serial frozen neural path and does not yet reuse p13's
chunk-parallel fast encoder.

The legacy byte-level `--codec hybrid` path remains intact: a 1 KiB batch-4
roundtrip using the p8 artifact passed cmp, with a 216-byte stream.  It remains
a separate legacy bitstream because byte-level categorical mixing and the new
bit-tree format are architecturally different.

### Explicit non-goals / negative transfers

* Byte-level SSE/APM was not blindly ported: fixeddirect never materializes a
  causal 256-way byte distribution before coding, so the p5 byte-mixture win
  does not automatically transfer.  A bit-level SSE would be a new format and
  requires separate ablation.
* Structural experts and order64 remain rejected/absent based on prior negative
  or near-zero evidence.
* No corruption detection is claimed.  Arithmetic streams are not
  self-authenticating; valid-stream roundtrip/replay is the correctness target.

See `FINAL_MERGE.md` for the complete format, commands, table budgets, caveats,
and reproduction evidence.
