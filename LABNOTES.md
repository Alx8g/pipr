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

