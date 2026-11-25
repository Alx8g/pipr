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

| matcher-1m | completed | pure-Python PAQ/cmix-style adaptive byte-expert mixer, arithmetic coded with total 8192 | 1,048,576 | 154,839 | 0 | 154,839 | 1.181 | 82.6s encode | matcher.py; ideal mixture cost 1.213 bits/byte; model-only 13,039 B/s in 80.4s, arithmetic-coded pass 12,694 B/s; zstd-19 same slice 159,061 bytes (1.214 bits/byte); final weights concentrated in sparse16 (0.862); RSS about 163MB; repetitive Lean-like synthetic roundtrip 347 bytes for 4,160 input bytes (0.667 bits/byte); strict >50kB/s mixer speed target not met |

### matcher.py mixer notes

- `matcher.py` is dependency-light (numpy plus `codec.py`) and keeps exact four-/eight-byte context keys; 16-/32-byte contexts use deterministic polynomial rolling-hash fingerprints modulo 2^64.
- Exact-match experts (orders 4/8/16/32), sparse continuation-count experts (orders 2/4/8/16), and a Jelinek-Mercer order-1..4 backoff expert are combined with exponentiated weights and a small weight floor.  Order 2 uses a dense perfect-index count table shared by the sparse and backoff components; higher sparse orders use fixed-size open-addressed tables.
- The mixer validates causal adaptive decoding by feeding only already-decoded bytes back into the model.  `matcher_test.py` passes 7/7 tests, including bitwise determinism and exact arithmetic-codec roundtrips.
- Compression on the first 1MiB beat the zstd slice baseline, but throughput did not meet the requested >50kB/s target.  Profiling shows the remaining cost is Python-level per-byte expert preparation/probing/count updates rather than the arithmetic codec itself.
