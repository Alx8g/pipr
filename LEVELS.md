# Fixed-point compression levels 1-9

This branch adds `--level 1..9` to the canonical Rust fixed-point codec and to
the `--codec mixer` path in `pipr.py`.  Levels are curated model compositions:
higher levels use more context families, copy experts, structure/text experts,
and calibration.  They are not merely effort knobs; adjacent levels can produce
different arithmetic-coded payloads.

Level 9 is exactly the existing grand-v2 default model.  On the canonical Lean
1 MiB benchmark it writes the canonical byte stream with SHA-256

```text
f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f
```

## Interface

```bash
rustmixer/target/release/pipr c --level 4 input.bin output.pipr
rustmixer/target/release/pipr d output.pipr restored.bin

python3 pipr.py c input.bin output.pipr --codec mixer --level 4 --quiet
python3 pipr.py d output.pipr restored.bin --codec mixer --quiet
```

Normal decode is self-describing and must not be given model flags.  A level is
a complete composition, so `--level` cannot be combined with feature overrides
in a container stream.  The undocumented substrate overrides used for ablation
(`--diet`, `--matchorders`, `--matchcap`, `--matchways`, and `--ssevariant`) are
raw-mode research controls; noncanonical combinations are rejected in normal
containers rather than writing a stream the decoder cannot reconstruct.

## Self-describing metadata

Version-2/codec-2 streams retain the 16-bit feature word in header bytes 6..7.

* Levels 1-6 require reduced substrate state that has no orthogonal pre-level
  flag representation.  They set the formerly reserved high bit (bit 15) as a
  level marker and store the level number in the low fifteen bits.
* Levels 7-9 use only canonical full-diet substrate choices, so they are
  written in the pre-existing orthogonal feature-word form.  In particular
  level 9 is byte-for-byte the canonical grand-v2 stream.  Older grand-v2
  decoders can decode level 7-9 files because those files contain no unknown
  metadata.
* Legacy version-1 streams and the p19/p21 compatibility headers are unchanged.

This design uses no extra header bytes and keeps all pre-level bitstreams
bit-identical.

## Level definitions

Abbreviations: copy orders are the causal copy experts; `cap` is the backward
extension cap; `ways` is the number of scanned associativity ways.  `sse3` is
the light single-lane calibrator; `sse0` is the canonical three-lane 18/20/24
bin calibrator.  `text1` is the current-word text expert.  All levels enable
the copy substrate and zoo32; zoo32 is dormant in reduced memory diets that do
not have order-32 state.

| level | memory diet | copy orders | cap/ways | alignment | SSE | text mask | confskip |
|---:|---|---|---|---|---|---|---:|
| 1 | low2 | 4,6 | 16/2 | off | off | 0 | 128 |
| 2 | low2 | 4,6 | 16/2 | off | sse3 | 0 | 128 |
| 3 | low2 | 4,6 | 16/2 | off | sse3 | 1 | 128 |
| 4 | max4 | 4,6 | 16/2 | off | sse3 | 0 | 128 |
| 5 | max4 | 4,6,8 | 16/2 | off | sse3 | 0 | 128 |
| 6 | max8 | 4,6,8 | 16/2 | off | sse0 | 0 | 128 |
| 7 | full | 4,6,8 | 64/4 | off | sse0 | 0 | 128 |
| 8 | full | 4,6,8 | 64/4 | align4+16 | sse0 | 1 | 128 |
| 9 | full | 4,6,8 | 64/4 | align4+16 | sse0 | 123 | 64 |

Memory-diet meanings:

* `low2`: dense order-0/1/2 backoff only; no high-order exact-match or sparse
  continuation families.
* `max4`: order-3/4 backoff and order-4 exact/sparse families; orders 8/16/32
  disabled.
* `max8`: additionally retains order-8 exact/sparse families; orders 16/32
  disabled.
* `full`: the canonical grand-v2 model family.

## Canonical Lean 1 MiB measurements

Input: the first 1,048,576 bytes of `ns_corpus.bin` (`bench_out/lean1m.bin` in
the measurement tree).  The codec is single-threaded.  Throughput below is
median user-CPU megabytes per second over two independent process executions on
an Apple M1 Pro.  User time is reported because the shared benchmark machine
had substantial unrelated load and wall-time medians were noisy; for a
single-threaded codec these numbers are the stable algorithmic comparison.
Every level round-tripped bit-exactly with header-only decode, and repeated
independent encodes produced identical SHA-256 hashes.

| level | bytes | bits/byte | vs xz -9e | encode user MB/s | decode user MB/s | SHA-256 |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 155,641 | 1.187 | 0.05% smaller | 1.044 | 1.033 | `c9930b58b1edbd3a55bfcb477b30c8579428ef87e955fd0a06d827e372bcc828` |
| 2 | 151,847 | 1.159 | 2.49% smaller | 1.005 | 0.950 | `acbbdc1776d3b3aa6543f15417181f2b6e2b12d380f0a00a97c2c46f05284e53` |
| 3 | 146,769 | 1.120 | 5.75% smaller | 0.803 | 0.771 | `5968cdabedc068ebc70ce8ccb6972e1e95aea017ef3fd71c71bfd0170b87e4ee` |
| 4 | 136,168 | 1.039 | 12.56% smaller | 0.734 | 0.563 | `29ba782500f3177070255e2777686e4af6bd1e06789c17ff2eaeb981bcd22274` |
| 5 | 132,451 | 1.011 | 14.94% smaller | 0.660 | 0.516 | `7d0c4aa95a8669b15677dec19b8cea9d2b2deeaa0b4578e4af0cab102c523457` |
| 6 | 128,614 | 0.981 | 17.41% smaller | 0.565 | 0.432 | `eccdd3dba642f16bbe0c58bb17cf34a47b652efa7e09634f613ec7b300c8d183` |
| 7 | 127,407 | 0.972 | 18.18% smaller | 0.440 | 0.337 | `9f065232b911ce815639d1f55224266d22b10c37de0d3b489566a21a7f377be9` |
| 8 | 125,562 | 0.958 | 19.37% smaller | 0.306 | 0.265 | `b60f288ec28764acecfa2599f39039c28b8040560613599f4ba9a46c377e5cea` |
| 9 | 122,736 | 0.936 | 21.18% smaller | 0.165 | 0.148 | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` |

xz measured on the same input and host:

| compressor | bytes | encode user MB/s |
|---|---:|---:|
| xz -1 | 187,952 | 24.35 |
| xz -6 | 156,160 | 3.11 |
| xz -9 | 156,160 | 3.26 |
| xz -9e | 155,720 | 2.65 |

## Honest xz comparison

There is currently **no large speed win over xz**.  Level 1 is the only level
near 1 MB/s user time.  It is only 79 bytes smaller than `xz -9e` on this
benchmark (0.05%) while `xz -9e` remains about 2.5x faster in user-CPU time.
Level 2 gives a more meaningful 2.49% ratio win at about 1.0 MB/s encode, but
is still about 2.6x slower than `xz -9e`.

The useful pareto claim is therefore the opposite direction: levels 4-9 buy
substantially better compression than xz at much lower speed.  Level 4 is
already 12.6% smaller than `xz -9e`, level 6 is 17.4% smaller, and level 9 is
21.2% smaller.  This branch does not claim parity with xz encode speed.

## Compatibility verification

On the canonical Lean 1 MiB input the pre-existing non-level streams were
re-encoded after the change and matched exactly:

```text
legacy 135541 bytes  sha256 5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700
grand  122736 bytes  sha256 f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f
```

All nine levels were additionally verified by decoding with no model flags and
byte-comparing the recovered 1 MiB payload to the original input.
