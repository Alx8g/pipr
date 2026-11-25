# p21 bit-node SSE/APM calibration results

## Summary

The fixeddirect bit-tree mixer now has a causal integer secondary bit-probability
estimator.  It is **not** the old byte-level categorical SSE: no 256-way byte
distribution is materialized.  Instead, calibration is applied independently at
every MSB-first binary tree node, which is the representation fixeddirect already
uses for coding.

Canonical zoo32 results on the canonical `data/ns_corpus.bin` prefix:

| slice | final-merge zoo32 | p21 SSE zoo32 | bytes saved | saving | p21 bpb |
|---|---:|---:|---:|---:|---:|
| 1 MiB (1,048,576 B) | 135,541 B | **133,032 B** | **2,509 B** | **1.851%** | 1.014954 |
| 10 MiB (10,485,760 B) | 1,127,361 B | **1,109,380 B** | **17,981 B** | **1.595%** | 0.846390 |

Sizes are complete 16-byte-header container sizes.  Payloads are 16 bytes smaller:
133,016 B at 1 MiB and 1,109,364 B at 10 MiB.

Container SHA-256:

```text
1 MiB   530a02a4a55510d14ba606cebb8497ca83011db5d75c4f454ba6c1a477a1d19c
10 MiB  08cd3c4a099087cc51ee857ba505e6cedf658176d334cb2e522bae9f0516a2e7
```

The `--no-sse` ablation/legacy path exactly reproduces final-merge:

```text
1 MiB   135,541 B  sha256 5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700
10 MiB  1,127,361 B sha256 d6d8cfea8ffe15907cca61a318ac90c08b3969447c30104e8b58965943d0d002
```

These are byte-for-byte the sizes and hashes recorded in `FINAL_MERGE.md`, so the
measured savings are purely the new calibration stage.

## Design

At each binary bit-tree node the direct fixed-point mixer first produces the
legacy 12-bit probability `p`.  The SSE stage uses only causal integer state:

1. Clamp the input to the codable range `[1,4094]` and map it through the same
   paq integer stretch table already used by the mixer.
2. Use the bit-tree node as context.  This is paq's partial-byte `c0` shape:
   `(1 << bitpos) | prefix`.  The high set bit encodes bit position and the low
   bits encode the prior MSB-first prefix, giving 255 reachable nodes including the root.
3. Evaluate three count-dependent APM interpolators with respectively 18, 20,
   and 24 interpolation centers in stretched-probability space.  Their outputs
   are weighted 1:2:1 in linear 12-bit probability space.  Each context/node row
   is independent.
4. Blend the calibrated ensemble 15/16 with the original mixer probability 1/16
   as a small safety correction.
5. Arithmetic-code the resulting integer probability, clamped as before.
6. After the bit is revealed, update only the nearest interpolation center in
   each APM.  Encoder and decoder perform exactly the same integer operations in
   exactly the same order.

Each packed APM entry is a `u32`: probability state in the high bits and a capped
10-bit count in the low bits.  The update uses the cmix/paq8 StateMap32 learning
schedule `dt[n] = 16384/(2n+3)`, so adaptation automatically slows as evidence
accumulates.  The count cap is 1023.  The three-resolution ensemble reduces
constant-rate adaptation noise while retaining enough fine resolution for the
10 MiB slice.  This configuration was selected by causal offline replay scans of
the raw fixeddirect bit-probability trace and then verified by actual arithmetic
coded roundtrips.

The additional fixed table memory is:

```text
256 contexts * (18 + 20 + 24 nodes) * 4 bytes = 63,488 bytes
```

per independent mixer stream, plus a few words of bookkeeping.  This is small
relative to the memory-diet context tables.

## File-format integration

SSE is the default canonical model.  Self-describing files now use:

* codec id `1`: legacy final-merge fixeddirect, no SSE;
* codec id `2`: fixeddirect plus bit-node SSE/APM;
* flag bit 0: zoo32 enabled;
* flag bit 1: SSE enabled in codec 2.

`--no-sse` writes codec 1 and exactly preserves the old bitstream.  Codec 1
decoding remains supported, so old final-merge files roundtrip.  Raw streams do
not describe themselves and require matching `--sse`/`--no-sse` and zoo32 flags.

## Correctness evidence

* `cargo test --release`: **10/10 pass**, including explicit SSE and legacy
  deterministic encode/decode roundtrip tests.
* `python -m unittest codec_test.py matcher_test.py`: **17/17 pass**.
* 512-byte fixed-hybrid batch-1 roundtrip with the p8 prior (`--dmodel 128`):
  **cmp PASS**.  The FFI external-expert path therefore also replays with the
  new SSE stage.
* CLI `cmp` roundtrips passed for empty, one-byte, text, zero-filled, ramp,
  64 KiB random, and 128 KiB repetitive inputs.
* 1 MiB separate-process decode: **cmp PASS**.
* 10 MiB separate-process decode: **cmp PASS**.
* Three independent 1 MiB SSE encodes in separate CLI processes all produced the
  same SHA-256 `530a02a4...1d19c`.
* Three independent 1 MiB `--no-sse` encodes all produced final-merge SHA-256
  `5013d7db...29b700`.
* The 10 MiB `--no-sse` encode produced final-merge SHA-256
  `d6d8cfea...0d002`.

## Speed cost

The benchmark machine was heavily contended by other swarm jobs, so wall-clock
numbers vary widely.  The most comparable measurements are single-thread `user`
CPU seconds from `/usr/bin/time`; they are reproducible within a few percent but
should still be treated as approximate.

| slice | operation | legacy user CPU | SSE user CPU | cost |
|---|---|---:|---:|---:|
| 1 MiB | encode | 2.56 s median | 2.57 s final spot | approximately parity |
| 1 MiB | decode | 2.88 s | 2.67 s final spot | no measurable cost (noise) |
| 10 MiB | encode | 30.08 s | 31.39 s | **+4.4%** |
| 10 MiB | decode | 31.53 s | 33.99 s | **+7.8%** |

The 10 MiB rows are the more reliable cost estimate because they amortize machine
noise.  A bitstream-neutral optimization replaced per-bit integer division in
`dt[n]` with a compile-time table.  The final optimized binary still emits the
exact 1 MiB SHA-256 above; its final 1 MiB spot timings are shown in the table.

## Commands

```sh
cd rustmixer
cargo build --release

# canonical SSE codec (default)
./target/release/pipr c input.bin output.pz
./target/release/pipr d output.pz restored.bin
cmp input.bin restored.bin

# exact final-merge ablation/legacy stream
./target/release/pipr c --no-sse input.bin output-legacy.pz
```
