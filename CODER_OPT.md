# CODER_OPT — arithmetic coder / decode-path optimization

Branch: `p18-coderopt`  
Base: `final-merge` (`2950cd4`)  
Scope: Rust fixeddirect arithmetic coding, bit packing/input, and CLI file I/O only.  No mixer probabilities, expert math, count updates, SIMD code, or neural code were changed.

## Hard bitstream result

Canonical first-1MiB fixeddirect container SHA-256 after optimization:

`5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700`

This exactly matches the required final-merge hash.  The optimized output was also `cmp`-identical to a separately produced baseline stream, and two independent optimized encoder processes produced byte-identical output.

## What changed

### 1. Binary arithmetic algebra (encode and decode)

The fixeddirect bit tree always uses the two-entry table `[4096-p1,4096]`.  The generic encoder computed both endpoint products for every bit.  The specialized binary encoder computes only the split

`split = floor((4096-p1) * range / 4096)`

and then uses the exact power-of-two identities:

* bit 0: low endpoint unchanged, `high = low + split - 1`;
* bit 1: high endpoint unchanged, `low = low + split`.

The generic decoder previously evaluated a 64-bit division and binary-searched the two-entry cumulative table for every bit.  For positive integers,

`floor((((code-low+1)<<12)-1)/range) < 4096-p1`

is exactly equivalent to

`code - low < split`.

The decoder therefore uses one multiplication, one u32 comparison, and no division or bisection.  This is an integer identity, not an approximation.

### 2. Encode renormalization and bit packing

Equal-top-bit emission is now recognized as the leading-zero count of `low ^ high`; consecutive underflow iterations are the leading-one run of `(low & !high) << 1`.  The encoder applies the exact n-fold integer composition instead of iterating bit-by-bit.  Pending inverse underflow bits are emitted as runs.

The output bit packer accumulates MSB-first bits in a u64 word and appends eight big-endian bytes per filled word.  This preserves the reference bit order while avoiding one `Vec::push` per output byte and one loop iteration per pending bit.  The arithmetic payload vector is pre-reserved to a moderate `input_len/8+64` bytes to avoid early reallocation cascades.

### 3. Decode-specific renormalization/input

A batched leading-count decoder was implemented and measured, but rejected: decode-side renormalization runs in this workload are usually length one, and the counting/batching machinery cost more than it saved.  The final decoder keeps the exact iterative renormalization loops, but feeds them from a u64 bit window.  The common refill is a fixed eight-byte conversion (one unaligned load plus byte swap on aarch64); EOF remains infinite zero bits exactly as before.

This asymmetry is deliberate: batching helps the encode side, while simple length-one loops plus a wide input window are faster on decode.

### 4. File I/O

The CLI already used whole-file large reads, so there was no per-byte file flushing to remove.  The encode path no longer copies the payload into a second container vector: the 16-byte header and payload are written directly as large writes.  Decode output is likewise one large write after exact decoding.  The end-to-end effect is below the noise floor at 1 MiB (the payload is only 135,525 bytes), but the extra payload-size copy is gone.

## Arithmetic-coder microbenchmarks

Harness: `/tmp/p18coderwork/coder_micro.rs`, release `rustc -O -C target-cpu=native`, 8,388,608 binary decisions (the number of bit-tree decisions in 1 MiB), deterministic correlated 12-bit probabilities, median of 7 repetitions.  All variants were first verified to emit the same payload (542,363 bytes for this workload).  Times are for arithmetic coding only, not the context mixer.

| operation | implementation | median time | throughput | speedup vs base |
|---|---|---:|---:|---:|
| encode | final-merge generic | 0.096248 s | 87.2 Mbit/s | 1.000x |
| encode | binary algebra only | 0.066736 s | 125.7 Mbit/s | 1.442x |
| encode | packed/batched coder, generic algebra | 0.083821 s | 100.1 Mbit/s | 1.148x |
| encode | final binary+packing | 0.061224 s | 137.0 Mbit/s | **1.572x** |
| decode | final-merge generic | 0.162116 s | 51.7 Mbit/s | 1.000x |
| decode | binary algebra only | 0.058729 s | 142.8 Mbit/s | 2.760x |
| decode | wide-input/generic algebra | 0.161093 s | 52.1 Mbit/s | 1.006x |
| decode | final binary+wide input | 0.057947 s | 144.8 Mbit/s | **2.798x** |

A second, more skewed workload (`coder_micro_extreme.rs`, payload 312,070 bytes) gave final arithmetic throughput of 170.5 Mbit/s encode and 185.0 Mbit/s decode.  The dominant decode win is the division/bisection elimination; encode gains come from both single-product binary updates and batched output.

## End-to-end fixeddirect measurements

Machine: Apple M1 Pro, macOS, Rust 1.99.1, release profile (`lto=fat`, `codegen-units=1`, `target-cpu=native`).  The swarm machine was heavily loaded by unrelated agents during measurement (load average roughly 12-18), so end-to-end deltas of a few percent are noisy.  The most controlled end-to-end series used five alternating 1 MiB encode/decode pairs and `/usr/bin/time` user CPU seconds.

| 1 MiB end-to-end | final-merge median user CPU | optimized median user CPU | time change | throughput change |
|---|---:|---:|---:|---:|
| encode | 2.37 s | 2.42 s | +0.05 s (noise; no reproducible win) | 0.442 -> 0.433 MB/s nominal |
| decode | 2.59 s | 2.44 s | **-0.15 s / 5.8% less time** | **0.405 -> 0.430 MB/s / +6.1%** |

Paired per-repetition decode differences (baseline minus optimized) were `[0.18, -0.01, 0.29, 0.15, 0.05]` seconds, median +0.15 s.  The CLI's internal wall timer showed the same direction but larger variance: decode medians 2.751 s baseline -> 2.538 s optimized (7.7% less time).

Encode needs interpretation.  The isolated arithmetic encoder saves about 0.035 s per MiB in the first microbenchmark, but that is only about 1.4% of the model-dominated 2.4 s end-to-end encode.  The measured encode medians moved by about the same amount in the opposite direction under load, so no honest end-to-end encode speedup is claimed.  The arithmetic encoder itself is measurably faster and uses strictly less work per bit.

A 4 MiB attempt was abandoned as a throughput benchmark because unrelated swarm jobs changed the load by severalx during the series; its compressed stream remained byte-identical, but its timings are not reported as performance evidence.

## Correctness evidence

* Required 1 MiB SHA-256: **PASS** (`5013d7db...29b700`).
* Optimized stream vs baseline stream `cmp`: **PASS**.
* 1 MiB decode then `cmp` against input: **PASS**.
* Two independent cross-process optimized encodes, byte-identical: **PASS**.
* `cargo test --release`: **12/12 PASS**; debug `cargo test`: **12/12 PASS**.
* New unit oracles: naive MSB-first bit-packer model, independent iterative binary arithmetic oracle, generic-vs-binary stream equality, EOF-zero reader behavior.
* Roundtrip matrix, both zoo32 and no-zoo32, both container and raw modes: empty, one byte, text, zeros, ramp, 64 KiB random, 128 KiB repetitive — **28/28 cmp PASS**.
* Python `--codec mixer` wrapper smoke roundtrip: **cmp PASS**.
* `codec_test.py`: all roundtrip tests passed; `matcher_test.py`: 7/7 OK.
* `probe_ab.py cpu 1024 2`: no divergence, rc 0.
* `probe_incremental.py cpu 4096 1`: no encode/decode divergence over 4096 coded row-positions, rc 0.

## Files changed

* `rustmixer/src/coder.rs` — binary algebra, encode renormalization batching, u64 bit packing/input, capacity constructor, correctness oracles.
* `rustmixer/src/fixed.rs` — fixeddirect bit-tree calls use the binary coder interface; payload vector reserve.  Mixer math unchanged.
* `rustmixer/src/main.rs` — header construction without a container-copying Vec; direct large-block output writes.
