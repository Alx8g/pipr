# Final merge: fixed-point memory-dieted pipr codec

This document is the capstone integration report for `final-merge`.  It merges
the verified branch work into one repository/CLI while preserving the legacy
neural and hybrid modes for comparison.

## Canonical codec selected

The canonical mixer-only codec is the Rust `fixeddirect` bit-tree mixer in
`rustmixer/src/fixed.rs`, layered on the memory-dieted context state in
`rustmixer/src/diet_mixer.rs` and `rustmixer/src/diet_experts.rs`.

The final configuration is:

* exact-match experts at orders **4, 8, and 16**;
* sparse count experts at orders **2, 4, 8, and 16**;
* an interpolated backoff expert over orders **1..4**;
* a sleeping, power-of-two-quantized sparse order-32 continuation expert
  (`sparse32qs`) **enabled by default** (`--no-zoo32` selects the memory-minimal
  ablation configuration);
* no exact order-32 point-match expert;
* memory-diet count saturation at 31, exact continuation-byte match metadata
  for the exact-match experts, a 32-byte history ring, bounded order-2 rows,
  and the table capacities listed below.

`sparse32qs` sleeps for a first-time order-32 context: it updates statistics
after the byte is revealed but does not duplicate the smooth backoff prior as a
separate expert on that first occurrence.  When participating, each stored
count is converted to a power-of-two evidence weight and the remaining mass is
assigned to the backoff expert's byte distribution.

### Bitwise fixed-point mixing

Bytes are coded MSB-first as an eight-node binary tree.  At each node the
causal byte experts are evaluated only on the two interval masses actually
needed on the coded path.  For every expert `e`, the child conditional ratio
`mass_one[e] / mass_parent[e]` is quantized to the 12-bit probability scale,
mapped through the exact paq8l-style integer stretch table, and used as a
signed integer logit input to a fixed-point logistic mixer.  The mixer has
eight bit-position contexts, initial weight 128, rate 7, and updates by integer
logit error.  The final binary probability is clamped to `[1,4094]` and coded
with the 32-bit arithmetic coder at total 4096.  Context tables are updated
once per byte after the eighth bit.

The coefficient and interval-mass arithmetic used to evaluate the memory-diet
experts is still deterministic IEEE-754 `f64`; it was inherited from the
verified memory-diet implementation.  The mixing, probability quantization,
arithmetic coding, and count updates are integer.  Thus the format is not yet a
fully integer-only codec end to end, but it contains no Python-side mixer state
and no dense per-byte distribution construction.

## Standalone file format

`rustmixer/target/release/pipr` writes a 16-byte self-describing header:

| bytes | meaning |
|---|---|
| 0..3  | ASCII `PIPR` |
| 4     | format version, currently `1` |
| 5     | codec id, currently `1` = fixeddirect memory-diet mixer |
| 6     | flags; bit 0 set means `sparse32qs` enabled |
| 7     | reserved zero |
| 8..15 | big-endian unsigned uncompressed byte length |

The arithmetic payload follows the header.  Reported standalone bpb values in
this document use the complete container size including those 16 bytes.
`--raw` is available only for controlled tests and requires the correct
`--length` and model flags at decode time.

Canonical commands:

```sh
cd rustmixer
cargo build --release

# mixer-only, final default configuration (sparse32qs enabled)
./target/release/pipr c input.bin output.pz
./target/release/pipr d output.pz restored.bin
cmp input.bin restored.bin

# memory-minimal ablation configuration
./target/release/pipr c --no-zoo32 input.bin output-base.pz
```

The Python driver exposes the same native codec as `--codec mixer`; it is a
thin subprocess wrapper and does not place Python floating-point state in the
bitstream:

```sh
python pipr.py c input.bin output.pz --codec mixer
python pipr.py d output.pz restored.bin --codec mixer
```

## Corpus benchmark evidence

The corpus is the canonical 34,170,744-byte `data/ns_corpus.bin` copy with
SHA-256 `f4dcb46bf6336950920cf0d72455dfa2943d3e405a6fac759d91073980a36b51`.
Reference commands used highest-normal settings (`zstd -19`, `xz -9e`).  Sizes
below are complete compressor container sizes; fixeddirect payload sizes are 16
bytes smaller.

### 1 MiB prefix (1,048,576 bytes)

| codec | bytes | bits/byte | encode time | decode time |
|---|---:|---:|---:|---:|
| fixeddirect, final default zoo32 | **135,541** | **1.034096** | ~2.34 s | ~2.5 s |
| fixeddirect, `--no-zoo32` | 136,703 | 1.042961 | ~1.7 s | ~1.9 s |
| xz `-9e` | 155,720 | 1.188049 | reference | reference |
| zstd `-19` | 159,061 | 1.213539 | reference | reference |

Final-default 1 MiB container SHA-256:

```text
5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700
```

The no-zoo32 ablation container SHA-256 is:

```text
a41f801d302f31ddb2801922fa6d59054ad458b371e4865754f30638f215cec3
```

The final default is 1,162 bytes smaller than no-zoo32, 20,179 bytes smaller
than xz, and 23,520 bytes smaller than zstd on this slice.

### 10 MiB prefix (10,485,760 bytes)

| codec | bytes | bits/byte | encode time |
|---|---:|---:|---:|
| fixeddirect, final default zoo32 | **1,127,361** | **0.860108** | 30.0 s |
| fixeddirect, `--no-zoo32` | 1,143,181 | 0.872178 | 25.3 s |
| xz `-9e` | 1,184,588 | 0.903769 | reference |
| zstd `-19` | 1,215,930 | 0.927681 | reference |

Final-default 10 MiB container SHA-256:

```text
d6d8cfea8ffe15907cca61a318ac90c08b3969447c30104e8b58965943d0d002
```

No-zoo32 10 MiB container SHA-256:

```text
72ba64654dfc68be5baf1efb202c78cd0734088e1da3a64c279aacbb65c332ad
```

At 10 MiB, sparse32qs saves **15,820 bytes** relative to the same fixeddirect
memory-diet design without it.  The final codec is **57,227 bytes smaller than
xz** and **88,569 bytes smaller than zstd**.  These are single-run timings on a
busy development machine; they are not clean throughput measurements, but the
sizes and hashes are deterministic.

### sparse32qs tension resolved

This is the direct test requested by the earlier branch conflict.  In the old
fp64 full byte-mixture, sparse32qs had looked useful in the expert zoo, while
the memory-diet branch rejected order-32 state because exact order32 retained
little value for its memory.  In the merged direct fixed-point design, the
sleeping quantized order-32 continuation expert is unambiguously positive:

* 1 MiB: **1,162 bytes saved**;
* 10 MiB: **15,820 bytes saved**;
* additional fixed table memory: 3,407,872 logical bytes for the 2^18-slot
  order-32 table, plus small dynamic overflow/full-index growth.

The final merge therefore includes sparse32qs by default and omits exact
order32.  `--no-zoo32` remains as an explicit ablation/memory-minimal mode.

## Memory evidence

`memory_report()` reports logical table memory, excluding input/output buffers,
executable, allocator overhead, and process RSS.  At the end of the 1 MiB
zoo32 encode the report was:

```text
dense2=1017964B rows=2907 overflow=1798254B fullindex=2097152B
table4=1114112B/over24652/max1796 table8=4980736B/over40929/max961
table16=9961472B/over28132/max249 backoff3=360448B/over18674/max1586
table32=3407872B/over2679/max75
```

Summing dense2, dynamic overflow, full-index, and fixed table bytes gives about
**24.74 MiB** of logical table memory.  At 10 MiB the corresponding sum was
about **33.29 MiB**.  This is far below the historical full-memory prototype
(~234.8 MiB at 1 MiB), but overflow/full-index side storage is input-dependent;
these are measured corpus values rather than adversarial worst-case bounds.

Principal fixed table budgets:

* order-4 table: 2^16 slots, cap 2;
* order-8 table: 2^18 slots, cap 1;
* order-16 table: 2^19 slots, cap 1;
* optional order-32 table: 2^18 slots, cap 1, no exact-match metadata;
* backoff order-3 table: 2^15 slots, cap 2;
* order-2 dense row arena: 4096 bounded rows with deterministic circular
  replacement.

## Correctness and determinism evidence

Performed in this merged tree:

1. `cargo test --release`: **8/8 pass**, covering small fixed-format
   roundtrips, deterministic repeated encode, squash reference values,
   zero-training behavior, coder edge cases, and quantizer edge cases.
2. Standalone CLI roundtrips with byte-for-byte `cmp` passed for both zoo32 and
   no-zoo32 on empty, one-byte, text, zero-filled, ramp, 64 KiB random, and
   128 KiB repetitive cases.
3. Separate-process decode/cmp passed at 1 MiB and 10 MiB for both the final
   zoo32 and no-zoo32 configurations.
4. Independent cross-process encodes of the same 1 MiB input produced identical
   container bytes and SHA-256 `5013d7...29b700` twice: **PASS**.
5. `python -m unittest codec_test.py matcher_test.py`: **17 tests pass**.
6. `probe_rustbridge.py`: exact legacy-hybrid probabilities/tables for 4 rows x
   1000 steps: **PASS**.
7. `probe_incremental.py`: incremental encode/decode bitwise equal for 4096
   coded row positions: **PASS**.
8. Python `--codec mixer` CLI roundtrip passes and emits the same `PIPR`
   fixeddirect header.

The implementation intentionally does not include a cryptographic checksum or
error-correction layer.  Arithmetic streams are not self-authenticating; a
corrupt or truncated file can decode to different bytes rather than produce a
clean authentication error.  Correctness verification here means exact
roundtrip/replay of valid streams, not tamper detection.

## Neural hybrid integration

The fixed-point mixer exposes an external byte-expert input.  The new
`fixed-hybrid` Python mode computes the frozen neural prior distribution,
inserts it through the external expert slot, and performs the same eight
fixed-point binary coding decisions per byte.  Rust state remains authoritative
for context tables and logistic mixing; Python owns transformer evaluation and
arithmetic-coder ordering.

Validated examples:

* 512-byte fixed-hybrid batch-1 encode/decode roundtrip: **cmp PASS**;
* independent repeated 512-byte batch-1 encodes: byte-identical **PASS**;
* 1 KiB fixed-hybrid batch-4 encode/decode roundtrip: **cmp PASS**;
* 16 KiB fixed-hybrid batch-4 encode/decode roundtrip: **cmp PASS**.

Fixed-hybrid stream bytes were 390 at 1 KiB and **2,820 at 16 KiB**, versus
472 and 4,524 respectively for fixeddirect alone.  Thus the neural expert
materially improves the fixed-point bit-tree stream even before counting the
neural weight artifact.  At 16 KiB the fixed-hybrid stream rate was 1.376953
bits/byte; including the 279,474-byte prior artifact in honest total accounting
gives 282,294 total bytes for that toy input.  The legacy byte-level hybrid
remains stronger on the 1 KiB toy slice (216 stream bytes), as expected because
it mixes complete byte distributions directly rather than factorizing through
the new bit tree.

The enhanced p8 `weightio.py` and the best verified prior artifact
`artifacts/p8/d128_drow3e4_sc8_ref4.nzw` (279,474 bytes, mode `drow3e4`) are
merged.  The legacy p13 fast hybrid path remains available as `--codec hybrid`
and roundtripped with that artifact.  It is not re-encoded through the new
fixed-point bit-tree mixer yet; `fixed-hybrid` currently uses the serial frozen
neural path and is a correctness/hook integration, not a replacement for the
p13 chunk-parallel speed result.

## What was deliberately not merged as canonical

* **Dense 256-way fixed-point mixer:** only about 354 payload bytes better than
  direct evaluation on the old 1 MiB full-memory prototype, while much slower
  and allocation-heavy.  Direct interval evaluation is retained.
* **Exact order32:** rejected; sparse32qs supplies most of the useful
  long-context evidence at much lower cost in this design.
* **Order64:** negative in the old expert-zoo evidence.
* **Structural zoo experts:** only about +36 bytes in the old byte-mixture
  ablation and not retuned for the bitwise format.
* **Byte-level SSE/APM calibration:** the old expert-zoo win does not transfer
  automatically because fixeddirect never forms one causal byte distribution
  before coding the byte.  A bit-level SSE would be a new model/bitstream
  requiring separate ablation; none is claimed here.
* **Simple causal LZ/copy expert:** prior scaling study found only a tiny win
  and it does not explain xz-like scaling.  The fixeddirect bit-tree result
  already scales better than xz on this corpus through context mixing.

## Repository layout touched by the merge

* `rustmixer/src/fixed.rs` — direct fixed-point bit-tree mixer and external
  expert input;
* `rustmixer/src/diet_experts.rs`, `rustmixer/src/diet_mixer.rs` — memory-diet
  causal context/statistical state;
* `rustmixer/src/main.rs` — self-describing fixeddirect CLI/container;
* `rustmixer/src/ffi_fixed.rs` and `rustfixedbridge.py` — fixed-hybrid external
  expert ABI;
* `pipr.py` — mixer mode delegates to the native fixed codec; `fixed-hybrid`
  mode wires the neural byte expert into it;
* `weightio.py` and `artifacts/p8/` — p8 quantized-prior loading/artifact;
* legacy `matcher.py`, `codec.py`, `rustmixer/src/mixer.rs`, and
  `rustmixer/src/ffi.rs` — retained for the verified legacy hybrid path and
  tests.  Do not confuse them with the final fixeddirect implementation.
