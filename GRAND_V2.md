# GRAND_V2 — unified feature-composition codec

Branch: `grand-v2`  
Base: `final-merge` (`2950cd4`)  
Status: implemented, bit-exactness validated, and cross-corpus roundtripped.

This branch is the canonical composition of the correctness-positive branches:

* `final-merge`: fixed-point memory-diet fixeddirect codec,
* `p21-sse`: integer bit-node SSE/APM calibration,
* `p19-algo-attacks`: pure confidence-skipping only (no pruning),
* `p26-crown-gap`: lexical/word, nesting, XML-tag, and indirect bit-history experts,
* `p25-match-model`: causal order-4/6/8 copy experts plus positional/alignment experts,
* `p17-microopt` and `p18-coderopt`: bit-exact arithmetic/model evaluation optimizations.

The default stream composes all of the correctness features:

```text
zoo32=true match=true align4=true align16=true sse=true textmask=123 confskip=64
```

`--confskip 128` exposes the more aggressive variant; pruning variants and the p19 dead ends are deliberately absent.

## 1. Canonical container format

Every non-raw stream begins with exactly 16 bytes:

| bytes | meaning |
|---|---|
| 0..3 | ASCII `PIPR` |
| 4 | stream version |
| 5 | codec id |
| 6..7 | feature word or legacy flag bytes |
| 8..15 | original uncompressed length, u64 big-endian |

The canonical composition is:

```text
version = 2
codec   = 2
```

Bytes 6..7 are a 16-bit **little-endian** feature word:

| bit(s) | meaning |
|---|---|
| 0 | zoo32 order-32 quantized sparse expert |
| 1 | causal match substrate and copy experts |
| 2 | align4 experts |
| 3 | align16 experts |
| 4 | bit-node SSE calibration |
| 5..11 | 7-bit p26 text-expert mask |
| 12..13 | confidence-skip code: 0=off, 1=M64, 2=M128 |
| 14 | p33-diet2 table geometry (see DIET2_RESULTS.md) |
| 15 | reserved; must be zero |

The text mask bits are the p26 meanings:

* 1 current-token continuation,
* 2 previous-token continuation,
* 4 previous-token-bigram continuation (implemented but off by default),
* 8 current-token × previous-token,
* 16 bracket/punctuation/nesting,
* 32 XML/wiki tag-name,
* 64 indirect bit-history continuation.

The all-feature default text mask is 123 (`1+2+8+16+32+64`).  The full default
feature word is therefore `0x5f7f`, stored as bytes `7f 5f` (bit 14 is the
p33-diet2 memory geometry; `--no-diet2` produces the original `0x1f7f`
composition bit-exactly).  For example, a first-byte header begins:

```text
50 49 50 52 02 02 7f 5f
 P  I  P  R  v2 c2  flags-le
```

Raw mode (`--raw`) omits the 16-byte header and is a debugging/ABI mode only.

## 2. CLI feature controls

The default is the full composition.  Feature controls are composable:

```text
--legacy          start from the exact final-merge model/container
--no-zoo32        disable order-32
--match / --no-match
--align / --no-align        (both align4 and align16)
--sse / --no-sse
--textmask N / --no-text
--confskip 64|128 / --no-confskip
```

Later flags override earlier flags for independent features.  Thus:

* `pipr c --legacy input out.pz` is the exact final-merge format and model;
* `pipr c --legacy --match input out.pz` is match-only over the final-merge base;
* `pipr c --no-sse input out.pz` is the full grand composition minus SSE.

## 3. Mixer input layout

The unified integer logistic mixer has 32 inputs.  The low layout deliberately
preserves p25, including `EXTERNAL=15` for the neural FFI hook:

| slot | expert |
|---:|---|
| 0 | exact4 |
| 1 | exact8 |
| 2 | exact16 |
| 3 | sparse2 |
| 4 | sparse4 |
| 5 | sparse8 |
| 6 | sparse16 |
| 7 | byte backoff |
| 8 | sparse32 quantized-strength |
| 9 | match copy |
| 10 | align4 |
| 11 | align16 |
| 12 | match repeat |
| 13 | match-aligned repeat |
| 14 | match far |
| 15 | external expert (reserved ABI slot) |
| 16 | positional bit mod 4 |
| 17 | positional bit mod 16 |
| 18 | short/order-4 match copy |
| 19 | order-2 positional bit mod 4 |
| 20 | order-2 positional bit mod 16 |
| 21 | mid/order-6 match copy |
| 22 | text current-token continuation |
| 23 | text previous-token continuation |
| 24 | text previous-token bigram |
| 25 | text current×previous token |
| 26 | text nesting/punctuation |
| 27 | text XML/wiki tag |
| 28 | text indirect bit-history (binary expert input) |
| 29..31 | reserved, exactly zero |

Text byte-continuation experts are sleeping byte-mass experts.  The indirect
expert is a true per-bit binary expert: its quantized q12 prediction is mapped
through the same stretch table and injected directly into mixer input 28; it
does not pass through a fake byte-interval mass.

## 4. Composition-order decisions

For each bit:

1. byte/match/text/positional experts are evaluated causally;
2. the integer logistic mixer combines their stretched logit inputs;
3. if enabled, bit-node SSE calibrates the integer mixer output;
4. the arithmetic coder uses the calibrated probability;
5. mixer and SSE training replay the revealed bit.

Confidence skipping uses the **raw integer-mixer probability before weight
update**, not the SSE-calibrated probability.  This is an explicit grand-v2
format decision.  If every bit of a byte was confidently correct, only the
memory-diet sparse count/table updates are skipped for that byte.  The dense
order-1/order-2 counts, zero-order statistics, rolling hashes/history, position,
match experts, positional experts, text experts, SSE state, and indirect bit
state all continue to update.  This is the conservative composition rule: it
preserves the p19 memory-diet mechanism without dropping state needed by the
newer causal experts.

The match substrate is strictly causal.  Encoder-only path caching may use the
plaintext byte solely as a scheduling hint to gather the same continuation
masses in fewer table scans; it cannot read future bytes or choose a different
model.

## 5. Backward compatibility and non-goals

### Exactly compatible

* **final-merge** v1/codec1 streams decode exactly.  `--legacy` re-encodes the
  canonical Lean first-MiB stream byte-for-byte.
* **p19 pure confidence-skip** compatibility headers are accepted:
  * v1/codec1 byte7=7 means variant 7 / M128;
  * v1/codec1 byte7=35 means variant 35 / M64.
* **p21 experimental SSE** v1/codec2 streams are accepted as SSE-only streams.
* **p25** v2/codec2 streams with byte7=0 are valid grand-v2 feature-word
  streams because grand-v2 intentionally preserves p25's low flag bits.

### Payload equivalence but different canonical headers

When the same feature set is selected through the grand CLI, the arithmetic
payload is byte-identical for isolated p19 and p21 features even though the
canonical output header is v2/codec2 rather than the old experimental header.

### Deliberately rejected

p26's pre-integration v1/codec1 packed text-mask files are rejected.  That
experimental format put text experts in low mixer slots 9..14, conflicting with
the canonical p25 match/alignment layout.  Decoding it as a final-merge stream
would be wrong, so grand-v2 fails explicitly with an explanatory error.

No pruning variant from p19 is integrated.  Exact16/sparse4 pruning was
corpus-type-dependent, and lazy mixer training, absolute-weight sleeping,
insertion-order scan caps, and exact8/sparse8/sparse32qs pruning were documented
dead ends.

## 6. Bit-exactness evidence

Canonical Lean first-1MiB input: `/tmp/nzip/data/ns_corpus.bin` first 1,048,576 bytes.

| oracle / configuration | compressed bytes | SHA-256 / result |
|---|---:|---|
| final-merge legacy oracle | 135,541 | `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700` |
| grand `--legacy`, before and after speed integration | 135,541 | **same hash exactly** |
| p25 match+align reference | 128,851 | full container `cmp` equal to grand `--legacy --match --align` |
| p21 SSE reference | 133,032 | arithmetic payload `cmp` equal; p21 stream decodes exactly |
| p19 variant7/M128 reference | 135,327 | arithmetic payload `cmp` equal; p19 stream decodes exactly |
| p19 variant35/M64 reference | 135,164 | arithmetic payload `cmp` equal; p19 stream decodes exactly |
| full grand default | 122,736 | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` |

The full grand hash was identical before and after the p17/p18 speed
integration.  Two independent cross-process grand encodes of Lean 1MiB were
byte-identical.  Two independent cross-process grand encodes of enwik8 first
1MiB were also byte-identical, hash:

```text
fc64898b63313ee627fc39f84e96d5e8894fa2f553ee2226f094068c15e1f7f6
```

`cargo test --release` passes all 14 tests.

## 7. Roundtrip validation

All listed streams were decoded with a separate decoder process and compared
with `cmp` against the original input.  The validation matrix passed in full.

Edge cases:

* empty input,
* one byte,
* short repeated text,
* 4 KiB zeros,
* 4 KiB byte ramp,
* 64 KiB deterministic pseudorandom data,
* 128 KiB repetitive data.

First-1MiB corpus roundtrips, all with the default full composition:

| input | compressed bytes |
|---|---:|
| enwik8 first 1MiB | 246,023 |
| silesia/dickens first 1MiB | 245,611 |
| silesia/ooffice first 1MiB | 452,770 |
| silesia/osdb first 1MiB | 284,698 |
| silesia/reymont first 1MiB | 168,931 |
| silesia/x-ray first 1MiB | 454,247 |

Lean 10MiB also roundtripped exactly:

* compressed size: **945,145 bytes**,
* container SHA-256: `9bec7dde9aee683a382c8fe5e349a5e95cde23007310bb03824a127d6ae07246`.

## 8. Lean feature ablations, first 1MiB

All configurations below roundtripped exactly.  “Delta” is relative to the
full default composition's 122,736 bytes; positive means removing the feature
hurts compression.

| configuration | bytes | delta when removed/disabled |
|---|---:|---:|
| full default | 122,736 | — |
| no SSE | 124,362 | +1,626 |
| no text | 126,597 | +3,861 |
| no match substrate | 126,425 | +3,689 |
| no align4/align16 | 123,146 | +410 |
| no confidence skipping | 123,174 | +438 |
| confidence skipping M128 instead of default M64 | 122,688 | −48 vs default |
| legacy+match only | 130,308 | — |
| legacy+alignment only | 134,022 | — |
| final-merge legacy | 135,541 | — |

These numbers measure interactions in the actual composition, not merely the
isolated branch deltas.  In particular, confidence skipping remains slightly
helpful even though it does not skip match/text/SSE state updates; M128 is only
marginally smaller than M64 on this input, so conservative M64 remains the
default.

## 9. Headline comparison with xz -9e

Lean corpus prefix, default full grand composition:

| input | grand-v2 bytes | grand bpb | xz -9e bytes | xz bpb | grand improvement |
|---|---:|---:|---:|---:|---:|
| first 1MiB | **122,736** | **0.9364** | 155,720 | 1.1880 | 32,984 bytes / 21.18% smaller than xz |
| first 10MiB | **945,145** | **0.7211** | 1,184,588 | 0.9038 | 239,443 bytes / 20.21% smaller than xz |

The 10MiB encode/decode roundtrip was exact.  On the heavily loaded shared
swarm machine, the 10MiB grand encode measured about 74.6 wall seconds (62.9
user CPU seconds) and decode about 64.5 wall seconds (61.8 user CPU seconds).
These timings are workload evidence, not a clean machine benchmark.

## 10. Speed integration

Integrated bit-exactly:

* p18 specialized binary arithmetic algebra (no decode division/bisection),
* p18 batched MSB-first bit packing and u64 decode input window,
* p18 large-block output writes / no payload container copy,
* p17 sparse-table allocation reuse and order-32 probe acceleration,
* p17 shared order-4 interval scan,
* p17 encoder-only continuation-path scan caching,
* p17 release-path invariant demotion where bit-exactness is proved.

The p17 dead-lane elimination was **not** copied.  It was valid only because
slots 9..14 were structurally zero in the old 16-input fixeddirect layout;
those slots are live match/alignment inputs in grand-v2.

The speed changes were accepted only after both of these hashes remained exact:

* legacy Lean 1MiB: `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700`,
* grand Lean 1MiB: `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f`.

## 11. Remaining limitations

* This is still a research codec: the fully composed model is slow and uses
  substantially more memory than the original memory-diet-only model because
  match, alignment, and text tables are active by default.
* No GPU/neural expert is part of the canonical default; slot 15 is preserved
  as the external ABI hook.
* The p26 experimental container namespace is intentionally unsupported.
* Pruning and other p19 dead ends are intentionally unsupported.
* Cross-input feature interactions are validated empirically here, but the
  ablation table is not a proof of universal additivity.
