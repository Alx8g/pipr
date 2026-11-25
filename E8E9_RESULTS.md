# p79 E8E9 x86 branch preprocessing

> **grand-v11 integration note:** this is the historical v9-era passenger report.
> Its branch-local byte10 `0x40` allocation collided with the canonical grand-v10
> numeric-umbrella bit.  In the integrated grand-v11 registry, byte10 `0x40`
> remains numeric and E8E9 preprocessing selection is instead chained byte16
> bit `0x04`.  The transform, selection logic, mutual exclusion with PP41, and
> measurements described below are unchanged; only the final wire allocation
> differs.  See `GRAND_V11.md` and the central registry comment in
> `rustmixer/src/main.rs` for the canonical allocation.


Branch: `p79-e8e9`  
Base: canonical `grand-v9` (`5199d07`, “Integrate grand-v9 PP41 preprocessing”)

Mission result: **the kill gate is passed**.  E8E9 is not dead like WRT on the measured x86 executable domain.  On the genuine x86 Silesia `ooffice` first-1MiB prefix, the modern grand-v9 model compresses the E8E9-transformed candidate to **371,394 payload bytes versus 423,719 raw payload bytes**, a **-52,325 byte (-12.35%)** improvement, and the integrated encoder correctly selects it.  On the non-x86/false-positive binary controls the transform is measurably harmful, but exhaustive try-both selection keeps the emitted streams regression-free.

## Exact transform implemented

`rustmixer/src/e8e9.rs` implements only the canonical x86 `E8`/`E9` rel32 transform.  It deliberately does **not** implement the wider paq8px filter (`0F 8x`, conditional-jump handling, xor-176, 64KiB block framing, or high-byte validity filtering).  The wire transform is length-preserving and has no metadata or bundle:

```text
i = 0
while i + 5 <= len:
    if byte[i] is 0xE8 or 0xE9:
        x = little-endian u32 at bytes i+1..i+5
        endpoint = (i + 5) modulo 2^32
        forward: x = (x + endpoint) modulo 2^32
        inverse: x = (x - endpoint) modulo 2^32
        write x little-endian at i+1..i+5
        i += 5
    else:
        i += 1
```

The skip-5 scan is part of the format.  It makes forward and inverse visit exactly the same candidate positions even when a displacement contains `E8`/`E9` bytes; overlapping would-be opcodes are consumed as displacement bytes.  Candidates ending exactly at EOF are transformed; incomplete tails are literal.  Wrapping-u32 arithmetic is intentional.  The same code is exposed through the diagnostic `e8e9_transform` binary and through a streaming `StreamTransform` used by the integrated encoder/decoder.

## Container integration

The central byte10 registry now allocates:

```text
0x01 confrows-ppmd       existing grand-v8 model bit
0x02 sparsematch         existing grand-v8 model bit
0x04 record              existing grand-v8 model bit
0x08 PP41 preprocessing  existing grand-v9 selection bit
0x10/0x20 unallocated    rejected
0x40 E8E9 preprocessing  new selection bit
0x80 future escape       reserved/rejected
```

PP41 and E8E9 are independent candidates, not chained transforms.  Both selection bits set together is invalid and decode rejects it as `conflicting byte10 preprocessing selection bits PP41 and E8E9`.

Length-field semantics are explicit:

* neither bit: bytes 11..15 are plaintext length;
* PP41 bit: bytes 11..15 are arithmetic-decoded PP41 bundle length;
* E8E9 bit: bytes 11..15 are plaintext length because E8E9 is length-preserving.

The encoder now compresses three complete candidates: raw, PP41, and E8E9.  It emits the strictly smallest arithmetic payload.  Tie preference is raw, then PP41, then E8E9.  Since the raw candidate is always measured, selection remains compressed-size regression-free.  `--no-preproc` remains the exact grand-v8 compatibility path.

## Validation

### Unit/integration tests

Final `cargo test --release` result:

* 48/48 library tests passed;
* 14/14 main/header tests passed;
* all doc/bin test targets passed;
* only pre-existing warning: unused `mode` field in `crown2_experts.rs`.

The E8E9 tests cover empty/short input, exact-end and incomplete-tail boundaries, x86 next-instruction positioning, wrapping arithmetic, overlapping/opcodes-inside-displacement scan behavior, writer/reference equality, deterministic opcode-biased adversarial streams, streaming/batch equality, byte10 roundtrip, unknown-bit rejection, and PP41/E8E9 mutual exclusion.

### Adversarial harnesses

`bench/e8e9_adversarial.py` final result:

```text
E8E9_ADVERSARIAL_OK cases=10 forced=10 determinism=true
```

It roundtripped natural/default encodes for exact-end, incomplete-tail, overlapping, wrapping, opcode-biased random, all-bytes, ASCII, and x86-call fixtures; forced inverse selection for all ten fixtures including empty input; repeat-encode determinism; and rejection of a header with both PP41 and E8E9 bits.  In the three-way selection fixture, `ascii_repetitive` selected PP41 (`0x0b`) while dense `x86_calls` selected E8E9 (`0x43`).

The existing PP41 adversarial harness was rerun unchanged as a regression check:

```text
PP41_ADVERSARIAL_OK cases=8 forced=8 determinism=true
```

### Canonical anchors, byte-exact

All three canonical inputs were re-encoded with the integrated three-candidate encoder, decoded, and `cmp`-verified byte-exact.  The compressed outputs are exactly the canonical grand-v9 artifacts:

| input | expected selection | observed selection | compressed bytes | sha256 | encode/decode s |
|---|---|---|---:|---|---:|
| lean1M | raw | raw (`0x03`) | 113,209 | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` | 43.2/16.6 |
| lean10M | PP41 | PP41 (`0x0b`) | 840,306 | `18ec6389b3d1386f5c9d473105b3f0d0863091afc9c4a47043d9bd979bf83ecb` | 535.9/201.1 |
| enwik1M | raw | raw (`0x03`) | 232,031 | `b1c4eb7a0c703da4ab68a40bc065a099ffc5e0f021b09a317211c8171df18e71` | 56.8/22.3 |

Candidate details are important here: lean1M and lean10M contain zero first-pass `E8/E9` scan hits, so their E8E9-transformed streams are byte-identical to raw and therefore compress to the same payload size; strict tie preference still emits raw/PP41 exactly as canonical.  enwik1M has 44 incidental hits and its E8E9 candidate was 408 bytes worse than raw, so raw was correctly selected.  The timings are from the heavily loaded host and include the cost of compressing all three candidates; they are not optimized isolated benchmarks.

## Corpus measurements

Silesia inputs are first-1MiB prefixes of the canonical Silesia files.  Every row is one real integrated encode plus decode and byte comparison; raw/PP41/E8E9 values are the measured arithmetic payload sizes printed by the encoder.  `compressed container` adds the 16-byte header.  Encode/decode times are internal seconds on the loaded machine.

| input | scan hits | raw payload | PP41 bundle | PP41 payload | E8E9 payload | E8E9 delta vs raw | selected | byte10 | container | enc/dec s | cmp |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| `ooffice.1m` | 33,870 | 423,719 | 1,299,309 | 435,305 | 371,394 | **-52,325 (-12.35%)** | `e8e9` | `0x43` | **371,410** | 65.7/21.3 | yes |
| `generated_calls` | 30,675 | 34,932 | 1,168,690 | 50,098 | 34,674 | **-258 (-0.74%)** | `e8e9` | `0x43` | **34,690** | 48.0/15.1 | yes |
| `mr.1m` | 973 | 212,604 | 1,983,790 | 216,370 | 215,227 | +2,623 (+1.23%) | `raw-selected` | `0x03` | 212,620 | 88.4/23.1 | yes |
| `x-ray.1m` | 2,618 | 453,284 | 1,623,768 | 453,908 | 459,896 | +6,612 (+1.46%) | `raw-selected` | `0x03` | 453,300 | 97.1/29.3 | yes |
| `osdb.1m` | 582 | 262,324 | 1,195,391 | 266,404 | 263,730 | +1,406 (+0.54%) | `raw-selected` | `0x03` | 262,340 | 77.9/38.3 | yes |
| `sao.1m` | 4,351 | 635,929 | 1,198,645 | 657,068 | 641,081 | +5,152 (+0.81%) | `raw-selected` | `0x03` | 635,945 | 113.6/40.7 | yes |
| `dickens.1m` | 0 | 233,624 | 1,066,416 | 233,762 | 233,624 | 0 | `raw-selected` | `0x03` | 233,640 | 69.5/26.5 | yes |
| `nci.1m` | 0 | 47,253 | 1,036,051 | 48,584 | 47,253 | 0 | `raw-selected` | `0x03` | 47,269 | 37.9/13.1 | yes |

`generated_calls` is a locally constructed valid x86_64 Mach-O executable (899,368 bytes, sha256 `681f4eb0a0c2a9247a9f74671e728174e3e79f65935282a1feba414373537f94`) containing thousands of direct x86 calls.  It is supplementary controlled evidence, not a substitute for a real executable: its source layout is highly repetitive, so even the raw model compresses it extremely well and the marginal E8E9 win is small.  The decisive realistic-binary evidence is `ooffice.1m`, a PE32 Intel 80386 executable prefix.

Input-prefix hashes for the Silesia rows are:

```text
dickens.1m  afd479dd0e0339643530bf4ee3d10423265c515a06e7994bbe26ccba39aea9ab
mr.1m       470f6baf5a1e97e0003e84ab6bebfa9ca680145630504b09c22d8653de91a4ac
nci.1m      3d234780bf0ef1a8f13459589904c5f6b0abe8da8c3e2119f20201c6bea6010d
ooffice.1m  1ed1cfc6b104bb390188e22082608ac8a79b59e367cdbb82796d99b980a9e2bd
osdb.1m     79c5f0f50af5dbb61368cfb91f735545ccc4de12062f6b62cf7f2bcd4290ef14
sao.1m      ac3e75948e2d88287758dd1e22bbe3ba45d92595b393202e300374a45559bc26
x-ray.1m    7d21ad3a7773607c966985ba5abc0919081a8237d76123af1b7a909bbadcc67f
```

## Why selection behaves this way

The scan-hit count alone is not enough; what matters is whether converting relative displacements to endpoint-relative pseudo-absolute values increases repeated structure.  For `ooffice.1m`:

* 33,870 scan hits (31,882 `E8`, 1,988 `E9`);
* original rel32 values: 31,060 unique; only 4,101 hit positions use a repeated rel32 value;
* transformed values: 7,367 unique; 29,111 hit positions use a repeated transformed value;
* top transformed values occur 1,038, 959, and 677 times.

That is exactly the intended executable-code mechanism: many calls/jumps share targets, but their raw relative displacements depend on call site.  Endpoint conversion makes target-shared values repeat, exposing them to the copy/match and context substrate.

For the false-positive binary controls the opposite happens.  In `mr`, `x-ray`, `osdb`, and `sao`, incidental `E8/E9` bytes are not a coherent x86 branch stream.  The few original rel32 repetitions are destroyed and every transformed value in those files was unique in the scan statistic, so the transformed candidate is worse by +0.54% to +1.46%.  Try-both selection emits raw, so none of those regressions reaches the output.  `dickens` and `nci` have zero scan hits in the first MiB; E8E9 is byte-identity there and exactly ties raw.

`mozilla` and `samba` were inspected but not used as x86 proof: their embedded executable-looking tar members in the first MiB are Alpha COFF objects, not x86.  They are therefore irrelevant to the x86 kill gate.

## Erosion against the model stack

To separate transform value from the modern feature stack, raw and externally E8E9-transformed inputs were compressed with the actual grand-v2 control binary in legacy mode and in grand-v2 copy-substrate mode.  Payload deltas are E8E9 minus raw; negative is a transform win.

| input | legacy delta | grand-v2 delta | integrated grand-v9/E8E9 delta |
|---|---:|---:|---:|
| `ooffice.1m` | **-67,434** | **-55,962** | **-52,325** |
| `x-ray.1m` | +13,826 | +7,097 | +6,612 |

This is real erosion but not death.  On `ooffice`, moving from the legacy model to the grand-v2 copy substrate removes 11,472 bytes of transform benefit, and moving onward to the modern grand-v9 model removes another 3,637 bytes.  In total about 22.4% of the legacy transform benefit has been internalized/eroded by the modern model stack.  Nevertheless **77.6% of the original benefit remains**: -52,325 bytes at 1 MiB.  The copy substrate does not already internalize enough relative-offset structure to make the transform redundant on real x86 code.

The `x-ray` rows are the negative control.  The transform is consistently harmful there in every substrate generation, but less harmful in the modern stack; regardless, selection rejects it, so the emitted x-ray stream remains exactly raw-sized.

## Costs and limitations

* Encode cost is now three full arithmetic candidates.  This is the price of compressed-size regression freedom; preprocessing selection is not free in wall time.
* On zero-hit inputs the E8E9 candidate is mathematically byte-identical to raw but is still compressed.  A future implementation optimization could deduplicate that candidate after proving identity, without changing the wire format; that optimization was not added in this branch.
* PP41 still constructs a whole-file bundle in memory and writes it to temporary storage.  E8E9 itself streams with bounded state, but its transformed input and compressed candidate are temporary files during encode.
* The transform is not a semantic x86 parser and does not distinguish true instructions from data.  False-positive `E8/E9` bytes can make non-code binary data worse; exhaustive selection is the safety mechanism.
* No high-byte validity filter, `0F 8x` support, xor-176, block framing, or executable-section knowledge is used.  Those are possible future ablations, not part of this wire transform.
* PP41 and E8E9 are not chained.  A combined candidate might be explored separately, but this branch keeps the registry simple and makes the bits mutually exclusive.
* Like the rest of pipr, the format is bit-exact but not cryptographic corruption detection; corrupted payloads may decode to incorrect bytes rather than fail authentication.

## Conclusion

E8E9 survives erosion and clears the mission kill gate.  It is a large, domain-selective win on genuine x86 code (-52,325 bytes / -12.35% on `ooffice.1m` under the modern model), while the exhaustive three-candidate selector preserves exact canonical output on lean/enwik anchors and rejects harmful false-positive transforms on `mr`, `x-ray`, `osdb`, and `sao`.  This is not a universal binary compressor improvement; it is a successful self-describing executable-domain specialist layer.

Reproducibility helpers committed with this branch:

* `bench/e8e9_adversarial.py` — hostile correctness/selection harness;
* `bench/e8e9_binary_bench.py` — sequential integrated three-candidate measurement harness;
* `bench/e8e9_erosion_probe.py` — legacy/grand-v2 substrate erosion probe using the actual grand-v2 control binary;
* `rustmixer/src/bin/e8e9_transform.rs` — standalone forward/inverse transform utility.
