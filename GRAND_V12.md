# grand-v12 integration record

`grand-v12` rebases four validated passenger waves onto canonical grand-v11:

1. LINECAP (`LINEMODEL` + `CAPSTATE`),
2. GAPXWORD (`GAPJOINT` + `XWORD`),
3. XMLTYPE (`XMLATTR2` + `TYPESTREAM2`),
4. SPECIALON (`RECORD` and `NUMERIC` always on), plus RAWSTORE container robustness.

EXEMODEL was deliberately held out.  Its strongest evidence is concentrated on
x86 executables and overlaps the E8E9 ownership question; it is a grand-v13
research item rather than a hidden part of this wire format.

## Wire format

The fixed header remains the grand-v11 16-byte version-5 registry header.  The
chained byte physically follows that header whenever byte10 bit `0x80` is set.
There is no recursively chained byte17 in v12; byte16 bit `0x80` remains
reserved and is rejected.

Final byte16 allocation:

| bit | meaning |
|---|---|
| `0x01` | substitution-shadow copy refinement |
| `0x02` | DMC copy-conflict gate |
| `0x04` | E8E9 container selection metadata |
| `0x08` | LINECAP umbrella (`LINEMODEL` and `CAPSTATE`) |
| `0x10` | GAPXWORD umbrella (`GAPJOINT` and `XWORD`) |
| `0x20` | XMLTYPE umbrella (`XMLATTR2` and `TYPESTREAM2`) |
| `0x40` | STORE container selection metadata |
| `0x80` | reserved for a future chained byte; rejected in v12 |

Canonical compressed-model byte16 is `0x3b`.  If the E8E9 candidate is
selected it becomes `0x3f`; if STORE is selected it becomes `0x7b`.  E8E9 and
STORE are mutually exclusive.  Feature-identity bits are family-atomic at the
container-registry level: the sleeping expert implementation is the complete
family definition, so partial family bits are not encoded as separate wire
bits.  CLI subfeature flags remain exact ablation controls.

## Mixer lane map

The final mixer has 96 inputs.  Pairwise lane parity is preserved by moving
each new passenger as a complete aligned block.  Zero-valued inputs have exact
zero integer mixer contribution and exact zero training delta; every newly
added slot is explicitly zero-initialized in both direct and companion weight
initialization.  Consequently a disabled passenger is bit-invisible, not merely
small.

| lanes | owner |
|---|---|
| 0..43 | canonical memory-diet/copy/CM2 interval inputs and firebreak |
| 44..47 | record/sparsematch |
| 48..51 | DMC forest |
| 52..67 | numeric ResidualMap evidence pairs |
| 68..71 | substitution-shadow refinement |
| 72..77 | LINEMODEL line/column/above/XML-indent/prevhash experts |
| 78 | CAPSTATE indirect lexical-capitalization lane |
| 79 | LINECAP zero-pairing pad |
| 80..82 | GAPJOINT-lite byte-continuation experts |
| 83 | GAPJOINT zero-pairing pad |
| 84..86 | XWORD link/heading/emphasis byte-continuation experts |
| 87 | XWORD zero-pairing pad |
| 88..91 | XMLATTR2 state/attribute/parent/content direct experts |
| 92..95 | TYPESTREAM2 stem/type-sequence/sentence/paragraph direct experts |

The passenger branches used overlapping branch-local lane layouts.  The v12
layout is a deliberate whole-block remap, not the accidental union of those
layouts: p84 occupied 68..75, p88 and p97 both occupied 76..83.  The final
+4/+12 shifts preserve pair parity after the existing subshadow block.

GAPXWORD is byte-interval evidence, unlike the direct per-bit LINECAP/XMLTYPE
lanes.  The speedmerge interval-mass array therefore extends through lane 87.
Slots 44..79 remain statically zero in that array; this is a conservative speed
cost, not a modeling difference.  XMLTYPE lanes 88..95 do not need interval
mass and are outside the array.

## Defaults and exact reproduction

grand-v12 turns these canonical defaults on:

* `record=true`
* `numeric_lms=true` and `numeric_hand=true`
* `linemodel=true` and `capstate=true`
* `gapjoint=true` and `xword=true`
* `xmlattr_mask=XMLATTR2_ALL` and `typestream_mask=TYPESTREAM2_ALL`
* STORE as a strict try-all fallback candidate

The exact v11 reproduction command is:

```sh
pipr c --no-record --no-numeric --no-linecap --no-gapxword --no-xmltype input output
```

For exact v10 reproduction add the v11 controls:

```sh
pipr c --no-record --no-numeric --no-linecap --no-gapxword --no-xmltype \
  --no-subshadow --no-dmcgate --no-e8e9 input output
```

Measured reproduction evidence:

| target | expected | measured | sha256 | result |
|---|---:|---:|---|---|
| lean1m exact v11 | 112,351 | **112,351** | `eef29730e359085860192d1118dbeb0bb3cdc699aa45d6889ca13c33cea5b46c` | exact, cmp-verified |
| lean1m exact v10 | 112,578 | **112,578** | `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` | exact |

## RAWSTORE semantics

STORE is not compression and is not allowed to hide a model regression.  The
encoder evaluates the raw arithmetic candidate and eligible preprocessing
candidates first.  It selects STORE only if the literal plaintext container is
strictly smaller than every compressed candidate.  Ties never select STORE.
The emitted STORE payload is exactly the input bytes; the 40-bit header length
is the original length, so decode is a bounded copy with truncation detection.

A 64 KiB `/dev/urandom` smoke input selected `preproc=store`, emitted exactly
65,536+17=65,553 bytes, and decoded byte-exactly.  The one-byte chained
metadata cost is included in that total.  This validates the regression-bound
mechanism; it is not a claim that STORE speeds up compression, because candidate
evaluation still occurs before selection.

## In-composition measurements

Measurement definitions:

* `v11ref`: exact v11 reproduction flags above.
* `none`: v12 SPECIALON only, all three text families off.
* `L`, `G`, `X`: LINECAP, GAPXWORD, XMLTYPE alone on top of `none`.
* `LG`, `LX`, `GX`, `LGX`: pair/triple compositions.
* All rows use canonical preprocessing selection.  All listed 1m rows selected
  raw rather than PP41/E8E9/STORE.

### lean1m matrix

| config | bytes | delta vs `none` |
|---|---:|---:|
| v11ref | 112,351 | +18 |
| none | 112,333 | 0 |
| L | 111,725 | -608 |
| G | 112,124 | -209 |
| X | 112,258 | -75 |
| LG | 111,564 | -769 |
| LX | 111,664 | -669 |
| GX | 112,059 | -274 |
| LGX (canonical) | **111,512** | **-821** |

Individual text-family savings sum to 892 B; the full triple saves 821 B, so
total overlap/erosion is 71 B.  Pairwise observed erosion is small: LG 48 B,
LX 14 B, GX 10 B.  SPECIALON itself improves lean1m by 18 B in this final
composition.  Canonical v12 improves on exact v11 lean1m by **839 B**,
comfortably above the 150 B kill gate.

### enwik1m matrix

| config | bytes | delta vs `none` |
|---|---:|---:|
| v11ref | 230,979 | +164 |
| none | 230,815 | +0 |
| L | 229,958 | -857 |
| G | 229,136 | -1,679 |
| X | 230,343 | -472 |
| LG | 228,622 | -2,193 |
| LX | 229,571 | -1,244 |
| GX | 228,696 | -2,119 |
| LGX | 228,209 | -2,606 |

Canonical v12 improves on exact v11 enwik1m by **2,770 B**. Individual text-family savings sum to 3,008 B; the full triple saves 2,606 B, for total erosion of 402 B. Pairwise erosion: LG 343 B, LX 85 B, GX 32 B.

## Generality and specialist probes

Canonical probe encodes were launched under `/tmp/p101-work/probes/` at the checkpoint; published v11 anchors are in `GRAND_V11.md`. The random-input STORE mechanism itself was validated byte-exactly at 64 KiB with exact +17 B container size.

## Scale validation

Full canonical lean10m encode completed at **829,624 B** (sha256 `6726a7a0190c8aa72f2cbbda6e38416fad84379f8e6295a4a26de734e309da08`), **-4,879 B** versus canonical v11 834,503 B. Decode/cmp validation was still running at the checkpoint; the artifact chain is `/tmp/p101-work/lean10m/status`.

## Kill-gate decision

Canonical v12 survives the ratio kill gate on completed evidence: lean1m improves by 839 B (>150 B), enwik1m improves by 2,770 B and cmp-verifies, lean10m encoding is scale-positive at -4,879 B, exact v11/v10 feature-off reproduction is bit-exact, and STORE is bounded/cmp-verified. Final probe-table and lean10m decode rows should be copied from the running artifacts before release sign-off.

## Validation commands and artifacts

The release binary is `rustmixer/target/release/pipr` in this workspace.
Artifacts and logs are under `/tmp/p101-work/`:

* `matrix/results.tsv` — lean/enwik passenger matrix;
* `probes/results.tsv` — silesia/numeric/random probes;
* `lean10m/status` — full-scale encode/decode/cmp chain;
* `cargo-test.log`, `test-final.log`, `fmt-final.log` — validation logs;
* `storetest/` — random-input STORE smoke test.

`cargo test --release`, `cargo fmt --check`, and `git diff --check` are clean
on the integrated tree.

## Honest limitations

* STORE selection is container-size exactness/robustness, not an encoder speed
  optimization: the compressed candidates are still evaluated first.
* The interval-mass speedmerge fast path is conservative in v12 because the
  remapped GAPXWORD byte experts live above the legacy interval-input block.
  Dead direct-input lanes in 44..79 are still scanned/divided.  This does not
  change the bitstream; a sparse interval-lane representation is future work.
* XMLTYPE is the validated lite form, not a complete paq8px XML tag-cache or
  Porter-style morphology clone.
* EXEMODEL remains outside v12 because its ownership interacts with E8E9.  The
  correct v13 question is whether x86 executable state should feed the mixer,
  the transform selector, or both without double-counting evidence.
