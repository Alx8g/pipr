# grand-v15 integration and sign-off

**Status: signed off.**

grand-v15 integrates the validated grand-v14 substrate with three measured
structured-domain passenger families:

* **OSDBROW+OSDB2**, ported from `p158-osdb2` commit `a554c28` (itself the
  measured extension of `p143-osdbrow`): ten sleeping MyISAM dynamic-row/schema
  lanes, including the two coherent byte-histogram STRBYTE/NUMTEXT lanes;
* **SAOSPEC**, ported from `p150-saospec` commit `cf16264`: four strict
  fixed-28-record semantic evidence pairs for sao RA/DEC high-boundary,
  carry-corrected vertical-linear, and proper-motion float byte structure;
* **ZIPSTRUCT**, ported from `p149-zipstruct` commit `0d18716`: eight sleeping
  zip/jar local-container structural lanes for fixed headers, filenames,
  extra fields, and early payload phase.

The integration is manual/central rather than a cherry-pick of branch-local
wire assignments.  All three passengers were siblings on the p134 line and
collidingly claimed byte17 `0x40` plus overlapping slots around 116..125.
No pre-v15 lane index is moved; the passenger blocks are appended centrally.

## Mixer lanes

`MIXER_INPUTS` is **160**:

| lanes | family |
|---|---|
| 0..95 | inherited grand-v12 base lanes |
| 96..99 | SYNSKEL |
| 100..103 | BALANCE |
| 104..107 | UTF8 |
| 108..115 | U16RES low/high linear and repetition residual evidence |
| 116..123 | XRAY2D raster GAP residual evidence |
| 124..129 | NUMCOL replication, vertical-progression and carry evidence |
| 130..133 | DOMAINKEY frame, distance, bigram and scope evidence |
| 134..143 | OSDBROW+OSDB2 MyISAM frame/schema/string/numeric-text evidence |
| 144..151 | SAOSPEC BNDREP/BNDCARRY/PMLOW/PMHIGH evidence pairs |
| 152..159 | ZIPSTRUCT fixed-header/name/vertical/extra-payload evidence |

Every new block starts on an even lane index, preserving pair parity in the
packed mixer.  All 26 new primary-mixer lanes are zero-initialized.  Companion
crown2 initialization intentionally preserves the measured passenger-branch
asymmetry: SAOSPEC's eight lanes are also zero-initialized in companion mixers,
while OSDBROW and ZIPSTRUCT lanes retain default companion initialization.
That asymmetry is compatibility with the measured evidence, not an accidental
integration divergence.  Disabled or sleeping families provide exact zero
inputs and therefore neither mix nor train.

## Central wire registry

The version-5 fixed header remains 16 bytes.  Byte16 remains:

`0x01 SUBSHADOW | 0x02 DMCGATE | 0x04 E8E9 | 0x08 LINECAP |
0x10 GAPXWORD | 0x20 XMLTYPE | 0x40 STORE | 0x80 byte17-present`.

Byte17 remains the v14 registry:

| bit | meaning |
|---|---|
| `0x01` | SYNSKEL canonical mode 3 |
| `0x02` | BALANCE full mask 15 |
| `0x04` | UTF8 full mask 15 |
| `0x08` | SSE q4 heterogeneous widths 12/14/12 |
| `0x10` | SSE q4 uniform widths 15/15/15 |
| `0x20` | U16RES |
| `0x40` | XRAY2D |
| `0x80` | byte18-present chain marker |

Byte18 is extended in place rather than chaining byte19:

| bit | meaning |
|---|---|
| `0x01` | NUMCOL canonical mask 15 |
| `0x02` | DOMAINKEY canonical mask 15 |
| `0x04` | stride-4 RMSProp denominator refresh |
| `0x08` | OSDBROW canonical mask `0x3ff` |
| `0x10` | SAOSPEC canonical mask 15 |
| `0x20` | ZIPSTRUCT canonical mask 15 |
| `0x80` | reserved future byte19 marker; rejected by this decoder |

All other byte18 bits are reserved zero and rejected.  Canonical raw-selected
v15 streams carry byte16 `0xbb`, byte17 `0xf7`, byte18 `0x3f`; E8E9 selection
changes byte16 to `0xbf` exactly as before.  Because byte18 already existed in
v14, v15 adds **zero** metadata bytes relative to v14.  Feature-off streams use
byte18 `0x07` and are byte-identical to v14, as measured below.

## CLI and compatibility controls

Canonical defaults enable all v14 features plus OSDBROW mask `0x3ff`, SAOSPEC
mask 15, and ZIPSTRUCT mask 15.  Controls include:

* `--no-osdbrow` / `--osdbrow`; `--osdbrow-lanes N` is raw-research-only
  except canonical `0x3ff`;
* `--no-saospec` / `--saospec`; partial `--saospecmask N` is raw-only;
* `--no-zipstruct` / `--zipstruct`; partial `--zipstructmask N` is raw-only.

Exact v14 reproduction uses:

```text
--no-osdbrow --no-saospec --no-zipstruct
```

SAOSPEC deliberately reuses the canonical record detector/ring; containers
with the SAOSPEC bit therefore require the byte10 record feature.  Partial
passenger masks remain useful raw research ablations but are not valid
self-describing canonical containers.

## Measured canonical matrix

Every v15 row was encoded sequentially under `nice -n 19`, decoded again, and
cmp-verified against the original input.  v14 rows are the cmp-verified p147
matrix artifacts.  Sizes are total container bytes including all chained
metadata.  Negative deltas are improvements.

| input | v13 anchor/control | v14 canonical | v15 canonical | v15−v14 | v15−v13 | v15 payload | selection | v15 sha256 | cmp |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| osdb1m | 247,475 | 247,453 | 216,914 | -30,539 | -30,561 | 216,895 | raw-selected | `f718badf0d119c4e…` | 0 |
| sao1m | 573,843 | 573,876 | 549,699 | -24,177 | -24,144 | 549,680 | raw-selected | `c49ae33b3f04b31e…` | 0 |
| mozilla1m | 624,655 | 624,498 | 622,332 | -2,166 | -2,323 | 622,313 | raw-selected | `96f7fbe58fc641a0…` | 0 |
| xray1m | 444,216 | 430,605 | 430,605 | +0 | -13,611 | 430,586 | raw-selected | `3b1c1912ae9f094d…` | 0 |
| numeric-table | 75,586 | 55,899 | 55,899 | +0 | -19,687 | 55,880 | raw-selected | `bdb4493a13eaf6a1…` | 0 |
| lean1m | 109,989 | 109,738 | 109,738 | +0 | -251 | 109,719 | raw-selected | `14003d0b6e520727…` | 0 |
| enwik1m | 226,093 | 226,022 | 226,022 | +0 | -71 | 226,003 | raw-selected | `e25000584aae533c…` | 0 |
| nci1m | 41,928 | 41,907 | 41,907 | +0 | -21 | 41,888 | raw-selected | `be05e96aa5bf6ba7…` | 0 |

The numeric row is the correct 1,048,560-byte `numeric_table.bin` input
(sha256 `f4a3bdade3e637d438ea7b49dfb44a209f694410d2f4fbba6b10e1167277a8ea`),
not the padded broad-suite diagnostic variant.  Wall/CPU times are intentionally
not used as performance evidence because the host is shared and heavily
contended; byte measurements are deterministic.

## Composition transfer and erosion analysis

The standalone passenger references are the exact sibling-branch measurements:
OSDBROW+OSDB2 saved 30,530 B of raw osdb payload (247,457→216,927), SAOSPEC
saved 24,136 B of raw sao payload (573,825→549,689), and ZIPSTRUCT saved
2,190 B on mozilla (624,637→622,447 raw payload; equivalently 624,655→622,465
canonical on its branch).  Since v14 and v15 containers have identical chained
metadata length, subtracting those payload wins from the v14 totals gives the
zero-erosion transfer ideals below.  Positive erosion means part of the
standalone win was lost in composition; negative erosion means the integrated
composition was superadditive.

| input | v14 total | standalone passenger win | zero-erosion transfer ideal | v15 total | actual v15 win vs v14 | composition erosion verdict |
|---|---:|---:|---:|---:|---:|---|
| osdb1m | 247,453 | 30,530 | 216,923 | 216,914 | 30,539 | superadditive by 9 B |
| sao1m | 573,876 | 24,136 | 549,740 | 549,699 | 24,177 | superadditive by 41 B |
| mozilla1m | 624,498 | 2,190 | 622,308 | 622,332 | 2,166 | eroded by 24 B |
| xray1m | 430,605 | 0 | 430,605 | 430,605 | 0 | exact transfer (0 B erosion) |
| numeric-table | 55,899 | 0 | 55,899 | 55,899 | 0 | exact transfer (0 B erosion) |
| lean1m | 109,738 | 0 | 109,738 | 109,738 | 0 | exact transfer (0 B erosion) |
| enwik1m | 226,022 | 0 | 226,022 | 226,022 | 0 | exact transfer (0 B erosion) |
| nci1m | 41,907 | 0 | 41,907 | 41,907 | 0 | exact transfer (0 B erosion) |

For additional context, compare integrated raw payloads directly with the final
standalone passenger payloads (osdb 216,927; sao 549,689; mozilla 622,447):
osdb1m -32 B; sao1m -9 B; mozilla1m -134 B.  Negative values mean the integrated v15 payload is
smaller even before accounting for the separate zero-erosion transfer metric;
they include beneficial v14 substrate movement and therefore are **not** the
erosion measurement itself.

Non-target rows have zero standalone passenger win by design.  Their v15−v14
sizes in the matrix are therefore the direct full-input neutrality evidence:
any nonzero delta would be interaction noise or accidental parser wake, not a
passenger-transfer benefit.  The activity diagnostics below identify whether
the structured parsers woke.

## Passenger activity diagnostics

Parsed from the final canonical encoder reports:

| input | OSDBROW awake/active | SAOSPEC awake | ZIPSTRUCT awake/active | U16RES awake | NUMCOL awake | DOMAINKEY commits | arithmetic tail identical to v14 |
|---|---|---|---|---|---|---:|---|
| osdb1m | true/1048156 | false | false/0 | false | false | 0 | no |
| sao1m | false/0 | true | false/0 | false | false | 3 | no |
| mozilla1m | false/0 | false | true/891870 | false | false | 2606 | no |
| xray1m | false/0 | false | false/0 | true | false | 0 | yes |
| numeric-table | false/0 | false | false/0 | false | true | 0 | yes |
| lean1m | false/0 | false | false/0 | false | false | 13772 | yes |
| enwik1m | false/0 | false | false/0 | false | false | 12626 | yes |
| nci1m | false/0 | false | false/0 | false | false | 1320 | yes |

## Small-stream neutrality and activation smokes

Raw small-stream canonical-all versus `--no-osdbrow --no-saospec
--no-zipstruct` rows were decode/cmp verified.  Unlike v14 DOMAINKEY, the new
v15 families are intended to be fully sleeping on these non-target inputs, so
byte identity is strict:

| raw prefix | v15-all bytes | v15-no-v15-passengers bytes | streams byte-identical |
|---|---:|---:|---|
| lean64k | 10,512 | 10,512 | PASS |
| enwik64k | 17,901 | 17,901 | PASS |
| xray64k | 30,002 | 30,002 | PASS |
| mozilla16k | 3,535 | 3,535 | PASS |
| nci16k | 996 | 996 | PASS |
| numeric64k | 4,494 | 4,494 | PASS |

Target activation is positive on small prefixes: osdb16k raw payload/container-size
8,062→7,742 B
(-320 B) and sao64k
38,861→37,001 B
(-1,860 B).  The osdb16k canonical encode
reported OSDBROW awake with no poisoning; the sao64k encode reported the strict
fixed-28 semantic wake.  These small rows are smoke evidence only; the full
matrix above is the release evidence.

## Feature-off exactness versus v14

The full canonical feature-off matrix used `--no-osdbrow --no-saospec
--no-zipstruct`, decoded every row with cmp=0, and compared the resulting
containers byte-for-byte against the cmp-verified v14 artifacts:

| input | v15 feature-off container | cmp-verified v14 artifact | byte-identical | v15off decode cmp |
|---|---:|---:|---|---|
| osdb1m | 247,453 | 247,453 | PASS | 0 |
| sao1m | 573,876 | 573,876 | PASS | 0 |
| mozilla1m | 624,498 | 624,498 | PASS | 0 |
| xray1m | 430,605 | 430,605 | PASS | 0 |
| numeric-table | 55,899 | 55,899 | PASS | 0 |
| lean1m | 109,738 | 109,738 | PASS | 0 |
| enwik1m | 226,022 | 226,022 | PASS | 0 |
| nci1m | 41,907 | 41,907 | PASS | 0 |

This is stronger than size equality: it validates exact encoder bit-invisibility
of the widened zero-input mixer and all v15 parser/state additions across text,
binary, raster, record, numeric, and archive inputs.

## Memory accounting

The canonical logical model-state increment over grand-v14 is approximately
**15.404 MiB** (16,152,408 B),
dominated by the OSDB byte-coherent histogram geometry:

| component | bytes | MiB |
|---|---:|---:|
| OSDBROW+OSDB2 expert state | 13,797,576 | 13.158 |
| SAOSPEC expert state | 866,364 | 0.826 |
| ZIPSTRUCT expert state | 1,475,520 | 1.407 |
| expert subtotal | 16,139,460 | 15.392 |
| final mixer widening, 134→160 lanes | 11,648 | 0.011 |
| crown2 companion widening | 1,248 | 0.001 |
| persistent pending-input snapshot widening | 52 | 0.000 |
| **total logical increment** | **16,152,408** | **15.404** |

Derivation: the final `PaqLogitMixer` has 32 row contexts per lane and stores
i16 weight + u64 input-power + u32 cached-inverse state (14 B) per row/lane;
26 additional lanes therefore cost 32×14×26 = 11,648 B.  The two crown2
companion mixers have 8 and 16 i16 rows per lane respectively, costing
(8+16)×2×26 = 1,248 B.  The persistent pending-input snapshot adds 26 i16
values.  Allocator padding, transient stack arrays, and input-history storage
are unchanged and excluded.  OSDBROW alone is 13.158 MiB;
its two 16,384-slot byte-histogram families are the dominant new memory cost.

## Backward compatibility

Historical artifact decode validation used the final v15 binary without explicit
compatibility flags; the chained registry is self-describing.  Artifact identity
hashes below are the expected canonical hashes, and decoded outputs were
byte-compared against `/tmp/p30-lean1m.bin`:

| artifact | expected size/sha256 | measured size/sha256 | v15 decode cmp |
|---|---|---|---|
| v14 lean1m canonical artifact | 109,738 / `5c5f6ea434db2065…` | 109,738 / `5c5f6ea434db2065…` | 0 |
| v13 lean1m canonical artifact | 109,989 / `8c367e4b742dd6ec…` | 109,989 / `8c367e4b742dd6ec…` | 0 |
| v12 lean1m canonical artifact | 111,512 / `de753c7f7ce6c035…` | 111,512 / `de753c7f7ce6c035…` | 0 |

In addition, the full feature-off matrix above is an exact v14 encoder
reproduction across all eight release inputs.  Unit tests cover byte18 mask
rejection, SAOSPEC-requires-record validation, XRAY2D-requires-U16RES, and
rejection of the reserved byte19 chain marker.

## Implementation verification

* `cargo test --release` PASS: 110 lib tests + 19 main tests, 0 failures.
* `cargo fmt --check`: PASS (empty log).
* `git diff --check`: PASS (empty log).
* Tiny canonical smoke before the matrix: 42-byte input roundtripped cmp-exact;
  header bytes were exactly byte16 `bb`, byte17 `f7`, byte18 `3f`, codec label
  `grandv15`.
* All matrix rows have encode rc=0, decode rc=0, and cmp=0.  The measurement
  harness is resumable and sequential; after an external harness death at the
  first sao launch it was restarted once and reused completed cmp-verified rows
  without duplicating them.

## Kill gates

* **osdb1m: PASS.**  v15 216,914 B vs gate ≤221,503 B (v14 247,453 minus at least 25,950); margin 4,589 B.
* **sao1m: PASS.**  v15 549,699 B vs gate ≤553,361 B (v14 573,876 minus at least 20,515); margin 3,662 B.

The full-transfer ideals were osdb ≈216,923 B, sao ≈549,740 B, and mozilla
≈622,308 B.  Measured osdb and sao are better than their ideals (superadditive
composition); mozilla is evaluated exactly in the erosion table above.

## Sign-off verdict

**PASS / SIGNED OFF.**  grand-v15 preserves v14 exactly when the three new
families are disabled, decodes prior-generation artifacts byte-exactly, passes
both structured-domain kill gates with margin, and shows no fatal composition
erosion.  The 26-lane widening and +15.4 MiB logical memory cost are explicit;
they are justified by large domain-specific ratio wins rather than claimed as
free.  Canonical default generation is the 160-lane grand-v15 composition with
byte18 `0x3f`.
