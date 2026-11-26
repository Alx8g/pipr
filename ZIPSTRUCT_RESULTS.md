> **grand-v15 integration note:** this is the p149 branch-local measurement report. Its branch-local byte17-0x40/slot-116 allocation was not retained; grand-v15 centrally assigns byte18 0x20 and mixer lanes 152..159. See `V15INT_RESULTS.md` for integrated measurements.

# p149 ZIPSTRUCT results

## Implementation

`rustmixer/src/zipstruct_experts.rs` implements a sleeping causal zip/jar
local-container parser plus eight zero-initial mixer lanes at indices
116..=123.  The detector scans for `PK\x03\x04`, strictly parses little-endian
local-header fields, skips filename/extra/compressed payload by the causal
length fields, and requires a second local signature at the exact chained byte
boundary before latching awake.  Inputs are exact zero when the feature is
absent, before the latch, and in scanning/central/inactive phases.

Lanes:

- 116..119: exact-position fixed-header tables for signature, low-entropy
  metadata/time-date bytes, significant size bytes, and name/extra lengths.
  CRC bytes, noisy low time byte, and low size bytes are deliberately inactive.
- 120: filename horizontal exact-key table using causal position class,
  previous byte, and distance-to-end class from the already decoded name
  length.
- 121: exact-key conditional vertical filename-continuation table.
- 122: direct byte-valued vertical replication evidence, zero until causal
  conditional same-position statistics are mature and the prefix still agrees.
- 123: exact-key extra-field positions plus a bounded first-eight-payload-byte
  phase discriminator.  Bulk compressed payload remains unmodelled.

Family ablation bits are fixed=1, name-horizontal=2, name-vertical=4, and
extra/early-payload=8.  Canonical containers use mask 15 through branch-local
chained byte17 bit `0x40`; partial masks are raw-research-only.  This byte17
allocation is branch-local and still requires central registry arbitration
because concurrent branches share byte17.

## Mozilla 1MiB-prefix measurements

Input: first 1,048,576 bytes of
`/tmp/p81-broad/artifacts/p81-broad/inputs/silesia_mozilla.bin`.
Every listed row was decoded and `cmp`-validated against the input.  Canonical
rows are self-describing containers; raw rows are research payloads with no
container header.

| row | bytes | delta vs feature-off |
|---|---:|---:|
| canonical `--no-zipstruct` | 624,655 | baseline |
| canonical ZIPSTRUCT mask 15 | 622,465 | **-2,190** |
| raw mask 0 (payload inferred from canonical raw payload) | 624,637 | baseline |
| raw fixed-only mask 1 | 623,217 | -1,420 |
| raw fixed+name-horizontal mask 3 | 622,995 | -1,642 |
| raw fixed+name-vertical mask 5 | 623,198 | -1,439 |
| raw fixed+extra/early-payload mask 9 | 622,713 | -1,924 |
| raw all mask 15 | 622,447 | **-2,190** |

Canonical encode report for mask 15: `zipstructmem=1475520B awake=true
wakepos=156705 chain=3 entries=473 bytes=1048576 active=891870 fixed=14155
name=20235 extra=9912 payload=591481 vert=12983 vexact=12576`.  The mozilla
zip slice begins at input byte 156,160; the latch occurs at byte 156,705, so
essentially the whole repeated-entry region is covered.  `payload` in that
report is parser phase occupancy, not active bulk-payload modelling; only the
first eight bytes of each payload are keyed.

Interpretation: the measured canonical win is **2,190 bytes** on the 1MiB
mozilla prefix.  Fixed-header exact-position lanes are the largest single
mechanism (1,420 bytes alone).  Extra/early-payload phase evidence adds about
504 bytes over fixed-only; horizontal filename evidence adds about 222 bytes
over fixed-only.  Vertical-only adds little in isolation (19 bytes over
fixed-only), but the full mask is better than every pairwise ablation, so the
name/extra mechanisms interact positively inside the mixer rather than being
purely additive.  This is a real positive integration, though it captures only
part of the oracle offline fixed+name+extra gap.

## Neutrality and tests

Raw compressed streams with canonical ZIPSTRUCT-on versus exact `--no-zipstruct`
were byte-identical for 64KiB prefixes of lean/enwik/xray/sao and 16KiB
prefixes of osdb/nci/numeric_fixed_table; both directions were decoded and
`cmp`-validated.  Unit tests cover exact chained-detector wake, random/isolated
signature sleep, MSB prefix causality, mixer roundtrip/report integration, and
byte17 self-description/partial-mask rejection.  `cargo test --release` passes.
