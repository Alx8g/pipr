> **grand-v15 integration note:** this is the p143/p158 branch-local measurement report. Its branch-local byte17-0x40/slot-116 allocation was not retained; grand-v15 centrally assigns byte18 0x08 and mixer lanes 134..143. See `V15INT_RESULTS.md` for integrated measurements.

# OSDBROW / p143 results

Status: positive at the osdb 1 MiB frontier; canonical integration implemented and byte-exact decode verified.  The final source is the grand-v13+u16res line plus a canonical default-on sleeping MyISAM dynamic-row/schema expert family.

## Hypothesis

NORACLE3's osdb decomposition showed a structured-row family rather than generic database noise.  The first MiB is a sequence of small MyISAM type-1/type-3 dynamic blocks.  Ordinary byte/context models see the row content at shifting phases, while a causal block parser can align exact schema positions.  The important regularities are:

- fixed binary integer and binary32 floating-point fields;
- bounded decimal/date length+body fields;
- a fixed 10-byte code and fixed 20-byte name field;
- a length-prefixed address, plus an exact fixed-80-byte address form;
- repeated small-cardinality values in the small-int, float, decimal, name, and address families;
- block/frame control bytes and schema lengths that are causally known before the modeled payload.

The design goal was not to memorize key sequences or noncausal exact copies.  In particular, the per-row-unique key/col_int sequence and the address-length sequence are not modeled as recency/copy oracles.  The implemented experts encode schema state, positional marginals, causal byte prefixes, and within-string predecessor statistics only.

## Implemented mechanism

`rustmixer/src/osdbrow_experts.rs` implements a causal type-1/type-3 MyISAM dynamic-row scanner and eight exact-key `BinaryContextTable` mixer lanes at final-mixer slots 116..=123:

| slot | lane | mechanism |
|---:|---|---|
| 116 | FRAME | block type, row length low bits, alignment/padding position, row flags/null control |
| 117 | NUMMARG | numeric column/index marginal, restricted away from uniform low-noise integer bytes |
| 118 | INTSEQ | causal integer byte-prefix/carry evidence at range-significant positions |
| 119 | FLOATSEQ | exact causal little-endian binary32 prefix evidence |
| 120 | STRMARG | schema string positional marginal, including decimal/date/name/address position and causal length class |
| 121 | STRPREV1 | within-string order-1 predecessor evidence for decimal/name/address bodies |
| 122 | STRPREV2 | within-string order-2 predecessor evidence for decimal/name/address bodies |
| 123 | LENGTHS | row/block/schema length residuals, including the causal row-length residual at the address-length byte |

All tables are exact zero while asleep, poisoned, inactive, or first-use neutral.  Because the final mixer is input-driven, exact-zero inputs neither mix nor train.  Canonical use requires the all-lane mask `0xff`; partial `--osdbrow-lanes` masks are raw-research-only ablations.

The scanner wakes only after four structurally valid rows.  It validates the block type, bounded row length, dynamic-pack control bytes, decimal/date character sets and lengths, printable fixed-width strings, exact address-length consumption, and block padding.  A structural contradiction after wake permanently poisons the family rather than allowing collateral adaptation on non-OSDB data.

The target uses both length-prefixed rows and the zero-nullmap exact-80-byte address form.  It also contains one rare valid zero/omitted-`col_int` row.  In that MyISAM dynamic-pack form the first row bitmap byte is `0x62` rather than `0x60`; the four physical `col_int` bytes are absent, later fixed numeric columns shift four bytes earlier, and the decimal length is at relative byte 18 rather than 22.  The final parser handles this causally from the already decoded bitmap byte and maps lane keys by logical schema column rather than fragile physical offsets.

## Feature/wire integration

`FixedFeatureOptions::osdbrow` gates construction.  `--osdbrow` is default-on in this generation and `--no-osdbrow` is the exact grand-v13+u16res feature-off ablation.  Chained byte17 bit `0x40` denotes OSDBROW; byte18 escape `0x80` remains rejected.  Since byte17 already exists in canonical grand-v13+u16res containers, setting this bit does not add a physical metadata byte.

Mixer width widens exactly from 116 to 124 inputs, and the eight new inputs are zero-initialized.  Feature-off streams therefore preserve prior bytes exactly.  Raw research streams require matching explicit flags as before.

Integration-allocation note: parallel sibling branch p144-numcol also used byte17 `0x40` and mixer slots beginning at 116 on the same p134 base.  That is a sibling-branch collision, not a runtime conflict inside p143.  A future combined integration must reallocate one family's registry bit and mixer slots.

## osdb structure evidence

The first-MiB probe parses as 10,407 complete rows plus a truncated tail row.  Row lengths cluster around 79-90 bytes; type-3 blocks dominate (7,654 type-3 versus 2,753 type-1 in the earlier complete-row scan).  The schema analysis found:

- key and col_int effectively unique per row;
- small-int restricted to 100 repeated values, with three zero high bytes;
- each float column restricted to about 100 repeated binary32 values;
- name and address each drawn from about 100 repeated candidate strings;
- decimal length in 11..=14 and date length in 8..=10;
- address length in 2..=80, with exact length 80 represented by the zero-nullmap full-width form.

Important per-position oracle evidence motivating predecessor lanes: name index 1 cost about 6,654 B in pipr versus 574 B for the NORACLE trace, and name index 2 cost about 1,994 B versus 2 B.  Address index 0 cost about 3,816 B versus 1,467 B.  The implementation targets those causal first/early character ambiguities without using noncausal sequence memorization.

## Compression measurements

All rows below are exact encode/decode/cmp-verified measurements.  Raw rows bypass preprocessing and therefore measure the arithmetic payload directly; canonical rows are normal self-describing containers.

### Headline 1 MiB result

| measurement | feature-off | OSDBROW | delta |
|---|---:|---:|---:|
| raw osdb1m payload | 247,457 B | **220,758 B** | **-26,699 B (-10.79%)** |
| canonical osdb1m container | TBD | TBD | TBD |

Final raw OSDBROW sha256: `427b86c47dc6094a4071265ced7dbbd533efc86ce346913fcd913eb01ae40b0e`.

Final detector report on osdb1m: `awake=true poisoned=false validrun=10407 validrows=10407 invalidrows=0 active=1048156/1048576`.  The inactive prefix is only the four-row wake-up region.  Memory report: `osdbrowmem=5079232B`.

A crucial scale correction was found during validation: an intermediate version poisoned on the single omitted-zero-`col_int` row at row 2780 and was active for only 279,856 of 1,048,576 bytes.  That version still measured 240,465 B.  Correct causal parsing of the rare valid row made the family active for essentially the whole input and improved the same 1 MiB payload to 220,758 B, a further -19,707 B.  This was parser correctness, not an added memorization mechanism.

### Iteration ledger on the 256 KiB raw probe

Feature-off raw size on this probe was 68,680 B.  Decode/cmp passed for every retained row.

| version | principal change | size |
|---|---|---:|
| v0 | initial eight-lane implementation | 62,724 |
| v1 | causal effective address-length class in address string keys | 62,446 |
| v2 | exclude per-row-unique code from predecessor lanes | 62,075 |
| v3 | include decimal/date bodies in positional string marginal | 61,935 |
| v4 | add decimal to recurrent predecessor lanes | 61,933 |
| v5 | experimental order-1-only-at-index-1 restriction; rejected | 62,284 |
| v6 | restrict INTSEQ to range-significant integer positions | 61,847 |
| v7 | restrict NUMMARG away from uniform integer low bytes | 61,728 |
| v8 | unfragment constant/bounded integer high-byte prefix contexts | 61,651 |

The 256 KiB probe does not contain the rare omitted-`col_int` row, so v9 is semantically identical there; the v9 correction is a 1 MiB scale/detector-validity fix.

### Final 1 MiB lane leave-one-out ablations

All rows are raw osdb1m payloads, decode/cmp verified.  “Cost” is the increase when that single lane is removed from the otherwise complete family; it is a nonlinear mixer marginal, not an additive entropy partition.

| row | size | cost vs all |
|---|---:|---:|
| all lanes | **220,758** | — |
| no FRAME | 222,478 | +1,720 |
| no NUMMARG | 224,774 | +4,016 |
| no INTSEQ | 222,415 | +1,657 |
| no FLOATSEQ | 222,391 | +1,633 |
| no STRMARG | 223,376 | +2,618 |
| no STRPREV1 | 225,559 | +4,801 |
| no STRPREV2 | 222,501 | +1,743 |
| no LENGTHS | 226,098 | +5,340 |
| feature-off | 247,457 | +26,699 |

Every lane is net positive in the final full composition.  The largest marginals are LENGTHS, STRPREV1, and NUMMARG, but the total feature gain is much larger than any single lane because the lanes supply complementary aligned evidence.

## Neutrality and negative controls

Final-source strict raw-mode feature-on/off streams were byte-identical, with zero differing bytes and decode/cmp ok on every control:

| input | payload each way | byte comparison |
|---|---:|---|
| lean64k | 10,533 | identical, diff_count=0 |
| enwik64k | 17,913 | identical, diff_count=0 |
| xray64k | 30,051 | identical, diff_count=0 |
| mozilla16k | 3,550 | identical, diff_count=0 |
| nci16k | 1,002 | identical, diff_count=0 |
| sao64k | 38,907 | identical, diff_count=0 |

This is stronger than equal-length neutrality: in raw mode there is no self-describing OSDBROW bit, so exact byte equality proves the sleeping detector produced no observable model difference on text, x86/binary, numeric-column, scientific, or small osdb-prefix negative controls.

## Correctness and test evidence

TBD.

## Interpretation

OSDBROW is a large, mechanism-positive win: **-26,699 B (-10.79%)** on the 1 MiB osdb arithmetic payload, with every final lane positive in leave-one-out ablation and exact-zero neutrality on non-target controls.  The result validates the NORACLE3 decomposition: the dominant implementable gap was schema misalignment plus small-cardinality repeated fields, especially the early characters of recurrent name/address strings, binary32 representation prefixes, and causal schema lengths.

The measurements also show why scale validation mattered.  A single valid but rare MyISAM zero-column omission row was enough to poison the strict detector in an intermediate version; fixing that parser case nearly quadrupled the measured 1 MiB gain.  Conversely, the rejected v5 experiment and the v6-v8 refinements show that more context is not automatically better: exact predecessor evidence is valuable for recurrent strings, while uniform random integer low bytes and overfragmented constant-high-byte prefixes are noise.

The remaining oracle gap should not be interpreted as equally available causal compression.  Some oracle structure is noncausal sequence memorization or exact-copy hindsight, especially the address-length sequence and unique key/code sequences deliberately excluded here.  OSDBROW therefore implements the defensible causal subset rather than chasing the entire oracle number.
