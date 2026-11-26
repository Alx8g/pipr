# grand-v13 integration checkpoint

grand-v13 integrates the validated grand-v12 substrate with four measured
orthogonal passengers:

* **SYNSKEL** canonical mode 3 (structure/landmark-only), ported from
  `p103-synskel` commit `f664867`;
* **BALANCE** full mask 15, ported from `p104-balance` code commit `e6f73d1`;
* **UTF8** full mask 15, ported from `p102-utf8` commit `f2af6a1`;
* **SSE cascade geometry controls**, ported semantically from `p98-ssegeom`
  commit `c09d260`, with two self-describing q4 candidates: heterogeneous
  12/14/12 and uniform 15/15/15.

The integration is manual rather than a cherry-pick: all passenger branches
predate canonical v12 and their branch-local lane/register claims collide with
LINECAP, GAPXWORD, XMLTYPE, or STORE.  Canonical v12 files and lane indices are
unchanged.

## Mixer lanes

`MIXER_INPUTS` increases from 96 to 108.  The new blocks are appended after
XMLTYPE without moving any pre-v13 lane:

| lanes | family |
|---|---|
| 96..99 | SYNSKEL indirect bit-history lanes |
| 100..103 | BALANCE closure-state indirect bit-history lanes |
| 104..107 | UTF8 codepoint-structure indirect bit-history lanes |

Each block starts on an even index, preserving pair parity in the packed SIMD
mixer.  All twelve weights are initialized to exact zero in both direct and
companion mixer initialization.  Disabled families do not instantiate expert
state and supply exact zero inputs, so feature-off streams are bit-invisible,
not merely approximately neutral.  BALANCE/UTF8 exact-neutral q12 first-use
values are also forced to zero before entering the mixer, matching their
passenger-branch discipline.

## Central wire registry

The version-5 fixed header remains 16 bytes.  Byte16 remains exactly the v12
chained registry:

`0x01 SUBSHADOW | 0x02 DMCGATE | 0x04 E8E9 | 0x08 LINECAP |
0x10 GAPXWORD | 0x20 XMLTYPE | 0x40 STORE | 0x80 byte17-present`.

Thus v13 changes the meaning of byte16 `0x80` from “reserved/rejected” to the
first nonambiguous forward-chain marker.  No pre-v13 encoder can emit it because
v12 rejected it; all v12 streams therefore parse bit-exactly.

Byte17 is allocated centrally as:

| bit | meaning |
|---|---|
| `0x01` | SYNSKEL canonical mode 3 |
| `0x02` | BALANCE full mask 15 |
| `0x04` | UTF8 full mask 15 |
| `0x08` | SSE q4 heterogeneous widths 12/14/12 |
| `0x10` | SSE q4 uniform widths 15/15/15 |
| `0x20`,`0x40` | reserved zero |
| `0x80` | future byte18 marker, currently rejected |

The two SSE bits are mutually exclusive.  Neither reinterprets byte9: absence
of both retains the exact pre-v13 q5, 15/15/15 cascade; presence of either
requires byte9 `EXT5_SSEGEOM` and canonical decay0.95/geometry2.  Other qbits
or widths remain raw-research-only.  The canonical v13 container normally costs
one additional chained metadata byte relative to v12; all size tables count
total container bytes including that byte.

## CLI and compatibility controls

Canonical default generation enables SYNSKEL mode 3, BALANCE mask 15, UTF8 mask
15, and the ratio-first q4 SSE geometry selected by the final composition
measurement.  Controls include:

* `--synskel N` / `--no-synskel` (only mode 3 is container-representable);
* `--balance`, `--balancemask N`, `--no-balance` (only mask 15 is container-representable);
* `--utf8`, `--utf8mask N`, `--no-utf8` (only mask 15 is container-representable);
* `--sse-cascade-qbits N` and `--sse-cascade-stage-bits A[,B[,C]]`;
* `--ssegeom13` for canonical q4 uniform 15/15/15;
* `--ssegeom12` / `--no-ssegeom13` for exact pre-v13 q5 15/15/15.

Exact v12 reproduction additionally uses `--no-synskel --no-balance --no-utf8
--ssegeom12`; exact v11/v10 reproduction keeps the documented v12 ablations as
well.  `--legacy`, `--grand`, and numeric `--level` constructors leave every
new feature off and preserve their historical streams.

## Measured results

**Release sign-off measurement set.**  Every grand-v13 artifact and every
compatibility re-encode below was produced by the release binary built from
commit `f3b8d81`, decoded again, and verified with byte-exact `cmp` against the
original input.  Pre-existing canonical v12 anchors used as baselines are
sha256/cmp-validated artifacts from the earlier v12 measurement chain; the
v12 lean10m row below is explicitly a v13-binary decode verification of that
existing artifact.  Artifact and JSON evidence is under
`/tmp/p105-work/matrix/final/`; all sizes in these tables are total container
bytes, including headers/chained metadata.  Wall times are not reported as
performance data because the shared measurement host was heavily contended.

The solo-feature and geometry ablation rows use self-describing raw-candidate
containers (`--no-preproc --no-e8e9`) so they isolate mixer composition rather
than orthogonal preprocessing candidate cost.  The all-on canonical rows are
full default-container encodes.  Both 1m canonical rows selected the raw
candidate, so their totals are directly comparable with the raw-candidate
ablations.  Separate no-CLI-flag anchor encodes exactly reproduced the two
all-on uniform hashes below, proving that the compiled defaults rather than
merely explicit flags generate the canonical streams.  Header inspection also
matched the central registry exactly: ablations carried only their allocated
byte17 bit, heterogeneous all-on streams carried `0x0f`, and every canonical
default stream carried byte16 `0xbb` plus byte17 `0x17`.

| input | v12 reproduction | SYNSKEL only | BALANCE only | UTF8 only | SSE q4 12/14/12 | SSE q4 15/15/15 | all-on canonical |
|---|---:|---:|---:|---:|---:|---:|---:|
| lean1m | 111,512 | 110,825 | 110,892 | 111,470 | 111,351 | 111,190 | 109,989 |
| enwik1m | 228,209 | 227,196 | 227,493 | 228,090 | 228,247 | 227,743 | 226,093 |

Solo-row deltas relative to the v12 reproduction are:

* lean1m: SYNSKEL −687 B, BALANCE −620 B, UTF8 −42 B, uniform q4 SSE −322 B,
  heterogeneous q4 SSE −161 B.
* enwik1m: SYNSKEL −1,013 B, BALANCE −716 B, UTF8 −119 B, uniform q4 SSE
  −466 B, heterogeneous q4 SSE +38 B.

**SSE geometry decision: uniform q4 15/15/15 wins in composition.**  With all
passengers enabled, uniform beats heterogeneous 12/14/12 by 152 B on lean1m
(109,989 vs 110,141) and by 497 B on enwik1m (226,093 vs 226,590).  The
canonical default therefore remains `--ssegeom13` uniform 15/15/15; heterogeneous
q4 remains self-describing and decodable but is not canonical.

Backward compatibility:

| target | expected | measured | sha256 | decode cmp |
|---|---:|---:|---|---|
| v12 lean1m | 111,512 | 111,512 | `de753c7f7ce6c035…` | cmp=0, exact re-encode |
| v11 lean1m | 112,351 / `eef29730…` | 112,351 | `eef29730e3590858…` | cmp=0, exact re-encode |
| v10 lean1m | 112,578 / `b8b1dfe4…` | 112,578 | `b8b1dfe4a8861e64…` | cmp=0, exact re-encode |
| v12 lean10m | 829,624 / `6726a7a0…` | 829,624 | `6726a7a0190c8aa7…` | cmp=0, v13 decode of canonical artifact |

The v12 reproduction rows are byte-identical to canonical v12 on both lean1m
(`de753c7f…`) and enwik1m (`7437c470…`).  The lean10m backward row validates
decode compatibility of the existing canonical v12 artifact; the exact 1m
re-encodes above demonstrate encoder bit-invisibility when the v13 families are
ablated.

Canonical scale and probe measurements.  The v12 probe baselines are the
cmp-verified canonical v12 measurements from the p101 matrix/probe chain:

| input | v12 canonical | grand-v13 canonical | delta | v13 selection | v13 sha256 | decode cmp |
|---|---:|---:|---:|---|---|---|
| lean1m | 111,512 | 109,989 | -1,523 | raw-selected | `8c367e4b742dd6ec…` | cmp=0 |
| enwik1m | 228,209 | 226,093 | -2,116 | raw-selected | `7cc5a915a6c42149…` | cmp=0 |
| lean10m | 829,624 | 820,201 | -9,423 | pp41 | `72b3a5bc5a2c26d6…` | cmp=0 |
| xray | 444,603 | 444,216 | -387 | raw-selected | `62e8da1474dbe30e…` | cmp=0 |
| osdb | 248,820 | 247,475 | -1,345 | raw-selected | `060a5edc68b1ed37…` | cmp=0 |
| numeric | 76,017 | 75,586 | -431 | raw-selected | `ef032a651e14273b…` | cmp=0 |

The three probes were deliberately chosen as non-lean regression cases.  All
three canonical v13 containers selected raw and improved their v12 totals:
xray −387 B, osdb −1,345 B, and numeric-table −431 B.  lean10m completes the
10x scale validation with byte-exact decode cmp; its selection and size are
recorded in the table rather than assumed from the 1m rows.

## Kill gate

**PASS.**  Canonical grand-v13 lean1m is **109,989 B**, versus canonical v12
**111,512 B**: an improvement of **1,523 B** after including the additional
byte17 chained metadata byte.  This is far beyond the strict requirement of
more than 150 B.  UTF8, the weakest passenger, is still positive by itself
(−42 B lean1m, −119 B enwik1m), so no passenger is dropped and all four
families remain canonical.

## Sign-off

grand-v13 is signed off with SYNSKEL mode 3, BALANCE mask 15, UTF8 mask 15,
and uniform q4 SSE cascade widths 15/15/15 as canonical defaults.  The central
wire registry and backward-compatibility behavior documented above are final;
heterogeneous q4 SSE remains a non-canonical but valid self-describing variant.
