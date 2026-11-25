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

This file is finalized from `/tmp/p105-work/matrix/results.tsv` and the probe
artifacts.  The release table is intentionally total-container bytes, including
headers/chained metadata, not raw payload-only numbers.

**Measurement status in this checkpoint:** integration, small-stream roundtrip,
and unit tests are complete; the full sequential matrix was still running under
`nice -n 19` in `/tmp/p105-work/matrix` when this checkpoint was written.  Do
not treat this file as release sign-off until the tables below are populated and
this status paragraph is removed.

| input | v12 reproduction | SYNSKEL only | BALANCE only | UTF8 only | SSE q4 12/14/12 | SSE q4 15/15/15 | all-on canonical |
|---|---:|---:|---:|---:|---:|---:|---:|
| lean1m | pending | pending | pending | pending | pending | pending | pending |
| enwik1m | pending | pending | pending | pending | pending | pending | pending |

Backward compatibility:

| target | expected | measured | sha256 | decode cmp |
|---|---:|---:|---|---|
| v12 lean1m | 111,512 | pending | pending | pending |
| v11 lean1m | 112,351 / `eef29730…` | pending | pending | pending |
| v10 lean1m | 112,578 / `b8b1dfe4…` | pending | pending | pending |
| v12 lean10m | 829,624 / `6726a7a0…` | pending | pending | pending |

## Kill gate

Pending final measurements.  The gate remains strict: canonical grand-v13 must
improve lean1m by more than 150 B relative to canonical v12 after accounting
for the additional byte17 metadata byte.  If it does not, the new families must
not become canonical defaults, regardless of probe-specific wins.
