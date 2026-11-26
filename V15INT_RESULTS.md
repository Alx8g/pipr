# V15INT results — p166 grand-v15 integration

Verdict: **POSITIVE / SIGNED OFF**.  See `GRAND_V15.md` for the canonical
release sign-off; this file is the compact integration-mission record.

## Headline canonical totals

| input | v14 | v15 | v15−v14 |
|---|---:|---:|---:|
| osdb1m | 247,453 | 216,914 | -30,539 |
| sao1m | 573,876 | 549,699 | -24,177 |
| mozilla1m | 624,498 | 622,332 | -2,166 |
| xray1m | 430,605 | 430,605 | +0 |
| numeric-table | 55,899 | 55,899 | +0 |
| lean1m | 109,738 | 109,738 | +0 |
| enwik1m | 226,022 | 226,022 | +0 |
| nci1m | 41,907 | 41,907 | +0 |

All v15 rows decode+cmp verified.  Feature-off `--no-osdbrow --no-saospec
--no-zipstruct` containers are byte-identical to the cmp-verified v14 artifacts
for all eight inputs.

## Passenger transfer

* osdb: v15 216,914 vs v14 247,453 = -30,539 B; standalone OSDBROW+OSDB2 win 30,530 B; superadditive by 9 B.
* sao: v15 549,699 vs v14 573,876 = -24,177 B; standalone SAOSPEC win 24,136 B; superadditive by 41 B.
* mozilla: v15 622,332 vs v14 624,498 = -2,166 B; standalone ZIPSTRUCT win 2,190 B; eroded by 24 B.

Kill gates: osdb 216,914 ≤ 221,503 PASS; sao
549,699 ≤ 553,361 PASS.

## Integration facts

* central lanes: OSDBROW 134..143, SAOSPEC 144..151, ZIPSTRUCT 152..159;
  `MIXER_INPUTS=160`;
* central byte18 registry: `0x08` OSDBROW, `0x10` SAOSPEC, `0x20` ZIPSTRUCT;
  canonical chain byte16 `bb`, byte17 `f7`, byte18 `3f`;
* all primary lanes zero-initialized; only SAOSPEC is companion-zeroed,
  deliberately preserving measured passenger semantics;
* logical memory increment 16,152,408 B
  (15.404 MiB), dominated by OSDB byte histograms;
* backward decode cmp PASS for canonical v14/v13/v12 lean1m artifacts;
* harness/evidence root: `/tmp/p166-v15int-work`, especially `v15-status.json`,
  `v15-analysis.json`, `finish-status.json`, `MATRIX_SUMMARY.md`, and `matrix/`.

The copied passenger reports in this repository are branch-local measurement
reports.  Their byte17-`0x40`/slot-116 claims were deliberately **not** retained;
this integrated document supersedes those allocations centrally.
