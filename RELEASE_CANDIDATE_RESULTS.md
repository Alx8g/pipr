# p171 release-candidate integration results

Branch `p171-release`, forked from signed grand-v15 `03532f4e1ea316b21737d5817bc9dbbfe35cb0c0`, integrates:

- the validated exact-speed stack from `p148-speedfwd` (`f94150a` lineage), adapted from 108 to 160 mixer lanes;
- PARCAND independent candidate scheduling and opt-in PIPRPARC chunked containers from `429cc86`/`a289bf5`, with strict byte18-aware canonical nested metadata;
- the exact lazy sparse OSDB byte-histogram representation from `p170-osdbmem` as a purely internal representation swap.

No canonical v15 model bytes were intentionally changed.  The canonical registry remains byte16 `0xbb`, byte17 `0xf7`, byte18 `0x3f`; canonical PIPRPARC nested metadata is therefore M=19.  The lane geometry remains 160 lanes and all new block positions/pair parity are unchanged.  The zero-input power scheduler mask was generalized to three 64-bit words for 160 lanes.

## Correctness / bitstream preservation

`cargo fmt --check`, `git diff --check`, and `cargo test --release` pass: 134 library tests plus 20 main tests, zero failures.  Canonical encode/decode roundtrips were run sequentially.  Every artifact below has the signed v15 size and is byte-identical to the preserved signed v15 artifact where that artifact is generation-identical; every decode is `cmp` exact:

| row | size | byte-identical artifact | decode cmp |
|---|---:|---|---|
| lean1m | 109,738 | yes (`v15.lean1m.pi`) | exact |
| enwik1m | 226,022 | yes (`v15.enwik1m.pi`) | exact |
| osdb1m | 216,914 | yes (`v15.osdb1m.pi`) | exact |
| xray1m | 430,605 | yes (`v15.xray.pi`) | exact |
| numeric-table | 55,899 | yes (`v15.numeric.pi`) | exact |
| nci1m | 41,907 | yes (`v15.nci.pi`) | exact |
| mozilla1m | 622,332 | yes (`v15.mozilla1m.pi`) | exact |
| sao1m | 549,699 | yes (`v15.sao1m.pi`) | exact |
| lean10m | 818,630 | size-preserving; not byte-comparable to v14 because byte18 gained v15 feature bits | exact |

PIPRPARC smoke used a byte18 canonical model header (`bb f7 3f`) and decoded cmp-exact.  The strict nested parser roundtrips M=19 metadata and rejects truncation, trailing bytes, nonzero nested arithmetic length, and nested whole-file PP41/E8E9/STORE selection.

## Exact-speed measurement: lean1m raw kernel

Three sequential rotated/interleaved rounds versus the preserved signed v15 binary.  Encode and decode outputs were byte-identical across baseline/candidate and every decode was cmp-exact.

| metric | v15 baseline mean | p171 mean | speedup baseline/p171 |
|---|---:|---:|---:|
| encode user CPU | 26.450 s | 21.387 s | 1.23675x |
| decode user CPU | 26.457 s | 21.453 s | 1.23322x |
| combined user CPU | — | — | **1.23498x** |
| combined instructions retired | — | — | **1.35445x** |
| combined cycles | — | — | **1.23468x** |
| combined wall | — | — | 1.23359x |

Raw encode artifacts were byte-identical across variants in all rounds.  Detailed per-round rows are in `/tmp/p171-finalint-work/composite_raw_1m_x3.json`.

## PARCAND enwik128

Two rotated rounds, same final binary, `--cand-threads 1` versus `--cand-threads 3`:

- wall 7.280 s -> 2.900 s: **2.51034x** on this run (system was heavily loaded; wall is reported as measured);
- user CPU 7.110 s -> 7.485 s (ratio 0.94990x), consistent with scheduling overlap rather than algorithmic work reduction;
- maximum RSS 199,925,760 B -> 470,851,584 B (**2.355x**);
- outputs byte-identical, decode cmp-exact.

## PIPRPARC lean10m scaling row

One opt-in row with fixed **2 MiB chunks**, requested and observed **4 workers**, 5 chunks total:

- compressed container: **946,534 B** versus canonical lean10m 818,630 B;
- inflation: **+127,904 B** (**1.15624x** container size);
- encode wall/user/RSS/peak: 98.9 s / 245.42 s / 688,324,608 B / 714,834,856 B;
- decode wall/user/RSS/peak: 96.4 s / 242.05 s / 710,213,632 B / 735,429,568 B;
- decode cmp-exact.  The harness initially looked for worker metadata in stdout, but the outer `.time` stderr captures confirm `workers=4` and `nominal_chunk=2097152` in both encode and decode.

PIPRPARC remains a distinct opt-in outer format and is not canonical-ratio-neutral.

## OSDBMEM memory evidence

The lazy sparse histogram representation preserves osdb1m at exactly 216,914 B and byte-identical canonical output.  Decode peak RSS (a cleaner apples-to-apples comparison because canonical encode default now overlaps three candidates) fell from 182,829,056 B with signed v15 to 174,604,288 B with p171: **-8,224,768 B (-4.50%)**.  This is consistent with the p170 logical saving of 8,454,480 B; allocator/packing noise accounts for the small difference.  The final encode RSS is higher when default PARCAND uses three threads because three complete model instances coexist; use `--cand-threads 1` for the memory-minimal sequential schedule.

## Known release-candidate notes

- PARCAND default remains 3 threads only for inputs up to 32 MiB; larger inputs default to 1.  It changes scheduling/memory, not emitted candidate bytes.
- PIPRPARC is strictly opt-in and independent-chunk coded, with the measured inflation above.
- Historical p148 documentation/artifacts are present in the integration merge for provenance; the authoritative release-candidate summary is this file.
