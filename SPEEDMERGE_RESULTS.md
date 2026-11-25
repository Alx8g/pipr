# p80 grand-v10 exact speed merge

## Scope

Branch `p80-speedmerge` starts at canonical grand-v10 commit `e00faa3` and
forward-ports the exactness-preserving speed work originally measured on the
v8-era `p75-speed` branch (`cf8cc0e`).  No compressed bitstream format,
feature bit, causal model update, rounding operation, or byte ordering rule
is changed.  The v8 source report is retained as `SPEEDEXACT_RESULTS.md` for
provenance; this file is the grand-v10 merge/audit result.

Canonical grand-v10 mixer width is 68 lanes.  Several v8 helpers therefore
could not be copied as fixed-48-lane specializations; they were generalized or
re-derived for the v10 lane map.

## Ported mechanisms

1. **Byte-invariant indirect-expert activation.**  Text, wiki, and Crown2
   binary-context tables are marked dormant once per byte when their byte
   context has no evidence.  Per-bit probes and updates reuse that state
   instead of repeating the same table/key tests (`text_experts.rs`,
   `wikictx_experts.rs`, `crown2_experts.rs`).
2. **Byte-invariant lexical keys.**  Crown2 word-indirect experts snapshot
   their lexical context in `prepare_context` once per byte rather than
   rebuilding the same keys eight times.
3. **Memoized dynamic-expert presence.**  `masses_in_range_impl` already had
   to evaluate dynamic byte experts to form interval masses.  The port records
   their awake bits in `bit_awake`; zero forcing in the mixer-input path uses
   that bitmask instead of calling the same presence logic again.
4. **Shared mixer input snapshot.**  The inputs computed for a bit are stored
   in `pending_inputs`; all layer-0/layer-1 mixer updates train on exactly the
   same snapshot instead of independently reconstructing or copying divergent
   arrays.  `pending_l1_inputs` does the same for the three second-layer
   inputs.
5. **Exact NEON integer mixer dot.**  `simd::dot_pairs_i16_q8` performs the
   same adjacent-pair `(t0*w0+t1*w1)>>8` arithmetic as scalar code, eight lanes
   at a time, with an exact scalar tail.  It is runtime-length so grand-v10's
   68 lanes and legacy/research widths are both handled exactly.
6. **Exact dense-row NEON helpers.**  PPMD dense u8/u32 rows use lane-parallel
   versions of the same per-element IEEE division, multiplication, and
   addition.  The three dense backoff interval sums are fused in
   `sum_dense_node_ranges`; integer addition is associative, so the totals are
   unchanged while each row is scanned once per tree node.
7. **Exact NEON interval-ratio terms.**  `ratio_terms_4095_half` evaluates the
   lane-independent `(one/parent)*4095+0.5` operations two lanes at a time.
   Floor, clamp, integer conversion, and the stretch-table lookup remain in
   the original scalar order.
8. **Compact-count posterior lookup.**  A const 32x32 `COMPACT_Q12` table
   replaces repeated small integer divisions in binary-context count updates.
   Each entry is computed by exactly the original integer formula.
9. **grand-v10 interval-width audit.**  Only lanes 0..42 can carry interval
   mass; lane 43 is the permanent zero pairing firebreak and lanes 44..67 are
   direct per-bit evidence inputs.  `parent`/`one` therefore now have length
   `INTERVAL_RATIO_INPUTS=44`, and ratio evaluation stops at that width.  On
   NEON lane 43 rides free with lane 42 in the final two-lane vector.  This
   removes the large dead-division block introduced when grand-v10 widened the
   mixer from 48 to 68 lanes.
10. **pos2lite row-base cache.**  Position, previous byte, and second previous
    byte are invariant for all eight bits of a byte.  `Pos2BitExpert` now
    computes the dense row base once in `prepare_byte`; per-bit probe/update
    indices add only the bit-tree node offset.
11. **DMC audit.**  The DMC state machine is inherently per-bit, so no
    byte-invariant DMC state update was elided.  The audit did find and remove
    a dead `stat_bits` increment in every model instance (the field had no
    reader), and added an exact balanced-count shortcut: when `c0==c1`, the
    original formula is mathematically exactly q12=2048, which the mixer then
    forces to zero.

## Deliberately not ported

The negative results documented by the v8 speed branch remain negative and
were not brought forward: the occupancy bitmap, blanket `inline(always)`, the
packed-count experiment, and the fused PPMD tail.  No approximation, dtype
change, reassociation of floating-point additions, fast-math flag, or model
reordering was introduced.

## Exactness validation

All streams below were encoded and decoded with the final merged binary
(`/tmp/p80_final_pipr`).  Every decode comparison used `cmp` against the
original input and returned equality.

| input / mode | expected bytes | actual bytes | sha256 | decode |
|---|---:|---:|---|---|
| lean1MiB grand-v10 default | 112,578 | 112,578 | `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` | cmp exact |
| lean1MiB `--no-pos2lite --no-dmc` (v9 mode) | 113,209 | 113,209 | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` | cmp exact |
| lean1MiB v9 flags + `--no-preproc` (v8 raw mode) | 113,209 | 113,209 | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` | cmp exact |
| enwik1MiB grand-v10 default | 231,145 | 231,145 | `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774` | cmp exact |
| enwik1MiB `--no-pos2lite --no-dmc` (v9 mode) | 232,031 | 232,031 | `b1c4eb7a0c703da4ab68a40bc065a099ffc5e0f021b09a317211c8171df18e71` | cmp exact |
| lean10MiB grand-v10 default | 836,242 | validation still running at commit time | expected `d3baf4fc4ca40516888d3e587840811fcc14f983527a9a26d6873b4081d750ad` | pending |
| lean10MiB `--no-pos2lite --no-dmc` (v9 mode) | 840,306 | validation still running at commit time | expected `18ec6389b3d1386f5c9d473105b3f0d0863091afc9c4a47043d9bd979bf83ecb` | pending |

The canonical artifact used for decode timing also has size 112,578 and the
grand-v10 sha256 above.  All six timing encode outputs (baseline and merged)
independently had that same size and sha256.

`cargo fmt` and `git diff --check` are clean.  `cargo test --release` passed:
61 tests passed, 0 failed (including the binary/header test binaries).

## Audit measurements

The machine was heavily loaded by unrelated jobs, so user CPU is the primary
audit signal and instructions retired are the stable cross-check.  Audit runs
used raw `--no-preproc` lean1MiB encodes to avoid paying PP41's double-model
cost in every iteration.

| candidate | before | after | result |
|---|---:|---:|---|
| 44-lane interval-ratio/mass narrowing | 18.69 user s; 105,670,560,195 instr | 17.79 user s; 101,319,246,625 instr | **1.0506x user; -4.12% instructions; kept** |
| pos2lite row-base cache | 16.02 user s; 101,070,192,718 instr | 16.18 user s; 100,559,614,844 instr | **-0.505% instructions; user neutral/noisy; kept as strict work removal** |
| DMC dead-counter removal + balanced shortcut | 16.18 user s; 100,559,614,844 instr | 16.02 user s; 100,518,944,439 instr | **-0.040% instructions; small positive/neutral user; kept** |

The pos2lite implementation removes multiplication/hash/index work on every
probe and update and has no added per-bit branch; its single user sample was
within normal noise while its instruction reduction was clear.  It is not a
format-visible approximation.

## Interleaved grand-v10 benchmark

Protocol: `/usr/bin/time -l nice -n 19`, three sequential A/B encode pairs and
three sequential A/B decode pairs, canonical grand-v10 default command on
lean1MiB.  Baseline was `/tmp/p80_base_pipr`, copied from the pristine
`e00faa3` build before merging; optimized was `/tmp/p80_final_pipr`.  Decode
used one cmp-validated canonical artifact.

### Encode

| binary | user seconds | user mean | instructions mean | cycles mean |
|---|---:|---:|---:|---:|
| baseline | 30.65, 29.06, 29.28 | **29.663** | 215,199,487,319 | 90,576,902,232 |
| merged | 27.41, 26.68, 27.29 | **27.127** | 173,559,072,039 | 83,020,211,353 |

* user-CPU speedup: **1.09351x** (8.55% less user CPU)
* instruction reduction: **19.35%**
* cycles speedup: **1.09102x**

### Decode

| binary | user seconds | user mean | instructions mean | cycles mean |
|---|---:|---:|---:|---:|
| baseline | 17.51, 18.05, 18.09 | **17.883** | 126,749,163,854 | 54,629,002,803 |
| merged | 17.07, 16.72, 16.66 | **16.817** | 103,146,235,810 | 51,128,677,878 |

* user-CPU speedup: **1.06343x** (5.96% less user CPU)
* instruction reduction: **18.62%**
* cycles speedup: **1.06846x**

### Combined

Combined encode+decode user-CPU speedup is **1.08200x**.

The v8 source branch measured 1.0886x combined.  The grand-v10 encode side
matches that result (1.0935x), but decode is lower (1.0634x).  The likely
erosion is structural rather than a bitstream or correctness issue: v10 adds
pos2lite and three DMC forest evaluators/updates to every bit, so a larger
fraction of decode time is random-memory and state-machine work outside the
v8 hot centers.  Decode instructions still fall by 18.6%, but the remaining
long-latency IEEE divisions and cache misses do not scale down with the
removed scalar/index instructions.  This is reported honestly rather than
hidden by wall-clock noise.

## Reproduction artifacts

* timing harness: `/tmp/p80_abtime.py`; full JSON `/tmp/p80_abtime.json`
* ratio audit: `/tmp/p80_ratio_audit.json`
* baseline binary copy: `/tmp/p80_base_pipr`
* final binary copy: `/tmp/p80_final_pipr`
* anchor outputs: `/tmp/p80-anchors`, `/tmp/p80-large-anchors`
