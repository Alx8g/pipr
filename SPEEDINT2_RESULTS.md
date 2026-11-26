# p146 / SPEEDINT2 — second integrated exact-speed stack

## Verdict

**PASS.**  The canonical feature-off bitstream is byte-exact on all anchors, all decode artifacts compare equal, and the integrated kernel is faster than both the p135-SPEEDINT base and the preserved grand-v12 baseline.

Headline lean1m raw-kernel composite (encode+decode, 3 rotated/interleaved rounds):

| comparison | user CPU | instructions | cycles |
|---|---:|---:|---:|
| v12 / p146 | **1.25151x** | **1.33329x** | 1.24663x |
| p135 / p146 | **1.04588x** | **1.06343x** | 1.04080x |

Mode detail vs v12: encode user 1.29216x; decode user 1.21184x.  All three variants emitted lean1m raw size 111,495 with identical SHA-256, and every timed decode compared byte-equal.

## Integrated exact-neutral ingredients

1. **PRECOND algebra** (`rustmixer/src/precond.rs`, `fixed.rs`, `simd.rs`): one-multiply RMSProp recurrence; exact eps=128 reciprocal-sqrt specialization; exact nested-rounding collapse `sign*floor((abs(t*inv)+16512)/32768)`; corrected sign-symmetric NEON implementation.  A naive single biased arithmetic shift is not equivalent because 16,512 is 128 larger than the half-scale bias; this was caught and fixed by the randomized scalar/NEON differential test.
2. **Zero-input completion**: exact proof boundary `power<=496` for canonical beta 32735/32768. FITZ/bitmask scalar lane walking was measured negative, so production uses exact NEON chunk-level elimination: all-zero input chunks either advance only live power decay or are skipped entirely once all power is in the fixed-point range. Weight updates remain vectorized.
3. **DECSPEED interval compaction**: fp64 interval arrays now contain only 49 physically live lanes (identity 0..42 plus dense GAPXWORD lanes 80..82/84..86), with `INTERVAL_TO_MIXER` reverse mapping. Dead direct/firebreak lanes are no longer evaluated.
4. **DECSPEED PPMD metadata**: dense order-2, order-1, and zero-order total/distinct counts are maintained incrementally; the three 256-bin metadata reduction scans per byte are removed.
5. **FPLUT posterior LUT**: finite-domain exact `COUNT31_BIT_P1[z][o]=(o+0.5)/(z+o+1)` is used by PositionBitExpert and Pos2BitExpert; bitwise domain test compares every entry to the direct correctly rounded quotient.
6. p135's exact pairwise NEON mixer dot was already present and was retained, not duplicated.

## Canonical anchor validation

`anchor_validation.json`: `all_exact=true`.

| anchor | size | SHA-256 | decode cmp |
|---|---:|---|---|
| lean1m | 111,512 | de753c7f7ce6c035c4cec670fc2d5d176584b342b8eca965ba97df0d5a0fd265 | exact |
| enwik1m | 228,209 | 7437c470b6c0d5d9344f58f3ea891a34788c7a257ff0c4ca606b4ab3be9b1939 | exact |
| lean10m | 829,624 | 6726a7a0190c8aa72f2cbbda6e38416fad84379f8e6295a4a26de734e309da08 | exact |

Tests: release unit tests pass, 78 lib tests + 15 main tests, zero failures. `cargo fmt` and `git diff --check` pass. The only remaining compiler warning is the pre-existing unused `WordMatchExpert.mode` field.

## Container/PARCAND interaction

enwik128 canonical container, p135 base vs p146 candidate, two rotated rounds:

- combined user **1.03896x**, instructions **1.06030x**, wall 1.03709x;
- encode user 1.03309x, encode instructions 1.06068x;
- output size identical 33,103; all decode cmp true;
- encode RSS changed only 461,881,344 -> 461,209,600 bytes (about -0.15%).

Direct PARCAND arbitration inside the p146 binary (`--cand-threads 1` vs default): encode wall 2.24661x but user 0.97323x and instructions 0.99449x; RSS 211.8MB -> 462.6MB (~2.18x). This confirms PARCAND is a wall/threading tradeoff, not a user-CPU algorithmic win.

## stride4 research row (bitstream-changing, canonical OFF)

Implemented `--precond-stride 1|2|4|8`; non-1 is rejected for container streams and must be repeated on raw decode. It uses per-row visit ticks and cached exact inverse denominators. Canonical containers do not allocate a registry bit.

64KiB byte probes (all decode cmp true): lean 10,681 -> 10,671 (**-10 bytes**); enwik 18,100 -> 18,099 (**-1 byte**).

lean128k raw speed, two rotated rounds, canonical stride1 vs stride4: combined user **1.02313x**, instructions **1.02788x**; sizes 17,650 -> 17,641 (-9 bytes); all decode cmp true. This is a positive research operating point but remains explicitly noncanonical.

## Artifacts

- final binary `/tmp/p146-speedint2-work/pipr-speedint2-final`, sha256 `2ea786ffbadab1a98d47c6a2b701f4735238d6f1a4e5923db42f21eccd609eee`
- `anchor_validation.json`
- `composite_raw_1m_x3.json`
- `container_enwik128_x2.json`
- `parcand_direct_enwik128_x2.json`
- `stride_probe.json`, `stride_speed_128k_x2.json`

Measurement discipline: strictly sequential `nice -n 19` runs, rotated/interleaved rounds, decode cmp for every artifact. Host remained heavily oversubscribed, so user CPU/instructions are primary evidence.
