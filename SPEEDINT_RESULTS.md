# SPEEDINT — integrated speed validation (p135)

## Verdict

**POSITIVE.** This branch integrates the bit-exact speed work on top of `p101-grandv12` (`e1742ff`) without changing the canonical container format or decode output.  The final integrated binary is byte-exact on the anchor corpus and every decode validation uses `cmp`/byte equality.

The final source keeps:

1. **SIMDPROTO** — exact NEON mixer/preconditioner training updates plus the exactly narrowed u32 preconditioner power state.
2. **MEMSPEED packed binary tables** — only the proven packed AoS binary-context layout; the unproven aligned allocator, SSE q4 controls, mem-diagnostics production surface, and packed sparse rows from that experiment are not included.
3. **CACHELAY packed sparse rows** — after direct integrated arbitration; see conflict-resolution evidence below.
4. **PARCAND** — independent complete candidate encodes overlapped by scoped worker threads for inputs at most 32 MiB, with `--cand-threads 1|2|3` control.
5. **DYADIC** — already present in the grand-v12 base; no port was needed.

## Provenance

| ingredient | source branch / commit | disposition |
|---|---:|---|
| grand-v12 base | `p101-grandv12` / `e1742ff` | integration base |
| SIMDPROTO | `p111-simdproto` / `1f6dcf7` | integrated directly, then adapted to current source formatting |
| MEMSPEED | `p113-memspeed` / `185ded6` | selectively integrated: packed binary table only |
| CACHELAY | `p92-cachelay` / `a6814ed` | forward-ported from v10-era layout to current sparse table |
| PARCAND | `p95-parcand` / `83628c9` | forward-ported around grand-v12 candidate selection and E8E9 reuse |
| DYADIC | already in `e1742ff` | verified present; no change |

## Implementation notes

### SIMDPROTO

`src/simd.rs` contains exact four-lane NEON implementations of `train_update_i16` and canonical preconditioned i16/u32 training.  Dispatch remains bit-exact because each lane performs the same wrapping/scaling/clamping sequence as the scalar path; lane order does not mutate any shared state.  `src/fixed.rs` stores preconditioner power as u32 and uses the canonical helper.  The optional `lane-stats` feature is off in the default build.

Prior isolated evidence on the same host: lean128 encode user ratio about `0.9155` and instructions ratio `0.8216`; lean1m encode user ratio `0.8938` and instructions ratio `0.8262`, with identical compressed streams and decode `cmp` success.

### MEMSPEED packed binary table

`src/text_experts.rs` uses one unpadded byte arena for binary-context keys plus count pairs.  Entries are compact 10-byte ordinary / 12-byte scaled records using explicit unaligned little-endian scalar accesses.  This removes the old 16-byte stride and padding while preserving logical count arithmetic exactly.  The aligned allocator experiment, SSE q4 experiment, production memory diagnostics, and p113 packed sparse rows are deliberately absent.

The p113 standalone combined user measurement was positive (about `0.9261` time ratio, roughly `1.079x` throughput), although its retired-instruction counter was contaminated by system time/page-reclaim artifacts.  The packed binary table was retained because it is small, logically exact, and interacts cleanly with the integrated tree.

### CACHELAY packed sparse rows

`src/diet_experts.rs` replaces the sparse-count table's parallel arrays with packed per-slot rows in one unpadded backing arena: key, total, entry count, optional match metadata, then interleaved byte/count pairs.  The overflow arena and all count arithmetic are unchanged; no prefetching is used.

A direct integrated arbitration was required because the old p113 experiment conflated packed sparse rows with allocator/memstats/SSE-q4 changes and its instruction data were contaminated.  The final arbitration compared two otherwise identical integrated binaries, differing only in sparse-row layout.

### PARCAND

`src/main.rs` adds `--cand-threads 1|2|3`.  Each candidate worker performs a complete independent raw/PP41/E8E9 encode into its own output vector.  Scoped threads pull candidate indices from a mutexed queue; the main thread also performs candidate work, so at most `cand_threads - 1` extra OS threads are spawned.  Results are reassembled in canonical raw/PP41/E8E9 precedence.  The default is three candidate workers for inputs up to 32 MiB and sequential candidate evaluation above that limit unless explicitly overridden.  `--no-e8e9` is respected, and byte-identical E8E9 output still reuses rather than recompresses the PP41 stream.

### DYADIC

No integration change was needed.  The base already contains dyadic sparse-order caching and the bit-exact scan-equivalence test.

## Exactness validation

- `cargo fmt --check`: pass.
- `git diff --check`: pass.
- `cargo test --release`: **72/72 library tests pass, 15/15 binary tests pass**.
- SIMD randomized scalar/NEON exactness tests pass.
- Dyadic cache scan-equivalence test passes.
- Small-file smoke output is byte-identical across `--cand-threads 1`, `2`, and `3`.
- enwik128 smoke output is byte-identical across candidate-thread schedules; final decode round-trip passed.
- CACHELAY arbitration compressed streams were byte-identical and all decode comparisons passed.

### Anchor triad

Final binary `sha256 bf64365c8a6cfee7c136324d1872736407139f1c2a56f7862c2b057e5901cbd2`, default canonical encode/decode, exact output size+hash and full decode byte equality:

| input | input sha256 | compressed size | compressed sha256 | decode cmp |
|---|---|---:|---|---|
| lean1m (`/tmp/p30-lean1m.bin`) | `f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6` | 111,512 | `de753c7f7ce6c035c4cec670fc2d5d176584b342b8eca965ba97df0d5a0fd265` | pass |
| enwik1m (`/tmp/p53-work/enwik1m.bin`) | `4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834` | 228,209 | `7437c470b6c0d5d9344f58f3ea891a34788c7a257ff0c4ca606b4ab3be9b1939` | pass |
| lean10m (`/tmp/p30-lean10m.bin`) | `a3c2fa2987f06c0d9ddad33c574affe24e2a9c76ed1aaba24f767b542552c40f` | 829,624 | `6726a7a0190c8aa72f2cbbda6e38416fad84379f8e6295a4a26de734e309da08` | pass |

Anchor-validation peak encode memory was 300.7 MiB (lean1m), 528.0 MiB (enwik1m), and 384.3 MiB (lean10m).  These are correctness runs under external load, not controlled speed rows.

## CACHELAY arbitration

The clean integrated arbitration used three interleaved lean1m raw-kernel rounds.  `base` below is the integrated binary **with** CACHELAY packed sparse rows; `cand` is the otherwise identical integrated binary with the original parallel-array sparse table.  Both produced the same 111,495-byte raw payload (`sha256 c3267f51d01844d0894c6402a580f75f3ac5a709e8622f5c8c75630ff8627ca3`), and every decode comparison passed.

| metric | encode base/cache | encode no-cache | decode base/cache | decode no-cache |
|---|---:|---:|---:|---:|
| user CPU s, mean of 3 | 22.9167 | 23.4800 | 23.7000 | 24.8700 |
| instructions, mean of 3 | 114.391B | 114.025B | 115.366B | 114.791B |
| cycles, mean of 3 | 67.645B | 69.570B | 70.505B | 74.263B |
| RSS MiB, mean of 3 | 147.2 | 147.1 | 146.7 | 146.9 |

Time ratios are `base/cand`, so values below 1 favor CACHELAY:

- encode user ratio `0.9760` (`1.0246x` speedup),
- decode user ratio `0.9530` (`1.0493x` speedup),
- combined user ratio `0.9642` (`1.0372x` speedup),
- combined cycle ratio `0.9605` (`1.0411x` speedup),
- combined instruction ratio `1.0041` (CACHELAY executes about 0.4% more retired instructions but wins on user time/cycles through locality).

A separate 128 KiB one-round arbitration had the same sign but was not treated as decisive.  An earlier lean1m one-round run had severe system-time/page-reclaim contamination and was superseded by the cleaner three-round run.  Therefore **CACHELAY is retained**, but its benefit is documented as small rather than extrapolated multiplicatively.

## Composite raw-kernel speed versus grand-v12

Primary composite comparison: lean1m raw kernel, three interleaved rounds, `nice` sequential execution, exact canonical flags (`--raw --no-preproc --no-e8e9`; decode adds `--length 1048576`).  `base` is the preserved grand-v12 binary (`sha256 179b1a5151d18b6bc577f8460163e2e9e2136b1c3f382e9d90733e6f8e19690f`); `cand` is the final SPEEDINT binary (`sha256 bf64365c8a6cfee7c136324d1872736407139f1c2a56f7862c2b057e5901cbd2`).  Ratios are baseline/final, so values above 1 are speedups.

| metric | encode baseline | encode final | encode ratio | decode baseline | decode final | decode ratio |
|---|---:|---:|---:|---:|---:|---:|
| user CPU s, mean of 3 | 31.0067 | 24.9467 | **1.2429x** | 30.0233 | 25.1100 | **1.1957x** |
| instructions, mean of 3 | 144.789B | 114.608B | **1.2633x** | 143.907B | 114.827B | **1.2532x** |
| cycles, mean of 3 | 95.886B | 74.780B | **1.2822x** | 89.522B | 74.930B | **1.1948x** |
| RSS MiB, mean of 3 | 146.8 | 146.8 | ~1.00x | 146.6 | 147.0 | ~1.00x |

Per-round user ratios were encode `1.3436x / 1.1971x / 1.2012x` and decode `1.1924x / 1.1980x / 1.1962x`.  The first encode round had higher baseline system time; the subsequent cleaner rounds still show about 1.20x user speedup.  Combined means:

- **user CPU: 1.2192x**,
- **retired instructions: 1.2583x**,
- **cycles: 1.2385x**,
- wall in this noisy shared-host run: `1.2847x` (reported but not used as primary evidence).

Both binaries emitted exactly the same 111,495-byte raw payload (`sha256 c3267f51d01844d0894c6402a580f75f3ac5a709e8622f5c8c75630ff8627ca3`) in every round, and all decode outputs compared byte-equal.  This is the central positive composite result: it is smaller than a naive product of the best isolated claims, but it is a real integrated improvement rather than benchmath.

## Container/PARCAND wall-time and memory behavior

Container-mode comparison used the first 128 KiB of enwik1m, two interleaved rounds, default candidate selection (raw + PP41 + E8E9), and default candidate threading.  Thus baseline encoded candidates sequentially while final used up to three candidate workers.  Compressed outputs were byte-identical (`33,103` bytes, `sha256 84dd8b02cfcabf2d2b29a3b81544c287ed5b2b107696299042fe2aa5d87aea9c`) and all decode comparisons passed.

| metric | encode baseline | encode final | ratio baseline/final |
|---|---:|---:|---:|
| user CPU s, mean of 2 | 10.905 | 9.180 | **1.188x** |
| wall s, mean of 2 | 15.520 | 6.720 | **2.310x** |
| instructions, mean of 2 | 51.183B | 41.851B | **1.223x** |
| RSS MiB, mean of 2 | 211.0 | 426.2 | final **2.020x** |
| peak memory MiB, mean of 2 | 219.1 | 447.8 | final **2.044x** |

Decode is single-stream in both binaries, so its memory is unchanged; final decode user CPU was `3.245 s` versus `4.080 s` baseline (`1.257x`) in this small-input run.  Combined encode+decode wall ratio was `1.984x` on this noisy shared host.  The wall gain is the intended PARCAND trade: candidate CPU work is overlapped, while peak encode memory approximately doubles because independent candidate model/output states coexist.  User CPU still improves because SIMDPROTO/MEMSPEED/CACHELAY reduce the work inside every candidate.

A direct final-binary schedule comparison isolates PARCAND from the other speed ingredients.  On the same enwik128 input, three interleaved rounds compared final `--cand-threads 1` with final default/auto threading; outputs were again byte-identical and decode comparisons passed.  Sequential encode user/wall/RSS were `7.517 s / 8.697 s / 182.8 MiB`; parallel encode user/wall/RSS were `7.700 s / 4.073 s / 439.2 MiB`.  Thus PARCAND itself gave **2.135x encode wall speedup**, cost about **2.40x encode RSS** (peak memory `185.2 -> 447.8 MiB`, about `2.42x`), and had approximately neutral user CPU (`+2.4%`, within small scheduling/allocator overhead).  Decode rows were unchanged as expected.

The memory cost is bounded by design: at most three candidates, only for inputs up to 32 MiB by default, and `--cand-threads 1` restores the historical sequential schedule exactly.  Inputs above 32 MiB default to sequential candidate evaluation unless the user explicitly overrides.

## Memory notes

- SIMDPROTO reduces mixer preconditioner power state from u64 to u32.
- MEMSPEED packed binary rows reduce binary-context table stride from 16 bytes to 10/12 bytes.
- CACHELAY packed sparse rows preserve logical entries while keeping hot key/count metadata contiguous in the sparse-table arena.
- PARCAND intentionally trades memory for wall time by constructing independent candidate outputs concurrently.  Prior p95 measurements were lean1MiB peak/memory about `+71%`, enwik1MiB about `+179%`, lean10MiB about `+56%`; user CPU was approximately neutral while wall time improved about `1.7-2.1x` on multi-candidate inputs.  Fresh final-binary numbers are in the container section.

## Remaining limitations

- The machine was externally time-shared; all primary comparisons were interleaved and run under `nice`, but wall time remains less reliable than user CPU.
- macOS retired-instruction counters can be perturbed by system time/page reclaims.  Rows with visibly high sys time are identified rather than hidden.
- PARCAND wall gain applies only when more than one distinct candidate is actually encoded.  Raw-kernel measurements intentionally bypass candidate parallelism.

## Local evidence artifacts

Measurement JSON/log artifacts from this run are under `/tmp/p135-speedint-work/`: `cache_arbitration_1m_x3.json`, `composite_raw_1m_x3.json`, `container_enwik128_x2.json`, `parcand_direct_enwik128_x3.json`, `anchor_validation.json`, `cargo_test_final.log`, and the interleaved `.time` files referenced by the harnesses.
