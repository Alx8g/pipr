# p86 decoder-safe dyadic interval-count cache

## Scope

Branch `p86-dyadic` starts from the canonical `p80-speedmerge` / grand-v10
state and implements the R-SPEEDLIT Tier-1 interval-count mechanism: scan a
sparse byte-continuation row once per byte and reuse exact dyadic interval
counts for the root plus the eight high-child bit nodes.  The compressed
bitstream, causal update order, feature bits, byte ordering, integer counts,
and downstream fp64 arithmetic order are unchanged.

This is an evaluation cache only.  Sparse continuation tables remain the
authoritative model state and continue to be updated exactly as before.  The
cache is rebuilt after all causal prepare work for a byte and before the root
interval-mass evaluation; no count is retained across the byte update.

## Mechanism

`DirectFixedPointByteMixer` now carries small 256-lane dyadic caches for the
decoder-side order-3/4/8/16 continuation tables, sparse32qs, and the six
sleeping text continuation rows.  Index zero is the root count.  Index
`(1<<j)|partial` is the count in the high child under a depth-`j` prefix.
Only 255 non-root high-child nodes exist in an eight-bit byte tree.  Low-child
masses are not queried directly in the existing codec: after a zero bit the
fp64 recurrence subtracts the high-child mass from the parent, so caching only
high children is sufficient.

Integer counts are regrouped but never approximated.  Modular unsigned integer
addition is associative and commutative, and downstream code receives the same
integer it would have received from repeated inline/overflow scans.  The fp64
coefficient order after count materialization is deliberately unchanged.
For `sparse32qs`, continuation bytes are unique, a row has at most 256 entries,
and every power-of-two weight is at most 2^31; the exact integer sum is below
2^39 and is converted once to f64.  This is exactly representable and matches
the previous exact scalar f64 sum.  `sleeping_byte_mass_from_count` preserves
the original coefficient multiply, count/denominator divide, and addition
sequence while taking an already materialized integer count.

The encoder already had plaintext-hinted path counts for order-3/4/8/16 and
sparse32qs, so those target-dependent encode paths are left unchanged.  The
target-independent cache is used for unhinted decode queries.  Text rows had
no encoder path cache, so their dyadic cache is populated and used in both
encoder and decoder.

A small exact dead-scan elision is also present: when PPMD subordinates the
primary sparse8 lane, its count is scanned only if the CM2 side input can
actually consume it.  In canonical CM2-enabled streams that side input is
normally active, so this is not the source of the canonical benchmark gain.

## Profiling and negative dense-row result

macOS `sample` profiling of the pre-change binary (`/tmp/p86_sample.txt`,
3,677 samples in a lean1MiB roundtrip) showed the repeated scan center clearly
but boundedly:

* `sparse_count_range`: 146 samples
* `sleeping_byte_mass`: 115 samples
* `masses_in_range_impl`: 150 samples, with much of that self time in dense
  SIMD/fp work rather than sparse scanning
* the largest costs remained mixer training/update, PPMD preparation, and
  other per-bit model updates

Sparse/text scan symbols therefore accounted for roughly 7% process-wide, with
a larger share attributable to decode because encode already had core-table
plaintext path counts.  This predicted a modest single-digit gain, not a
multi-x gain.

Dense order-1/order-2/zero rows were tested as a separate experimental
variant and rejected.  Those rows already use the fused contiguous NEON helper
`sum_dense_node_ranges`; replacing that with scalar cache construction cost
**112,939,772,654 instructions** versus **100,523,067,473** for the sparse-only
variant in a single decode A/B (about +12.4% instructions), with user time
17.31 s versus 16.38 s.  Dense rows are therefore deliberately not cached.
PPMD cascade preparation is also outside this mechanism.

## Exactness validation

Final binary: `/tmp/p86_final_pipr`.  Baseline binary preserved before all
edits: `/tmp/p86_base_pipr`.

| input / mode | expected bytes | actual bytes | sha256 | decode |
|---|---:|---:|---|---|
| lean1MiB grand-v10 default | 112,578 | 112,578 | `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` | cmp exact |
| enwik first 1MiB grand-v10 default | 231,145 | 231,145 | `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774` | cmp exact |

The enwik input used for validation is the canonical first 1MiB of enwik8,
sha256 `4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834`,
recovered from the prior cmp-verified anchor output.  A nearby
`/tmp/p30-enwik-1m.bin` file is the first **1,000,000** bytes rather than the
canonical 1MiB input and was not used for the final anchor claim.

`cargo test --release` passed: 50 fixed/library tests plus 12 binary/header
tests, 0 failed.  This includes `dyadic_cache_matches_sparse_range_scans`,
which compares every root/high-child dyadic cache entry against direct sparse
scans on a deterministic inline+overflow table for both raw counts and
sparse32qs power-of-two counts.

`cargo fmt` and `git diff --check` are clean.

## Interleaved benchmark

Protocol: `/usr/bin/time -l nice -n 19`, sequential interleaved A/B pairs,
canonical grand-v10 default command on lean1MiB.  The machine was heavily
loaded by unrelated compression jobs during the audit, so user CPU is the
primary signal and instructions retired are the stable cross-check.

### Encode

| binary | user seconds | user mean | instructions mean | cycles mean |
|---|---:|---:|---:|---:|
| baseline | 30.47, 31.19, 30.56 | **30.740** | 174,191,437,266 | 91,209,486,325 |
| dyadic | 30.70, 31.06, 29.01 | **30.257** | 172,618,524,820 | 89,891,381,257 |

* user-CPU speedup: **1.01597x** (1.57% less user CPU)
* instruction reduction: **0.903%**
* cycles speedup: **1.01466x**
* all six encode outputs were 112,578 bytes with the canonical lean sha256 above

### Decode

| binary | user seconds | user mean | instructions mean | cycles mean |
|---|---:|---:|---:|---:|
| baseline | 17.54, 18.25, 17.41 | **17.733** | 103,286,375,515 | 53,156,232,980 |
| dyadic | 17.23, 17.41, 16.91 | **17.183** | 100,232,675,926 | 51,461,025,290 |

* user-CPU speedup: **1.03201x** (3.10% less user CPU)
* instruction reduction: **2.957%**
* cycles speedup: **1.03294x**
* all six decode outputs were cmp-exact against the original lean1MiB input

### Combined

Combined canonical encode+decode user-CPU speedup is **1.02178x**.


## Interpretation

The result is a real but intentionally modest positive.  Decode is the
primary target and improves by 3.2% user CPU with a stable 3.0% instruction
reduction.  Encode also improves in the formal canonical measurement, but its
effect is smaller and noisier: the existing plaintext path cache already
covered the core n-gram tables, and PP41 try-both/default-container work
dilutes the end-to-end encode ratio.  The consistent instruction reduction is
therefore the stronger encode evidence; individual user seconds varied under
the heavily loaded shared machine.

The measured gain is much smaller than the profiled upper bound for total
scan elimination.  That is expected: cache construction still scans every
active row once, distributes entries into multiple dyadic nodes, and zeroes
the 256-lane row cache each byte.  The remaining mixer training, PPMD
preparation, pos2lite/DMC updates, dense-row SIMD work, and fp64/bit-tree
recurrence dominate runtime.  The cache is nevertheless strict work removal
with no bitstream or arithmetic-order change, and decode (the mission target)
shows a consistent positive result.

No further row-count census is needed to explain a null result because the
result is not null.  The census/fill-overhead question remains a valid future
optimization rather than a correctness concern: epoch-tagged or dirty-node
cache clearing could reduce fixed construction cost for very sparse rows, but
would add query/build complexity and must itself be measured.


## Reproduction artifacts

* timing harness: `/tmp/p86_abtime.py`; full JSON `/tmp/p86_abtime.json`
* baseline binary copy: `/tmp/p86_base_pipr`
* final binary copy: `/tmp/p86_final_pipr`
* final anchors: `/tmp/p86-anchors/lean-v10`, `/tmp/p86-anchors/enwik-v10`
* pre-change profile: `/tmp/p86_sample.txt`
