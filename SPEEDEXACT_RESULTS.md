# grand-v8 exact-speed work (p75-speed)

## Scope and invariant

This branch changes implementation scheduling, integer vectorization, and cache/
recomputation behavior only.  It does **not** change the canonical grand-v8
bitstream format or model arithmetic.  The required anchors were reproduced
byte-for-byte:

| input | compressed size | sha256 |
|---|---:|---|
| lean1M | 113,209 | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` |
| lean10M | 848,176 | `8f5f40a325dfb267c3b6731d5c7b70fcfd9d9bb39c202c73438f70181e6791b4` |

Decode round trips compare exactly (`cmp` status 0) at both sizes.  All 45
release tests pass and `cargo fmt --check` / `git diff --check` are clean.

Canonical composition under test:

`ppmd=true crown2=0x1e diet2=true copypost=2 precond=true infomass=36 wikictx=7 decay95=true ssegeom=2 reanchor=true cm2conf=true confrows_ppmd=true sparsematch=true record=false`

## Exact transformations integrated

1. **Byte-invariant binary-expert inactivity elimination.**  Wiki parser,
   entity, and stem tables are now deactivated once per byte when their
   byte-invariant activation predicate is false (`wikictx_experts.rs:429`).
   Text indirect and double-indirect inputs use the same dormant state for
   inactive byte contexts, and word-indirect inputs return without probing
   when no lexical context exists.  An inactive `BinaryContextTable::prepare`
   never mutates keys/counts and its update is a no-op, so performing that
   state transition once rather than eight times per byte is exact.

2. **Byte-invariant word-indirect key caching.**  `WordIndirectExpert` now
   snapshots its current/previous/bigram context at byte preparation
   (`crown2_experts.rs:516`, calls at `fixed.rs:4228`).  Crown2 lexical state
   is not advanced while the eight bits are coded, so the cached key is the
   same key previously recomputed at every bit.

3. **Exact awake-state memoization for dynamic byte experts.**  The interval
   mass calculation already computed `bit_p1` for match, alignment, position,
   and word-match experts.  A per-bit bitmask (`fixed.rs:3858`) records which
   of those exact calls returned `Some`; mixer sleep gates reuse the presence
   bit instead of repeating the same table probe and probability calculation.
   This records only control-flow presence, not a rounded value, and the mask
   is cleared inside every interval-mass evaluation.

4. **Mixer input snapshot elimination and fixed-lane NEON dot product.**
   The 48 mixer inputs are snapshotted once per bit (`fixed.rs:4648`) instead
   of being copied independently by the base mixer and both crown2 layer-0
   companion mixers.  The snapshot is immutable before `update_bit`, exactly
   like the old per-mixer copies.  Fixed 48-lane companion dot products use
   `dot_pairs_i16_q8_48` (`simd.rs:198`).  The helper preserves the pairwise
   `(t0*w0+t1*w1)>>8` recurrence; integer addition is associative modulo
   2^32, so horizontal reduction order cannot change the result.

5. **Exact SIMD input-ratio terms.**  `(one/parent)*4095+0.5` is evaluated in
   independent NEON lanes (`simd.rs:292`, used at `fixed.rs:4450`).  No
   addition is reassociated and no fused multiply-add is used; floor, clamp,
   integer conversion, and the zero-parent discard remain scalar and unchanged.

6. **Fused exact integer interval scans.**  The order-1 dense row, order-2
   dense row, and order-zero row are scanned once together for a bit-node
   interval (`simd.rs:318`, used at `fixed.rs:3902`).  These are integer count
   sums, so SIMD pairwise reduction is exactly associative.  This ports the
   proven p16 dense-scan idea into the grand-v8 composition.

7. **Elementwise NEON PPMD dense-level preparation.**  Order-2/order-1 u8 and
   order-zero u32 cascade rows use lane-parallel division, multiplication, and
   addition (`simd.rs:233` and `:259`, used at `ppmd_expert.rs:127` and
   `:147`).  Every symbol lane performs the same IEEE operation sequence as
   scalar.  Evaluating a zero-count lane adds +0.0; PPMD distributions are
   nonnegative, so this is bit-invisible.

8. **Compact indirect posterior lookup.**  Compact binary counts saturate at
   most 31 per side.  Their exact posterior
   `floor((n1+1)*4095/(n0+n1+2))` is now a 2KiB constant lookup
   (`text_experts.rs:713`) rather than a variable integer division for every
   active probe.

## Measurements (lean1M, Apple M1 Pro)

Protocol: sequential `nice -n 19` runs, interleaved base/opt/base/opt for
three independent pairs of both encode and decode.  The machine remained
heavily loaded (load average about 11-12 from unrelated codec jobs), so wall
time was noisy; user CPU is the primary metric and cycles are shown as a
lower-noise cross-check.  Base binary was the untouched pre-branch
`/tmp/p75_base_pipr`; opt was the final composition before the 10MiB
validation rebuild.

### User CPU seconds

| phase | base reps | base mean ± stdev | opt reps | opt mean ± stdev | speedup |
|---|---|---:|---|---:|---:|
| encode | 16.48, 15.60, 15.96 | **16.013 ± 0.442** | 14.81, 13.93, 15.42 | **14.720 ± 0.749** | **1.0879x** |
| decode | 17.22, 16.24, 17.13 | **16.863 ± 0.542** | 15.23, 14.60, 16.61 | **15.480 ± 1.028** | **1.0894x** |
| encode+decode sums | 32.877 mean |  | 30.200 mean |  | **1.0886x** |

### Hardware counter cross-check

Encode instructions fell from a mean of 107.967B to 91.531B (**15.34% fewer**);
decode instructions fell from 110.424B to 94.189B (**14.70% fewer**).

| phase | base cycles (G) | opt cycles (G) | cycle speedup |
|---|---:|---:|---:|
| encode | 48.638 ± 1.308 | 44.782 ± 2.009 | **1.0861x** |
| decode | 50.875 ± 1.200 | 46.797 ± 2.370 | **1.0871x** |

The honest integrated result is therefore **about 1.09x combined user CPU**,
not the aspirational >1.25x.  The large instruction reduction does not translate
one-for-one because the remaining workload is dominated by random indirect-table
cache traffic, long-latency FP division in PPMD/input preparation, and ordered
floating-point interval sums whose reassociation would change the bitstream.

## Diagnostic evidence and negative results

A feature-gated probe census (not used in timing builds) counted all canonical
`BinaryContextTable` prepares over a 256KiB prefix:

- total 25,165,824; inactive 4,393,312 (17.46%);
- active 20,772,512;
- found/participating 17,985,097 (86.58% of active);
- absent 2,787,415, split into both-empty 428,796, one-empty 283,621,
  both-ways-full 2,074,998.

Thus a bitmap that only proves “both ways empty” could avoid at most about 2%
of active probes and would not eliminate training insertions.  Most absent
probes hit full sets and still need exact victim selection.  A broad occupancy
filter was therefore not integrated; the profitable exact part was eliminating
byte-invariant inactive calls.

Measured experiments intentionally excluded:

- `#[inline(always)]` on binary-table prepare/update: instructions fell slightly
  but cycles/user time were neutral to worse, consistent with icache pressure.
- Packing binary count bytes/lanes: a one-run experiment regressed encode user
  time from about 15.3s to 15.8s; extra pack/unpack arithmetic outweighed the
  cache-line saving.
- Fusing all dense PPMD tail levels into one pass: bitstream-identical but a
  severe cycle regression (about 16.9s user in one encode).  The fusion
  serialized long-latency FP divisions and destroyed the independent-lane
  pipelining of the separate loops.  Only the non-reassociating elementwise
  SIMD helpers were retained.

## Exactness notes

No confidence gate, nonzero input, model count, table collision rule, training
update, or floating-point reduction order was removed or altered.  In
particular, sparse/nonparticipating indirect probes are still trained exactly;
the optimization only avoids probes whose byte-invariant inactive state already
made prepare/update provably no-ops.  SIMD is limited to integer arithmetic or
independent lanes performing the same IEEE operations.  The ordered PPMD
interval sums remain scalar because FP addition is not associative.
