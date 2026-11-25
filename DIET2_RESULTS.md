# DIET2_RESULTS — memory-dieting grand-v2 without losing ratio

Mission: grand-v2 was the memory hog of the sweep (~104MB peak RSS on the
Lean first MiB, dominated by fixed-size logical tables that do not shrink for
small inputs, versus ~30MB for zstd -19).  Diet the integrated codec toward
zstd-class memory **without sacrificing bit-exactness or ratio**.  Target:
halve total memory at ≤0.5% ratio cost on the Lean first MiB.

All sizes are compressed container bytes.  `peak` is the macOS peak memory
footprint during encode.  Ratio deltas are against the original grand-v2
composition, which `--no-diet2` still reproduces bit-exactly.

## Headline result

| metric | grand-v2 baseline | p33-diet2 | delta |
|---|---:|---:|---:|
| Lean 1MiB compressed | 122,736 B | **122,685 B** | **−51 B (−0.04%)** |
| Lean 1MiB peak memory | 104.6 MB | **46.6 MB** | **−55%** |
| Lean 1MiB encode user CPU | 5.57 s | 5.07 s | −9% |
| Lean 1MiB decode user CPU | 6.19 s | 5.85 s | −5% |
| Lean 10MiB compressed | 945,145 B | 949,581 B | +4,436 B (+0.47%) |
| Lean 10MiB peak memory | 124.1 MB | **77.9 MB** | **−37%** |
| Lean 10MiB encode user CPU | 70.3 s | 53.1 s | −25% |
| Lean 10MiB decode user CPU | 67.0 s | 63.6 s | −5% |

The mission target is met with margin at 1MiB: memory is cut by more than
half while the bitstream is slightly *smaller* than baseline, because several
diet components are ratio-positive (bounded-memory adaptation is a feature,
repeating the p9 lesson).  The 10MiB regression of +0.47% stays inside the
same half-percent envelope while memory drops 37% and encode runs a quarter
faster; the memory reduction at 10MiB is smaller in relative terms because
the input/history buffers and the input-driven dense2/fullindex overflow
growth dominate the footprint there.

diet2 streams carry feature bit 14 (`0x4000`) in the header feature word, so
the decoder replays the identical geometry deterministically.  Default header
bytes are now `50 49 50 52 02 02 7f 5f` (feature word `0x5f7f`).

## Bit-exactness and compatibility

* `--no-diet2` on the Lean first MiB: **122,736 B, sha256
  `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f`** —
  identical to pre-diet grand-v2.
* `--legacy`: **135,541 B, sha256
  `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700`** —
  identical to final-merge.
* diet2 Lean 1MiB stream: **122,685 B, sha256
  `94dd4b0dcf2b0f515361c2062fbc9fbb7a677fe85ea716d5f79432621d2313ed`**.
* Pre-diet streams written before this branch (codec-1 legacy and codec-2
  `0x1f7f` grand) decode bit-identically; decode auto-detects the feature
  word, no flags needed.
* Roundtrips verified on empty/1-byte/text/zeros/ramp/random/repetitive edge
  inputs, and cross-process encode is byte-deterministic.
* `cargo test --release`: 14/14 pass.
* The FFI/hybrid path constructs the mixer with legacy options and is
  unaffected.

## What diet2 changes

Exact (bit-invisible) storage narrowing — same values, smaller words, both
sides replay the same width:

1. **match positions u64 → u32** in the copy-expert way chains.  Streams up
   to 4GiB replay identically.  Saves ~4.2MB per order-4/6/8 substrate at
   legacy geometry (~12.6MB total).
2. **mask-disabled text experts allocate inert minimum tables**: the default
   text mask never enables the previous-token-bigram continuation, so its
   real table was dead memory (−852KB).
3. **dense2 perfect-index row pointers u32 → u16** (−131KB).

Ratio-affecting geometry (behind feature bit 14):

4. **Pos2 positional experts removed.**  The phase-2/phase-4 Pos2 experts
   were 20.9MB of the 23.5MB positional memory and nearly worthless in the
   full composition: +4 B at 1MiB, +250 B at 10MiB.
5. **Positional expert counts saturate at 15 and pack as nibbles** (low
   nibble zeros, high nibble ones, one byte per context instead of two lane
   bytes).  Count-15 saturation is *ratio-positive* at both scales
   (−71 B at 1MiB, −552 B at 10MiB): faster forgetting of stale phase
   evidence.  alignmem drops 23.5MB → 1.3MB including the Pos2 removal.
6. **order-16/order-32 sparse keys truncated to 32 bits.**  Essentially free
   at both scales (−25/+2 B and +67/+4 B); saves ~4 B/slot.
7. **order-32 slots halved** (2^18 → 2^17): +29 B at 1MiB, +527 B at 10MiB
   for ~1.2MB.  The sleeping sparse32qs expert reaches few distinct contexts.
8. **text continuation tables halved**: +15 B at 1MiB, ~+1.5K B at 10MiB in
   the final composition, for ~3.8MB.
9. **dense2 rows 4096 → 2048.**  Ratio-positive at both scales (−48 B at
   1MiB, −481 B at 10MiB): bounded row memory forces adaptation.
10. **match substrate halved with smart eviction.**  Geometry 2^15 buckets ×
    4 ways (half the legacy 2^16 × 4 slots) plus a *confirmation-length and
    recency aware victim policy*: on eviction pressure the substrate keeps
    ways with the longest position chains (frequency proxy), breaking ties
    toward the most recently seen (recency proxy).  The legacy round-robin
    victim discarded hot four-deep ways as readily as stale single-hit ways;
    the scan is deterministic so encode/decode replay exactly.  The victim
    policy alone recovered 5.2K B at 10MiB at zero memory cost.

## Ablation evidence

Single-change costs, measured against the original grand-v2 composition
(positive = worse ratio).  1MiB deltas are vs 122,736 B; 10MiB deltas vs
945,145 B.

| change | 1MiB | 10MiB | verdict |
|---|---:|---:|---|
| drop Pos2 experts | +4 | +250 | adopt |
| positional countmax 15 | −71 | −552 | adopt (positive) |
| order-16 keys → 32 bits | +2 | −25 | adopt |
| order-32 keys → 32 bits | +4 | +67 | adopt |
| order-32 slots halved | +29 | +527 | adopt |
| text tables halved | +15 | +1,382 | adopt |
| dense2 rows 2048 | −48 | −481 | adopt (positive) |
| order-16 slots halved | +55 | **+4,986** | reject |
| table8 halved | +137/+211 | — | reject |
| table4 halved | +81 | — | reject |
| indirect table halved | +130 | — | reject |
| indirect quartered | +302 | — | reject |
| match buckets 2^15 ways 2, round-robin | ~+2 | **+18,759** | reject geometry |
| match ways 1 / buckets 2^14 | +84/+124 | ~+11K/+12K | reject |
| match chain 2 | +83 | — | reject |
| drop order-4 substrate | +156 | — | reject |
| drop order-6 substrate | +620 | — | reject |
| order-8 keys → 32 bits | +1,967 | — | reject (keys must stay wide) |
| dense2 rows 512/256 | **−557/−452** | **+23K class** | reject: small-input artifact |

The dense2-512 row experiment is the important methodological warning: tiny
row arenas look excellent on the first MiB (local adaptation dominates) but
regress badly at 10MiB (+23K B class).  Every adopted component was therefore
validated at both scales; several memory savings that are free at 1MiB
(match-capacity cuts above all) are expensive at 10MiB because open-addressed
substrates lose coverage once the distinct-context count exceeds capacity.

Victim-policy comparison at 10MiB, fixed half-memory geometry
(2^15×4 = 2^16×2 slots):

| geometry/eviction | 10MiB size |
|---|---:|
| buckets 2^15 ways 2, round-robin | 974,258 |
| buckets 2^16 ways 2, round-robin | 962,083 |
| buckets 2^16 ways 2, len/recency victim | 956,931 |
| buckets 2^15 ways 4, len/recency victim | **955,191** |

Associativity (ways) beats capacity (buckets) at fixed memory, and the
len/recency victim is worth ~5.2K B at fixed geometry.  (These four numbers
were measured in a context that still halved order-16 slots; the final
package keeps full order-16 slots, which is worth most of the remaining gap
to the 949,581 B final result.)

## Logical memory report (1MiB encode, final diet2)

```text
dense2=663552B rows=2048  table4=1114112B  table8=4980736B  backoff3=360448B
table16=7864320B  table32=1179648B  indirect=2752512B  bitsse=63488B
match substrates=4227072B x3 orders  alignmem=1315800B
text tables: wordcur=983040B wordprev=491520B wordbigram=208B(inert)
             wordcurprev=851968B nest=983040B tag=491520B
```

Baseline comparison: table16 was 9,961,472 B, table32 3,407,872 B, match
substrates 8,454,144 B each (after the exact u32 narrowing), alignmem
23,521,200 B, text tables roughly double.

## Reproduction

```sh
cd rustmixer && cargo build --release
target/release/pipr c lean1m.bin out.pz        # diet2 default
target/release/pipr c --no-diet2 lean1m.bin out.pz  # original grand-v2
target/release/pipr d out.pz out.bin           # auto-detects geometry
```
