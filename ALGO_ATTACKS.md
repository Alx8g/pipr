# ALGO_ATTACKS — algorithmic assumption attacks on the fixed-point memory-diet codec

Branch `p19-algo-attacks`, based on `final-merge`.  Mission: attack the
algorithmic assumptions nobody questioned, measuring the ratio-cost-vs-speed-gain
pareto for each on the 1 MiB corpus slice (`slice1m.bin`, first 1 MiB of
`data/ns_corpus.bin`), honestly, with cmp-exact self-consistent roundtrips for
every variant.

## Measurement methodology (read before trusting any number here)

* The dev machine is **heavily oversubscribed** (load average ~18 on 10 cores,
  several swarm agents benchmarking in parallel).  Wall-clock times are
  meaningless, so all times reported here are **per-process CPU time**
  (user+system via `RUSAGE_CHILDREN`), which is robust to scheduling
  interference.  Variants were measured **round-robin** (each variant once per
  round, 3-4 rounds) so machine-wide load spikes hit all variants roughly
  equally; best CPU time across rounds is kept.  Residual noise is about
  ±5-8% of the time value; treat time differences smaller than that as noise.
* Compressed sizes are exact integers, deterministic, and noise-free.
* Baseline control: variant 0 encodes bit-for-bit to the documented
  `final-merge` stream (SHA-256 `5013d7db…29b700` at 1 MiB, and 1,127,361
  bytes at 10 MiB — both exactly reproduced).
* The original pre-attack binary measured 2.46 s CPU vs 2.47 s for the new
  variant-0 binary on the same 1 MiB encode: the refactor itself is speed-neutral.

## Harness

Every attack is a numbered **variant** stored in container header byte 7, so
files are self-describing and decode replays the identical configuration
(`pipr c --variant N` / `pipr d` reads it back).  Variant 0 is bit-for-byte the
baseline format.  Implementation: `rustmixer/src/fixed.rs`
(`AttackConfig`, `attack_config_for_variant`), `diet_mixer.rs`
(`update_statistics_controlled`, `drop_tables`), `diet_experts.rs`
(`for_each_overflow_while`, scratch-arena reuse in `remove_head_pos` /
`remove_with`).

Profile of the baseline at 1 MiB (macOS `sample`, ~3700 samples): sparse-table
interval scans `sparse_count_range` **37%**, table `probe` **21%**,
`slot_for_update` **15%**, `masses_in_range` self (dense scans + fp64) **9%**,
`increment` 3%, paq mixer weight update **0.3%**.  This profile predicts the
outcome of every attack below.

## Results: 1 MiB corpus slice (135,541 bytes / 2.47 s enc CPU baseline)

### Attack 1 — lazy mixer weight updates (train every K bits) — DEAD END

| variant | K | bytes | ratio cost | enc CPU | verdict |
|---|---:|---:|---:|---:|---|
| 0 | 1 (base) | 135,541 | — | 2.47 | — |
| 1 | 2 | 559,250 | **+313%** | 2.53 | catastrophic |
| 2 | 4 | 766,122 | +465% | 2.61 | catastrophic |
| 3 | 8 | 866,221 | +539% | 2.61 | catastrophic |

The assumption "the mixer must retrain on every single bit" is **load-bearing,
not wasteful**.  Two independent reasons, both measured:

1. The paq weight update costs only **0.3% of runtime** — there is no speed to
   win here no matter what.  Attacking it for speed was misconceived.
2. Training is per bit-position (8 independent weight vectors).  Byte-aligned
   lazy training with K ∈ {2,4,8} trains only bit positions ≡ K−1 (mod K);
   the other positions keep their initial uniform weights forever, so half or
   more of the bit positions never adapt at all.  K=8 trains only bitpos 7 and
   is worst, exactly as this model predicts.

### Attack 2 — aggressive expert sleeping

**Absolute thresholds (variants 4/5/6, |w| < 32/64/128 in every position):
total no-op.**  Output streams are byte-for-byte identical to baseline at all
three thresholds.  Cause, measured with `weights_probe`: trained weight
magnitudes reach thousands to ±30,000 within 32 KiB, so no expert is ever
below threshold in *all eight* positions after the first few hundred bytes.
Any absolute threshold above 128 deadlocks at cold start (all weights start at
128, sleeping experts can never train, so nothing ever wakes) — the design is
intrinsically broken.  Dead end, documented so nobody retries it.

**Relative thresholds (variants 15/16/17): expert sleeps for the byte when
`max|w_e|` × S < `max|w_all|`, S ∈ {4,8,16}** — scale-invariant, no cold-start
deadlock:

| variant | S | bytes | Δ bytes | enc CPU |
|---|---:|---:|---:|---:|
| 15 | 4 | 138,135 | +2,594 (+1.9%) | 2.23 (−10%) |
| 16 | 8 | 136,674 | +1,133 (+0.8%) | 2.30 (−7%) |
| 17 | 16 | 136,703 | +1,162 (+0.9%) | 2.35 (−5%) |

Real but modest speed for real ratio cost — and sleeping is permanent
(frozen weights can never recover), so experts retire early and stay retired.
At S=16 the size is byte-identical to the `--no-zoo32` ablation (136,703),
evidence that sparse32qs is retired almost immediately.  Not free.  Note the
speed win is small partly because sleeping skips evaluation scans but not the
per-byte table probes and updates.

**Weight-probe facts** (1 MiB, final matrix): backoff weights are large
**negative** (−21,000…−30,000): the mixer uses backoff as a subtraction
reference because every other expert's mass already includes backoff mass.
sparse4 weights are small and sign-flipping (max |w| 5,772 vs global ~29,700) —
the weakest expert, consistent with the pruning results below.

### Attack 3 — count-update skipping at extreme confidence — WINNER

Rule: a byte whose **every bit** was predicted correctly with extreme
confidence (12-bit pr ≤ M for a 0-bit, ≥ 4096−M for a 1-bit) skips all sparse
open-addressed table updates (order-3 backoff table, central order-4/8/16/32
tables including exact-match metadata).  Dense order-1/order-2 counts,
zero-order statistics, history ring, rolling hashes, and position still
advance exactly.  Skip rates measured on the slice: 48% at M=128, 56% at
M=256, 64% at M=512, 72% at M=1024.

| variant | margin M | bytes | Δ bytes | enc CPU | dec CPU |
|---|---:|---:|---:|---:|---:|
| 37 | 8 | 135,435 | **−106** | 2.14 | 2.34 |
| 36 | 32 | 135,213 | **−328** | 2.12 | 2.17 |
| 35 | 64 | 135,164 | **−377** | 2.11 | 2.30 |
| 7 | 128 | 135,327 | **−214** | 2.10 | 2.11 |
| 8 | 256 | 136,323 | +782 | 2.26 | 2.08 |
| 9 | 512 | 139,371 | +3,830 | 2.13 | 2.06 |
| 10 | 1024 | 146,489 | +10,948 | 2.21 | 2.03 |

**Strict margins (M ≤ 128) are better than baseline on both axes
simultaneously: smaller stream AND ~12-15% less CPU.**  Looser margins skip
bytes the model still needs to learn from and cost real ratio.

Robustness across diverse files (1 MiB each, M=128 / M=64 Δ bytes vs baseline):

| file | base bytes | M=128 Δ | M=64 Δ |
|---|---:|---:|---:|
| enwik8 | 271,256 | −403 | −287 |
| silesia/dickens | 261,680 | −691 | −444 |
| silesia/ooffice | 512,038 | −169 | −133 |
| silesia/osdb | 331,504 | +1,159 | **+44** |
| silesia/reymont | 185,134 | −314 | −314 |
| silesia/x-ray | 548,101 | −6 | −1 |
| ns_corpus | 135,541 | −214 | −377 |

M=64 is ratio-neutral-or-better on all seven files (worst case +44 bytes =
+0.013% on binary-ish osdb).  M=128 mostly better but +0.35% on osdb.

**Scale validation (10 MiB ns_corpus, exact container sizes, v7 cmp-roundtrip-verified):**

| variant | 10 MiB bytes | Δ vs baseline 1,127,361 |
|---|---:|---:|
| v45 prune-only | 1,127,138 | −223 (−0.02%) — pruning does not scale at all |
| v36 confskip M=32 | 1,115,301 | −12,060 (−1.1%) |
| v35 confskip M=64 | 1,107,817 | −19,544 (−1.7%) |
| v48 prune+M64 | 1,107,957 | −19,404 |
| v46 prune+M128 | 1,103,799 | −23,562 |
| **v7 confskip M=128** | **1,103,125** | **−24,236 (−2.15%)** |

Full margin ladder at 10 MiB: M=32 −12,060; M=64 −19,544; **M=128 −24,236
(optimum)**; M=256 −22,621; M=512 −3,895.  The improvement grows with scale,
the optimal margin shifts upward with scale (M=64 at 1 MiB → M=128 at
10 MiB — more saturated counts make moderately-confident bytes redundant too),
and pure M=128 beats every prune combo — pruning contributes nothing at scale.

**Control experiment — confidence targeting is everything (variant 38).**
Skipping every second byte regardless of confidence (flat 50% rate, slightly
above the 48% rate M=128 exhibits on this corpus) costs **+22,343 bytes
(+16.5%)** — catastrophic — while confidence-targeted skipping at the same
rate is slightly better than baseline.  The value is entirely in *which*
bytes skip: ultra-confident correct bytes carry no new information (their
counts are already dominant/saturated), while uncertain bytes are exactly
where the tables must keep learning.  Mechanism consistent with all evidence:
counts saturate at 31 and hitting the cap halve-rescales the whole slot,
destroying tail-count resolution; ultra-confident bytes are the repetitive
high-count continuations whose increments mostly accelerate rescale churn.
Skipping them preserves tail information and implements a saturation-aware
learning-rate decay.  At 10 MiB counts saturate far more, hence the bigger win.

### Attack 4 — capped interval-mass lane scans (top-N entries) — NOT FREE

Scan at most N entries (inline first, then overflow in insertion order) per
sparse-table interval query; remaining entries treated as zero mass.

| variant | cap N | bytes | Δ bytes | enc CPU |
|---|---:|---:|---:|---:|
| 11 | 2 | 155,398 | +19,857 (+14.7%) | 2.03 (−18%) |
| 12 | 4 | 148,964 | +13,423 (+9.9%) | 2.05 (−17%) |
| 13 | 8 | 143,190 | +7,649 (+5.6%) | 2.14 (−13%) |
| 14 | 16 | 138,784 | +3,243 (+2.4%) | 2.22 (−10%) |

Long overflow chains in hot slots are real scan cost (attack-3-confirmed
profile: scans dominate even after update skipping), but truncating them is
expensive ratio-wise: insertion order is not count order, so a late-arriving
dominant continuation sits in the tail and gets dropped.  The tradeoff is
strictly worse than attack 3, which is free.  Dead end in this form; a
count-ordered or count-aware-truncated scan (approximating rather than
dropping tail mass) is the only version worth a future retry.

### Attack 5 — pruning experts in the fixed-point dieted design — zoo wins do NOT transfer

Single-expert pruning ablations (expert input forced to zero; tables still
probed/updated, so time savings are scans only):

| variant | pruned | bytes | Δ bytes | enc CPU |
|---|---|---:|---:|---:|
| 20 | exact4 | 137,803 | +2,262 (+1.7%) | 2.36 |
| 21 | exact8 | 135,783 | +242 (+0.2%) | 2.35 |
| 22 | exact16 | 135,525 | **−16** | 2.32 |
| 23 | sparse2 | 136,758 | +1,217 (+0.9%) | 2.31 |
| 24 | sparse4 | 135,467 | **−74** | 2.37 |
| 25 | sparse8 | 138,463 | +2,922 (+2.2%) | 2.17 (−12%) |
| 26 | sparse16 | 136,525 | +984 (+0.7%) | 2.23 (−10%) |
| 27 | backoff | 137,112 | +1,571 (+1.2%) | 2.42 |
| 28 | sparse32qs | 136,703 | +1,162 (+0.9%) | 2.38 |

* **exact16 and sparse4 are both worthless-to-harmful in the fixed-point
  bit-tree design**: pruning either *improves* the stream.  The old byte-mixture
  zoo evidence does not transfer, exactly as suspected.
* sparse8 is the single most valuable expert (+2.2% if pruned) and also the
  most expensive evaluation scan — no free lunch there.
* exact16 vs sparse16 are **complements, not substitutes**: joint pruning of
  both (v50) costs +3,330 — exactly the cost of dropping the whole order-16
  table (v32, same byte count 138,871) — far more than the sum of the single
  prunings (−16 +984).  exact16's spike covers the ultra-confident cases that
  sparse16's counts would otherwise blur.

**Whole-table elimination** (no probe, no update, no scan — the full cost of
a table):

| variant | dropped | bytes | Δ bytes | enc CPU | dec CPU |
|---|---|---:|---:|---:|---:|
| 32 | order-16 | 138,871 | +3,330 (+2.5%) | 1.88 (−24%) | 2.02 (−21%) |
| 33 | order-8+16 | 157,569 | +22,028 (+16%) | 1.62 (−34%) | 1.70 |
| 34 | order-4+8+16 | 205,259 | +51.4% | 1.24 (−50%) | 1.35 |

Big speed, real ratio cost — a legitimate pareto tradeoff for a speed-critical
mode, but not free.

### Combinations with the attack-3 winner

| variant | config | bytes | Δ bytes | enc CPU |
|---|---|---:|---:|---:|
| 45 | prune exact16+sparse4 | 135,454 | −87 | 2.38 |
| 46 | +confskip M=128 | 135,306 | **−235** | 2.04 (−17%) |
| 48 | +confskip M=64 | 135,113 | **−428** | 2.18 (−12%) |
| 47 | prune +exact8 too | 135,900 | +359 | 2.40 |
| 40 | M=128 + scan cap 16 | 138,713 | +3,172 | 1.80 (−27%) |
| 42 | M=128 + sleep ratio 8 | 136,441 | +900 | 1.95 (−21%) |
| 43 | M=128 + drop16 | 138,598 | +3,057 | 1.76 (−29%) |
| 51 | M=64 + drop16 + prune sparse4 | 138,374 | +2,833 | 1.93 (−22%) |

**10 MiB validation of the champions** (baseline 1,127,361):

| variant | 10 MiB bytes | Δ vs baseline |
|---|---:|---:|
| v35 confskip M=64 | 1,107,817 | **−19,544 (−1.7%)** |
| v48 prune+confskip M=64 | 1,107,957 | −19,404 |
| v46 prune+confskip M=128 | 1,103,799 | **−23,562 (−2.1%)** |

Scale flips the ranking: M=64 is best at 1 MiB, but M=128+pruning wins at
10 MiB because saturation — and therefore the value of skipping — increases
with scale.  Both dominate baseline on both axes at both scales.

## Final interleaved timing (4 rounds round-robin, best CPU, 1 MiB)

| variant | config | bytes | Δ ratio | enc CPU | dec CPU |
|---|---|---:|---:|---:|---:|
| 0 | baseline | 135,541 | — | 2.27 | 2.32 |
| 7 | confskip M=128 | 135,327 | −0.16% | 2.01 (−11.5%) | 2.06 (−11%) |
| 35 | confskip M=64 | 135,164 | −0.28% | 2.12 (−7%) | 2.18 (−6%) |
| 46 | prune exact16+sparse4 + M=128 | 135,306 | −0.17% | 1.99 (−12.4%) | 2.08 (−10%) |
| 48 | prune exact16+sparse4 + M=64 | 135,113 | **−0.32%** | 2.11 (−7%) | 2.08 (−10%) |

All five measured in one interleaved session; baseline CPU here (2.27 s) is
lower than the solo calibration (2.47 s) because machine load fluctuates —
only intra-table comparisons are meaningful.  M=128 variants skip more bytes
and are correspondingly faster than M=64; M=64 keeps the better ratio.

## INTEGRATION-READY

**Variant 46 / 48 family — confidence-skipping count updates (M=64 or M=128)
plus pruning exact16 and sparse4** — smaller AND faster at both scales,
cmp-exact, deterministic cross-process, edge-case clean:

* ratio: −0.2…−0.3% at 1 MiB, **−1.7…−2.1% at 10 MiB** (improves with scale);
* speed: 7-12% less CPU on both encode and decode at 1 MiB (interleaved,
  conservative), with larger wins in the single-sweep measurements;
* robustness: ratio-neutral-or-better on enwik8 + 5 silesia files for pure
  confskip M=64 (worst case +0.013%);
* verifications: empty/1B/text/zeros/ramp/random/repetitive roundtrips PASS,
  cross-process double-encode byte-identical PASS, separate-process 1 MiB
  decode cmp PASS, cargo tests 8/8 PASS, Python `--codec mixer` CLI PASS.

**Cross-file validation of the prune combos (Δ bytes vs baseline, 1 MiB):**

| file | v46 (prune+M128) | v48 (prune+M64) | pure M=64 (v35) |
|---|---:|---:|---:|
| enwik8 | −319 | −202 | −287 |
| dickens | −263 | −73 | −444 |
| ooffice | −800 | −761 | −133 |
| osdb (binary) | **+1,792** | **+444** | +44 |
| reymont | −294 | −333 | −314 |
| x-ray (binary) | **+1,398** | **+1,397** | −1 |

The pruning half of the combo is **corpus-type-dependent**: exact16+sparse4
are dead weight on text-like data but carry real value on executables/binary
data (x-ray +0.26%, osdb +0.13-0.5%).  Pure confidence skipping without
pruning is the only variant that is ratio-safe everywhere measured.

**Final recommendation:**

* **Unconditionally integration-ready: pure confidence-skip, no pruning.**
  Ratio-neutral-or-better on every file tried (7 files), strictly better at
  corpus scale, 6-12% less CPU encode and decode.  Margin choice:
  * **M=128 (variant 7)** — the best measured configuration at scale:
    **−24,236 bytes (−2.15%) at 10 MiB**, better even than the prune combos;
    worst case +0.35% on binary osdb at 1 MiB.
  * **M=64 (variant 35)** — the conservative choice: worst case +0.013%
    anywhere, still −1.7% at 10 MiB.  Recommended when inputs may be
    binary-ish; M=128 when inputs are text-like or large.
* **Text-only upgrade: add exact16+sparse4 pruning (variants 46/48)** for
  another ~0.1-0.3% on small text-like corpora — but it costs real bytes on
  binary inputs and does not even win at 10 MiB (pure M=128 beats it there),
  so it is *not* recommended as a default.

Also bit-exact-free and already in the tree (same SHA-256 as baseline,
integration-ready but admittedly small): merged backoff/sparse4 order-4 scan,
scratch-arena reuse in `remove_head_pos`/`remove_with` (kills per-replacement
malloc/free churn).

## Dead ends documented (do not retry without new evidence)

* Lazy mixer weight updates at any K — 0.3% cost center, catastrophic ratio
  because per-position adaptation matters.
* Absolute-weight sleeping thresholds — provably inert or deadlocking.
* First-N insertion-order scan caps — insertion order is not count order;
  tail truncation loses dominant continuations.
* exact8/sparse8/sparse32qs pruning — all ratio-positive contributors.

## Open follow-ups (measured but not yet attacked)

* After confskip, the remaining cost is ~37% sparse interval scans (hot-slot
  overflow chains) + ~30% table probes (cache misses on multi-MB tables) +
  fp64 divisions in `bit_prob`.  Bit-exact accelerations visible but
  unimplemented: byte-sorted/count-ordered entry layout (integer count sums
  are order-independent, so reordered evaluation is stream-identical),
  per-byte entry compaction, probe prefetching.  These are format-preserving
  speedups worth a dedicated branch.
* drop16 (−24% CPU for +2.5% ratio) is a legitimate speed-mode tradeoff but
  the order-16 evidence is worth more than expected — joint exact16+sparse16
  complementarity measured above.
