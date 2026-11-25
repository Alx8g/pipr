# p82 substitution-shadow results

Branch: `p82-subshadow`  
Base: canonical `p75-grandv10` (`e00faa3`, grand-v10 final)  
Experiment bit: `--subshadow`, container-signaled through byte10 `0x80` plus chained extension byte `0x01`

## Verdict

**MEASURED POSITIVE — all three kill gates pass.**

* Lean 1MiB improves by **193 B** net (112,578 → **112,385 B**), exceeding the strict >150 B requirement; the strict passing threshold was at most 112,427 B, so the result is 42 B inside it.
* Lean 10MiB remains scale-positive and grows in absolute terms: **1,396 B** net improvement (836,242 → **834,846 B**, -0.167%).
* enwik 1MiB does not regress; it improves by **159 B** net (231,145 → **230,986 B**).
* All feature-on measured streams decode byte-exactly; Lean/enwik repeated encodes are deterministic; feature-off Lean 1MiB/10MiB and enwik sizes match the canonical v10 anchors exactly.

## Container/registry design

All ordinary byte10 bits were already allocated in grand-v10:

* `0x01` confrows, `0x02` sparsematch, `0x04` record, `0x08` PP41 metadata,
* `0x10` pos2lite, `0x20` DMC, `0x40` numeric umbrella,
* `0x80` reserved chained-extension escape.

The experiment therefore does **not** steal a passenger bit or reuse a documented zero mixer firebreak.  A subshadow stream sets byte10 `0x80`; one chained extension byte physically follows the fixed 16-byte header before the arithmetic payload.  In that byte, `0x01` means canonical substitution-shadow mode.  `0x80` is reserved as a future continuation marker and is rejected by this implementation.  The arithmetic-decoded length remains in bytes 11..15.  This costs exactly **+1 byte/container** and is included in every measured size below.  Containers also require canonical full copypost; older streams without byte10 `0x80` cannot be reinterpreted.

## Model design

The implementation is deliberately passive rather than a rewrite of copypost semantics:

1. When all live copypost candidates contradict the revealed byte, the normal exact-chain kill, failure-distance note, backup state, and T3 reanchor path still run unchanged.
2. Before that kill, the contradicted candidates are snapshotted into a separate shadow state.  Each candidate starts one byte downstream with substitution count one and zero confirmations.
3. The shadow remains lockstep-causal: source and target both advance one byte per target byte.  It never inspects future bytes.
4. Initial exact-continuation mass is weak, `492/4096 ~= 12%`, matching the oracle's low first-byte continuation evidence.  Confirmation classes are `492/1884/3277/3686` q12 for zero/one/two/three-or-more consecutive downstream exact confirmations, approximately 12%, 46%, 80%, and 90%.
5. A second substitution multiplies the applicable confirmation class by integer q12 decay `1843/4096 ~= 0.45`.  A third retires the candidate (`SHADOW_MAX_SUBSTITUTIONS = 2`).
6. Candidates retain the frozen relative copypost posterior `pi_q12` from shadow entry.  Their mass is additionally scaled by the substitution/confirmation class; missing mass falls back to uniform byte noise using the same prefix-conditioned byte-vs-noise algebra as copypost.
7. If the causal bit prefix contradicts every shadow candidate's source byte, the lane sleeps for the remainder of that byte, because the shadow cannot identify which substituted byte occurred.
8. A live exact/recovery chain in the same substrate suppresses the shadow input but does not erase the shadow.  This is the exact-priority composition boundary: stock exact copypost and +-1/+-2 T3 reanchors are trusted first; shadows represent only the same-position substitution hypothesis those mechanisms cannot represent.
9. Shadow evidence is carried in three new terminal mixer inputs: slot 68 = order8, 69 = order4, 70 = order6, with slot 71 a zero pairing firebreak.  Inputs are zero-initialized.  Zero inputs neither mix nor train, and the widening preserves all pre-existing pair boundaries, so the feature is bit-invisible when off.
10. The canonical exact chain statistics, hazard/posterior training path, and reanchor mechanism are not modified.  On Lean 1MiB the exact copy substrate counters remained identical with the feature on: order8 `activations=105472 predictions=850367 correct=726574 mismatch=123793`, order4 `145009/1010597/831721/178876`, order6 `156007/1035291/836852/198439`.

## Correctness validation

Automated tests added/updated:

* `fixed::tests::subshadow_roundtrips_determinism_and_reports_activity`
  * feature-on batch roundtrip;
  * repeated deterministic encode equality;
  * streaming encoder output exactly equals batch payload;
  * feature-off roundtrip with the same otherwise-canonical features;
  * report exposes shadow activity counters.
* existing fixed-point coder/model tests, including copypost/reanchor/CM2/DMC/pos2/numeric roundtrips, still pass;
* `main` header tests now cover byte10 escape parsing, chained-byte application, malformed/unknown chained bytes, canonical-copypost enforcement, and the physical chained-byte registry allocation;
* a manual container smoke test roundtripped a feature-on stream.  Its first bytes showed byte10 changing from `0x33` to `0xb3`, followed by extension byte `0x01` before payload, and decode recovered the exact input.

Canonical feature-off validation:

* Lean 1MiB default grand-v10 encode after the mixer widening is exactly **112,578 B**, sha256 `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` — the canonical v10 anchor;
* Lean 10MiB default grand-v10 encode after the mixer widening is exactly **836,242 B**, sha256 `d3baf4fc4ca40516888d3e587840811fcc14f983527a9a26d6873b4081d750ad` — the canonical v10 anchor;
* feature-off Lean 1MiB decode compared byte-exact.  The 10MiB feature-off bitstream is byte-identical to the already decode-validated canonical anchor, so the expensive redundant decode was not repeated during this measurement pass.

Feature-on Lean determinism: two independent default encodes both produced **112,385 B**, sha256 `bf174d7ff5a3ef9db08c01945a4c8043855b639d31c5e9c182c97c366641379a`; decode compared byte-exact.

## In-composition measurements

All sizes are complete self-describing container sizes using the default PP41 try-both path.  Measurements were run sequentially with `nice -n 19` on a shared machine.

| input | v10 canonical | p82 subshadow | delta (p82-v10) | roundtrip | determinism |
|---|---:|---:|---:|---|---|
| Lean 1MiB | 112,578 B | **112,385 B** | **-193 B** | exact | exact repeated encode |
| Lean 10MiB | 836,242 B | **834,846 B** | **-1,396 B** | exact | not repeated at 10MiB |
| enwik 1MiB | 231,145 B | **230,986 B** | **-159 B** | exact | exact repeated encode |

### Lean 1MiB decomposition

* v10 arithmetic payload: **112,562 B**; total **112,578 B** = 16-byte header + payload.
* p82 arithmetic payload: **112,368 B**; total **112,385 B** = 16-byte header + 1-byte chained extension + payload.
* Therefore the model payload improvement is **194 B = 1,552 bits**, and the net container improvement after metadata is **193 B**.
* PP41 was honestly measured but not selected on Lean: p82 PP41 payload **113,995 B** versus raw payload **112,368 B**.


### Lean 10MiB scaling

* p82 total: **834,846 B**, sha256 `4d9ddd997b9bf6c78ba07c3795073a54a83bf0087b65b4474b2d1b6930ff527a`.
* Net container improvement: **1,396 B (-0.167%)**, versus 193 B at 1MiB — scale-positive rather than scale-collapsing (7.23x the 1MiB byte saving on 10x input; absolute gain grows, although per-byte marginal efficiency dilutes by about 28%).
* PP41 was selected in both runs.  v10 payload was **836,226 B**; p82 payload was **834,829 B**, a **1,397 B = 11,176-bit** model-composition payload improvement before the one-byte chained-extension cost.  Raw-model payloads were 843,659 B (v10) and 842,294 B (p82).
* p82 Lean 10MiB shadow MAP hit rates were 18.27% order8 (120,298/658,569), 18.80% order4 (24,775/131,813), and 19.28% order6 (6,418/33,289).  Exact-priority suppression remains dominant: 1,296,210/2,342,530/2,537,994 suppressed positions for order8/order4/order6 respectively.

## Mechanism diagnostics on Lean 1MiB

Unsuppressed shadow byte-MAP hit rates are low, as expected immediately after substitutions:

| substrate | shadow activations | unsuppressed positions | byte-MAP correct | hit rate | suppressed positions |
|---|---:|---:|---:|---:|---:|
| order8 | 105,471 | 80,404 | 11,815 | **14.69%** | 156,691 |
| order4 | 145,008 | 31,633 | 4,917 | **15.54%** | 261,853 |
| order6 | 156,006 | 12,018 | 1,999 | **16.63%** | 289,785 |

The hit-rate rows are not directly the oracle's +1 conditional rows: they pool first downstream bytes, confirmed continuations, second-substitution survivors, and multi-candidate MAP positions.  Nevertheless the order8 rate is close to the oracle's Lean unconditional 14.09% at +1.  The compressed gain despite low byte-MAP accuracy comes from weak but useful bit-level orientation plus the confirmation ramp, not from confidently predicting most substituted bytes.

The suppression counts expose the main overlap/erosion boundary.  Exact chain/reanchor activity suppresses shadows far more often than shadows are allowed to fire, especially in order4/order6.  This is intentional and protects the proven exact/T3 mechanism, but it also means late bytes already recoverable by exact reactivation are not double-counted.

## Lean 10MiB mechanism scaling

At 10MiB the exact-copy substrate counters again remained bitwise identical with the feature on and off (order8 `833595/6444177/5456260/987917`, order4 `1182269/7810824/6343539/1467285`, order6 `1274188/7921671/6306482/1615189` for activations/predictions/correct/mismatch), while passive shadow diagnostics were:

| substrate | shadow activations | unsuppressed positions | byte-MAP correct | hit rate | suppressed positions |
|---|---:|---:|---:|---:|---:|
| order8 | 833,594 | 658,569 | 120,298 | **18.27%** | 1,296,210 |
| order4 | 1,182,268 | 131,813 | 24,775 | **18.80%** | 2,342,530 |
| order6 | 1,274,188 | 33,289 | 6,418 | **19.28%** | 2,537,994 |

The higher hit rates and larger absolute gain at 10MiB are consistent with deeper repetition making downstream continuations more reliable.  Suppression still dominates order4/order6, so the measured gain is the residual value after exact-reactivation/reanchor overlap rather than the full oracle mass.

## Oracle realization

The fuzz oracle's controlled class-I information ceiling was **63,684 bits** on Lean.  That is an information-theoretic downstream ceiling, not a compressed-byte promise.  The measured Lean arithmetic-payload improvement is **1,552 bits**, or **2.44%** of that ceiling.  The net container gain of **193 B** lies inside the oracle's honest implementation expectation of approximately **+100..+700 B** on Lean 1MiB.  The corresponding enwik realization is **1,280 / 54,376 = 2.35%** of its controlled ceiling, also inside the oracle expectation.

Reasons the realization is far below the raw information ceiling:

1. the divergence byte itself is unreachable by construction;
2. the first downstream exact-continuation rate is low, so the implemented initial mass is only about 12%;
3. most shadow candidates die after repeated misses rather than becoming high-confidence continuations;
4. exact order4/order6/order8 reactivation and T3 reanchor already own late aligned runs and suppress the shadow in the same substrate;
5. compressed savings depend on causal bitwise residual cost after the entire 68-input v10 composition, not on exact byte-match information in isolation.

## enwik interaction

The canonical enwik input here is the 1,048,576-byte enwik8 prefix used by the grand-v8/v9/v10 anchor measurements (input sha256 `4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834`), not the separate 1,000,000-byte p30 probe file.

* Feature-off total: **231,145 B**, sha256 `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774`, exactly the canonical v10 size anchor; decode cmp-exact.
* Feature-on total: **230,986 B**, sha256 `95d3f2206ac87b414be7a28b40f7c8cacb6132a812d47e0a21a2abefc5270df4`; decode cmp-exact and repeated encode deterministic.
* Raw payload improved from **231,129 B** to **230,969 B** (**160 B = 1,280 bits**); net container improvement is **159 B** after the chained byte.  PP41 was honestly measured but not selected (p82 PP41 payload 234,441 B versus raw 230,969 B).
* Feature-on shadow MAP hit rates were lower than Lean, as the oracle predicted: order8 15,219/160,716 = **9.47%**, order4 6,238/62,798 = **9.93%**, order6 2,412/23,486 = **10.27%**.
* The measured payload improvement is **2.35%** of the oracle's controlled 54,376-bit enwik class-I information ceiling and lies inside the oracle's honest **+0..+400 B** implementation expectation.

## Cost

The fixed memory increase is small: four additional final-mixer inputs across 32 confidence rows plus per-substrate shadow state for at most four candidates.  No new retrieval index or large table is allocated.  On the shared measurement machine, Lean 1MiB encode time was **41.625 s off** versus **42.015 s on** (+0.9%); decode was **23.193 s off** versus **24.408 s on** (+5.2%).  These timings are noisy because other compressor jobs were running, but there is no indication of a significant CPU or memory regression.

## Remaining limitations / non-claims

* This is not spaced-seed retrieval; no spaced-seed mechanism was implemented.
* The first substituted byte is still unreachable.
* The mechanism is copypost-full only in self-describing containers.  Raw research combinations outside canonical copypost are not claimed as a product feature.
* A fresh exact-chain contradiction can replace an older shadow under the exact-priority design.  This is deliberate but is one source of untested residual value.
* The per-byte gain dilutes somewhat at 10MiB even though the absolute gain grows: 194 payload bytes/MiB at 1MiB versus about 140 payload bytes/MiB at 10MiB.  Scaling is positive, not nonlinearly explosive.

## Reproduction

```sh
cargo build --release
# feature-off canonical anchor
./target/release/pipr c /tmp/p30-lean1m.bin off.pz
# feature-on in-composition measurement
./target/release/pipr c --subshadow /tmp/p30-lean1m.bin on.pz
./target/release/pipr d on.pz on.out
cmp /tmp/p30-lean1m.bin on.out
```

