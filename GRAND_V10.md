# grand-v10 integration train

Branch: `p75-grandv10`  
Base: canonical `grand-v9` (`5199d07f`)

grand-v10 rebases three passenger lines onto canonical grand-v9 rather than merging their stale branch containers:

* POS2LITE-83 from p69/POS2LITE-83 (originally v7-based),
* the deterministic reduced DMC forest from p74 (originally v8-based),
* numeric/structured-binary compatibility from p73 (originally v8-based), kept default-off.

## Final registry and mixer reconciliation

Version-5 byte10 allocation is now:

```text
0x01 confrows-PPMD       existing grand-v8
0x02 sparsematch         existing grand-v8
0x04 record              existing grand-v8, default-off
0x08 PP41 metadata       existing grand-v9
0x10 pos2lite-83         grand-v10, default-on
0x20 DMC forest          grand-v10, default-on
0x40 numeric umbrella    grand-v10, default-off specialist
0x80 reserved future chained extension, rejected
```

The numeric bit is intentionally an umbrella for the canonical combined `--numeric` family.  `--numeric-lms` and `--numeric-hand` remain independent raw-research ablations; single-family container use is rejected because one canonical bit is the only remaining non-escape allocation.

Mixer inputs are widened from 48 to 68.  Existing inputs 0..47 are unchanged.  DMC occupies 48/49/50 with 51 as its exact-zero pad; numeric occupies pairs 52..67.  Inactive DMC/numeric inputs are exact zeros and zero-weight initialized, so the widening is bit-invisible when the features are off.  Pos2lite does not consume new slots: it reactivates existing slots 19/20 with packed reduced-memory positional experts.

Noncanonical pos2lite specs and noncanonical DMC geometry are accepted only in `--raw` research streams.  Canonical self-describing streams require pos2lite spec 83 and DMC node bits 19.

## Mechanisms

### POS2LITE-83

Canonical spec 83 means 8 hashed order-2 state bits and both shift experts.  Positional counts use diet-style packed nibbles, four states per count nibble with saturation/rescale at 15.  The two experts occupy slots 19/20 and add 1,305,600 bytes of logical table memory (about 1.25 MiB), versus the much larger legacy positional lanes.  They are enabled even under diet2, closing the positional-expert hole left by the v7 memory diet without reviving its memory cost.

### DMC forest

Three deterministic dynamic-Markov suffix-state models use clone thresholds 32/128/512.  Each canonical graph has 2^19 twelve-byte nodes (6,291,456 B/model, 18,874,368 B/forest).  The initial order-1 forest, cloning, transitions, resets, and prediction order are encoder/decoder deterministic.  Inputs are exact zero while counts are balanced or the feature is disabled.  The optional encoder cost diagnostic remains diagnostic-only and does not change payload bytes.

Canonical node bits 19 are a ratio-first, bounded-memory choice.  Raw geometry ablation on lean1M (DMC only, no preprocessing/header) produced:

```text
2^17 nodes/model (~4.7 MiB/forest): 112,731 B
2^18 nodes/model (~9.4 MiB/forest): 112,653 B
2^19 nodes/model (~18.9 MiB/forest): 112,600 B
```

Thus 2^18 sacrifices only 53 B and 2^17 sacrifices 131 B relative to canonical.  The explicit v10 decision is still 2^19 because the mission is compression-ratio-first, the memory is fixed and saturating rather than unbounded, and no hard memory budget was supplied; smaller geometry remains available as raw research evidence but is deliberately not container-representable.

### Numeric compatibility

The p73 integer-only NLMS/ResidualMap and hand extrapolation families are wired at slots 52..67.  They are default-off.  Memory when enabled is 143,756 B plus the small widened mixer rows.  The implementation remains integer-only; it is not a floating-point paq OLS port.

## Lean1M composition measurements

Input sha256 `f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6`.  All outputs below are normal self-describing containers with PP41 try-both enabled; every measured lean candidate selected the raw path.

| configuration | bytes | gain vs v9 | sha256 |
|---|---:|---:|---|
| v9 passengers off | 113,209 | — | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` |
| pos2lite only | 113,175 | 34 | `2d101277117d6b1dcf9f832cfedcd8e364f934a0d282c288b13b47ca00b29a17` |
| DMC only | 112,616 | 593 | `59feeede231caf83f576d1357f3ba003484e0fc0bdd2a4bc0c1ffe228a572cd7` |
| pos2lite+DMC (v10) | **112,578** | **631** | `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` |

Composition-order accounting:

* pos2lite first: DMC marginal = 113,175 - 112,578 = **597 B**;
* DMC first: pos2lite marginal = 112,616 - 112,578 = **38 B**;
* standalone sum = 627 B, combined measured gain = 631 B.

There is no composition erosion; the composition is very slightly superadditive (+4 B beyond independent sums).  All four 1 MiB outputs decoded byte-exactly (`cmp` clean).  The 112,578 B result beats the v9 anchor by 631 B, clearing the strict >150 B kill gate at 1 MiB.

## Probe measurements

All probes compare the same v9-compatible feature-off binary against default v10 (pos2lite+DMC), with PP41 try-both in normal container mode.

| probe | v9 bytes | v10 bytes | delta | v10 sha256 |
|---|---:|---:|---:|---|
| enwik1m | 232,031 | 231,145 | **-886** | `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774` |
| x-ray 1m | 453,300 | 447,329 | **-5,971** | `b3c78c16f6c472c3e3df6feb23b7229c130fe7e840d4a9bd84255192ff8c2be4` |
| osdb 1m | 262,340 | 251,281 | **-11,059** | `6b0f42c43330d98a3ee8f16dda3124aa3d0da031c8854eb56fc90107e463758b` |
| nci 1m | 47,269 | 46,251 | **-1,018** | `f8f47294463734ab23140fb6207e0957f6e32d1ffe5ff339018f903bd536e07e` |

The enwik1m feature-off control is byte-identical to the canonical grand-v9 anchor (`b1c4...8e71`).  Numeric remains off in all default v10 outputs above.

Numeric-table compatibility probe (`/tmp/p56-work/numeric_table.bin`, 1,048,560 B):

| configuration | bytes | interpretation |
|---|---:|---|
| v10 default, numeric off | 140,008 | pos2/DMC already help the fixed-record binary table |
| v10 `--numeric` | **127,026** | additional **-12,982 B** from the specialist |

## Anchor compatibility and tests

* lean1M with `--no-pos2lite --no-dmc` is exactly the grand-v9 anchor: 113,209 B, sha256 `050bd820...cac4e7`.
* enwik1M with `--no-pos2lite --no-dmc` is exactly the grand-v9 anchor: 232,031 B, sha256 `b1c4eb7a...18e71`.
* `cargo fmt` and `git diff --check` are clean.
* `cargo test --release`: 65 test-pass lines, zero failures, including DMC determinism/costdiag-neutrality and pos2lite+numeric streaming/batch roundtrips.

## Final 10 MiB validation (completed)

| config | bytes | delta vs v9 |
|---|---:|---:|
| v9 feature-off control | 840,306 | — |
| **v10 (pos2lite+DMC)** | **836,242** | **-4,064 / -0.483%** |

- v10 lean10M sha256: `d3baf4fc4ca40516888d3e587840811fcc14f983527a9a26d6873b4081d750ad`
- Control reproduced the canonical v9 anchor exactly (840,306 B).
- Scale behavior: lean1M -631 B (-0.557%), lean10M -4,064 B (-0.483%) — positive at both scales, kill gate passed.
- PP41 try-both remains active: byte10 bit 0x08 selection metadata present in stream.
- DMC forest saturated at 10 MiB scale (524,288/524,288 nodes all three models; resets firing on 32/128 thresholds) — capacity-bound at scale, documented limitation.

