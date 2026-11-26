> **grand-v15 integration note:** this is the p158 branch-local measurement report. Its branch-local byte17-0x40/slot-116 allocation was not retained; grand-v15 centrally assigns byte18 0x08 and mixer lanes 134..143. See `V15INT_RESULTS.md` for integrated measurements.

# OSDB2 / p158 results

Status: positive at the osdb 1 MiB frontier.  The p158 branch extends the p143 OSDBROW family with two additional sleeping schema lanes and passes the thousands-of-bytes kill gate: the raw 1 MiB arithmetic payload improves by **3,831 B** relative to final p143 OSDBROW, with exact decode/cmp verification.

## Residual cost anatomy after OSDBROW

Before implementing p158, positional cost diagnostics were added behind `--costdiag` as write-only encoder instrumentation.  At final p143 OSDBROW (220,758 B raw osdb1m), the schema-position anatomy was approximately:

| schema family | charged cost |
|---|---:|
| numeric columns | 91,297 B |
| 10-byte code column | 79,900 B |
| date body | 18,328 B |
| name body | 12,839 B |
| row-length low byte | 6,454 B |
| address body | 4,728 B |
| address length | 3,109 B |
| decimal body+length | 491 B |

Interpretation was deliberately conservative:

- most key/col_int low-byte cost is consistent with true per-row randomness, not implementable causal structure;
- the code column behaves like a fresh bounded-alphabet nonce, so its large cost is mostly an entropy floor unless a generator constraint is discovered;
- exact-string empirical entropy puts a simple date floor near 17.1 KiB, close to the observed 18.3 KiB;
- repeated small-candidate name/address strings still had several KiB of implementable early-prefix/continuation cost;
- decimal text is deterministic from the already decoded second binary32 float, but the residual decimal mass was already only about 0.5 KiB.

Thus p158 targeted the defensible recurrent-string and numeric/text cross-field residue rather than the large but mostly random key/code mass.

## Implemented mechanism

`rustmixer/src/osdbrow_experts.rs` now has ten lanes.  The original eight p143 bit-node lanes remain unchanged in slots 116..=123.  Mixer width widens 124 -> 126 with two zero-initialized inputs:

| slot | lane | mechanism |
|---:|---|---|
| 124 | STRBYTE | coherent byte-valued histogram for NAME/ADDRESS, keyed by schema class, causal address length where applicable, explicit index, and the full causal current-field prefix |
| 125 | NUMTEXT | coherent byte-valued histogram for decimal/date length/body; decimal keys use exact causal little-endian bits of float column f2, date keys use length plus bounded order-2 causal prefix |

Unlike the older bit-node lanes, each new lane maintains one 256-way byte distribution per exact context and derives all eight MSB-first bit probabilities from that distribution.  This matches the actual mechanism: after one or two characters a repeated candidate string is a deterministic continuation, and independent bit-node adaptation wastes evidence by learning eight mutually inconsistent bit marginals.

The histograms are exact-zero while the row detector is asleep, poisoned, inactive, masked off, or first-use neutral.  First-use contexts abstain entirely; they become visible only after one complete byte has been causally revealed.  Encoder and decoder replay the same byte-boundary prepare/update ordering.  Tables are direct-mapped exact-key geometries of 16,384 slots each, with deterministic collision replacement and bounded count rescaling.  Final detector report on osdb1m: `awake=true poisoned=false validrows=10407 invalidrows=0 active=1048156`; lane activations include STRBYTE 414,946 and NUMTEXT 243,330 byte positions.  `osdbrowmem=13,797,576B`; the increase over p143 is the collision-reducing byte-histogram geometry.

Canonical use requires mask `0x3ff`.  Mask `0xff` exactly selects the original eight p143 lanes and is retained as a raw-research ablation.  Partial masks are rejected in containers.

## Feature/wire integration

OSDBROW remains behind chained byte17 bit `0x40`; no additional physical metadata byte is added in canonical containers because byte17 already exists in this generation.  Feature-off preserves the exact pre-p143 stream: the two widened mixer inputs are zero-initialized and exact-zero while asleep.  `--no-osdbrow` remains the exact feature-off ablation.

Branch-local allocation warning is unchanged but now more explicit: independent sibling branches p144 NUMCOL, p150 SAOSPEC, p149 ZIPSTRUCT, and related structured-format work have colliding byte17/slot claims on the same base.  Central integration must remap registry bits and mixer slots.  This branch is a measured generation of OSDBROW, not a central integration resolution.

## Compression measurements

All rows are raw osdb1m arithmetic payloads and were decode/cmp verified.  The p143 baseline rows below are the final p143 measurements reproduced from `OSDBROW_RESULTS.md`; p158 rows use the final p158 source/binary.

| row | size | interpretation |
|---|---:|---|
| p158 all ten lanes (`0x3ff`) | **216,927** | final result |
| p158 no STRBYTE (`0x2ff`) | 220,381 | STRBYTE marginal **+3,454** when removed |
| p158 no NUMTEXT (`0x1ff`) | 217,371 | NUMTEXT marginal **+444** when removed |
| p158 original eight lanes (`0xff`) | 220,758 | exact in-source reproduction of final p143 payload |
| final p143 OSDBROW | 220,758 | prior frontier |
| feature-off | 247,457 | exact `--no-osdbrow` reference |

The `0xff` row is not merely size-equal: its sha256 is exactly the final p143 hash `427b86c47dc6094a4071265ced7dbbd533efc86ce346913fcd913eb01ae40b0e`, proving that zero inputs for lanes 8/9 preserve the old model exactly.

Final p158 raw sha256: `ca9b04ad1083ff697cf6fdf90845827d129c6fefac34e5ad2ca29e2121bd26a9`.

Therefore the additional p158 gain is **220,758 - 216,927 = 3,831 B** (1.74% of the p143-on payload), and total osdb1m improvement versus feature-off is **30,530 B** (12.34%).  This passes the thousands-of-bytes mission kill gate.

256 KiB iteration evidence was consistent with the 1 MiB result and decode/cmp verified:

| geometry/prior iteration at 256 KiB | all-lane size |
|---|---:|
| initial 4,096-slot histograms | 60,913 |
| 8,192 slots | 60,587 |
| 16,384 slots | 60,357 |
| 16,384 slots, smaller symmetric prior | 60,218 |
| final 16,384 slots/prior, longer count horizon | **60,163** |
| original eight lanes | 61,651 |

## Neutrality, correctness, and tests

Final-source `cargo fmt` was run and full `cargo test --release` passes: 92 lib tests plus 18 main tests, 0 failed.  Coverage includes detector regressions, omitted-zero-`col_int`, first-use-neutral byte-histogram behavior, ten-lane canonical mask coverage, canonical-mask container rejection, codec roundtrip/determinism, and byte17 self-description.  A normal self-describing osdb64k canonical-default container encoded/decoded cmp-clean (19,744 B, sha256 `d41414956c18b14edcd0c2097bb0ccb0af4ca3a016ff752f52a2c9e2b3df8dbb`).  Strict raw-mode feature-on/off streams were byte-identical and decode/cmp-verified on every negative control, and each stream exactly matched the corresponding final p143 artifact: lean64k 10,533; enwik64k 17,913; xray64k 30,051; mozilla16k 3,550; nci16k 1,002; sao64k 38,907.  This is byte-level sleeping neutrality across text, binary/x86, numeric-column, scientific, and SAO controls despite the mixer widening.

## Interpretation and remaining floor

STRBYTE is the dominant new mechanism: removing it costs 3,454 B at 1 MiB.  This confirms the NORACLE3/name-address hypothesis and the residual positional anatomy.  The coherent byte-histogram representation is important because recurrent candidate identity is a byte-level constraint, not eight independent bit phenomena.

NUMTEXT is small but positive (+444 B marginal at 1 MiB).  Decimal rendering is genuinely deterministic from causal f2 bits, but p143 had already reduced decimal body+length cost to roughly 0.5 KiB, leaving little mass.  Dates are high-cardinality; simple exact-string entropy bounds most of the apparent date gap.  Consequently NUMTEXT is retained as a positive but minor lane; it is not the reason the mission passes the kill gate.

The remaining large numeric/code costs should not be read as a future compression promise.  key/col_int low bytes and the 10-byte code nonces are plausibly close to true random entropy or oracle sequence memorization.  p158 deliberately does not claim those masses as implementable causal structure.
