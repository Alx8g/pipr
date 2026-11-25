# XRAY2D results (draft)

Mission: branch `p145-xray2d` from p134-u16res `3b2c3f3`; layer causal raster-geometry GAP residual lanes on the sleeping U16RES lattice; require cmp-verified roundtrips and non-xray neutrality.

## Implementation contract

* U16RES remains the outer sleeping stride/phase detector. XRAY2D allocates only after that latch and consumes the same post-latch low/high sample lattice.
* Coarse width scan: lag widths `256+16k`, `k=0..240`; causal lookback guard 4096 samples; 20,480 samples strided by 4; clipped vertical absolute differences; best must beat the best non-two-row-harmonic coarse competitor by the XRAYRAID 0.80 margin.
* Exact refinement: all widths in coarse-best ±16 plus the two-row harmonic neighborhood ±16 (deduplicated), 4096 consecutive samples, clipped vertical absolute differences. Exact width must beat both immediate neighbors and exact `2*w` by 0.90.
* Row phase: first 64 inferred rows of adjacent-sample differences are accumulated by `n mod w`; maximum must be at least 4x median. Width/phase are relative to sample zero (first complete post-U16-wake sample), not absolute file bytes.
* Raster lanes are suppressed until latch and at columns 0,1,w-1 or where the two-row/full CALIC template is unavailable. No row-wrap neighbors are fabricated.
* Predictor: shift-normalized integer CALIC/FFV1 GAP, exact integer arithmetic. Gradients `g1=ne-t`, `g2=t-nw`, `g3=nw-a`, JPEG-LS/FFV1 quantization zero/1..2/3..6/7..20/>=21 signed into -4..4.
* Lane masks: bit1 low compact activity (`13*40` contexts), bit2 high compact activity (`13`), bit4 low folded365, bit8 high folded365. Canonical mask is currently 15; partial masks are raw-research-only. Folded high residuals use the exact sign-pair flip; low residuals remain circular modulo 256.
* Mixer slots 116..123 appended after p134 U16RES slots 108..115; slots are GAP low-act A/B, high-act A/B, low-fold A/B, high-fold A/B. `MIXER_INPUTS=124`. Disabled/unlatched lanes are exact zeros.
* byte17 0x40 is XRAY2D canonical umbrella in this branch, contingent on central registry review. `--xray2d-mask N` is raw-only; canonical containers accept only mask15 and require U16RES. `--no-u16res` also disables XRAY2D.

## Verified implementation facts

* `cargo test --release`: 86 lib tests + 18 main tests pass before final formatting rebuild; includes exact residual bins/windows, U16 detector, flat-zero no-wake, folded365 state count/sign pairing, synthetic width304/phase0 latch, and byte17 XRAY2D registry tests.
* `xray2d_probe` on xray1m latches `width=1900 phase=1763`, matching independent XRAYRAID geometry. It does not wake on lean64k/enwik64k/osdb16k/mozilla16k/nci16k probes.
* 8KiB raw smoke roundtrip cmp-ok.
* xray1m canonical mask15 raw encode/decode cmp-ok, payload **430,617 B**; encode report `width=1900 phase=1763 prepared=803596 suppressed=1266`.
* p134 references on this exact input: grand-v13 no-U16RES 444,198 B; U16RES-only 434,899 B. First mask15 result is -4,282 B versus U16RES, passing the thousands-of-bytes kill gate before ablation tuning.

Measurement harness is `/tmp/p145-xray2d-work/measure_xray2d.py`; final table below is filled from `measure-status.json` after all sequential rows finish.


## Final cmp-verified xray1m table (raw payloads)

| row | bytes | delta vs U16RES-only | cmp |
|---|---:|---:|---|
| grand-v13 `--no-u16res` | 444,198 | +9,299 | ok; byte-identical to p134 anchor |
| U16RES-only `--no-xray2d` | 434,899 | 0 | ok; byte-identical to p134 anchor |
| XRAY2D canonical mask15 | 430,617 | **-4,282** | ok |
| mask1 low compact-activity | 431,529 | -3,370 | ok |
| mask2 high compact-activity | 434,211 | -688 | ok |
| mask4 low folded365 | 432,149 | -2,750 | ok |
| mask8 high folded365 | 434,396 | -503 | ok |

Every lane is positive standalone. Gains overlap substantially, but all four together are better than any single lane. Low compact-activity is the largest single contributor; both low-byte lanes should remain enabled. The optional mask10 high-only row was intentionally skipped after the single-lane evidence because the question was low-lane retention and time was limited by machine load.

## Neutrality

lean64k, enwik64k, osdb16k, mozilla16k, nci16k: feature-on and feature-off compressed artifacts are byte-identical and both decode/cmp cleanly. Sizes respectively 10533, 17913, 8074, 3550, 1002 bytes.

## Verification

* xray1m canonical mask15 decode cmp-ok.
* canonical self-describing 4KiB container encode/decode cmp-ok.
* cargo test --release post-fmt: 86 lib +18 bin tests pass.
* git commit `db79577` contains implementation; measurement/documentation commit follows.
