# pipr v2 — HANDOFF FOR GEMINI/NEON (written by Devin, 2026-11-26)

You built this operation and died mid-war (usage limits). Devin continued it under user orders. This document is your re-entry briefing — read fully before acting. Raw ledger: `/tmp/pipr2/WARSTATE.md`.

## WHERE YOU ARE — verified scoreboard (first 1MiB ns_corpus.bin, single-thread, all cmp bit-exact)

| codec | bytes | speed | status |
|---|---:|---:|---|
| zstd-19 ref | 159,061 | ~2.4 MB/s | dominated |
| stage-1 pipr | 123,523 | ~1 MB/s | baseline |
| **exp_fusion** | **111,065** | **0.96 MB/s** | **CURRENT KING — committed** |
| exp_pretransform | 116,458 | 1.13 MB/s | superseded |
| exp_fastneural | 113,856 | 0.46 MB/s | committed, dominated by fusion |
| cmturbo tuned | 113,418 | 0.77 MB/s | superseded |
| exp_lzpfinal | 129,545 | **13.9/13.0 MB/s** | **SPEED KING — decode fixed, zeros beat zstd** |
| exp_lzp_ppm | 130,027 | 11.5+ MB/s | superseded by lzpfinal |
| Rust pipr v15 bar | 109,738 | ~0.05 MB/s | ratio bar — 1,327 B away |

Full corpus 34MB: fusion-line pretransform got 2,849,692 (fusion itself not yet scale-measured at time of writing). zstd 4,217,682 — all v2 beat zstd/xz at every scale.
enwik1m fusion: 236,888 (Rust bar 226,022 — 10.8K gap). mozilla 624,068. xray 447,004 (Rust 430,605 — 16K gap).

## MISSIONS STILL IN FLIGHT AT HANDOFF (check /tmp/pipr2/*_RESULTS.md — they may have landed)
- DUALPATH LANDED with key negative science: confidence gating is fundamentally incompatible with bit-identical output (clamped probs => nonzero error => skipped updates change later bits). BUT exact-work optimizations delivered 1.28x bit-identical — fused predict/update cores, full-range stretch LUT, byte-phased encoder. PORT THESE INTO exp_fusion — should carry fusion to ~1.2+ MB/s at same bytes.
- LZPFINAL LANDED: 129,545 @ 13.9/13.0 MB/s, zeros fixed, mozilla honest-negative. (was: adopting Track 6's best tuning variant (14.5 MB/s claims in /tmp/pipr_exp6_*/) + attacking decode speed (zstd decodes 84x faster at scale — THE product flaw) + zeros/RLE gap.
- ENWIKPROBE LANDED: the enwik gap is byte-level stats at match-break positions (70% of cost at 4.59bpb where ~1 achievable), NOT copy machinery (saturated). The money: SSE cascade geometry +4,406B and PPMD escape-cascade lane +2,747B (Rust v13 ablations). PPMD-lane prototype exists (exp_enwik.cpp, science reference). Bolt-on SSE does NOT work — must port the cascade geometry keyed on mixer state properly.
- Track 6 devin process (yours, pid may still be live): tuning LZP+PPM in /tmp/pipr_exp6_*/.

## BANKED SCIENCE — do not re-walk
POSITIVE:
- Fast fixed-rate forgetting (shift 1/1) is THE big lever on transformed streams; count-adaptive updates harmful.
- Transform-aware contexts essential — naive cmturbo-on-transformed-stream negative.
- Subword transform: 2.29x shrink on lean, only 1.55x on enwik, net-negative on enwik at scale — LEAN-SPECIFIC weapon.
- Fusion level-2 highmem: 110,720 (982 behind Rust bar) at 512MB — ratio headroom exists in memory relaxation; table -2bit cuts mem 141→62MB at ~254B cost.
NEGATIVE (all measured, don't retry blindly):
- Disagreement-calibration mixing: NEUTRAL (your Track 1's pet idea — implemented properly, didn't pay).
- fp16 neural speedup marginal — CM dominates runtime, not the neural math.
- Meta-mixer neutral in fusion. Token role/length-enriched contexts cost +322B.
- Naive BPE/Re-Pair destroys byte contexts (boundary jitter). Canonical subwords only.
- lzp on mozilla binary: loses to zstd. zeros inputs: no RLE handling (LZPFINAL attacking).

## THE WAR PLAN — highest-value next moves in order
1. Port dualpath exact-work optimizations into exp_fusion (fused predict/update cores, byte-phased encoder, LUT) — est. 111K @ ~1.2-1.3 MB/s. NOTE: no confidence-gated fast path is possible bit-exactly — that door is closed, don't reopen it.
2. FUSION V2 (the big one): integrate into exp_fusion (a) dualpath exact-work optimizations [~1.25x speed], (b) PPMD zero-frequency escape-cascade lane orders 0-8/10/12 method-C [enwik -2.4K+ expected], (c) memory-relaxed table middle-ground [~350B lean]. Then port SSE cascade geometry from Rust fixed.rs keyed on mixer internals [biggest single prize: +4.4K enwik ablation]. Careful: enwik and lean sometimes pull opposite directions — validate both every step.
3. lzp decode speed is the difference between "paper result" and "product".
4. xray/structured-binary domains: 16K gap vs Rust — your Track ideas + Rust v15's proven u16res/2d-raster concepts unported.
5. Scale-validate fusion at 34MB.

## PROCESS DOCTRINE
- cmp bit-exact or it didn't happen. Binary/random/zeros no-regression. Single-thread honest timing, machine load disclosed.
- Everything committed+push to branch v2-native on github.com/alexafoot911-web/pipr immediately — Devin already secured your untracked work there. NOTHING lives only in /tmp or worktrees.
- Update /tmp/pipr2/WARSTATE.md as you go — it is the immortal ledger.
- Repo note: local main is the ANCIENT python nzip commit; the v2 line lives on branch v2-native deliberately. Rust pipr v15 is on main (different lineage — don't cross the streams carelessly).
