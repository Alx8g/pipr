# NUMCOL p144 — detector-gated numeric fixed-column cross-column experts

## Verdict

**Positive / integration-grade on the exact mission input.**  On the exact
1,048,560-byte numeric fixed-column table, the canonical NUMCOL stream is
**55,954 B**, versus **75,568 B** for the unchanged p134/grand-v13+u16res base:
**-19,614 B (-25.96%)**.  Every reported compressed row below decoded and
`cmp`-verified byte-identically.  The gain is **84.5%** of NORACLE3's
+23,212.18 B numeric-table ceiling and comfortably exceeds the
thousands-of-bytes kill gate.

NUMCOL is deliberately not a noise-byte predictor.  It attacks the verified
mechanisms: same-row exact replication, exact small-increment vertical
progressions, and carry propagation through multi-byte little-endian fields.
The high-entropy source columns remain for the incumbent mixer.

## Base, input, and oracle target

- Base: branch `p134-u16res` HEAD `3b2c3f3` (grand-v13+u16res).
- Exact input: `/tmp/p144-numcol-work/inputs/numeric_table.bin`.
- Input length: 1,048,560 B = 43,690 x 24-byte rows.
- Input sha256: `f4a3bdade3e637d438ea7b49dfb44a209f694410d2f4fbba6b10e1167277a8ea`.
- Independently verified target structure: cols16-19 exactly replicate col6 in
  the same row; col4 increments by +7 every row; col12 by +3; col0 is a mostly
  +1 counter family with rare block resets; cols8-11 are `ABC!`; cols20-23 are
  spaces.  Cols6-7 are the noise/negative-control columns.

NORACLE3's decomposition (`/tmp/p140-noracle3/NORACLE3_RESULTS.md`, lines
114-149) assigned the implementable ceiling principally to exact replication
(+9,809.7 B), counters/progressions/carry (+8,165.5 B across the two field
families), and small constant-column residue, while warning that cols6-7 were
noise rather than a structure target.

## Implemented mechanism

New file: `rustmixer/src/numcol_experts.rs`.

### Strict causal detector

NUMCOL maintains its own causal fixed-record detector and per-column evidence.
It wakes only when all of the following are present in already decoded bytes:

1. a stable record stride no wider than 128 columns;
2. at least three independent same-row replication pairs, each with:
   - at least 12 observations,
   - **exactly 100% agreement**,
   - at least two source-value changes (excluding constants); and
3. at least one column with a nonzero small vertical delta in 1..=15 that has
   at least 10 votes and a 90% majority over at least 12 observations.

On the target the detector wakes at byte **425** with stride 24.  The exactness
rule is intentional.  A looser prototype woke on nci's repetitive binary
records; with the shipped rule nci remains asleep.  The conjunction is a
precision-first gate for the oracle-verified numeric-table mechanism, not a
claim that every numeric table must contain replication.

### Mixer lanes

The mixer widens from 116 to 122 inputs.  NUMCOL occupies the even-aligned
block:

| slot | lane |
|---:|---|
| 116 | exact-key replication `BinaryContextTable` |
| 117 | direct confidence-shaped replication evidence |
| 118 | exact-key vertical-progression table |
| 119 | direct vertical-progression evidence |
| 120 | exact-key carry-chain table |
| 121 | direct carry-chain evidence |

All six lanes are exactly zero when the feature is off, when the detector is
asleep, or when the current byte has no validated mechanism.  paq's
input-driven training delta for zero input is exactly zero, and numeric64k
feature-off output is byte-identical to the pre-change p134 anchor even after
widening.

The exact-key tables use causal frame/column/predictor-bit/prefix-agreement
keys and sleep on first use.  Direct lanes supply byte-valued evidence before
every bit-node has warmed up; confidence ramps with causal agreement evidence
and the lane becomes exactly zero as soon as the current prefix contradicts the
prediction.

Replication uses same-row causal source bytes at lags up to 24.  On the target
it selects the exact col6 replication chain for cols16-19.

Vertical progression predicts `previous-row byte + stable small delta mod 256`
for matured progression columns (cols0/4/12 on the target).

Carry prediction selects a nearby matured progression base column, reconstructs
the exact lower-byte modular addition chain from prior-row bytes and already
decoded current-row lower bytes, validates that chain, and predicts the target
high byte as prior-row target plus propagated carry.  Target columns must also
have the causal vertical `{0,+1}` carry-shape signature; this is what excludes
the random cols6-7 rather than quietly chasing them.  Reset/anomalous rows sleep
instead of emitting knowingly wrong carry evidence.

### Registry allocation

Central byte17 registry allocation in `main.rs`:

- **byte17 bit `0x40` = NUMCOL canonical mask 15**.

This was confirmed free in the p134 base: byte17 bits 0x01..0x20 were already
allocated and 0x40 was documented reserved-zero.  Bit 0x80 remains the rejected
future byte18 escape.  Partial NUMCOL masks are raw-research-only ablations.
Because canonical p134 streams already physically include byte17, setting this
bit adds no further metadata byte.

Canonical default now emits byte16 `0xbb`, byte17 `0x77`.  A 64 KiB
`--no-preproc --no-e8e9` self-describing container round-trip decoded with no
explicit model flags and `cmp` exit 0; total/payload were 4,578/4,560 B.

## Full-input compression measurement

All rows here are raw arithmetic payloads with preprocessing bypassed by raw
mode, matching the p134 measurement methodology.  Feature-off base was encoded
before the NUMCOL patch with the inherited p134 binary; the feature-on row is
the final NUMCOL binary.  Both feature-on encode and decode completed with
`cmp` exit 0.

| input | base p134 raw payload | final NUMCOL raw payload | delta | relative | NUMCOL bpb |
|---|---:|---:|---:|---:|---:|
| numeric_table 1,048,560 B | 75,568 B | **55,954 B** | **-19,614 B** | **-25.96%** | 0.426902 |

Hashes:

- base raw payload sha256 `934f0927dc580a596ddcf57d5b027561fbb0246db7c4d6ae99195b2ce81d338a`
- final NUMCOL raw payload sha256 `dc61770e85293d9a1f3754f1d2c393350460c833d66cedc88913adeb96eecb99`

Final full-input report (the diagnostic memory line shown here is the final corrected accounting; the measured stream is unaffected):

```text
awake=true wakepos=425 rlen=24 bytes=1048560 active=1048134
rep=174688 vprog=131014 carry=305571
exact=174688/130971/305571 pairs=10 mask=0x0f
numcolmem=1048704B
```

Thus replication and validated carry predictions were byte-exact on every active
byte; vertical progression was exact on 130,971/131,014 active bytes (99.967%),
with the small residue caused by rare counter-reset rows.  This is direct
evidence that the mechanism, not noise fitting, is responsible for the gain.

Timing is machine-contention dependent and not a mission metric; the full
feature-on row reported about 42.4 s encode and 42.7 s decode under `nice -n 19`.

## Lane ablations at 64 KiB

The 64 KiB feature-off payload is 7,670 B and is byte-identical to the
pre-change p134 raw anchor (sha256
`1b292e6ee44a6052e20062a59174c658e23f962a8ad66c63fb11f6520c2d9e39`).  Every
ablation row below decode+`cmp` verified.  Masks are raw research flags; the
detector is unchanged so each row isolates lane evidence rather than detector
behavior.

| mask | active lanes | payload | delta vs 7,670 B |
|---:|---|---:|---:|
| 1 | replication table only | 6,285 B | -1,385 B |
| 2 | replication direct only | 5,850 B | -1,820 B |
| 3 | replication table+direct | 5,793 B | -1,877 B |
| 4 | progression table+direct | 6,573 B | -1,097 B |
| 8 | carry table+direct | 7,322 B | -348 B |
| 7 | replication+progression | 4,822 B | -2,848 B |
| 11 | replication+carry | 5,516 B | -2,154 B |
| 12 | progression+carry | 6,210 B | -1,460 B |
| 15 | full canonical NUMCOL | **4,560 B** | **-3,110 B** |

Marginal contributions in the full 64 KiB composition are all positive:

- replication given progression+carry: 6,210 -> 4,560 = **-1,650 B**;
- progression given replication+carry: 5,516 -> 4,560 = **-956 B**;
- carry given replication+progression: 4,822 -> 4,560 = **-262 B**.

Replication is the largest clean prize exactly as NORACLE3 predicted.  Carry is
smaller in composition because the incumbent vertical/record models already
compress long zero runs in high bytes, but it is positive and specifically
captures validated wrap/carry transitions rather than constant-byte repetition.

A design iteration measurement also isolated the value of direct
progression/carry evidence: the intermediate four-lane implementation with only
exact-key progression/carry tables produced 57,997 B on the full input, while
adding direct progression/carry lanes produced the final 55,954 B, a further
**-2,043 B**.  At 64 KiB the same design change improved 5,110 -> 4,560 B.
This comparison is mechanism-valid because newly appended zero lanes are
pairwise/bit-invisible when inactive.

## Neutrality battery

Raw feature-on and feature-off streams are byte-identical on every non-target
control, not merely equal in length.  Both decode directions were also
`cmp`-verified.  `stream_cmp=0` below means exact compressed-stream equality.

| input | len | off payload | on payload | stream cmp | detector |
|---|---:|---:|---:|---|---|
| lean64k | 65,536 | 10,533 B | 10,533 B | 0 | `awake=false active=0 rlen=0` |
| enwik64k | 65,536 | 17,913 B | 17,913 B | 0 | `awake=false active=0 rlen=5` |
| xray64k | 65,536 | 30,051 B | 30,051 B | 0 | `awake=false active=0 rlen=0` |
| osdb16k | 16,384 | 8,074 B | 8,074 B | 0 | `awake=false active=0 rlen=0` |
| mozilla16k | 16,384 | 3,550 B | 3,550 B | 0 | `awake=false active=0 rlen=16` |
| nci16k | 16,384 | 1,002 B | 1,002 B | 0 | `awake=false active=0 rlen=22` |
| sao64k | 65,536 | 38,907 B | 38,907 B | 0 | `awake=false active=0 rlen=28` |

enwik/mozilla/nci/sao can activate the generic fixed-record detector, but they
do not satisfy NUMCOL's exact varied-replication plus progression conjunction.
That is the desired separation: NUMCOL does not equate record periodicity with
numeric fixed-column semantics.

## Correctness validation

Final validation after `cargo fmt`:

- `cargo fmt --check`: clean.
- `cargo test --release`: **88 lib tests passed, 17 main tests passed**, zero
  failures.  The only warning is the pre-existing `WordMatchExpert::mode`
  dead-code warning.
- NUMCOL unit coverage includes MSB-first prefix helpers, synthetic numeric
  detector wake, flat/noise non-wake, integrated roundtrip/determinism, and
  byte17 registry validation.
- Full numeric feature-on command-line decode: byte-identical (`cmp` exit 0).
- All nine 64 KiB ablation command-line decodes: byte-identical.
- All fourteen neutrality command-line decode rows: byte-identical.
- Feature-off numeric64k is byte-identical to the inherited p134 output,
  validating exact mixer widening/feature-off semantics.

## Cost and limitations

NUMCOL's final reported expert-family memory is 1,048,704 B, dominated by three
2^14-slot x 2-way exact-key bit tables plus detector/column statistics.  The
six additional mixer lanes add only small fixed row-state overhead.  This is
bounded and input-independent.

The detector is deliberately brittle about replication exactness: one mismatch
prevents a pair from remaining exact under the current statistics.  That is a
precision tradeoff justified by the exact target and the nci negative control,
not a general claim about noisy replicated databases.  A future relaxed matcher
would need a separate causal contrast statistic and a fresh neutrality battery.

Cols6-7 remain unchased noise.  The remaining distance to NORACLE3's idealized
ceiling is about 3,598 B after the measured -19,614 B gain; some of that is
mixer adaptation/interference and rare counter resets rather than newly
permissioned noise prediction.

## Artifacts and harnesses

Workdir: `/tmp/p144-numcol-work`.

- `AGENT_STATE.md` — resumable handoff log.
- `run_neutrality.sh` — sequential neutrality battery.
- `run_numcol64_ablations_v2.sh` — final 64 KiB ablation matrix.
- `runs/numcol_neutrality.tsv`, `runs/numcol64_ablation_v2.tsv` — machine-readable results.
- `logs/` — encode/decode reports for all rows.

