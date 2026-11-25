# GAPXWORD_RESULTS — R-TEXTGAP T3/T4

Branch: `p88-gapxword`  
Base: canonical grand-v10 (`e00faa3`)

## Mechanisms

This branch implements two independently toggleable causal text-gap families in
`rustmixer/src/gapxword_experts.rs`:

* **GAPJOINT-lite** (`--gapjoint` / `--no-gapjoint`): exact-key sleeping
  byte-continuation experts for rolling non-word separator-token state:
  `(curhash,lastbyte,gapToken1)`, `(gapToken0,prevhash,lastbyte)`, and
  `(curhash,prevhash,gapToken1,lenclass)`, where `lenclass` is the
  saturated current partial-word length class (0,1,2,3,4,6,9,13+).  Newlines are normalized to spaces
  in gap hashes and consecutive whitespace runs are suppressed to one hashed
  whitespace element.
* **XWORD** (`--xword` / `--no-xword`): persistent wiki lexical memories for
  the last completed word captured at `[[...]]` close, heading `==` close, and
  emphasis `''` close, emitting `(curhash,linkword)`,
  `(curhash,headingword,firstlinechar)`, and `(curhash,emphasisword)`.
  Here `firstlinechar` is the first significant (non-space/non-tab) byte of
  the current line; line/column byte-above state is deliberately left to the
  sibling LINEMODEL branch.

Both families use exact-zero sleeping discipline: first-time contexts train
only after the byte is revealed and contribute no mixer input while asleep.
Both families are enabled in the default canonical composition; the positive/negative flags remain available for ablation and opt-out.  Their initial mixer weights are zero.  Slots 68..=75 are deliberately reserved
zero firebreaks for the sibling p84 LINEMODEL/CAPSTATE allocation; p88 uses
slots 76,77,78 for GAPJOINT, 80,81,82 for XWORD, and 79/83 as pair-padding
zero inputs.  The mixer is widened from 68 to 84 inputs without moving any
pre-existing pairwise accumulator.

## Container registry

Canonical byte10 bits 0x01..0x40 were already full.  This branch implements
the same chained-registry shape coordinated with the sibling line/cap branch:
byte10 bit 0x80 means that one chained byte16 follows the fixed 16-byte
header.  Byte16 allocations here are:

* `0x01`/`0x02`: reserved for the p82 substitution-shadow and p87 DMC/copy-gate
  lines;
* `0x04`/`0x08`: reserved for sibling p84 LINEMODEL/CAPSTATE;
* `0x10`: GAPJOINT;
* `0x20`: XWORD;
* `0x80`: reserved further-chain escape, currently rejected.

Zero byte16, unknown bits, reserved sibling/passenger bits pre-merge, and further escapes are
rejected.  Feature-on streams therefore pay exactly one container byte, which
is included in every measured size below.

## Validation status

* `cargo test --release`: passed in the final tree.  The fixed-codec test covers feature-on
  roundtrip, repeated-encode determinism, and streaming=batch equality.
* Feature-off enwik1m is byte-identical to canonical v10:
  `231,145` bytes, sha256
  `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774`.
* Feature-off lean1m is byte-identical to canonical v10:
  `112,578` bytes, sha256
  `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f`.
* Final-registry combined enwik1m and lean1m compressed streams decoded byte-exactly;
  the final XWORD-only enwik1m stream also decoded byte-exactly; feature-off
  and remaining family-ablation roundtrips were validated during measurement.
* xray1m and osdb1m combined canonical streams decoded byte-exactly.

## enwik1m ablation (first 1,048,576 bytes)

Measured with `--no-preproc`; enwik1m is raw-selected in canonical mode, so
these sizes are directly comparable to the canonical v10 anchor.  Feature-on
sizes include the one-byte chained registry overhead.  GAPJOINT-containing
rows were re-encoded with the final lenclass implementation and final byte16
allocation.  XWORD-only arithmetic payloads are independent of GAPJOINT/lenclass;
those measured streams were remapped only in byte16 from the provisional to the
final allocation.

| configuration | bytes | delta vs off | sha256 |
|---|---:|---:|---|
| off | 231,145 | — | `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774` |
| GAPJOINT only | 230,887 | **-258 (-0.112%)** | `2bafc7ee191ed920e1e35bcb92783645ebefcf45ed9c4767e075566fe2256ae7` |
| XWORD only | 229,537 | **-1,608 (-0.695%)** | `dcce05148123a4156456a40ab50420e29891b1c413f89831a9b9294c74e93435` |
| both | **229,440** | **-1,705 (-0.738%)** | `56aa54ac71b9f2cc2f1b83947187a38afc7a35fdb4ab6659337370a675048e01` |

The combined 1 MiB result is inside the raid estimate of 0.3–1.0%.  XWORD is
the dominant mechanism; GAPJOINT is positive standalone but overlaps strongly
with XWORD (97 B incremental after XWORD at this scale).

## lean1m neutrality/generality (first 1,048,576 bytes)

Measured with `--no-preproc`; lean1m is raw-selected in canonical mode.
Feature-on sizes include the chained byte.

| configuration | bytes | delta vs off | sha256 |
|---|---:|---:|---|
| off | 112,578 | — | `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` |
| GAPJOINT only | 112,442 | **-136** | `5ebfb9d36a625195cd916b56d5ef3a6548c625cfd4a4de045dd1d42cb28e3c10` |
| XWORD only | 112,436 | **-142** | `388e85e28e3408267dac318b4496d6d89114abc18d1e9e639240efc2fc769ef8` |
| both | **112,349** | **-229 (-0.203%)** | `dff7b10d7bb0ce7cbb0f1e5bd4e32e4813ec905b4cbdffb324ceca3e517361ff` |

Lean is not merely neutral at 1 MiB; it is positive.  XWORD can fire in source
text through apostrophe-pair constructs, while GAPJOINT is a generic lexical
separator mechanism.

## Scale/generality measurements

Canonical container mode (PP41 try-both active) is used for these rows.
Enwik10m is raw-selected both off and on, so the chained byte is the only
container overhead in the on stream.

| corpus/config | bytes | delta vs v10/off | sha256 |
|---|---:|---:|---|
| enwik10m off | 2,204,547 | — | `472f9144e6cee0fc2a38c0d982691d2e9b0197e14af5ef1edf52cc67670d3cc9` |
| enwik10m both | **2,188,771** | **-15,776 (-0.716%)** | `43cc5706db174e3f75f45b8ef1a4c6d98319ef5bb9e8632c25ac3051d61f0dd1` |
| lean10m both | **835,032** | **-1,210 (-0.145%)** | `23e590bd0da1361360ec2e716e94dd4a44dbac15ef637551622107dfbfe337bd` |
| xray1m both | **446,292** | **-1,037 (-0.232%)** | `0c6720bd4da84e57fb503e203f894f5f78da8c9072bc198da3889fada75f5886` |
| osdb1m both | **251,078** | **-203 (-0.081%)** | `fed9f00d32a10321aeaee219bf3250808f7b890ec1ff1a130590bd99cbb5967e` |

Enwik10m scale behavior is therefore essentially unchanged from enwik1m
(-0.716% vs -0.738%).  Raw payload improved by 15,777 B; even the PP41
candidate improved by 15,303 B (2,218,818 to 2,203,515), although raw remains
the selected representation.

Lean10m remains positive at scale in canonical PP41-selected mode: the
feature-on PP41 payload is 835,015 B versus the canonical 836,242 B v10
container.  Thus the one-byte chained registry does not erase the gain.
Xray and osdb are both raw-selected.  Their PP41 candidates lose (451,758 B
versus 446,275 B raw on xray; 255,007 B versus 251,061 B raw on osdb), yet both
generality probes remain positive after paying the chained byte.  Xword/gap
state is therefore not merely an enwik XML artifact, although the gain is
largest there.  Xray and osdb both decoded cmp-exactly.


## Cost

The six byte-continuation tables use 2^16 home slots each with capacity one:
851,968 B per table, or **5,111,808 B** fixed table memory when both families
are enabled.  The mixer is widened by 16 inputs (including eight dormant
sibling-reservation/zero-pad lanes), adding weight/input storage and integer pairwise-sum width.  Zero/firebreak
lanes contribute exact zero when the corresponding family is off.  XWORD capture state itself is scalar causal state, not
an unbounded topic database.

Encode-time measurements on this machine are noisy because many sibling pipr
jobs were active.  Enwik10m wall time was 584.1 s off versus 536.5 s combined
(despite the additional PP41 candidate work being identical in kind), so no
meaningful throughput regression is established.  The mechanism does add six
table probes/updates per byte and the fixed memory footprint above; that is the
honest cost.

## Kill-gate decision

**PASS: enable GAPJOINT and XWORD by default.**

* Enwik positive at 1 MiB: **-1,705 B (-0.738%)**.
* Enwik positive at 10 MiB: **-15,776 B (-0.716%)**.
* Lean positive/neutral at 1 MiB: **-229 B (-0.203%)**.
* Lean positive at 10 MiB: **-1,210 B (-0.145%)**.
* Generality probes are also positive: xray1m **-1,037 B** and osdb1m
  **-203 B**, both including the one-byte chained registry overhead.

The raid-estimated combined enwik gain was 0.3–1.0%; measured gain is 0.738%
at 1 MiB and 0.716% at 10 MiB, squarely in range.  XWORD dominates at 1 MiB,
while GAPJOINT supplies a smaller positive generic separator mechanism.  Their
combined gain is slightly less than additive because the families share lexical
boundary evidence.
