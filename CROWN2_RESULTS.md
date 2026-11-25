# CROWN RAID 2 — strip-mining cmix: word-match, deep indirect contexts, and multi-layer mixing

Branch `p34-crown2`, based on `grand-v2` (`488328d`).  This branch continues
the cmix inventory transfer documented in `CROWN_GAP.md` (p26), attacking the
remaining documented taxonomy in the pinned cmix v21 source:

1. **word-match copy continuation** (`src/predictor.cpp:117-130`) — direct
   word-level copy models, which pipr did not have (it had byte-level
   order-4/6/8 copy experts only);
2. **the eleven double-indirect context configurations**
   (`src/predictor.cpp:166-177`) — context-of-context bit-history models, of
   which p26 ported exactly one;
3. **sparse word indirect contexts** (`src/predictor.cpp:104-115`) —
   word-keyed bit-history models, whereas p26 built only word-keyed
   byte-continuation experts;
4. **cmix's multi-layer contextual mixer structure**
   (`src/predictor.cpp:193+`) — the deepest architectural difference: pipr's
   mixer was a single-layer integer logistic mixer with 8 bit-position
   weight-vector contexts, while cmix stacks two layers of context-selected
   mixers whose outputs feed forward into a final mixer.

All four items were implemented as feature-flagged additions to the canonical
fixed-point bit-tree mixer, in the new module `rustmixer/src/crown2_experts.rs`
plus a generic integer mixer layer in `fixed.rs`.  Every addition is
deterministic integer or deterministic fp64 arithmetic replayed in the same
operation order by encoder and decoder; every new expert input sleeps at
exactly zero when its context has no evidence, so disabled or unproven
contexts are bit-invisible.

## Headline results

The canonical enwik6 benchmark input is the first 1,000,000 bytes of enwik8,
sha256 `369b688978f649681136198fb96db14c1616756260c55fb4b65e9bc049552cad`.
The measured grand-v2 baseline on this exact input is **236,210 bytes**
(note: this differs from the 246,023-byte figure in `GRAND_V2.md`, which was
measured on the first 1 MiB = 1,048,576 bytes, a longer input).

| composition | enwik6 1MB bytes | lean 1MiB bytes |
|---|---:|---:|
| grand-v2 baseline (measured here) | 236,210 | 122,736 |
| **crown2 default (dblind + dblind3 + wordind + mixer2l)** | **232,967** | **120,383** |
| delta | **-3,243 (-1.37%)** | **-2,353 (-1.92%)** |
| everything incl. word-match big tables | 232,863 | 120,317 |

Against the published cmix enwik6 figure of 173,431 bytes: the grand-v2
baseline gap was 62,779 bytes; the crown2 default closes **5.2%** of that
remaining gap (3,243 bytes), leaving 59,536.  Cumulatively, from the original
fixeddirect 260,173-byte baseline, pipr has now closed 31.4% of the total
86,742-byte gap to cmix.  There is no preprocessing, no dictionary, and no
neural component in any of these numbers.

Cross-corpus generality of the default composition (first 1 MiB of each file,
grand-v2 baseline vs crown2 default):

| input | grand-v2 | crown2 default | delta |
|---|---:|---:|---:|
| enwik6 first 1MB | 236,210 | 232,967 | -3,243 |
| lean 1MiB | 122,736 | 120,383 | -2,353 |
| silesia/dickens | 245,611 | 243,524 | -2,087 |
| silesia/ooffice | 452,770 | 440,351 | -12,419 |
| silesia/osdb | 284,698 | 275,898 | -8,800 |
| silesia/x-ray | 454,247 | 452,058 | -2,189 |

Every measured input improved, with the largest gains on binary data.

## 1. What was implemented

### 1.1 Word-match copy continuation (cmix item 1) — feature bit 0x01/0x20

`WordMatchExpert` in `crown2_experts.rs` mirrors cmix's Match model semantics
keyed on lexical rather than byte-order contexts:

* three key combinations following cmix's sparse word-match inventory:
  current partial word (cmix `{1}`), previous word x evolving partial word
  (`{1,2}` lineage), and previous bigram x evolving partial word (`{1,2,3}`
  lineage), all case-folded exactly like the p26 lexical state;
* cmix's exact copy-source discipline: re-resolve the source from the
  context table at every byte boundary while fewer than 8 consecutive bits
  have matched, otherwise advance the running source by one position;
* cmix's exact confidence adaptation: per-bit-length probability table with
  cold ramp `0.5 + (i+0.5)/512`, count-capped divisor schedule
  (`delta=0.5`, `limit=200`), bit-level match length up to 255;
* positions are stored as continuation positions in a direct-mapped table,
  exactly as cmix stores `map[context] = history_pos`.

The pipr sleeping adaptation: with no table hit the expert emits exactly zero
mixer input (cmix never sleeps, but its cold confidence starts within 0.001
of one half, so a sourceless cmix match model is neutral noise; pipr exact-
zeroes it instead).  Table size is 2^16 entries by default; feature bit 0x20
selects a 2^18-entry variant.

### 1.2 Double-indirect contexts (cmix item 2) — feature bits 0x02/0x10

`DoubleIndirectExpert` generalizes the p26 indirect mechanism to cmix's full
(order1, hashsize1, order2, hashsize2) parameterization: a trailing order-1
byte context indexes a table of order-2 continuation fingerprints, and the
current context's fingerprint keys a per-bit binary-count table (the p26
bounded two-way associative table, first-occurrence neutral, integer
saturating counts).  Configurations in the default composition:

* bit 0x02: `{1,8,1,8}` (slot 32) and `{1,8,3,8}` (slot 33);
* bit 0x10: `{2,8,1,8}` (slot 37).

The namespace salt is XORed into the fingerprint so no fingerprint bit is
clamped (an OR-ed salt in the first development iteration aliased high
fingerprint bits of `{1,8,3,8}`; the fix measurably improved that family).

### 1.3 Sparse-word indirect bit-history (cmix item 3) — feature bit 0x04

`WordIndirectExpert` keys the same bounded binary-count table on the causal
lexical state: current partial word (slot 34), last completed word (slot 35),
and previous-word bigram (slot 36), each combined with positional/capped-
length features.  These are bit-history analogues of cmix's 18 sparse word
indirect contexts, at bounded memory.

### 1.4 Multi-layer contextual mixing (cmix item 4) — feature bit 0x08

The single biggest architectural transfer.  When enabled, three layer-0
mixtures of the same 40 expert inputs predict independently per bit:

* the **base mixer** — pipr's exact grand-v2 integer logistic mixer, 8
  bit-position contexts, error multiplier 7 (untouched code path);
* a **slow reference mixture** — same inputs/contexts, error multiplier 2,
  the integer analogue of cmix's many low-learning-rate mixers;
* a **copy-regime mixture** — 16 weight-vector contexts indexed by
  `(bitpos, copy-active)`, where copy-active is whether any byte-level or
  word-level copy expert supplied nonzero evidence this bit.  This is the
  bounded analogue of cmix's context-selected mixer weight vectors: copy
  regimes and noise regimes learn entirely different expert weights.

A **second-layer mixer** (3 inputs, 8 bit-position contexts, rate 7) then
mixes the three stretched layer-0 output probabilities.  Following cmix,
every mixer trains greedily on the revealed bit against its own output;
there is no backpropagation through the layers.  SSE calibration and
confidence skipping operate on the second layer's output exactly as they
operated on the base mixer's output (documented format decision).

All mixer arithmetic is the paq8l integer recurrence verbatim — same pairwise
accumulation order, squash table, and input-driven training delta — so the
whole stack is integer-deterministic.

## 2. Container format: version 3

Streams enabling any crown2 feature use version 3/codec 2:

```
bytes 0..3   "PIPR"
byte  4      version = 3
byte  5      codec = 2
bytes 6..7   grand 16-bit feature word, little-endian (unchanged meanings)
byte  8      crown2 extended feature byte
bytes 9..15  uncompressed length, 56-bit big-endian
```

Extended feature byte bits: 0x01 word-match, 0x02 double-indirect, 0x04
sparse-word indirect, 0x08 multi-layer mixer, 0x10 third double-indirect
config, 0x20 large-table word-match (requires 0x01).  Inputs of 64 PiB or
more are not representable.  Version-2 and version-1 streams decode exactly
as before; the version-3 stream layout is new on this branch.

The mixer input vector was widened from 32 to 40 slots for the new experts.
This is bit-invisible for all pre-crown2 streams: zero inputs contribute
exactly zero to the pairwise logit accumulation, and paq's input-driven
training delta is exactly zero for zero inputs.  Verified:

* `--legacy` lean 1MiB reproduces the final-merge oracle hash
  `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700` exactly;
* `--no-crown2` lean 1MiB reproduces the grand-v2 oracle hash
  `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f`
  exactly, before and after the crown2 default flip.

## 3. Codelength ablations (enwik6 1MB / lean 1MiB)

### 3.1 Individual families over the grand-v2 baseline

| added feature | enwik bytes | delta | lean bytes | delta |
|---|---:|---:|---:|---:|
| none (grand-v2 baseline) | 236,210 | — | 122,736 | — |
| word-match (small tables) | 235,124 | -1,086 | 122,027 | -709 |
| double-indirect | 235,523 | -687 | 121,867 | -869 |
| sparse-word indirect | 235,459 | -751 | 122,133 | -603 |
| multi-layer mixer | 234,549 | -1,661 | 121,983 | -753 |

Every family is individually positive on both corpora.  The multi-layer
mixer is the strongest single addition on enwik, validating the brief's
suspicion that cmix's mixer structure is the deepest transferable idea.

### 3.2 Leave-one-out at the all-family operating point

Starting from all4 = word-match + double-indirect + word-indirect + mixer2l
(enwik 233,157 / lean 120,557):

| removed family | enwik bytes | removal cost | lean bytes | removal cost |
|---|---:|---:|---:|---:|
| none (all4) | 233,157 | — | 120,557 | — |
| word-match | 233,148 | **-9 (improves!)** | 120,548 | **-9 (improves!)** |
| double-indirect | 233,843 | +686 | 121,303 | +746 |
| sparse-word indirect | 233,676 | +519 | 120,893 | +336 |
| multi-layer mixer | 233,906 | +749 | 120,884 | +327 |

Double-indirect, sparse-word indirect, and the multi-layer mixer each pay
for their inclusion in stream codelength.  Word-match does not: removing it
from the text-heavy composition is neutral-to-positive.  Its isolated value
(-1,086 enwik) is fully absorbed by the combination of byte-level copy
experts, copy-conditional mixing, and the indirect families.

### 3.3 The word-match capacity and generality probes

Two hypotheses for word-match's composition neutrality were tested:

* **capacity**: large 2^18-entry tables (bit 0x20).  In composition on text
  this flips word-match positive again: compA+wmbig is 232,991/120,455 vs
  compA 233,148/120,548 (-157/-93).  Collision pressure, not just
  redundancy, was capping it.
* **generality**: on silesia/osdb (binary database records) word-match is
  strongly harmful in composition at either table size:

| osdb first 1MiB | bytes |
|---|---:|
| compA | 276,032 |
| compA + word-match big | 281,247 (+5,215) |
| compA + word-match small | 281,394 (+5,362) |
| compA + dblind3 | 275,898 (-134) |

In binary data the alphanumeric-token hypothesis is noise, and the copy
noise costs real codelength that adaptation cannot fully erase.  Word-match
is therefore **excluded from the default composition** but retained as
feature bits for text-like inputs — an honest text-only win and a documented
binary negative result.

### 3.4 Composition buildup on text

| composition | enwik | lean |
|---|---:|---:|
| grand-v2 baseline | 236,210 | 122,736 |
| +dblind+wordind+mixer2l (compA) | 233,148 | 120,548 |
| compA + dblind3 (**crown2 default**) | **232,967** | **120,383** |
| compA + word-match big | 232,991 | 120,455 |
| everything | 232,863 | 120,317 |

## 4. Cross-corpus generality of the crown2 default

| input first 1MiB (enwik: first 1MB) | grand-v2 | crown2 default | delta |
|---|---:|---:|---:|
| enwik6 1MB | 236,210 | 232,967 | -3,243 (-1.37%) |
| lean | 122,736 | 120,383 | -2,353 (-1.92%) |
| silesia/dickens | 245,611 | 243,524 | -2,087 (-0.85%) |
| silesia/ooffice | 452,770 | 440,351 | -12,419 (-2.74%) |
| silesia/osdb | 284,698 | 275,898 | -8,800 (-3.09%) |
| silesia/x-ray | 454,247 | 452,058 | -2,189 (-0.48%) |

No input regressed.  The largest gains are on binary data (ooffice, osdb),
which is notable because the ported contexts are mostly byte-order and
mixture-structure mechanisms rather than text heuristics: the double-indirect
continuation fingerprints capture exactly the fixed-length record structure
of database/binary files, and the copy-regime-conditional mixing helps
everywhere copy evidence exists.  These final-default numbers were produced
by the exact committed binary with no CLI flags (the composition is the
default), and each stream roundtripped byte-exactly in a separate decoder
process.

## 5. Verification

Per the swarm doctrine, all of the following were performed with the release
binary in separate processes:

* **roundtrips**: every composition measured above was decoded in a separate
  process and `cmp`-verified against the input for the enwik and lean 1MiB
  canonical files, including the final default composition: PASS;
* **edge cases**: empty input, one byte, 4KiB zeros, 64KiB deterministic
  pseudorandom, repetitive text — all roundtrip exactly with all crown2
  features enabled: PASS;
* **cross-process determinism**: two independent encode processes of the
  enwik 1MiB input with the composition produced byte-identical output
  (`cmp` clean): PASS;
* **backward bit-exactness**: `--legacy` and `--no-crown2` reproduce the
  final-merge and grand-v2 oracle hashes exactly (section 2): PASS;
* **`cargo test --release`**: 14/14 tests pass;
* **final-default roundtrips**: `final-enwik.pz` (232,967 bytes) and
  `final-lean.pz` (120,383 bytes) decoded byte-exactly in separate
  processes: PASS;
* **consistency**: the compA configuration encoded twice under different CLI
  spellings (`--dblind --wordind --mixer2l` before/after the default flip,
  with and without `--no-crown2`) produces byte-identical 233,148-byte
  output on enwik: PASS.

## 6. Cost position

The crown2 default is slower and larger than grand-v2, as expected for a
deeper model inventory.  Additional logical table memory over grand-v2's
~100 MiB-scale tables: double-indirect ~4.2 MiB, sparse-word indirect
~3.9 MiB, mixer layers ~50 KiB.  (Word-match, off by default, would add
~3.1 MiB at the large-table setting.)  On the heavily loaded shared swarm
machine, enwik 1MiB encodes measured roughly 18 s (grand-v2) to 31-42 s
(crown2 default); these timings are load-contaminated and are workload
evidence, not benchmarks.  The speed cost is dominated by the two companion
full-width layer-0 mixers; reducing that cost is future work and does not
affect the bitstream.

## 7. What remains of the cmix gap

After this branch the remaining enwik6 gap to cmix is 59,536 bytes
(232,967 vs 173,431).  Honest inventory of what is still missing, in the
suspected value order of the original taxonomy:

1. **PPMD order-25 with a multi-GiB arena** (`predictor.cpp:100-102`) —
   owned by another agent;
2. **the byte-level LSTM** (`predictor.cpp:184-190`) — explicitly out of
   scope, neural mission;
3. **the remaining double-indirect parameterizations** — only 4 of 11 are
   ported; each costs a bounded table and a mixer slot, and the first four
   show diminishing but positive returns;
4. **the full sparse-word indirect inventory** — 3 of 18 combinations
   ported;
5. **cmix's match-model inventory depth** — 10 byte-order match
   parameterizations plus interval/bit contexts vs pipr's 3;
6. **deeper layer-1 mixer context selection** — cmix's second layer uses
   ~20 context-selected mixers including interval/byte-class quantized
   contexts; pipr's second layer is a single small mixer;
7. **the dictionary/preprocessing transform** — requires explicit byte
   accounting before fair comparison (see CROWN_GAP.md caveats).

## 8. Reproduction

```sh
git checkout p34-crown2
cd rustmixer && cargo build --release

# crown2 default composition (version-3 stream)
./target/release/pipr c ../enwik6-1mb.bin /tmp/final.pz     # 232,967 bytes
./target/release/pipr d /tmp/final.pz /tmp/final.out
cmp ../enwik6-1mb.bin /tmp/final.out

# exact grand-v2 bitstream
./target/release/pipr c --no-crown2 ../lean-1mb.bin /tmp/g.pz
shasum -a256 /tmp/g.pz   # f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f

# ablations
./target/release/pipr c --no-crown2 --dblind ../enwik6-1mb.bin /tmp/d.pz
./target/release/pipr c --no-crown2 --mixer2l ../enwik6-1mb.bin /tmp/m.pz
./target/release/pipr c --no-crown2 --wordind ../enwik6-1mb.bin /tmp/w.pz
./target/release/pipr c --no-crown2 --wordmatch ../enwik6-1mb.bin /tmp/wm.pz
./target/release/pipr c --crown2 --wmatchbig ../enwik6-1mb.bin /tmp/all.pz
```

Note that CLI crown2 flags are additive on the default composition; use
`--no-crown2` first when measuring individual families.  Benchmark inputs
and `.pz` artifacts are local and intentionally uncommitted.
