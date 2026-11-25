# Closing the enwik gap toward cmix: text, structure, and indirect contexts

Branch `p26-crown-gap`, based on `p22-generality` (`6753e96`).  This branch
attacks the specific gap documented in `GENERALITY.md`: the canonical
fixed-point `fixeddirect` bit-tree mixer compressed the first 1,000,000 bytes
of enwik8 (the enwik6 benchmark input) to **260,173 bytes / 2.081384 bpb**,
while the published cmix enwik6 result is **173,431 bytes / 1.387448 bpb**.

**Result:** the default codec now produces **243,920 bytes / 1.951360 bpb**
on the identical input, a reduction of **16,253 bytes (-6.25%, -0.130024
bpb)** with no preprocessing, no dictionary, and no floating-point model
training.  This closes **18.74%** of the original 86,742-byte gap to cmix.
The remaining gap is still large: **70,489 bytes**, or **0.563912 bpb**
relative to the published cmix bit rate.  The branch is therefore a real but
partial crown-gap result, not a cmix parity claim.

## Exact artifacts and verification

Input: first 1 MB of enwik8 / enwik6, sha256
`369b688978f649681136198fb96db14c1616756260c55fb4b65e9bc049552cad`.

| output | container bytes | payload bytes | bpb | sha256 |
|---|---:|---:|---:|---|
| baseline `--no-text`, original default | 260,173 | 260,157 | 2.081384 | `bad94b3cc26e7d22f5391c5f03cb738724b12ba254026c278ddd453e035ba036` |
| final default, text mask 123 | 243,920 | 243,904 | 1.951360 | `d5dac792ba8009b7a3a2da9847e29123102e45d0fd54844919ce1ab4db1162ce` |

Verification performed on the final artifact:

* normal self-describing decode, separate process, `cmp` against the input:
  **PASS**;
* two independent encode processes produced bit-identical output with the
  sha256 above: **PASS**;
* `--no-text` after the integration reproduced the old baseline bitstream
  exactly, same sha256 `bad94b3c...35ba036`: **backward-bitexact PASS**;
* `cargo test`: **10/10 PASS**;
* final single-thread local timing: encode 7.093 s (0.141 MB/s), decode
  6.458 s (0.155 MB/s).  These are small-input timings on the development
  machine, not a tuned performance claim.

The final logical table-memory report sums to about **41.0 MiB** (including
base mixer tables and a small inactive bigram table allocation).  This is far
above the old ~25 MiB configuration but still roughly two orders of magnitude
below cmix's published ~19 GiB-scale enwik6 memory use.  The memory figure is
the codec's own logical table accounting, not an RSS measurement.

## What was implemented

All additions are inside the canonical Rust fixed-point bit-tree mixer.  The
arithmetic coder, fp64 interval-mass operation order, integer logistic mixer,
and legacy expert-update order were not refactored.  New experts write into
previously neutral fixed mixer slots; a zero input is exactly neutral and
untrained in the paq-style integer mixer.  The 16-byte container header now
stores the 7-bit text ablation mask in flag bits 1..7, so normal `.pz` files
are self-describing.  `--raw` decoding still requires the correct explicit
mask.

The final default mask is **123 = 1+2+8+16+32+64**:

| bit | expert | final status |
|---:|---|---|
| 1 | current-token byte continuation | on |
| 2 | previous-token boundary byte continuation | on |
| 4 | previous-token-bigram byte continuation | implemented, off by default |
| 8 | current-token x previous-token byte continuation | on |
| 16 | bracket/punctuation/nesting byte continuation | on |
| 32 | XML/wiki tag-name byte continuation | on |
| 64 | indirect bit-history continuation expert | on |

### 1. Word/token contexts

`rustmixer/src/text_experts.rs` implements the causal lexical state mined
from cmix v21.  In cmix, `ContextManager::UpdateWords` updates rolling
case-folded alphanumeric/high-byte token hashes and shifts completed token
hashes at token boundaries (`src/context-manager.cpp:29-48` in the pinned v21
source).  cmix then instantiates 18 sparse word combinations as indirect
models (`src/predictor.cpp:104-115`), plus word-context match/direct variants
(`src/predictor.cpp:117-130`).

The pipr adaptation is not a source port.  It uses the same kind of causal
current/previous token hashes but stores bounded exact-key byte-continuation
counts, so every expert can be evaluated as a coherent byte distribution over
the existing MSB-first bit tree.  Experts are sleeping: first-time contexts
contribute exactly zero input and train only after the byte is revealed, so
they cannot hide behind the backoff distribution.

The dominant member is the current-token prefix context: it conditions the
next byte on the case-folded hash of the token prefix read so far and its
capped length.  This is a lexical analogue of order-n continuation that
generalizes across positions in a document.  Boundary contexts use the last
completed token, punctuation/gap features, and token combinations.

### 2. Nested/expression and XML/wiki structure contexts

The second family adapts paq/cmix `nestModel` ideas to the same sleeping
byte-continuation representation.  It maintains deterministic integer state
for additive bracket nesting, punctuation/markup hashes, recent character
classes, and a long unpunctuated-run reset.  A second small recognizer tracks
the first alphanumeric tag name after `<` or `</`, whether the coder is
inside a tag, tag position, and the most recently closed/opened tag.  These
features form two additional byte-continuation contexts.

This is intentionally much smaller than paq8's full text/XML machinery: no
stemmer, language detection, sentence/paragraph model, or full XML validation
was ported.  It is a bounded causal structural context, not a preprocessor.

### 3. A true indirect bit-history context

The branch also implements the cmix indirect-context mechanism itself rather
than only byte-count analogues.  cmix's double-indirect family hashes a local
byte context to a continuation fingerprint and uses that fingerprint as a
context for per-bit history states (`src/predictor.cpp:166-177`).  pipr now
maintains one such order-2 -> order-2 continuation-fingerprint state, then
consults a bounded exact-key two-way associative binary-count table once per
bit-tree node.  The bit position and partial byte are part of the key.
Counts are integer, nonstationary, saturating/rescaled at total 31, and
Laplace-smoothed directly onto the arithmetic coder's 12-bit scale.

This expert is architecturally different from the byte continuation tables:
it does not form a full byte distribution.  Instead, its per-node conditional
bit probability is fed directly to the bit mixer.  First-occurrence contexts
remain neutral.

## Codelength ablations

### Individual families measured against the original baseline

These single-bit runs show the effect of each family alone, before
interaction with the rest of the text ensemble:

| mask | enabled experts | bytes | delta vs 260,173 |
|---:|---|---:|---:|
| 0 | none (baseline) | 260,173 | 0 |
| 1 | current token | 251,988 | -8,185 |
| 2 | previous token | 259,676 | -497 |
| 4 | previous-token bigram | 260,048 | -125 |
| 8 | current x previous token | 258,579 | -1,594 |
| 16 | nesting/expression | 256,880 | -3,293 |
| 32 | XML/wiki tag | 259,331 | -842 |
| 48 | nesting+tag | 256,663 | -3,510 |
| 64 | indirect bit-history | 255,378 | -4,795 |
| 15 | all four word experts | 251,263 | -8,910 |

### Leave-one-out at the final operating point

The final default is mask 123.  Removing each enabled component from that
exact mixture gives the most relevant justification because it accounts for
overlap with the other experts:

| mask | change from final | bytes | cost of removal |
|---:|---|---:|---:|
| 123 | final default | **243,920** | — |
| 122 | remove current token | 250,949 | +7,029 |
| 121 | remove previous token | 244,003 | +83 |
| 115 | remove current x previous | 244,402 | +482 |
| 107 | remove nesting/expression | 246,039 | +2,119 |
| 91 | remove XML/wiki tag | 244,073 | +153 |
| 59 | remove indirect bit-history | 247,579 | +3,659 |
| 127 | add word bigram back | 243,938 | +18 worse |

Every enabled expert pays for its inclusion in final stream codelength.  The
largest final-mixture contributions are current-token (+7,029 bytes if
removed), indirect bit-history (+3,659), and nesting/expression (+2,119).
Previous-token and tag contributions are small but positive.  The word-bigram
table is retained only as an experimental ablation bit: it helped slightly in
isolation (-125 bytes), but adding it to the final ensemble makes the stream
18 bytes larger, so it is excluded from the default.

A sensitivity check doubling the indirect table from 2^17 to 2^18 homes
improved the stream by only 74 bytes (243,846 vs 243,920) while adding about
2.5 MiB of logical table memory.  The smaller 2^17 table was kept as the
better memory/codelength tradeoff for this branch.

## What cmix still has that pipr does not

The pinned cmix v21 source shows that the remaining gap should not be
attributed to one trick.  cmix is a large online ensemble plus a deep
contextual mixing stack.  Relevant source facts:

* `Predictor::Predictor` installs bracket, FXCM, PAQ8 facade, PPMD, word,
  direct, match, and double-indirect models before constructing mixers
  (`src/predictor.cpp:25-37`).
* PPMD is order 25 with a 14,000 MiB arena parameter
  (`src/predictor.cpp:100-102`).
* There are 18 sparse word indirect contexts, additional word match/direct
  variants, four direct byte-context orders, ten match models, and eleven
  double-indirect parameterizations (`src/predictor.cpp:104-177`).  This
  branch ports one small representative of the indirect family, not the full
  inventory.
* cmix uses a byte-level LSTM (vocab x vocab, 200 cells, 2 layers, horizon
  100) for byte-model mixing (`src/predictor.cpp:184-190`).
* Its mixer stack has multiple layers and many context-selected weight
  vectors, with mixer outputs recursively fed forward as inputs and final
  calibration/SSE (`src/predictor.cpp:193` onward).  pipr still has only one
  integer logistic mixer with 8 bit-position contexts.
* cmix's preprocessing detects text-like blocks and applies a paq-derived
  dictionary transform.  The dictionary replaces common words with short
  high-byte/control codes, handles capitalization, and pretrains the predictor
  on the dictionary stream.  That is a fundamentally different accounting
  regime from this branch: the English dictionary/pretraining artifact is
  hundreds of KiB and would be a substantial fraction of the entire 1 MiB
  compressed output if charged as transmitted/model bytes.  The exact role of
  the dictionary in the published enwik6 table entry is not established here,
  so this is an accounting caveat rather than an accusation.

Honest decomposition: this branch measured the value of small word,
structure, and one indirect-context representative in pipr, but it did **not**
run cmix ablations.  Therefore no exact byte split among PPMD, match models,
the LSTM, deeper mixing, SSE, or preprocessing is claimed.  The most plausible
remaining contributors, in architectural order, are:

1. **model inventory depth** — many interacting match/direct/indirect word
   and byte contexts rather than one representative each;
2. **long-range match and PPMD-like high-order modeling** — especially
   important for repeated XML/article scaffolding;
3. **contextual multi-layer mixing and final calibration** — pipr's mixer is
   deliberately tiny by comparison;
4. **online byte/LSTM modeling** — absent here;
5. **text preprocessing/dictionary modeling** — potentially important but
   requiring explicit byte accounting before a fair comparison.

Bit-level SSE is not inherently impossible in pipr (the fixeddirect mixer does
produce one causal bit probability per node), but it is not a trivial port of
cmix's final stage: cmix calibrates probabilities produced by a much deeper
mixer stack and uses its own quantized auxiliary contexts.  Byte-level SSE, as
discussed in `FINAL_MERGE.md`, still does not transfer because fixeddirect
never forms one unified byte distribution outside the bit tree.

## Entity-transform probe (not adopted)

A small offline probe replaced the four literal XML entities `&quot;`,
`&amp;`, `&lt;`, and `&gt;` with single control bytes using a reversible
escape scheme.  The transformation removed 15,497 raw bytes (1,000,000 ->
984,503), but compressing the transformed stream with the original codec saved
only **282 container bytes** (259,891 vs 260,173); with word experts it saved
**334 bytes** (250,929 vs 251,263).  The compressor was already capturing most
of the repetitive entity structure.  This does not rule out cmix's full
dictionary transform, but it does show that naive entity compaction is not the
missing 70 KiB.

## Cost position

The final codec remains deterministic, single-threaded, streaming, and
bitexactly invertible, but the new experts are not free: local throughput fell
from roughly 0.26 MB/s class in the old generality audit to 0.141/0.155 MB/s
encode/decode on this 1 MiB benchmark, and logical table memory rose to about
41 MiB.  Compared with the published cmix enwik6 cost (~832 s and ~19 GiB
class), pipr is still roughly two orders of magnitude faster and lower-memory,
but cmix remains 70,489 bytes smaller.  That is the current frontier.

## Reproduction

```sh
git checkout p26-crown-gap
cd rustmixer
cargo build --release

# input must be the first 1,000,000 bytes of enwik8 with sha256
# 369b688978f649681136198fb96db14c1616756260c55fb4b65e9bc049552cad
./target/release/pipr c ../enwik6-1mb.bin /tmp/final.pz
./target/release/pipr d /tmp/final.pz /tmp/final.out
cmp ../enwik6-1mb.bin /tmp/final.out

# backward-compatibility bitstream check
./target/release/pipr c --no-text ../enwik6-1mb.bin /tmp/notext.pz
shasum -a256 /tmp/notext.pz   # bad94b3cc26e7d22f5391c5f03cb738724b12ba254026c278ddd453e035ba036

# ablation examples
./target/release/pipr c --textmask 1   ../enwik6-1mb.bin /tmp/mask1.pz
./target/release/pipr c --textmask 64  ../enwik6-1mb.bin /tmp/mask64.pz
./target/release/pipr c --textmask 123 ../enwik6-1mb.bin /tmp/final-explicit.pz
```

The enwik input and generated `.pz`/`.out` artifacts are local benchmark
artifacts and intentionally are not committed.
