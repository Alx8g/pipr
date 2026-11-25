# grand-v4 composition notes

`grand-v4` composes four previously separate lines of work without changing
their bit-invisible behavior when disabled:

1. grand-v3: canonical grand-v2 plus the PPMD-style high-order escape cascade
   (feature-word bit 14, mixer input slot 29),
2. crown2: deep indirect contexts and multi-layer contextual mixing,
3. diet2: reduced memory geometry and deterministic copy-table eviction,
4. p32-levels: the legacy curated speed/ratio compression-level ladder.

The branch is intentionally conservative about compatibility.  Disabling the
new extended features reproduces the earlier canonical streams bit-for-bit;
the accepted anchors are listed in the validation section below.

## Container and feature-bit decisions

### Base feature word

Version-2/codec-2 streams retain the grand-v3 16-bit little-endian feature
word in header bytes 6..7 and a 64-bit big-endian length in bytes 8..15.
Bit assignments remain:

* bits 0..4: zoo32/match/align4/align16/SSE,
* bits 5..11: text-expert mask,
* bits 12..13: confidence-skip code,
* bit 14: PPMD,
* bit 15: numeric-level namespace.

### Extended version-3 header

Crown2 needs more self-describing bits than remain in the 16-bit word.  Any
nonzero crown2 or diet2 extended feature therefore uses container version 3,
codec 2.  Bytes 6..7 still contain the unchanged base feature word.  Byte 8 is
an extended-feature byte and bytes 9..15 contain a 56-bit big-endian length.
Inputs of at least 2^56 bytes are rejected in that representation.

Extended-byte layout:

* `0x01` crown2 word-match copy continuation,
* `0x02` crown2 double-indirect `{1,8,1,8}` and `{1,8,3,8}`,
* `0x04` crown2 word-indirect contexts,
* `0x08` crown2 multi-layer contextual mixer,
* `0x10` crown2 third double-indirect `{2,8,1,8}`,
* `0x20` large-table word-match variant (valid only with `0x01`),
* `0x40` diet2 geometry,
* `0x80` reserved and rejected.

This deliberately does **not** reuse p33-diet2's experimental feature-word bit
14.  That bit had already been assigned to PPMD in grand-v3.  Experimental
stand-alone diet2 streams therefore are not silently misdecoded as PPMD
streams; they are outside the grand-v4 compatibility contract.

### Numeric levels

Bit 15 keeps the exact p32-levels semantics: when set, the low fifteen bits are
a level number rather than independent feature flags.  Levels 1..6 use this
numeric form because their reduced substrate shape is not representable in the
orthogonal feature word.  Levels 7..9 use the older orthogonal feature-word
form so level 9 remains byte-for-byte canonical grand-v2.

This compatibility decision is explicit: **level 9 is not redefined as the
new grand-v4 maximum**.  Redefining it would silently change the meaning of an
existing self-describing stream/CLI contract.  The grand-v4 default is a
separate ratio-first operating point outside the legacy numeric ladder.  Level
streams never use version 3 or crown2/diet2 extended bits.  Their constructors
explicitly leave `ppmd=false`, `crown2=0`, and `diet2=false`, so grand-v4
defaults cannot leak into legacy level definitions.

Reduced numeric levels use the pre-PPMD substrate exactly as p32 defined it.
PPMD depends on shared order-4/8/16 tables that those profiles disable, so the
branch does not invent an unmeasured reduced-PPMD composition.  Custom reduced
substrates remain available only through explicit raw/expert overrides.

## Mixer-slot and widening decision

Grand-v3 had only slots 30/31 free; crown2 originally used slot 29, colliding
with PPMD.  The v3+crown2 measurements showed that all six default crown2
inputs remained codelength-positive with PPMD enabled, so squeezing the
composition into two slots was not a valid lossless design.  The mixer was
therefore widened uniformly to 40 inputs:

* 0..28: original grand experts/text inputs,
* 29: PPMD,
* 30,31,38: optional word-match inputs (remapped away from PPMD's slot 29),
* 32..37: double-indirect and word-indirect inputs,
* 39: reserved.

A disabled optional input is exactly zero in the logit dot product and trains
exactly zero.  This is not merely a source-level assumption: with crown2 and
diet2 disabled the widened codec reproduces the grand-v3 1MiB anchor hash
exactly.  The zero-width alternative would have required dropping measured
positive experts or changing their numeric identities.

Crown2 default bits are `0x1e`: `dblind + wordind + mixer2l + dblind3`.
Word-match remains optional.  It helped text in isolation but was redundant or
harmful in composition and especially suspect on binary data.

## Diet2 composition decision

Diet2 is enabled in the default grand-v4 composition because memory reduction
is one of the branch goals, but the measured tradeoff is stated honestly: in
the post-PPMD/crown2 composition it is not ratio-free.

Its format-affecting geometry includes the smaller match substrate
(2^15 buckets, four ways, deterministic length/recency victim eviction),
removal of the order-2 positional experts, packed saturating positional
counts, truncated order-16/32 keys, halved order-32 slots, unchanged order-16
slot count, a 2048-row dense2 arena, and halved text continuation tables.
Bit-invisible narrowing (u64 to u32 match positions and u32 to u16 dense2 row
pointers) is always present and does not by itself select diet2.

The level-system copy substrate was unified rather than cherry-picked:
logical bucket ways are parameterized, while round-robin canonical geometry
and diet2 victim geometry remain distinct format choices.  For legacy reduced
levels, using only the first one/two logical ways of each bucket is equivalent
to p32's partially populated four-way arrays, so their streams remain exact.
The backward-extension cap is a constructor parameter and canonical full
streams keep cap 64.

## Measurements

All sizes below include the 16-byte container.  Encoding/decoding used the
same release binary on this host; cross-process determinism used two separate
encoder invocations.

### Crown2 with PPMD

Lean 1MiB ablations from the post-merge measurement run:

| configuration | bytes | delta vs full crown2 |
|---|---:|---:|
| grand-v3 baseline, crown2 off | 118,837 | +1,750 |
| full crown2 default `0x1e` | **117,087** | 0 |
| no mixer2l | 117,596 | +509 |
| no wordind | 117,423 | +336 |
| no double-indirects | 118,010 | +923 |

enwik 1MiB:

| configuration | bytes |
|---|---:|
| grand-v3 baseline | 239,840 |
| full crown2 default | **237,199** |
| no mixer2l | 238,377 |
| no double-indirects | 238,042 |
| no wordind | 237,846 |

Thus the crown2 families still pay after PPMD, although less dramatically than
in the pre-PPMD crown2 branch.  The full composition roundtripped byte-exactly.

### Diet2 interaction

| input/composition | bytes | note |
|---|---:|---|
| Lean 1MiB, v3+crown2, diet2 off | 117,087 | crown2 integration measurement |
| Lean 1MiB, v3+crown2+diet2 | **117,221** | diet2 costs 134 B here |
| Lean 1MiB, v3+diet2, crown2 off | 118,828 | 9 B better than grand-v3 |
| Lean 1MiB, exact grand-v3 | 118,837 | anchor reproduced |
| enwik 1MiB, v3+crown2, diet2 off | 237,199 | crown2-only |
| enwik 1MiB, v3+crown2+diet2 | **237,736** | diet2 costs 537 B here |

Diet2 therefore does constrain the post-PPMD/crown2 model slightly at these
sizes.  In return it reduces peak encode footprint substantially: the final
Lean 1MiB encode peaked at 97,304,984 B versus 142,049,736 B for the same
composition with diet2 disabled (about 44.7 MiB, or 31.5%, lower).  Its table
report also shows the expected substrate reductions.  This is accepted as the
grand-v4 memory/ratio operating point, not misrepresented as ratio-neutral.

### Final grand-v4 validation

| stream/input | bytes | sha256 / check |
|---|---:|---|
| grand-v4 Lean 1MiB | **117,221** | `b9e39f6a404a241c5b6065ef799cafdd2f5ffc3cde319a31c2c2cfd77aac5cc0` |
| grand-v4 enwik 1MiB | **237,736** | `7f411adc5e390b81560820c48fd8070af893060add82923f3ad04a363d9c4395` |
| grand-v4 Lean 10MiB | **886,770** | `f649d06e57261e07687293d7663e482cda9c8702cb14129c8e9afe4e4e23ca41` |
| grand-v3 compatibility (`--no-crown2 --no-diet2`) | 118,837 | exact anchor `a1795db7cc4b6add009148eaf2240dfefeed864e6b3d2178369a7d56edce2dfd` |
| grand-v2 compatibility (also `--no-ppmd`) | 122,736 | exact anchor `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` |
| final-merge legacy (`--legacy`) | 135,541 | exact anchor `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700` |
| `--level 9` Lean 1MiB | 122,736 | exact grand-v2 hash, confirming legacy level semantics |

Relative to grand-v3, final grand-v4 improves Lean 1MiB by 1,616 B
(118,837 to 117,221), enwik 1MiB by 2,104 B (239,840 to 237,736), and Lean
10MiB by 6,706 B (893,476 to 886,770).  Two independent Lean 1MiB encodes had
identical sha256 (`PASS`), and all final streams above roundtripped with
`cmp` exactly.

Sequential release-binary measurements on this host: Lean 1MiB encode
14.303 s / peak 97,304,984 B, decode 13.829 s / peak 96,879,000 B; enwik
1MiB encode 15.445 s / peak 115,278,232 B; Lean 10MiB encode 151.523 s /
peak 151,454,152 B.  These are wall/CPU-accounting numbers from the final
sequential validation run, not cross-load benchmark claims.


## Correctness checks

* `cargo test --release`: 20/20 tests passed, including PPMD and crown2 small
  roundtrips and deterministic repeated encoding.
* Final `--level 1` self-describing smoke stream roundtripped byte-exactly.
* Numeric level metadata is decoded without any user-supplied model options.
* The version-3 extension parser rejects unknown bit `0x80` and rejects the
  large-wordmatch bit unless wordmatch itself is present.

## Known boundaries

* Stand-alone experimental p33-diet2 version-2 streams used colliding bit 14
  and are not part of the compatibility contract.
* Reduced numeric levels intentionally do not include PPMD/crown2/diet2.
* Custom combinations of reduced level substrate with PPMD are raw expert
  experiments, not canonical self-describing compositions.
* Version-3 extended headers reduce the representable uncompressed length to
  56 bits; the encoder rejects larger inputs rather than truncating length.
