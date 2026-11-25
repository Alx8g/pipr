# grand-v6: information mass, wiki structure, and memory-redesigned SSE cascade

`grand-v6` is a manually integrated descendant of canonical `grand-v5`.  It is
not a cherry-pick of the original passenger branches: each mechanism was
reconciled with the v4/v5 registry, crown2/PPMD composition, and p33-diet2
memory geometry.  All v6 mechanisms are optional bits in the same 16-byte
self-describing container family.  With the v6 bits cleared the bitstream is
byte-identical to canonical grand-v5.

## Canonical composition

Default `pipr c` is grand-v5 plus all three accepted passengers:

1. **information mass preset 36** — conservative-symmetric integer
   multiplicity: a byte costs mass 2 only when its total ideal bit cost is at
   least 8 bits and its causal order-4 exact-match context recurs within 64
   positions; a byte already correct within margin 64 at every bit costs mass
   0; all other bytes cost mass 1.  This replaces binary confidence skipping
   rather than stacking with it.  Exact-match metadata is weighted: mass-0
   bytes neither insert nor refresh metadata, and confirmed mass-2 bytes add
   two confirmations.
2. **wiki structural contexts mask7** — causal XML/wiki parser state,
   entity-position, and stemmed word-type indirect bit-history experts.
3. **SSE cascade geometry 2 plus decay 0.95** — three 15-bit post-SSE APM
   cascade stages using the paq order-1/2/3 byte-context construction and
   33-point interpolation, together with exact integer 19/20 post-update count
   decay in the remaining diet2 positional bit experts and canonical text
   indirect bit table.

## Central registry allocation

The v5 escape layout is unchanged.  Byte 8 bit `0x80` means byte 9 is the
extension byte and bytes 10..15 are the 48-bit uncompressed length.

| byte9 bit | meaning |
|---|---|
| `0x01` | canonical copypost full/evidence-ablated |
| `0x02` | RMSProp mixer preconditioner |
| `0x04` | canonical generic-text cold-start prior |
| `0x08` | v6 information-mass preset 36 |
| `0x10` | v6 wiki structural contexts mask7 |
| `0x20` | v6 canonical SSE cascade geometry 2 + count decay 0.95 |
| `0x40..0x80` | reserved; still rejected |

The v6 canonical byte9 value is therefore `0x3b` when text-prior is off.
Unknown bits remain hard errors.  Experimental cascade geometries other than
geometry 2 are raw-research streams only and are rejected in containers.

## Mixer-slot reconciliation for wikictx

The original p51 experiment used slots 30..34 in a narrower grand-v3 mixer.
Grand-v4/v5 uses a fixed 40-input mixer in which slots 30, 31, and 38 are the
optional crown2 word-match lanes and slots 32..37 are active crown2 indirect
lanes.  Widening the mixer was rejected.  Canonical v6 remaps the five wiki
families causally and deterministically as:

| family | v6 slot | lane note |
|---|---:|---|
| parser coarse | 30 | shares disabled crown2 `WMATCH_CURPREV` lane |
| parser fine | 31 | shares disabled crown2 `WMATCH_BIGRAM` lane |
| entity | 38 | shares disabled crown2 `WMATCH_CUR` lane |
| stem current | 39 | formerly reserved lane |
| stem previous | 15 | external/neural hook lane, unavailable to wiki+external compositions |

Wiki containers are mutually exclusive with crown2 word-match.  The copy-regime
multi-layer detector now counts word-match slots only when those experts are
actually enabled, preventing wiki evidence from being mistaken for copy
evidence.  The canonical crown2 composition (`0x1e`, no word-match bit) is
unchanged.

## Lean 1 MiB incremental results

Canonical input `/tmp/p30-lean1m.bin`, SHA-256
`f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6`.
Sizes below are full self-describing container sizes except the raw geometry
sweep, whose payload comparison differs from a container by the same 16-byte
header for every row.

| composition | size B | delta vs v5 | incremental delta | SHA-256 |
|---|---:|---:|---:|---|
| canonical grand-v5 | 116,616 | 0 | 0 | `be732137e0c8e94a312ab31b29acf84985bce6368e7401ac72ff08bcb2e1c3b1` |
| + information mass p36 | 116,182 | -434 | -434 | `5b233dd06a93f39b034f36a60469e4bb106df9a192eab26a7da59bd01e2b2199` |
| + wikictx mask7 | 115,916 | -700 | -266 | `814f25a842c1461d4045f4778e3f0de7a27c90fa52c731db300cf70dbc04f566` |
| + SSE geometry2/decay0.95 | 114,711 | -1,905 | -1,205 | `937e1a2e20c7ba5cc122895c4d2041f6647bff225a235c283dde8238e237be11` |

Both information mass and wikictx clear the approximately 200-byte incremental
acceptance threshold in the actual v6 composition.  The combined SSE passenger
also clears it.

## SSE cascade geometry and memory experiment

Control is information-mass+wikictx with decay/cascade disabled.  All rows use
raw streams on Lean 1 MiB and pass exact roundtrip.  `gain` is bytes saved
relative to the control payload of 115,900 bytes.

| geometry | shape | payload B | gain B | gain / original | logical cascade table B | measured peak bytes |
|---|---|---:|---:|---:|---:|---:|
| control | no cascade/decay | 115,900 | 0 | — | 0 | about 104.2 MB in matching container run |
| 1 | 3 stages × 16-bit contexts | 114,656 | 1,244 | 100% | 25,952,256 | 135,299,528 |
| 2 | 3 stages × 15-bit contexts | 114,695 | 1,205 | 96.9% | 12,976,128 | 122,388,912 |
| 3 | 2 stages × 16-bit contexts | 114,841 | 1,059 | 85.1% | 17,301,504 | 125,862,320 |
| 4 | 2 stages × 15-bit contexts | 114,889 | 1,011 | 81.3% | 8,650,752 | 117,948,848 |
| 5 | 3 stages × 14-bit contexts | 114,815 | 1,085 | 87.2% | 6,488,064 | 115,261,848 |

The original 16-bit three-stage cascade retains the strongest compression but
is not acceptable as the default memory shape.  Geometry 2 preserves 96.9% of
the original in-composition gain while halving cascade table memory.  Count
decay adds 3,947,400 logical bytes in the remaining diet2 positional contexts
and 524,288 logical bytes in the canonical indirect bit table.  Thus geometry
2's logical passenger memory increase is about 17.45 MB, below half of the
roughly 48 MB pre-diet2 original-shape cost; geometry 1's post-diet2 increase
would still be about 30.42 MB.  Geometry 2 is therefore the canonical bit
`0x20` passenger.  Smaller geometry 5 is attractive but gives up another 120 B
at 1 MiB and was not selected as the ratio-first canonical default.

## Scale validation

The winner was validated at canonical enwik1M and Lean 10 MiB.  Both outputs
roundtrip byte-exactly.

| corpus | canonical v5 B | canonical v6 B | delta | v6 SHA-256 |
|---|---:|---:|---:|---|
| Lean 1 MiB | 116,616 | 114,711 | -1,905 (-1.634%) | `937e1a2e20c7ba5cc122895c4d2041f6647bff225a235c283dde8238e237be11` |
| enwik 1 MiB | 237,431 | 232,823 | -4,608 (-1.941%) | `fe06c46be5af809f537fdeae0ed3c61b8de20899ab8b3eed7137e21afac1d645` |
| Lean 10 MiB | 878,961 | 860,285 | -18,676 (-2.125%) | `93bd2e9d4527db18cbf62ea35b7ad57f4d476a6b662fb784b3b23dae36bd936c` |

The enwik1M run peaked at 139,952,584 bytes of memory footprint.  Wiki
structural contexts are especially valuable there, while exact-match-rich Lean
benefits more strongly from information mass and cascade/alignment structure.

## Backwards compatibility and determinism

Final Lean 1 MiB compatibility validation reproduced every target exactly, and
roundtrips compared cleanly:

| mode | size B | resulting SHA-256 | target status |
|---|---:|---|---|
| exact v5 | 116,616 | `be732137e0c8e94a312ab31b29acf84985bce6368e7401ac72ff08bcb2e1c3b1` | exact |
| exact v4 | 117,221 | `b9e39f6a404a241c5b6065ef799cafdd2f5ffc3cde319a31c2c2cfd77aac5cc0` | exact |
| exact v3 | 118,837 | `a1795db7cc4b6add009148eaf2240dfefeed864e6b3d2178369a7d56edce2dfd` | exact |
| exact v2 | 122,736 | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` | exact |
| level 9 | 122,736 | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` | exact |
| final-merge legacy | 135,541 | `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700` | exact |

`cargo test --release` passes 33 tests (27 library tests plus 6 header
registry tests).  `cargo fmt --all -- --check` and `git diff --check` are
clean.  A repeat canonical Lean 1 MiB encode produced the identical compressed
artifact byte-for-byte.  The only compiler warning is the pre-existing unused
`WordMatchExpert::mode` field inherited from grand-v4.

## Implementation notes

* Information-mass probabilities use only causal bit-by-bit final arithmetic
  probabilities.  Cost is accumulated in integer q12 by a deterministic
  fixed-point log2 recurrence.  The first eight bytes always have unit mass.
* Sparse open-addressed tables treat position-bearing metadata-only entries as
  occupied.  Without that change, mass-0 high-order updates could create
  invisible exact-match state and later produce encoder/decoder divergence.
* Count decay uses Q8 counts in `u16` lanes.  One observation adds 256 units,
  then both lanes are replaced by `(count*19+10)/20`.  This exact integer
  recurrence is part of the format.
* The cascade APMs use the paq 33-point stretched-probability grid, initial
  count 6, cap 1023, paq/cmix `3/2` update scaling, order-1 exact previous
  byte plus bit-tree node context, and deterministic multiplicative order-2/3
  hashes XORed with the node.  Geometry 2 masks all three contexts to 15 bits.
* Wiki table memory is 7,536,640 logical bytes; measured peak footprint in the
  information-mass+wikictx composition was 104,202,648 bytes versus
  97,059,224 bytes for canonical v5.  Full canonical v6 peaked at
  121,242,008 bytes on Lean 1 MiB, so the measured SSE/decay increment over
  the same information-mass+wikictx base was 17,039,360 bytes.
* Encode cost at 1 MiB on the heavily loaded validation machine rose from
  about 15 s for v5 to about 15-20 s for the full v6 composition.  This is a
  ratio-first research codec; no SIMD/concurrency was introduced.

## Reproduction

Canonical default:

```sh
pipr c input output.pz
pipr d output.pz roundtrip
```

Exact grand-v5 compatibility:

```sh
pipr c --no-infomass --no-wikictx --no-decay95 --no-sse-cascade input output.pz
```

Additional exact anchors are selected as documented in `GRAND_V5.md`; the v6
off bits must also be disabled when starting from the default composition.
