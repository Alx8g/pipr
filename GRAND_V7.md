# grand-v7 composition and validation

`grand-v7` is built directly on canonical `grand-v6`.  It integrates three
measured passengers:

1. **T3 copy indel/reanchor recovery** from `p54-copytrust`;
2. **CM2 uncertainty-gated confidence inputs** from `p57-cm2`;
3. **bit-exact streaming codec I/O** from `p58-stream`.

The branch remains ratio-first.  No neural/SIMD/concurrency machinery was
introduced, and canonical model semantics are deterministic fp64/integer in
the same operation order on encode and decode.

## Container registry

grand-v7 continues the normal version-3/codec-2 container.  Byte 8 bit `0x80`
remains the escaped-extension marker; byte 9 is the feature registry; bytes
10..15 carry the 48-bit plaintext length when escaped.

| byte9 bit | feature |
|---:|---|
| `0x01` | canonical full copypost, evidence-ablated |
| `0x02` | RMSProp mixer preconditioner |
| `0x04` | canonical generic-text prior mode 7 |
| `0x08` | information-mass preset 36 |
| `0x10` | wiki structural contexts mask 7 |
| `0x20` | small-geometry SSE cascade plus count decay 0.95 |
| `0x40` | **T3 copy indel/reanchor recovery** |
| `0x80` | **CM2 confidence-shaped secondary inputs** |

All byte9 bits are now allocated.  Unknown-bit rejection remains for byte8
bits, but there is no longer an unknown byte9 bit to test.  Streaming I/O is
infrastructure and deliberately has no registry bit.

Canonical v7 streams have byte9 `0xfb` when the neutral text prior is off:
`0x01+0x02+0x08+0x10+0x20+0x40+0x80`.

## Ratio passengers

### T3 copy indel/reanchor recovery

T3 is applied independently to the order-8, order-4 short, and order-6 middle
copy substrates.  On the first contradictory bit it backups up the active copy
source, probes byte boundaries in zmix order `stock,+1,-1,+2,-2`, requires a
strictly causal hit, and allows three failed byte boundaries of patience.
Recovery starts one byte after the hit; the first three stable recovery bytes
use reduced confidence.  Live normal copy candidates have priority.

The v7 port composes T3 with canonical copypost rather than replacing it: the
backup shadows the posterior winner without disturbing the live candidate
chain.  If the live chain dies, a successful backup probe is injected as a
one-candidate recovery chain and therefore still participates in copypost
marginalization.  T2 copy-trust mixer contexts/corrector machinery was not
ported; it was measured dead in p54.

### CM2 confidence-shaped inputs

The fixed mixer is widened from 40 to 44 slots.  Slots 40..42 are half-scale
secondary duplicates of mature primary evidence:

* 40: order-8 sparse evidence when the context count is at least 3;
* 41: PPMD cascade evidence when orders >=4 have consumed at least 0.25 of
  unit cascade mass before low-order backoff;
* 42: order-8 copy evidence when active copy length is at least
  `MATCH_ORDER+12` (20 bytes).

Slot 43 is reserved zero.  The secondary inputs are halved after the same
quantization/stretch path as primary inputs.  Warmup deferral and maturity
encoding were measured harmful in p57 and were not ported.

One source discrepancy is documented explicitly: p57 had a `high_order_mass`
accessor but did not visibly assign the field, so its PPMD gate appears inert
in the passenger branch.  v7 implements the intended causal accounting after
the order-4 cascade level.  The integrated v7 increment is therefore not a
claim that p57 measured this exact live PPMD gate; it is a newly measured
composition on the v7 base.

## Measured ratio increments

All sizes include the 16-byte self-describing container.  SHA-256 values hash
the complete compressed file.

### Lean 1 MiB

| stage | size B | increment | SHA-256 |
|---|---:|---:|---|
| canonical v6 | 114,711 | baseline | `937e1a2e20c7ba5cc122895c4d2041f6647bff225a235c283dde8238e237be11` |
| v6 + T3 | 113,951 | -760 (-0.663%) | `eb6ce880392762ed306bb518b738e4477dcf0064ad158616f04e91357fa9ffee` |
| v6 + T3 + CM2 = canonical v7 | 113,629 | -322 incremental; -1,082 total (-0.943%) | `f19f7a49b5c120c0f45634e6e5d07103e9912e22748865d389b49beaf53e0498` |

Both the T3 and full-v7 Lean 1 MiB streams decoded in separate processes and
`cmp`-matched the input exactly.  Canonical v7 encode time on the heavily
loaded validation host was about 16-17 s; decode was about 17 s.

### Larger corpora

| corpus | v6 size B | v7 size B | delta | v7 SHA-256 | roundtrip |
|---|---:|---:|---:|---|---|
| Lean 10 MiB | 860,285 | 851,598 | -8,687 (-1.010%) | `b0e458ffd465d3a7021f30509d410768233f29c983ec74bb16327217b4abec1e` | exact |
| enwik 1 MiB | 232,823 | 232,510 | -313 (-0.134%) | `fa27bea538870d2bc8068e0ff439b80c65a5133abf6bb041185c54c28e265392` | exact |

## Streaming I/O

The CLI no longer holds the entire uncompressed input, compressed encode
payload, compressed decode input, or plaintext decode output merely for I/O.
It uses 64 KiB input/output staging, streaming arithmetic bit backends, a
fixed 16-byte header read, and sticky I/O errors.  Input/output aliasing is
rejected before output creation.

The bitstream is unchanged.  On Lean 1 MiB the first streaming encode was
byte-identical to the pre-streaming v7 artifact: size 113,629 and SHA-256
`f19f7a49b5c120c0f45634e6e5d07103e9912e22748865d389b49beaf53e0498`; separate
streaming decode roundtripped exactly.

Canonical memory is still honestly `O(input)` because copy distances are not
format-limited and the causal plaintext history is model state.  Streaming
removes duplicate input-sized I/O buffers, not mandatory causal history.  The
raw `--match-window N` mode is non-canonical research scaffolding only and is
accepted only with `--raw`; encoder and decoder must use the same N.

On the final sequential validation run, Lean 10 MiB encode peak RSS was 157,302,784 B and decode peak RSS was 157,450,240 B; enwik1M encode/decode peaks were 137,314,304/136,675,328 B.  The validation host was heavily loaded, so wall time was not used as a speed benchmark.

## Backwards compatibility and determinism

Every compatibility target was reproduced exactly on Lean 1 MiB and decoded with `cmp` status 0 except the duplicate level-9 encode, whose bytes already exactly matched grand-v2:

| mode | size B | SHA-256 status |
|---|---:|---|
| exact v6 | 114,711 | exact `937e1a2e...be11` |
| exact v5 | 116,616 | exact `be732137...c3b1` |
| exact v4 | 117,221 | exact `b9e39f6a...5cc0` |
| exact v3 | 118,837 | exact `a1795db7...2dfd` |
| exact v2 | 122,736 | exact `f070fb5a...393f` |
| level 9 | 122,736 | exact same grand-v2 artifact |
| final-merge legacy | 135,541 | exact `5013d7db...b700` |

Canonical v7 Lean 1 MiB was encoded repeatedly with byte-identical output.

## Tests and hygiene

`cargo test --release` passes 39 tests (33 library tests plus 6 CLI/header
registry tests), including memory-vs-stream arithmetic coding equivalence,
streaming fixed-codec equivalence, T3 roundtrips, CM2 roundtrips, and the v7
escaped-extension registry.  `cargo fmt --all -- --check` and `git diff
--check` are clean.  The only compiler warning is the pre-existing unused
`WordMatchExpert::mode` field inherited from earlier branches.

## Reproduction

Canonical v7:

```sh
pipr c input output.pz
pipr d output.pz roundtrip
```

Exact grand-v6 compatibility:

```sh
pipr c --no-reanchor --no-cm2conf input output.pz
```

Then add `--no-infomass --no-wikictx --no-decay95 --no-sse-cascade` for v5,
`--copypost off --no-precond` for v4, `--no-crown2 --no-diet2` for v3, and
`--no-ppmd` for v2.  `--legacy` and `--level 9` retain their historical exact
namespaces.
