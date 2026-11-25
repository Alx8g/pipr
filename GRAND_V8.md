# GRAND-V8 — confidence rows and masked sparse matches

Branch: `grand-v8`
Base: canonical `grand-v7` (`76598bd`)

**Status: validation complete at the required anchors; ready for final test/commit review.**

## Mission and result

grand-v8 harvests the measured passenger mechanisms from:

* p55 `confrows-ppmd`: PPMD-confidence-conditioned final-mixer rows;
* p56 `sparsematch-lite`: paq8px-style masked sparse matches `0xDF` and `0x0F`;
* p56 `record-lite`: adaptive-period fixed-record columnar experts.

The integration result on Lean 1MiB is:

| stream | bytes | delta vs v7 | sha256 |
|---|---:|---:|---|
| canonical grand-v7 compatibility (`--no-confrows-ppmd --no-sparsematch --no-record`) | 113,629 | 0 | `f19f7a49b5c120c0f45634e6e5d07103e9912e22748865d389b49beaf53e0498` |
| v7 + confrows | 113,410 | **−219** | `3889f1997751a9e9221ce8817d9cb77d28c31b20b593db8f1dbf6b21504aa477` |
| v7 + confrows + sparsematch (**grand-v8 default**) | **113,209** | **−420** | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` |
| v7 + confrows + sparsematch + record | 113,182 | −447 | `10f371b2f12ec8dd01bed0d0f0429bac547a7dc0fc9ae9a3e383fdb34fb839ed` |

All four streams roundtripped byte-exactly with `cmp`.  The v8 default artifact was
re-encoded after making confrows/sparsematch default-on and reproduced the same
`113,209`-byte size and sha256 exactly, independently demonstrating repeat-process
determinism.

Incremental kill-gate arithmetic at 1MiB:

| passenger | increment in v8 composition | prior isolated result | verdict |
|---|---:|---:|---|
| confrows-ppmd | **−219 B** | −327 B on grand-v4 | survives the 150 B gate, attenuated but substantial |
| sparsematch-lite after confrows | **−201 B** | −401 B on grand-v4 | survives the 150 B gate, attenuated but substantial |
| record-lite after both | **−27 B** | −41 B on grand-v4, but −44.5% on fixed-record numeric probe | below the Lean gate; wired default-off as a binary-domain specialist |

The two winners are exactly additive at this measurement resolution:
−219 − 201 = **−420**.  Record remains small-positive on text but far below the
integration gate.  That result is consistent with p56 rather than a regression:
record's real value is concentrated in dense fixed-record binary data.  Because
it also allocates about 2.6 MiB of tables and its Lean gain is below the explicit
150 B gate, it is **not** part of the default v8 composition.

## Canonical v8 composition

Canonical v8 is exactly canonical v7 plus:

1. PPMD-confidence-conditioned final-mixer rows (`confrows-ppmd`), default on;
2. SparseMatchModel-lite masked matches `0xDF`/`0x0F` (`sparsematch`), default on;
3. RecordModel-lite wired and self-describing (`record`), default off.

No v7 mechanism was removed or retuned.  In particular copypost, preconditioning,
infomass, wikictx, SSE cascade+decay, T3 reanchor, CM2 confidence inputs,
confidence-skip, PPMD, crown2, and diet2 remain canonical.

Canonical grand-v8 anchors established by this branch:

| input | bytes | sha256 | bits/byte |
|---|---:|---|---:|
| Lean first 1MiB | **113,209** | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` | 0.863716 |
| Lean first 10MiB | **848,176** | `8f5f40a325dfb267c3b6731d5c7b70fcfd9d9bb39c202c73438f70181e6791b4` | 0.647107 |
| enwik first 1MiB | **232,031** | `b1c4eb7a0c703da4ab68a40bc065a099ffc5e0f021b09a317211c8171df18e71` | 1.770256 |

Exact v7 compatibility is available with:

```sh
pipr c --no-confrows-ppmd --no-sparsematch --no-record input output
```

Older exact compatibility flags are unchanged in meaning, but the three v8
features must also be disabled when starting from the v8 default.

## Mixer remapping

The main mixer is widened from 44 to 48 inputs.  Slot 43 remains reserved and
exactly zero.  New slots are deliberately placed after the v7 reserved slot rather
than reusing p56's branch-local slots 39..42, because v7 already owns slots 39..42:

| slot | input |
|---:|---|
| 0..21 | legacy v2/v3 inputs |
| 22..28 | text experts |
| 29 | PPMD |
| 30,31,38 | wiki/crown shared lanes |
| 32..37 | crown indirect experts |
| 39 | wiki stem-current |
| 40..42 | CM2 confidence-shaped inputs |
| 43 | reserved zero |
| 44 | `RECORD_COL` |
| 45 | `RECORD_VERT` |
| 46 | `SPARSE_DF` |
| 47 | `SPARSE_0F` |

Record inputs are indirect-style binary bit-history experts: their tables emit a
quantized conditional bit probability, converted through `stretch`.  Sparse-match
inputs are paq-style direct logit-domain additive evidence.  Inactive or sleeping
experts emit exactly zero.

Width widening is bit-invisible for old streams because every new input is exactly
zero when its feature is disabled.  A zero input contributes zero to the paired
integer dot product and has exactly zero training delta, independent of its weight.
This was not merely assumed: after widening, the unmodified default/v7 feature set
reproduced the canonical v7 Lean 1MiB artifact byte-for-byte (`113,629` bytes,
sha256 `f19f7a49b5c120c0f45634e6e5d07103e9912e22748865d389b49beaf53e0498`).

## Confidence-row mechanism

The final mixer now has `8 bit positions × 4 confidence bins = 32` rows.  Rows
0..7 are the canonical legacy rows.  Rows 8..31 are dormant when confidence rows
are disabled.

At bit position zero, the maximum probability in the current PPMD byte
distribution (`pmax`) is computed once and cached for the byte:

| bin | condition | rows |
|---:|---|---|
| 0 | `pmax < 0.5` | legacy rows 0..7 |
| 1 | `0.5 <= pmax < 0.75` | rows 8..15 |
| 2 | `0.75 <= pmax < 0.9` | rows 16..23 |
| 3 | `pmax >= 0.9` | rows 24..31 |

Because the byte distribution is fixed before the first bit of the byte and does
not change inside that byte, this cache is a pure speed optimization and is
causal for all eight bit positions.  In the canonical crown2 `mixer2l`
composition the conditioned row indexes the final three-input layer-1 mixer;
without `mixer2l`, it indexes the main direct mixer, matching p55's design.
Layer-0 companion mixers remain on the original bit-position rows.

Lean 1MiB confidence-bin bit counts in the winning composition were
`1,101,312 / 1,200,000 / 915,480 / 5,171,816`, confirming that all four bins are
used and that the highest-confidence regime dominates but does not monopolize the
stream.

## SparseMatchModel-lite

Two reduced paq8px v217 sparse-match configurations are implemented:

* mask `0xDF`: case-insensitive ASCII-ish matching, primarily a text signal;
* mask `0x0F`: low-nibble matching, primarily a structured/binary signal.

Both use stride 1, no deletions, minimum match length 5, hash-position tables with
16 hash bits, masked backward verification, forward continuation, paq's
length-scaled additive confidence evidence, and the masked-prefix kill rule.  The
implementation uses independent per-mask experts rather than paq's single
MTF-arbitrated sparse model because pipr's mixer weights input families directly.

Lean 1MiB diagnostics in the canonical composition:

| expert | table memory | active bytes | correct masked bits |
|---|---:|---:|---:|
| `0xDF` | 262,144 B | 949,541 | 5,132,377 / 5,277,171 |
| `0x0F` | 262,144 B | 985,388 | 2,543,589 / 2,714,511 |

The sparse experts add 0.5 MiB total bounded table memory.  Speed on the heavily
shared measurement machine is noisy; p56 measured roughly +5% encode CPU for this
family on the older base.

## RecordModel-lite

RecordModel-lite is a reduced implementation of paq8px v217's adaptive
fixed-record detector and columnar experts.  The detector keeps the last four
positions per byte value, confirms equal spacing, tracks two candidate periods,
uses the length-dependent promotion threshold, and rejects doubling.  Deviations
remain documented in `rustmixer/src/record_experts.rs`: record lengths are
limited to 4..=1024, initial length 0 sleeps, and padding-run/linear-extrapolation/
24bpp special cases are not ported.

In the v8 composition the record detector churned to `rlen=10` with 10 promotions
on Lean text, yet the stream still improved by 27 B.  This confirms the important
safety property that false-positive record detections are largely neutralized by
sleeping inputs and mixer credit assignment.  It does **not** overcome the gate:
−27 B is far below 150 B, and the mechanism costs about 2.6 MiB.  Record is
therefore self-describing and exposed as `--record`, but default-off.

The in-v8 structured-binary probe confirms that the mechanism is still valuable
after sparsematch has already harvested much of the low-nibble structure:

| numeric-table 1MiB stream | bytes | delta | sha256 |
|---|---:|---:|---|
| canonical v8 (`confrows+sparse`, record off) | 152,339 | 0 | `2b5b9a782ee3e3de9d88c77abac46cd4b69d608eb8633654333a5fa9b36354d7` |
| canonical v8 + `--record` | **87,862** | **−64,477 / −42.3%** | `b21bf4aeb96bd792228c3c109ca0f13257b75d6ec21f14cff1f99bc315d86c84` |

Both probe streams roundtripped byte-exactly.  With record enabled the detector
found the true `rlen=24` once and held it (`promotions=1`).  As an additional
text-safety probe, canonical v8 + `--record` compressed enwik 1MiB to
**231,874 B** versus 232,031 B with record off (−157 B), sha256
`7f5de351b280b13651f2bc07c1dd735eda954fb316b82d662fe542049b0c54ca`, with an
exact `cmp` roundtrip.  Thus record was not harmful on either text probe in this
composition: 27 B saved on Lean and 157 B saved on enwik.

Those safety data still do not override the integration rule for the default
composition: the decisive Lean-text increment is only −27 B, below the explicit
150 B Lean 1MiB kill gate, and its 2.6 MiB table allocation is present even on
inputs with no record structure.  The detector also does not literally stay
asleep on all text — it churned through ten spurious promotions on Lean — even
though mixer credit assignment kept the result positive.  Prior p56 evidence is
consistent: fixed-record numeric tables improved by about 44.5% at 1MiB and
41.6% at 10MiB on the older base, with a smaller but real osdb gain.  Record is
therefore wired, self-describing, and recommended for structured-binary use via
`--record`, but remains default-off in canonical v8.  It is the first candidate
for any future structured-binary profile or a policy revision that explicitly
trades the bounded 2.6 MiB memory cost for large binary-domain ratio gains.

## Version-5 registry container and byte10 namespace

### Why byte9 cannot be extended

The v7 byte9 registry is completely full:

| bit | v5..v7 meaning |
|---:|---|
| `0x01` | copypost |
| `0x02` | preconditioner |
| `0x04` | canonical text prior |
| `0x08` | infomass36 |
| `0x10` | wikictx mask7 |
| `0x20` | SSE cascade geometry + decay0.95 |
| `0x40` | T3 reanchor |
| `0x80` | CM2 confidence inputs |

There is no free byte9 bit, and byte9 value `0xff` is not a safe escape: the text
prior is orthogonal to the other seven features, so the all-bits-set value is a
valid representable v7 combination.  Reusing either a bit or the all-ones value
would silently reinterpret valid v7 streams.

### v8 container decision

grand-v8 therefore uses a new fixed-layout wire container, `VERSION_REGISTRY=5`,
instead of mutating version-3 parsing.  Wire version 4 is deliberately left
unassigned: grand-v4 itself remained wire version 3, so allocating 4 now would
suggest a historical layout that never existed.  Version 5 is unambiguous to all
old decoders, which reject it as an unknown version.

Fixed 16-byte layout:

| bytes | meaning |
|---|---|
| 0..3 | magic `PIPR` |
| 4 | wire version 5 |
| 5 | codec id 2, fixed-grand model family |
| 6..7 | unchanged little-endian grand feature word |
| 8 | original crown2/diet2 byte8 registry; bit `0x80` mandatory |
| 9 | v5..v7 byte9 registry, possibly zero |
| 10 | grand-v8 feature byte |
| 11..15 | plaintext length, 40-bit big-endian |

byte10 registry:

| bit | meaning |
|---:|---|
| `0x01` | PPMD-confidence-conditioned final-mixer rows |
| `0x02` | SparseMatchModel-lite `0xDF`+`0x0F` |
| `0x04` | RecordModel-lite |
| `0x08..0x40` | unallocated; rejected |
| `0x80` | reserved future chained-extension escape; rejected by this decoder |

If bit `0x80` is ever used, extension bytes must follow the fixed 16-byte base
header before the arithmetic payload.  The plaintext length remains in bytes
11..15.  No v8 encoder emits it; rejecting it makes unknown future streams fail
loudly rather than misparse.

The version-5 container spends eight length bits to keep the fixed header at 16
bytes while adding byte10.  It therefore represents lengths up to `2^40 - 1`
(1 TiB−1).  This is far beyond the benchmark scale and far beyond what the
canonical unbounded match history can practically address.  Old containers keep
their exact old length interpretations: unescaped version-3 uses 56 bits, and
byte9-escaped version-3 uses 48 bits.

When no byte10 feature is enabled, the encoder continues writing the old
byte9-escaped version-3 container.  Thus exact v5/v6/v7 compatibility streams do
not change by even one header byte.

Codec id 3 remains reserved for the future hardened PIPC container line because
p42 and p45 experimentally collided there; v8 does not claim it.

CLI flags:

```text
--confrows-ppmd / --no-confrows-ppmd
--sparsematch / --no-sparsematch
--record / --no-record
```

## Validation matrix

Input corpus hashes:

* `lean1m.bin` sha256 `f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6`
* `lean10m.bin` sha256 `a3c2fa2987f06c0d9ddad33c574affe24e2a9c76ed1aaba24f767b542552c40f`
* `enwik1m.bin` sha256 `4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834`

Compatibility validation completed in `/tmp/gv8-measure/validation_summary.txt`.
Every row below was encoded by the v8 binary with the corresponding
compatibility flags, decoded, and `cmp`-verified byte-exactly:

| mode | Lean 1MiB bytes | sha256 | result |
|---|---:|---|---|
| exact v7 | 113,629 | `f19f7a49b5c120c0f45634e6e5d07103e9912e22748865d389b49beaf53e0498` | exact |
| exact v6 | 114,711 | `937e1a2e20c7ba5cc122895c4d2041f6647bff225a235c283dde8238e237be11` | exact |
| exact v5 | 116,616 | `be732137e0c8e94a312ab31b29acf84985bce6368e7401ac72ff08bcb2e1c3b1` | exact |
| exact v4 | 117,221 | `b9e39f6a404a241c5b6065ef799cafdd2f5ffc3cde319a31c2c2cfd77aac5cc0` | exact |
| exact v3 | 118,837 | `a1795db7cc4b6add009148eaf2240dfefeed864e6b3d2178369a7d56edce2dfd` | exact |
| exact v2 | 122,736 | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` | exact |
| `--level 9` | 122,736 | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` | exact |
| final-merge legacy | 135,541 | `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700` | exact |

Winner validation on enwik1M and lean10M:

| input | v7 bytes | v8 bytes | delta | v8 sha256 | roundtrip |
|---|---:|---:|---:|---|---|
| enwik first 1MiB | 232,510 | **232,031** | **−479** | `b1c4eb7a0c703da4ab68a40bc065a099ffc5e0f021b09a317211c8171df18e71` | exact `cmp` |
| Lean first 10MiB | 851,598 | **848,176** | **−3,422** | `8f5f40a325dfb267c3b6731d5c7b70fcfd9d9bb39c202c73438f70181e6791b4` | exact `cmp` |

The winning composition is scaling-positive on Lean: the improvement is 0.370%
of the v7 compressed size at 1MiB and 0.402% at 10MiB.  The enwik improvement
is real but smaller in relative compressed-size terms (0.206%), as expected
because confrows is PPMD-confidence structure rather than wiki syntax and
sparsematch's 0xDF mask primarily exploits case-insensitive lexical redundancy.

## Tests

Implemented unit/integration coverage includes:

* v8 passenger small roundtrips and repeat-encode determinism for confrows,
  record, sparsematch, and the combined composition;
* batch-vs-streaming bit equality with all v8 mechanisms enabled;
* version-5 registry header roundtrip, byte10 placement, and 40-bit length;
* rejection of unknown byte10 bits and the reserved future escape;
* proof that no-byte10-feature streams retain the legacy v7 wire version;
* pre-existing streaming, batch, legacy, level, and header tests.

`cargo fmt --all` and `git diff --check` are clean.  Final debug `cargo test`
passes **35/35 library tests and 10/10 binary-header tests** (plus zero
doc-tests).  The only compiler warning is the pre-existing dead `mode` field in
`crown2_experts.rs`, unrelated to this branch.
