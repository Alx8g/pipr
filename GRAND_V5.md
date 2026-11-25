# grand-v5: measured mixer-passenger composition

`grand-v5` is an incremental composition branch based exactly on canonical
`grand-v4` (`d970fc5`).  It ports three independently measured mixer
passengers into the v4 architecture rather than assuming that gains measured
on older bases transfer unchanged:

1. **copypost** (`p43-copypost`): retain and posterior-marginalize the causal
   copy-candidate chain instead of committing to one hard-selected candidate.
2. **RMSProp preconditioning** (`p45-precond`): fixed-point per-coordinate
   normalization of base-mixer training inputs.
3. **generic text prior** (`p48-coldstart`): deterministic ASCII/unigram
   order-0 initialization for text-like inputs.

The measured default is **grand-v4 + canonical copypost + RMSProp
preconditioning**.  The text prior is implemented behind a self-describing
flag but is **off by default** because its incremental Lean 1 MiB effect in
this composition was exactly zero bytes.

## Default result

Lean 1 MiB, canonical corpus `/tmp/p30-lean1m.bin`
(SHA-256 `f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6`):

| stream | size B | delta vs grand-v4 | SHA-256 |
|---|---:|---:|---|
| canonical grand-v4 | 117,221 | 0 | `b9e39f6a404a241c5b6065ef799cafdd2f5ffc3cde319a31c2c2cfd77aac5cc0` |
| + copypost | 116,880 | -341 (-0.291%) | `0e590c6afcb965b8fcff389dcea4d90c59526e1e9d493d0d92c7948176987d12` |
| + copypost + precond (**v5 default**) | **116,616** | **-605 (-0.516%)** | `be732137e0c8e94a312ab31b29acf84985bce6368e7401ac72ff08bcb2e1c3b1` |
| + copypost + precond + text prior | 116,616 | -605 (0-byte increment) | `75b3797179e1a6ca32f14de4961d15226dec351cd3171ce8dc82c9a650c1e518` |

The v5 default stream roundtrips exactly and is stable across separate
encoder processes: repeat compressed bytes compare identical.

## Incremental interaction measurement

The passengers were measured in the required order on the actual v4/v5 base,
not just quoted from their original branches.

| measurement | size B | increment at this base |
|---|---:|---:|
| grand-v4 | 117,221 | — |
| v4 + copypost | 116,880 | **-341** |
| v4 + copypost + precond | 116,616 | **-264** |
| v4 + copypost + precond + text prior | 116,616 | **0** |

A precond-only v4 ablation was also measured at **117,026 B**, a **-195 B**
increment.  Thus preconditioning is retained despite falling just below the
rough 200-byte standalone threshold: on the actual candidate composition its
increment is -264 B, and copypost×precond is not adversely interacting.

The old-base measurements attenuated substantially:

* copypost: -1,080 B on grand-v2 at Lean 1 MiB → -341 B on grand-v4;
* precond: -921 B on grand-v2 at Lean 1 MiB → -195 B alone on grand-v4,
  but -264 B when added after copypost;
* text prior: -5 B on grand-v3 at Lean 1 MiB → 0 B in the v5 composition.

This is exactly the non-transferability the branch was intended to test.  The
most plausible attenuation mechanism is overlap: crown2, diet2, PPMD, and the
already improved match substrate absorb part of the independent passenger
signal.  Preconditioning partly re-emerges once copyposterior changes the
match-expert evidence distribution, which is why the composition measurement,
rather than the standalone threshold alone, decides retention.

## Passenger integration decisions

### Copypost: retained, canonical full mode

The canonical representation is exactly the measured p43 winner:

* `COPYPOST_FULL`;
* candidate marginalization over the four-position causal chain;
* integer fixed-point feature posterior and online cross-entropy training;
* integer hazard state machine;
* `--cp-ablate 4` / `CP_AB_NO_EVIDENCE`, because direct evidence lanes were
  slightly harmful even in the original full model.

The direct copy-margin/agreement/hazard mixer inputs are **not** ported into
v5.  In p43 they occupied spare mixer slots, but in grand-v4 slots 29, 30,
and 31 are occupied/reserved by PPMD and crown2 word-match lanes.  Reusing or
moving those lanes would no longer be the measured mechanism.  They are
therefore omitted as required by the winning `cp-ablate 4` configuration.
The copied `copypost_evidence` helper remains private research scaffolding and
is never wired into the production mixer.

`COPYPOST_SIMPLE` and ablations other than `CP_AB_NO_EVIDENCE` can still be
used in `--raw` research streams, but are deliberately not representable in
self-describing v5 containers.

### RMSProp preconditioning: retained, primary mixer only

The ported survivor is p45's deterministic integer RMSProp rule:

* EMA beta `32735/32768` (Q15 approximation of 0.999);
* reference input magnitude `256` in Q8 input units;
* epsilon amplitude `128` in Q8 input units, squared as a variance floor;
* denominator mode `RsqrtLutVarianceFloor`;
* a deterministic integer reciprocal-square-root LUT with exact documented
  rounding.

Prediction dot products and error calculation are unchanged.  Only the
effective input magnitude inside `train_delta` is preconditioned.  Input-power
state updates causally even when an input is zero, except for the exactly
equivalent zero-state fast path.  No floating point enters the codec path.

Scope decision: preconditioning applies to the **primary 40-input logit
mixer only**, not to crown2 companion `BitMixer`s.  The passenger measured
this primary training rule.  Extending it to companion mixers would be a new
mechanism, not a port of the measured survivor.  That extension remains a
future ablation, not part of canonical v5.

The p45 `zero_initial_mask` replay machinery was not ported.  It used a u32
mask and therefore cannot represent v4 mixer inputs 32..39.  It was replay
diagnostics rather than the canonical codec mechanism.

### Generic text prior: implemented, off by default

Mode 7 / strength 1024 is ported exactly as the measured p48 head behavior:
fixed corpus-independent ASCII/unigram weights are scaled to integer order-0
pseudocounts and installed deterministically in encoder and decoder.  The
encoder-side auto classifier is also implemented: up to the first 4 KiB must
be at least 75% printable ASCII/tab/LF/CR.  Automatic selection is available
with `--auto-text-prior`, but is not enabled by default.

Integration finding: p48's source contained a seed-decay helper, but the head
commit never called it.  The measured p48 bitstreams therefore reflected the
permanent initialized-count behavior.  This port intentionally reproduces the
measured head behavior rather than silently inventing an unmeasured decayed
stream.  The dormant-decay discrepancy is documented here rather than hidden.

Incremental Lean result was exactly zero bytes.  On canonical enwik 1 MiB it
improved the v5 candidate only from 237,431 B to 237,428 B (-3 B).  Together
with p48's original binary-file regressions, this is not enough evidence to
make the prior a default.  The mechanism is retained behind `--text-prior 7`;
use `--auto-text-prior` for input-classified text-only use.  The prior affects the
order-0 byte expert and, because `ppmd_expert.rs` reads the shared order-0
counts, also affects PPMD initialization.  That overlap is intentional but is
another reason the small old-base gain did not transfer.

## Container registry and collision resolution

All v5 feature metadata is centrally registered in `rustmixer/src/main.rs`.
There were **not** three free bits in the existing version-3 extension byte:
only `0x80` was reserved.  v5 therefore defines `0x80` as an extension escape:

* header byte 8 remains the original grand-v4 extension byte;
* if byte 8 bit `0x80` is clear, bytes 9..15 remain the exact grand-v4
  56-bit big-endian length;
* if byte 8 bit `0x80` is set, byte 9 is the grand-v5 extension byte and
  bytes 10..15 are a 48-bit big-endian length.

Allocated byte-9 bits:

| bit | feature |
|---:|---|
| `0x01` | canonical full copypost + `CP_AB_NO_EVIDENCE` |
| `0x02` | canonical RMSProp-preconditioned primary mixer |
| `0x04` | canonical generic-text prior mode 7 / strength 1024 |
| `0x08..0x80` | reserved; currently rejected |

The reserved `0x80` byte-8 value was rejected by all valid grand-v4 streams,
so old-stream parsing is unchanged.  Unknown byte-9 bits are rejected.
Noncanonical copypost modes are rejected in self-describing containers rather
than silently aliased.

### Codec-id-3 collision

`p45-precond` and `p42-fuzz` both experimentally used version-2 codec id 3.
That namespace is unsafe.  Canonical v5 does **not** use codec id 3.  Codec 3
is left reserved for the future hardened PIPC container line, while v5 uses
version-3/codec-2 plus the centrally registered extension escape above.

Likewise, p43's feature bits 14..15 and p48's feature bit 15 are impossible in
v4/v5 because bit 14 is PPMD and bit 15 is the level namespace.  Those
passengers were moved into the v5 extension byte instead of being overlaid on
existing bits.


## Scale validation

Canonical validation used the canonical 1 MiB enwik file
`/tmp/p48-work/corpus/enwik1m.bin` (exactly 1,048,576 bytes, SHA-256
`4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834`), not the
distinct 1,000,000-byte `/tmp/p30-enwik-1m.bin` probe.

| corpus | grand-v4 size B | grand-v5 default size B | delta | v5 SHA-256 |
|---|---:|---:|---:|---|
| Lean 1 MiB | 117,221 | 116,616 | -605 (-0.516%) | `be732137e0c8e94a312ab31b29acf84985bce6368e7401ac72ff08bcb2e1c3b1` |
| enwik 1 MiB | 237,736 | 237,431 | -305 (-0.128%) | `ba28635be9302294a26d043f8fb88836afbea01d4ec9fe28c7eb59dfff311f7a` |
| Lean 10 MiB | 886,770 | 878,961 | -7,809 (-0.880%) | `0c4bfe378e399187844bbc97d72874f937365d23a3a9e1d643e762d944c6c658` |

Lean 1 MiB, enwik 1 MiB, and Lean 10 MiB roundtrips all compare exactly.

## Backwards compatibility

The no-passenger path is bit-exact.  In particular, Lean 1 MiB with
`--copypost off --no-precond` reproduces canonical grand-v4 exactly:

* size `117,221`;
* SHA-256 `b9e39f6a404a241c5b6065ef799cafdd2f5ffc3cde319a31c2c2cfd77aac5cc0`.

Exact compatibility targets are:

| compatibility mode | Lean 1 MiB target hash |
|---|---|
| grand-v4 (`--copypost off --no-precond`) | `b9e39f6a404a241c5b6065ef799cafdd2f5ffc3cde319a31c2c2cfd77aac5cc0` |
| grand-v3 (`--copypost off --no-precond --no-crown2 --no-diet2`) | `a1795db7cc4b6add009148eaf2240dfefeed864e6b3d2178369a7d56edce2dfd` |
| grand-v2 (`... --no-ppmd`) | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` |
| final-merge legacy (`--legacy`) | `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700` |
| `--level 9` | exact grand-v2 target above |

All listed compatibility hashes above were reproduced exactly in the final
validation run, and the exact-v4/exact-v2 decode roundtrips compared cleanly.
`cargo test --release` passes 27 tests (23 library tests plus 4 v5 header
registry tests); `cargo fmt --all -- --check` and `git diff --check` are clean.
The only compiler warning is the pre-existing unused `WordMatchExpert::mode`
field inherited from grand-v4.

The final validation transcript and artifact paths are in
`benchout/final-validation.txt` (untracked measurement output).  `benchout/`
is not part of the committed codec source.

## Research controls

Canonical default:

```sh
pipr c input output.pz
```

Exact grand-v4 compatibility:

```sh
pipr c --copypost off --no-precond input output.pz
```

Copypost-only and precond-only ablations:

```sh
pipr c --copypost full --no-precond input output.pz
pipr c --copypost off --precond input output.pz
```

Text-prior experiments:

```sh
pipr c --text-prior 7 input output.pz
pipr c --auto-text-prior input output.pz
```

Raw research streams may use `--copypost simple` or noncanonical ablation
masks, but those combinations are intentionally rejected in self-describing
containers.

## Implementation notes

* Copypost candidate state is causal: backward extension inspects only bytes
  before the byte currently being coded.
* Posterior exponentiation uses a deterministic integer recurrence table;
  hazard and posterior probabilities are fixed-point integer arithmetic.
* The bit-training observer ordering is identical in encode and decode: the
  observer sees the just-revealed bit while `partial_byte` still contains the
  prior prefix, then `partial_byte` is updated.
* Copypost-off and precond-off paths are early-dispatched to the original v4
  code paths, which is why compatibility hashes remain exact.
* The extra preconditioner memory is mixer state only when enabled; wire
  format metadata costs no additional payload bytes.
