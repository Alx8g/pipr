# p97 XMLATTR2 + TYPESTREAM2-lite

Branch: `p97-xmltype`  
Base: `p75-grandv10` / canonical grand-v10 (`e00faa3`)

This branch implements only the remaining text-wave mechanisms assigned to the
XML/type raid: additive XML parser/attribute refinement and a deliberately
small English stem/type-sequence upgrade.  It does **not** implement the sibling
LINECAP line/column/capitalization work or the sibling GAPXWORD gap-joint/wiki
lexical-capture work.

## Wire-format allocation

grand-v10 byte10 was already full.  This branch therefore uses byte10 bit
`0x80` as the first chained-extension escape.  When either p97 family is on,
the fixed 16-byte registry header is followed by exactly one extension byte
(physical byte 16) before the arithmetic payload.  Bytes 11..15 remain the
40-bit arithmetic-decoded length.

First chained byte allocation in this branch:

```text
0x01  reserved, not implemented: p82/p87-era low-bit sibling passengers
0x02  reserved/contested, not implemented: sibling low-bit passengers
0x10  XMLATTR2 canonical all-family bit
0x20  TYPESTREAM2-lite canonical all-family bit
0x80  recursive further-chain marker; rejected by this branch
```

The low bits are intentionally not accepted here because sibling raids used the
same contested namespace for subshadow/dmcgate/E8E9/exemodel experiments.  A
future grand-v11/v12 integration must reconcile the chained namespace rather
than treating this branch-local allocation as final.  Empty chained bytes,
unknown bits, recursive chaining, and the reserved low bits are all rejected
loudly.  Container streams accept only the two complete families; narrower
nonzero lane masks remain `--raw` research ablations.

## Mixer-slot allocation

`MIXER_INPUTS` is widened from 68 to 84.  Existing slots 0..67 are unchanged.
Slots 68..75 are deliberately left zero/firebreak reservation space because
prior/sibling experimental branches used parts of that region.  This branch's
standalone assignments are:

```text
76 XMLATTR2 exact parser-state transition
77 XMLATTR2 attribute-name x attribute-index x owning tag
78 XMLATTR2 parent/current-tag relation
79 XMLATTR2 coarse number/date/time/URL content-type state
80 TYPESTREAM2 lite current stem
81 TYPESTREAM2 rolling word-type sequence
82 TYPESTREAM2 sentence stem stream
83 TYPESTREAM2 paragraph stem stream
```

All eight lanes are indirect sleeping bit-history experts.  Their first
occurrence is exactly neutral; inactive lanes leave exact-zero mixer inputs and
zero training deltas.  Slots 68..83 are zero-initialized in the primary and
companion mixers.  Consequently feature-off output is bit-identical to
canonical grand-v10 even though the mixer is wider.

## XMLATTR2 implementation

XMLATTR2 extends `wikictx_experts.rs` with parallel causal XML state; it does
not replace or alter the existing grand-v6 zone/tag-stack machine.  The exact
states are modeled after paq8px XMLModel but reduced to the mission scope:
none, tag-name, tag, attribute-name, attribute-value, content, CDATA, and
comment.  The four streams are:

1. exact previous/current parser-state transition, closing/empty bits, depth,
   current tag hash, previous-byte class, and wiki zone;
2. attribute-name hash, coarse attribute length/index, exact parser state,
   value-length class, owning tag hash, and depth;
3. current/parent tag hash relation using the existing wiki element stack,
   plus depth/state/closing mode and zone;
4. cumulative coarse content-type flags for digit/number evidence, ISO-like or
   day-first dates, colon times, and `http://`/`https://` URL evidence, mixed
   with current tag/zone/depth/length class.

Line phase/column/indentation remain owned by the sibling LINECAP raid and are
not newly modeled here.  The wiki bracket state, entity expert, existing coarse
parser state, and existing fine parser keys are unchanged.

## TYPESTREAM2-lite implementation

TYPESTREAM2-lite is not a Porter2 port.  It uses a one-pass conservative affix
reducer motivated by the paq8px English stemmer and enwik affix frequencies:
common `-ization/-ation/-tion/-sion`, `-ment/-ness/-ity`, `-ance/-ence`,
`-able/-ible`, `-ism/-ive/-ous/-al/-ic`, inflectional `-ies/-ied/-ed/-ing`,
adverbial `-ly` families, `-er/-est`, and plural `-es/-s`.  High-value paq
prefix strips are limited to negation/over/under forms; frequent but risky
`re/pre/inter/trans/sub/semi/anti/multi` are classified without stripping.
Short-root and vowel guards prevent the aggressive failures that a real Porter
pipeline handles with region logic.  The exact suffix/prefix class remains in
context keys, so merged stems do not hide morphology.

The four streams are:

1. lite-stemmed current partial word with length, exact affix classes, and
   cap/digit/derived type bits;
2. rolling previous-word type sequence (no stem identity in that lane), with
   suffix/prefix classes and boundary/current-word progress;
3. order-sensitive rolling sentence hash of completed prose-word lite stems,
   with current/previous sentence word-count classes;
4. analogous paragraph hash/count stream reset on blank lines.

Sentence/paragraph streams are restricted to prose zones: outside XML, title,
text body, and edit-comment content.  XML metadata and markup do not enter or
reset those streams.  This is intentionally much smaller than paq8px TextModel:
no language detection, embeddings, exception dictionaries, full Porter2 region
machinery, or heavyweight NLP inventory.

## Validation

* feature-off lean1m: **112,578 B**, sha256
  `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` — exact
  user-supplied grand-v10 anchor;
* feature-off enwik1m: **231,145 B**, sha256
  `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774` — exact
  user-supplied grand-v10 anchor;
* feature-on enwik1m combined stream decoded byte-exact (`cmp` clean);
* small XML/prose roundtrip and deterministic re-encode passed;
* `fixed::tests::p97_xmltype_roundtrips_determinism_and_streaming` passed,
  including streaming=batch;
* `cargo test --release`: 50/50 library tests and 13/13 header tests passed before the final stemmer unit-test addition; targeted lite-stemmer test then passed (51st library test);
* `cargo fmt --check` clean.

## enwik1m measurements

Input sha256 `4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834`.
All rows are normal self-describing containers encoded with `--no-preproc` to
match the canonical anchors.  Feature-on rows include one chained byte, so the
container overhead is +1 B before any model gain.

| configuration | bytes | delta vs v10 | payload delta* | sha256 |
|---|---:|---:|---:|---|
| v10 feature-off control | 231,145 | — | — | `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774` |
| XMLATTR2 only | 230,893 | **-252** | **-253** | `f27dbfd7d44e7150eb8d6a10b8875c1ad06b0d1697394c468ea0d699f586a873` |
| TYPESTREAM2 only | 230,884 | **-261** | **-262** | `37a7fc59ae684e16eaec55f83eb1a678df7ba18b1c7c97e48f5d408669954f42` |
| combined | **230,648** | **-497** | **-498** | `efa116b24cc60af8f717803356c1bfa6c6d061d5ebd042c66d0f55711eda4b33` |

\* payload delta subtracts the +1 B chained-byte overhead; it is shown only to
separate model behavior from container overhead.  The acceptance metric remains
full container bytes.

The independent gains sum to 513 B of container improvement; the measured
combination is 497 B, a modest 16 B overlap rather than destructive interference.

## lean1m neutrality/generality

Input sha256 `f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6`.

| configuration | bytes | delta vs v10 | sha256 |
|---|---:|---:|---|
| v10 feature-off control | 112,578 | — | `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` |
| XMLATTR2 only | 112,579 | +1 | `9c0a8d98865db61c363419d9ce91df4a7bc0ac05bab115be02f4de91db41bbd9` |
| TYPESTREAM2 only | 112,503 | **-75** | `835f32556b2847f9771723dd1e91e4006e5b6b6b08bbe5d426c1c9fb8de3a49c` |
| combined | **112,503** | **-75** | `3f8583636d3fb1f0d7b5691ba1383d4148f724e4a0cd99563a50b9cd0b0506d2` |

XMLATTR2 is exactly neutral on lean: its arithmetic payload is byte-identical
to the feature-off payload and the +1 B is solely the chained extension byte.
TYPESTREAM2 is positive rather than merely neutral on generic text.  Combined
lean output equals TYPESTREAM2-only payload because XMLATTR2 sleeps.

## xray/osdb generality

Both probes use the combined canonical container.  Baselines are the grand-v10
control measurements reproduced before implementation (and already documented
in `GRAND_V10.md`).

| probe | v10 bytes | combined bytes | delta | combined sha256 |
|---|---:|---:|---:|---|
| xray1m | 447,329 | **447,035** | **-294** | `9f70a1a998f70fbc84e35aed8e162209ef3f8272d1cfba8d1150b5052ae2b507` |
| osdb1m | 251,281 | **250,042** | **-1,239** | `5ac168f1229fa1cc8d2ea4d3fde96c24a842700efaf1002cda75962b1302dfb6` |

These are generality evidence, not target-domain evidence: the type/affix
streams are useful on mixed structured data and do not cause the binary probes
to regress.  XMLATTR2 still sleeps unless plausible XML markup is encountered.

## enwik10m scale

Input sha256 `5d7a724fcfbea8f6d7a1af9263e08f0c227e846dcee4621438b86c57e2f76221`.
These are `--no-preproc` feature-off/combined controls measured by this branch;
they are not the lean10M numbers reported in `GRAND_V10.md`.

| configuration | bytes | delta vs v10 | sha256 |
|---|---:|---:|---|
| v10 feature-off control | 2,204,547 | — | `472f9144e6cee0fc2a38c0d982691d2e9b0197e14af5ef1edf52cc67670d3cc9` |
| combined XMLATTR2+TYPESTREAM2 | **2,201,108** | **-3,439 / -0.156%** | `6d91feaff0793bc7b624957d65c4cb530def7d7c8f29d327013f145db624c9c7` |

The scale result is positive.  The relative gain is smaller than enwik1m
(-497 B / -0.215%) but the absolute gain is about 6.9x larger.  No 10 MiB
decode was run because wall time was dominated by the required dual control
encodes; byte-exact decode, determinism, and streaming=batch were validated at
small scale and on the 1 MiB combined stream.

## Kill-gate decision

Both mechanisms survive.  XMLATTR2 is independently positive on enwik1m and
exactly payload-neutral on lean1m; TYPESTREAM2 is independently positive on
both enwik1m and lean1m.  Their combination is positive at enwik1m and
enwik10m, neutral/positive on lean1m, and positive on both xray/osdb
generality probes.

## Honest limitations

* XMLATTR2 content flags are cumulative scalar flags rather than a full paq
  tag-cache reconstruction; after descending through a child element they do
  not restore every parent's pre-child content-type object exactly as paq8px
  does.  The current implementation nevertheless measures positive at 1 MiB.
* Attribute index is based on completed attribute values in the simplified
  state machine.  Canonical enwik attributes are valued, but valueless HTML-ish
  boolean attributes are not indexed as richly as paq8px.
* TYPESTREAM2-lite is intentionally morphology-lite.  Overstems are bounded by
  exact affix-class bits, but it is not a linguistically faithful Porter2.
* Runtime measurements during this raid are not comparable across rows because
  the host was heavily loaded by sibling compression jobs; only compressed
  sizes/hashes are treated as evidence.
