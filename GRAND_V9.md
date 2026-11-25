# grand-v9: PP41 reversible preprocessing over grand-v8

Branch: `grand-v9`

Base: canonical `grand-v8` (`67c9cf8`, “Integrate grand-v8 confidence rows and sparse matches”)

Harvested source: `p64-pp41` (`a5a3046`, originally based on grand-v6)

## Bottom line

**PP41 survives the grand-v8 erosion test and remains enabled by default.**
The integrated try-both encoder reduces the canonical lean 10 MiB stream from
848,176 bytes to **840,306 bytes**, a win of **7,870 bytes (0.9279%)**.  The
integration kill gate was 0.3%, requiring approximately 845,631 bytes or less;
the result is 5,325 bytes below that threshold.

The same default encoder remains byte-exact when the transform loses:

| input | grand-v8 canonical | grand-v9 default | result |
|---|---:|---:|---|
| lean 1 MiB | 113,209 | **113,209** | exact sha256; raw-selected |
| enwik 1 MiB | 232,031 | **232,031** | exact sha256; raw-selected |
| lean 10 MiB | 848,176 | **840,306** | PP41-selected; −7,870 B |

All three outputs roundtripped byte-for-byte.  No full-corpus extrapolation is
claimed: enwik 1 MiB still raw-selects, and the result is specific to the
tested slices.

## Canonical anchor validation

Input hashes used for validation:

| input | bytes | sha256 |
|---|---:|---|
| `lean1m.bin` | 1,048,576 | `f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6` |
| `lean10m.bin` | 10,485,760 | `a3c2fa2987f06c0d9ddad33c574affe24e2a9c76ed1aaba24f767b542552c40f` |
| `enwik1m.bin` | 1,048,576 | `4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834` |

Canonical grand-v8 references and grand-v9 measurements:

| input / artifact | bytes | sha256 | header bytes 8/9/10 | selected | roundtrip |
|---|---:|---|---|---|---|
| v8 lean 1 MiB | 113,209 | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` | `de fb 03` | raw | — |
| **v9 lean 1 MiB** | **113,209** | `050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7` | `de fb 03` | raw | cmp-exact |
| v8 lean 10 MiB | 848,176 | `8f5f40a325dfb267c3b6731d5c7b70fcfd9d9bb39c202c73438f70181e6791b4` | `de fb 03` | raw | — |
| **v9 lean 10 MiB** | **840,306** | `18ec6389b3d1386f5c9d473105b3f0d0863091afc9c4a47043d9bd979bf83ecb` | `de fb 0b` | PP41 | cmp-exact |
| v8 enwik 1 MiB | 232,031 | `b1c4eb7a0c703da4ab68a40bc065a099ffc5e0f021b09a317211c8171df18e71` | `de fb 03` | raw | — |
| **v9 enwik 1 MiB** | **232,031** | `b1c4eb7a0c703da4ab68a40bc065a099ffc5e0f021b09a317211c8171df18e71` | `de fb 03` | raw | cmp-exact |

Thus the raw-loss cases are not merely the same size: they are byte-identical
canonical grand-v8 streams, including sha256.

## Candidate measurements

The try-both log charges the complete self-describing PP41 bundle, including
method byte, dictionary, framing, and all length fields.

| input | raw compressed payload | PP41 bundle len | PP41 compressed payload | emitted total | encode s | decode s |
|---|---:|---:|---:|---:|---:|---:|
| lean 1 MiB | **113,193** | 763,145 | 114,762 | **113,209 raw** | 28.976 | 16.692 |
| lean 10 MiB | 848,160 | 7,957,016 | **840,290** | **840,306 PP41** | 382.504 | 211.156 |
| enwik 1 MiB | **232,015** | 855,341 | 235,618 | **232,031 raw** | 40.587 | 23.960 |

“Payload” excludes the common 16-byte container header.  At lean 10 MiB:

```text
container total      840,306 B
container sha256     18ec6389b3d1386f5c9d473105b3f0d0863091afc9c4a47043d9bd979bf83ecb
header hex           5049505205027f5fdefb0b0000796a18
byte8/byte9/byte10   de / fb / 0b
transmitted length   0x0000796a18 = 7,957,016 (the PP41 bundle length)
end-to-end bpb       0.641103
```

The raw candidate payload was exactly 848,160 bytes, so with the same 16-byte
header it corresponds exactly to the canonical 848,176-byte grand-v8 size.
The emitted PP41 stream is intentionally different because it is smaller.

## Erosion and kill-gate accounting

On grand-v6 the integrated PP41 artifact was 851,516 bytes versus a raw
860,285-byte container, a win of 8,769 bytes.  On grand-v8 both candidates
improve substantially:

```text
raw:       860,285 -> 848,176   improvement 12,109 B
PP41:      851,516 -> 840,306   improvement 11,210 B
PP41 win:    8,769 ->   7,870   erosion       899 B (10.25% of the v6 win)
```

Confrows/sparsematch therefore erode the marginal transform win slightly, but
they do **not** erode it away.  The remaining win is 0.9279%, more than three
times the 0.3% kill threshold.  Per the mission rule, PP41 remains enabled by
default.

The small-scale and enwik losses are also important negative results:

* lean 1 MiB PP41 payload is 1,569 bytes worse than raw;
* enwik 1 MiB PP41 payload is 3,603 bytes (1.553%) worse than raw;
* try-both prevents either loss from appearing in the emitted container.

## Registry allocation and bitstream semantics

grand-v8 byte9 was already full, so PP41 could not retain the p64 byte9
allocation.  grand-v9 allocates PP41 in the version-5 byte10 namespace:

| byte10 bit | meaning |
|---:|---|
| `0x01` | confrows-ppmd |
| `0x02` | sparsematch |
| `0x04` | record |
| **`0x08`** | **PP41 preprocessing container selected** |
| `0x10..0x40` | unallocated; rejected |
| `0x80` | future extension escape; currently rejected |

Canonical model state still has byte10 bits `0x01|0x02`; therefore:

* canonical raw-selected streams have byte10 **`0x03`**;
* canonical PP41-selected streams have byte10 **`0x0b`**.

The PP41 bit is **selection metadata**, not a context-model feature.  It is
masked out before reconstructing decoder feature flags, so enabling or
disabling it never changes arithmetic-coder model behavior.  This is why a
raw-selected stream is byte-identical to grand-v8, not merely equal in length.

The version-5 registry layout remains:

```text
bytes 0..3    "PIPR"
byte 4        version = 5
byte 5        codec = 2
bytes 6..7    base feature word
byte 8        extension byte8
byte 9        extension byte9
byte 10       registry byte10
bytes 11..15  40-bit arithmetic-decoded length
byte 16..     arithmetic payload
```

If byte10 bit `0x08` is clear, bytes 11..15 are the plaintext length and the
arithmetic-decoded bytes are the final output exactly as in grand-v8.

If byte10 bit `0x08` is set, bytes 11..15 are instead the length of the
arithmetic-decoded PP41 bundle.  The arithmetic decoder still streams exactly
that many bytes without transform knowledge.  After arithmetic decoding, the
payload must be a self-describing PP41 bundle:

```text
"PP41" magic           4 bytes
method                 uvarint
original_len           uvarint     (post-inverse plaintext length)
main_len               uvarint
main                   main_len bytes
section_count          uvarint
per section            len uvarint + bytes
```

Method 2 is identifier substitution with the frequency dictionary in section
zero.  Methods 7 and 9 are inverse-only compatibility implementations from the
p23/p41 vocabulary; the canonical encoder emits only method 2.  The inverse
verifies internal lengths, section bounds, substitution references, and the
final `original_len` before creating/writing output.

## Identifier transform exactness

The transform is the cap-512 greedy identifier-substitution transform from
p64.  It reproduces the Python regex:

```text
(?u)(?:[^\W\d_]|_)[\w']*
```

The semantically important point is that Python `\w` means `str.isalnum()`
plus underscore — Unicode categories L*/N* plus underscore — rather than the
larger “Unicode word” definition used by many regex engines.  Rust therefore
uses generated frozen range tables in `rustmixer/src/pp41_unicode_tables.rs`.
Combining marks break identifiers; decimal digits cannot start identifiers;
nondecimal numbers such as `²` can; underscore and apostrophe behavior matches
the Python reference.

Validation already performed:

* `bench/gen_pp41_unicode.py` regenerated the Rust table byte-for-byte
  (`UNICODE_TABLE_REGEN_EXACT`) using Python unicodedata 17.0.0;
* 47/47 Python/Rust differential cases were byte-exact after replacing only
  the expected four-byte measurement-oracle magic (`PP23` -> `PP41`);
* lean 1 MiB Rust forward output was byte-exact to the Python measurement
  oracle after the same magic substitution (763,145 bytes);
* lean 10 MiB Rust forward output was byte-exact after the same substitution
  (7,957,016 bytes);
* malformed/truncated/mutated bundle unit tests reject without panics;
* non-UTF-8 input roundtrips through the honest escaped-literal/empty-
  dictionary fallback.

## Try-both selection and compatibility behavior

Default `pipr c` performs exhaustive size selection:

1. compress the raw input with the selected grand-v8 model to a temporary
   payload file;
2. build the PP41 bundle, spool it to a temporary file, and compress it with
   the same model to a second temporary payload file;
3. compare arithmetic payload lengths;
4. emit the smaller payload with the correct byte10 selection bit;
5. select raw on equality.

Because both candidates use the same 16-byte header and both candidates are
actually measured, this is size-regression-free by construction.  The cost is
extra encode time, transform memory, temporary-file I/O, and temporary disk
space; decode cost is only the inverse pass when a PP41 stream is selected.

CLI compatibility rules:

* preprocessing is enabled by default;
* `--no-preproc` disables it and is the exact grand-v8 compatibility mode;
* `--preproc` explicitly requests the default;
* numeric `--level` streams implicitly disable preprocessing;
* `--level` plus explicit `--preproc` is rejected;
* `--legacy` and `--grand` legacy streams disable preprocessing;
* `--raw` research streams do not use preprocessing because they are not
  self-describing;
* decode ignores encoder preference flags and follows byte10 bit `0x08`, so
  the stream remains self-describing.

Old v2-v8 containers retain their exact parse paths.  byte10 `0x08` exists
only in the version-5 registry namespace and cannot collide with byte9 v7/v8
features or the legacy numeric-level namespace.

## Streaming, memory, and temporary-storage accounting

The arithmetic encoder/decoder remains streaming.  Compressed raw and PP41
candidates are spooled as temporary payload files rather than retained in
memory, and the PP41 bundle is also spooled before compression.  These files
are unlink-on-drop RAII temporaries and are normally removed on both success
and failure paths.

However, the PP41 transform is a whole-file reversible preprocessing layer,
not a fully streaming transform.  During bundle construction the input and
bundle are resident in memory before the bundle is spooled.  On PP41 decode
the arithmetic decoder streams into a bundle buffer, and inversion constructs
the plaintext before writing output.  Thus:

* non-PP41 encode/decode streaming behavior and bitstreams are unchanged;
* PP41 streams are arithmetically streamed but require bundle/plaintext-sized
  temporary memory during inverse;
* temporary compressed-candidate files require additional disk during encode,
  bounded by raw payload + PP41 bundle + PP41 payload for one encode;
* no compressed candidate is retained as a large in-memory byte vector.

Measured maximum resident sizes on the heavily loaded validation machine were:

| row | encode max RSS | decode max RSS |
|---|---:|---:|
| lean 1 MiB default, raw-selected | 144,752,640 B | 119,668,736 B |
| lean 10 MiB default, PP41-selected | 185,548,800 B | 167,362,560 B |
| enwik 1 MiB default, raw-selected | 150,421,504 B | 137,625,600 B |

These are factual process measurements, not a claimed asymptotic memory bound.
The memory overhead is an accepted cost of the current whole-file transform;
it does not change non-preprocessing streaming behavior.

## Validation

`cargo test --release` passed:

* 42/42 library tests;
* 12/12 CLI/header tests;
* PP41 roundtrip, malformed-bundle, mutation, truncation, non-UTF-8,
  Unicode-tokenization, registry-allocation, unknown-bit rejection, and
  40-bit length-boundary tests;
* existing streaming/batch equivalence tests, including the v8 sparse/record
  streaming tests.

`cargo fmt --all`, `git diff --check`, and Python compile checks are clean.

The exact compatibility mode was also measured end to end: lean 1 MiB encoded
with `--no-preproc` produced **113,209 bytes** with sha256
`050bd820e942fe4da476cffcbad79faeb696f35d0fdcf4a7de15be3f80cac4e7`, exactly the
canonical grand-v8 artifact, and decoded cmp-exact.  This is independent of
the default raw-selected coincidence because it exercises the explicitly
disabled preprocessing path.

A differential compatibility matrix against the actual grand-v8 binary used an
89,000-byte mixed text/binary input.  v9 `--no-preproc` output was byte-exact
to v8 for the default model, record-enabled v8, and the exact v6/v5/v4/v3/v2
flag compositions; `--level 9`, `--legacy`, and `--grand` outputs were also
byte-exact.  Raw full-history and raw `--match-window 65536` streams were
byte-exact to v8 and decoded cmp-exact through v9
(`RAW_STREAMING_COMPAT_OK`).

The adversarial harness `bench/pp41_adversarial.py` runs the real codec over:

* empty input;
* one byte;
* control-heavy bytes;
* all 256 byte values;
* deterministic random binary;
* invalid UTF-8;
* repetitive Unicode identifiers;
* repetitive ASCII identifiers.

It validates roundtrip equality, expected raw-vs-PP41 selection, deterministic
independent-process re-encodes, and forced inverse coverage.  For inputs that
naturally raw-select, the harness externally transforms the input, compresses
the bundle as a normal raw stream, and changes plaintext byte10 from `0x03` to
`0x0b`.  This is a valid PP41 stream because byte10 is outside the arithmetic
payload and the transmitted decoded length is unchanged; it exercises inverse
paths that normal size selection would not emit.

Adversarial result: **8/8 default cases roundtripped; 8/8 forced-inverse
cases roundtripped; deterministic re-encode identical.**  Empty, one-byte,
control-heavy, all-bytes, non-UTF-8, and random-binary inputs raw-selected
(byte10 `0x03`); Unicode-repetitive and ASCII-repetitive inputs PP41-selected
(byte10 `0x0b`).  The forced inverse set covered every fixture, including the
raw-selected binary and malformed-tokenization-risk cases.  Harness output:
`PP41_ADVERSARIAL_OK cases=8 forced=8 determinism=true`.

A CLI malformed-container check compressed a bundle whose `PP41` magic was
corrupted, then set byte10 `0x08`.  Decode failed with
`PP41 inverse transform failed: not a PP41 preprocessing bundle` and created
no output file (`MALFORMED_PP41_DECODE_REJECTED_NO_OUTPUT`).

## Reproduction

```sh
git checkout grand-v9
cd rustmixer
cargo build --release

# lean anchors; output paths may differ
./target/release/pipr c /tmp/p53-work/lean1m.bin lean1m.pz
./target/release/pipr d lean1m.pz lean1m.out
cmp /tmp/p53-work/lean1m.bin lean1m.out

./target/release/pipr c /tmp/p53-work/lean10m.bin lean10m.pz
./target/release/pipr d lean10m.pz lean10m.out
cmp /tmp/p53-work/lean10m.bin lean10m.out

./target/release/pipr c /tmp/p53-work/enwik1m.bin enwik1m.pz
./target/release/pipr d enwik1m.pz enwik1m.out
cmp /tmp/p53-work/enwik1m.bin enwik1m.out

# exact grand-v8 compatibility mode
./target/release/pipr c --no-preproc input output.pz

# validation
cargo fmt --all -- --check
cargo test --release
python3 ../bench/pp41_adversarial.py --pipr ./target/release/pipr --workdir /tmp/gv9-adversarial
cd ..
python3 bench/gen_pp41_unicode.py > /tmp/pp41_unicode_tables.rs
cmp /tmp/pp41_unicode_tables.rs rustmixer/src/pp41_unicode_tables.rs
```

## Honest limitations

* The 10 MiB win is validated only on the lean validation slice, not enwik9 or
  a broad corpus.
* enwik 1 MiB and lean 1 MiB PP41 candidates lose; only try-both makes their
  default output canonical-exact.
* Encode time is substantially increased because both candidates are
  compressed.  On the heavily loaded validation machine lean 10 MiB encode was
  382.504 s versus the previously measured grand-v8 single-pass 212.216 s
  (about 1.80x wall/internal time under different load conditions).
* Decode of the PP41-selected lean 10 MiB stream was 211.156 s on the same
  loaded machine; the inverse pass is small relative to arithmetic decode at
  this scale.
* The transform is whole-file in memory in this port.  Arithmetic coding and
  compressed-candidate I/O are streaming, but PP41 is not yet a streaming
  tokenizer/inverse pipeline.
* The container family still has no cryptographic integrity check.  A damaged
  PP41 selection bit can therefore cause either a loud bundle-parse failure or
  emission of the bundle bytes if the bit is cleared, just as other pre-PIPC
  containers lack corruption detection.  This is existing container behavior,
  not a new cryptographic claim.
