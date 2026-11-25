# p58 grand-v5 streaming I/O results

* Branch: `p58-stream`
* Base: `grand-v5` commit `478bb1d21ca9e3f5af1b0d8ea3c14e62411f34ef`
* Streaming design source: `p46-stream` commit `054a4c5cc36631b7da18405a6ec874b6894d7c0b`
* Machine: Apple M1 Pro, 32 GiB RAM, macOS arm64, shared and heavily loaded host

## Summary

The grand-v5 CLI no longer holds these input-sized objects in memory:

* the whole uncompressed encode input;
* the whole compressed encode payload;
* the whole compressed decode input;
* the whole plaintext decode output.

Encoding reads plaintext in 64 KiB chunks and writes arithmetic bytes through a
bounded 64 KiB compressed-output staging buffer.  Decoding reads the compressed
stream through a 64 KiB `BufReader` plus an eight-byte bit window and writes
plaintext through a bounded 64 KiB output buffer.  Self-describing encode still
requires a regular input file because the uncompressed length must be written
into the 16-byte header before the arithmetic payload begins.

The grand-v5 wire format is unchanged.  In particular, the byte-8 `0x80` escape
and byte-9 extension registry stream correctly: when byte 8 has the escape bit,
byte 9 is the v5 feature byte and bytes 10..15 are the 48-bit length.  All of
those bytes are inside the fixed 16-byte header, so the streaming decoder reads
exactly 16 header bytes and never treats byte 9 as arithmetic payload.  The
canonical default 1 MiB header prefix observed in validation was

```text
50 49 50 52 03 02 7f 5f de 03 00 00 00 10 00 00
```

with byte 8 `0xde` (`crown2=0x1e`, `diet2=0x40`, `v5-escape=0x80`), byte 9
`0x03` (`copypost=0x01`, `precond=0x02`), and length 1,048,576 in bytes 10..15.
An auto/explicit text-prior stream uses byte 9 `0x07` and also streamed and
roundtripped correctly.

Streaming adds one necessary CLI safety guard: input and output paths that may
alias are rejected before output creation, avoiding truncation of the still-
unread input.  This is I/O safety behavior only, not a format or model change.

## Canonical bitstream anchors

All hashes below are SHA-256 hashes of complete self-describing containers,
including the 16-byte header.  Every row used the streaming CLI and decoded in
a separate process with `cmp` status 0 against the canonical input.

| corpus | input SHA-256 | container size | required container SHA-256 | streaming result |
|---|---|---:|---|---|
| Lean 1 MiB | `f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6` | 116,616 B | `be732137e0c8e94a312ab31b29acf84985bce6368e7401ac72ff08bcb2e1c3b1` | **exact** |
| Lean 10 MiB | `a3c2fa2987f06c0d9ddad33c574affe24e2a9c76ed1aaba24f767b542552c40f` | 878,961 B | `0c4bfe378e399187844bbc97d72874f937365d23a3a9e1d643e762d944c6c658` | **exact** |
| enwik 1 MiB | `4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834` | 237,431 B | `ba28635be9302294a26d043f8fb88836afbea01d4ec9fe28c7eb59dfff311f7a` | **exact** |

The Lean 10 MiB decoded output SHA-256 was exactly the input hash
`a3c2fa2987f06c0d9ddad33c574affe24e2a9c76ed1aaba24f767b542552c40f`.
The canonical model line remained

```text
zoo32=true match=true align4=true align16=true sse=true textmask=123 confskip=64 ppmd=true crown2=0x1e diet2=true copypost=2 cpablate=4 precond=true textprior=0 dietprofile=full mo=7 mc=64 mw=4 sv=0
```

Two independent cross-process encodes of Lean 1 MiB both produced exactly
116,616 bytes with SHA-256
`be732137e0c8e94a312ab31b29acf84985bce6368e7401ac72ff08bcb2e1c3b1`, and the two
compressed files compared byte-identically.

## Backward-compatibility and registry hashes

The compatibility encodes below were repeated through the streaming CLI on Lean
1 MiB.  Every hash was exact and every separate-process decode compared cleanly
with `cmp` status 0.

| compatibility mode | container size | required/observed SHA-256 | status |
|---|---:|---|---|
| grand-v4: `--copypost off --no-precond` | 117,221 B | `b9e39f6a404a241c5b6065ef799cafdd2f5ffc3cde319a31c2c2cfd77aac5cc0` | exact |
| grand-v3: v4 options plus `--no-crown2 --no-diet2` | 118,837 B | `a1795db7cc4b6add009148eaf2240dfefeed864e6b3d2178369a7d56edce2dfd` | exact |
| grand-v2: v3 options plus `--no-ppmd` | 122,736 B | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` | exact |
| final-merge legacy: `--legacy` | 135,541 B | `5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700` | exact |
| `--level 9` | 122,736 B | `f070fb5a24b40cba0fdc73c58ed3fb209d34b57fb172f64d3217fc88f934393f` | exact grand-v2 |
| explicit text prior: `--text-prior 7` | 116,616 B | `75b3797179e1a6ca32f14de4961d15226dec351cd3171ce8dc82c9a650c1e518` | exact |

The explicit text-prior row is additional v5-extension evidence: its compressed
container uses byte 9 `0x07`, not merely the default `0x03` extension byte.

## Implementation

Key code locations in this branch:

* `rustmixer/src/coder.rs:22` — `BitOutput` abstraction shared by the exact
  in-memory bit packer and the streaming packer.
* `rustmixer/src/coder.rs:145` — `StreamBitPacker`, including draining inside
  long pending-underflow runs so even a long arithmetic-coder run cannot
  recreate an input-sized allocation.  I/O errors are sticky and surface at
  `finish`.
* `rustmixer/src/coder.rs:253` and `:346` — `BitInput` and `StreamBitReader`,
  preserving the reference decoder's infinite-zero EOF semantics without
  retaining the compressed input.
* `rustmixer/src/coder.rs:458` and `:620` — arithmetic encoder/decoder generic
  over memory and streaming backends.  The bit order is shared, not duplicated.
* `rustmixer/src/fixed.rs:1236` — the 64 KiB streaming I/O chunk size.
* `rustmixer/src/fixed.rs:4110` — exact-length history reservation.  This is
  not a format change; it avoids vector-doubling slack and transient copies
  when the plaintext length is already known.
* `rustmixer/src/fixed.rs:4275` and `:4355` — canonical fixeddirect streaming
  encode/decode entry points.
* `rustmixer/src/fixed.rs:4288` and `:4376` — explicitly windowed raw
  experimental variants.
* `rustmixer/src/history.rs:16`, `:37`, and `:73` — statically dispatched
  causal history abstraction, canonical full-vector implementation, and
  experimental bounded ring implementation.
* `rustmixer/src/main.rs:619` — fixed 16-byte streaming header parser.
* `rustmixer/src/main.rs:796` — bounded 4 KiB auto-text-prior classifier prefix;
  the prefix is chained back in front of the file reader rather than buffering
  the input.
* `rustmixer/src/main.rs:829` — input/output alias rejection.
* `rustmixer/src/main.rs:915` and `:984` — CLI use of streaming encode/decode.
* `rustmixer/src/main.rs:972` — decode reads exactly the 16-byte header before
  streaming the arithmetic payload.

The batch `Vec<u8>` library APIs remain intact for FFI, regression tests, and
small in-process users.  The scalable CLI path uses the streaming functions.
The existing `match-diagnostics` Cargo feature remains diagnostic-only and off
by default.

## Why canonical memory is still O(input)

The streaming port removes duplicate I/O buffers, not the canonical model's
mandatory causal plaintext history.  That distinction is important.  Canonical
copy distances are not format-limited:

* `MATCH_BACKWARD_CAP = 64` at `rustmixer/src/fixed.rs:1235` caps only the
  backward-extension *scoring* loop used to rank candidates; it is not a copy
  distance cap.
* match ways retain absolute plaintext positions (`fixed.rs:1241` and nearby)
  with no maximum age or bounded-distance rejection;
* activation distance is `current_start - cand` (`fixed.rs:2630`), again with
  no distance cap;
* once activated, `active_src_next` advances forward (`fixed.rs:2755`) without
  a maximum match length or distance;
* v5's canonical copypost chain uses the same unbounded causal candidates and
  posterior-marginalizes them rather than discarding far evidence;
* `MATCH_FAR` (`fixed.rs:84`) is a first-class mixer feature for distances
  greater than 65,536, so far copies are deliberate model evidence.

The p46 grand-v2 diagnostic study being ported measured correct copy
predictions at distances up to 10,472,872 bytes on the 10,485,760-byte Lean
input.  Those v2 counters do not describe v5 copyposterior acceptance exactly,
but they are direct evidence for the inherited substrate: useful references are
effectively unbounded at these scales, and v5 does not add any distance cap.
The honest canonical asymptotic memory is therefore still

```text
model tables + full causal plaintext history (N) + small bounded I/O
```

not just the fixed model-table size.  Windowing that history changes the
probability sequence and therefore the bitstream, so it is not a canonical
compression-memory optimization.

## Lean 10 MiB memory measurements

The baseline binary was the unmodified buffered `grand-v5` release binary; the
streaming binary was built from this branch.  Measurements used macOS
`/usr/bin/time -l` and were strictly sequential.  The 10 MiB runs themselves
were niced because the shared host had unrelated heavyweight compression work
and load averages around 13.  Wall time is therefore **not** a controlled speed
benchmark.  macOS `maximum resident set size` and `peak memory footprint` can
diverge under paging and memory compression, so both are reported.

Summing the `...B` fields in the final `mixer_memory` report gives roughly
112.9 MB of logical model-table memory for this corpus, excluding full causal
plaintext history, allocator/process overhead, and I/O buffers.

| phase | max RSS | peak memory footprint | user CPU | wall |
|---|---:|---:|---:|---:|
| baseline encode | 135,135,232 B | 150,503,880 B | 147.17 s | 167.08 s |
| streaming encode | 133,808,128 B | **138,281,416 B** | 149.38 s | 168.51 s |
| baseline decode | 144,310,272 B | 152,601,032 B | 159.04 s | 203.21 s |
| streaming decode | 133,742,592 B | **139,117,000 B** | 154.92 s | 180.66 s |

Reductions:

| phase | max-RSS reduction | peak-footprint reduction |
|---|---:|---:|
| encode | 1,327,104 B (**-0.98%**) | 12,222,464 B (**-8.12%**) |
| decode | 10,567,680 B (**-7.32%**) | 13,484,032 B (**-8.84%**) |

The structural allocation change is the result that matters:

```text
baseline encode:  model + history(N) + input(N) + compressed payload(C)
streaming encode: model + history(N) + bounded I/O

baseline decode:  model + history(N) + compressed input(C) + plaintext output(N)
streaming decode: model + history(N) + bounded I/O
```

For Lean 10 MiB, `N` is 10,485,760 bytes and the compressed payload `C` is
878,945 bytes, so the removed duplicate plaintext-plus-payload copies account
for about 11.36 MB before allocator effects.  The measured peak reductions are
close to that value.  Exact-length history reservation also removes some
vector-doubling slack/transient copies; that is deliberate allocation-layout
improvement and is disclosed rather than attributed solely to chunked I/O.
CPU/wall differences in the table are mixed and host-load-dominated, so no speed
claim is made.

## Edge, determinism, and test evidence

* Empty container roundtrip passed; compressed size 17 bytes.
* One-byte container roundtrip passed; compressed size 17 bytes.
* A 26-byte small input and a 6,656-byte mixed text/binary input roundtripped.
* Raw empty, one-byte, and small streams roundtripped with explicit lengths.
* Auto-text-prior streaming roundtripped; its test header had byte 8 `0xde`,
  byte 9 `0x07`, and length in bytes 10..15.
* A matching-window raw experiment roundtripped; windowed container use was
  rejected as intended.
* Same-path input/output use was rejected before truncation, and the input file
  remained intact.
* Two independent CLI encodes produced byte-identical canonical Lean 1 MiB
  containers.
* `cargo test --release`: **31/31 pass** (27 library tests plus 4 main/header
  tests).  The streaming tests compare streaming arithmetic output with the
  memory backend, compare fixeddirect streaming payloads with batch output for
  legacy/grand/v5 feature sets including crown2 word-match, and roundtrip the
  experimental windowed raw mode.
* `cargo fmt --all -- --check` passes and `git diff --check` is clean.
* The only compiler warning is the pre-existing unused `WordMatchExpert::mode`
  field inherited from the grand-v4/v5 line.

## Windowed-history experiment

`--match-window N` exists only for explicitly raw streams.  It is rejected for
self-describing containers because windowing changes the model and the canonical
container registry has no interoperable window field.  Raw encode and decode
must use the same `N`.

Windowed history uses a ring, but positions remain absolute causal positions.
Evicted bytes are unavailable rather than replaced with fabricated data, so the
encoder and decoder make the same degraded decisions and roundtrip exactly.
This is a research hook only.  No canonical ratio claim is made for it, and the
windowed mode is not a canonical or self-describing grand-v5 format.

## enwik8-scale measurement decision

No new full enwik8 measurement was run in this mission.  The requirement was to
measure enwik8 only if cheap.  At 100 MiB and the observed heavily contended
grand-v5 Lean throughput of roughly 0.06 MB/s, even one direction is on the
order of half an hour or more; a meaningful baseline/streaming encode/decode
set would cost multiple hours of additional shared-host time.  The host already
had unrelated enwik9/benchmark jobs and load averages around 13.  The Lean 10
MiB structural measurement above was therefore the controlled scale check, and
large-file scaling is inferred only structurally, not claimed as a measured
enwik8 grand-v5 result.

The p46 grand-v2 evidence remains relevant directionally: the benefit of
streaming grows with `N` because the removed duplicate input/output and
compressed-stream copies grow, while mandatory full history remains.  Any future
enwik8/enwik9 measurements should be niced and strictly sequential.

## Remaining limitations

1. Canonical memory remains linear in input length because full causal plaintext
   history is mandatory for bit-exact copy modeling.
2. Decode of a corrupt or malicious container trusts the length header enough
   to use it as a history-capacity hint.  This is a memory-layout hint only;
   hardened untrusted-container validation belongs to the separate PIPC/fuzzing
   line, not this bit-exact streaming port.
3. The batch library APIs necessarily return `Vec<u8>` and cannot themselves be
   the scalable path for very large inputs.  They are retained for compatibility
   and regression oracles.
4. A file-backed or compressed representation of full causal history could in
   principle preserve the bitstream with lower RAM, but it would be a separate
   format-invisible implementation/performance experiment and was deliberately
   not conflated with this streaming I/O port.
