# PARCIMPL: PIPRPARC v1 parallel chunk container

This branch implements the `PIPRPARC` version-1 parallel independent-chunk
container specified by p131-chunkspec.  The implementation is intentionally a
wire-visible operating-point layer around the canonical pipr codec: ordinary
`pipr c`/`pipr d` behavior and canonical grand-v12 bytes are unchanged, while
`pipr c --parallel` emits the distinct PIPRPARC outer format.

## Base, spec, and provenance

* Implementation base: p101-grandv12 commit `e1742ff`.
* Normative format source: p131-chunkspec `CHUNKSPEC_RESULTS.md`, commit
  `c9ea185` on branch `p131-chunkspec`.
* The p131 spec narrative says it was written on a grand-v13 base
  (`f3b8d81`), but p131 was not yet signed when this implementation branched.
  This branch therefore implements the specified self-contained container on
  top of signed grand-v12.  The nested model metadata is grand-v12-shaped
  (`M=17` for compressed models); this is expected metadata, not a malformed
  short header.
* Implementation commits: `4da7710` plus focused follow-up commits
  `85aa241`, `8fb16d0`, and `00baf48` (test and documentation only).
* No new Cargo dependency was added.  Threading uses `std::thread`; candidate
  spooling and atomic output handoff use ordinary filesystem objects.

## Implemented wire semantics

The outer container implements the p131 fixed layout:

* magic `PIPRPARC`, version `0x01`, flags and context-mode zero;
* big-endian outer integers;
* fixed global header plus exact nested canonical model metadata;
* front chunk table of 24-byte records in chunk-index order;
* table CRC32C (reflected Castagnoli, `"123456789" -> 0xe3069283`);
* payload bytes in chunk-index order, then exactly `PIPREND1` and no trailing
  bytes.

Per-chunk representations are `RAW`, `STORE`, chunk-local `E8E9`, and
chunk-local `PP41_IDENT512`.  Chunks are independent cold starts.  E8E9 and
PP41 never use cross-chunk history.  STORE is a strict fallback and never wins
a tie.  Deterministic candidate selection is implemented for all three
policies (`raw-store`, `filtered`, `exhaustive`) with the specified tie order.

The empty-container layout was checked byte-for-byte: for the grand-v12
length-zero nested metadata (`M=17`), `header_len=57`, the end marker starts
at byte 57, and the total file is exactly 65 bytes.

## Encode architecture

Parallel encode reads the input once, plans deterministic fixed/balanced/
throughput chunk layouts, and dispatches complete chunks to independent
workers.  Each worker:

1. constructs the exact length-zero canonical nested model metadata;
2. evaluates the selected per-chunk candidates independently;
3. applies strict tie-aware deterministic candidate selection;
4. verifies the selected inverse in memory before accepting it;
5. spools only the winning compressed payload to a unique temporary file; and
6. returns exact chunk metadata to the coordinator.

The coordinator computes the front table and table CRC, assembles the payload
region in chunk-index order, appends the end marker, validates the exact
container length and per-payload offsets, and only then renames the complete
temporary output over the requested destination.  Losing candidates and
winning spools are unlinked on success and error paths.

Worker count is capped by the request, physical cores, chunk count, explicit
parallel memory budget, and per-worker memory estimate.  The default memory
estimate is conservative (250 MiB per worker); operators can override it with
`--parallel-memory-mib`, `--worker-memory-mib`, and `--parallel-reserve-mib`.
The conservative probe is deliberate on shared machines but means memory-only
caps can serialize an otherwise parallel request unless a budget is supplied.

## Decode architecture and random access

Decode detects `PIPRPARC` by magic.  It first parses and validates the complete
outer structure: model metadata, chunk table, table CRC, ordering, bounds,
overflow, end marker, and trailing length.  Sequential decode remains the
default; `--parallel`/`--threads` enables independent worker decode.

For each chunk, decode verifies the compressed CRC before invoking the codec,
feeds exactly the bounded compressed slice to the arithmetic decoder, requires
exactly the table's uncompressed length, applies the selected chunk-local
inverse, and verifies plaintext CRC before the output is persisted.  Canonical
EOF-zero padding is tolerated: the codec is not required to consume every byte
of the compressed slice.  Parallel workers write at exact table-derived output
offsets.  A decode failure discards the temporary output.

`pipr d --extract-chunk N` uses only the front table to locate and decode the
requested chunk without decoding other chunks.  This provides true
per-chunk random access at container granularity.

## Correctness validation

The Rust test suite covers, at minimum:

* CRC32C reference vector;
* strict global-header, metadata, table, offset, table-CRC, end-marker,
  truncation, trailing-byte, length, and checksum rejection;
* empty-container exact wire layout;
* fixed and adaptive multichunk round trips;
* single-chunk random-access extraction;
* STORE fallback, RAW, E8E9, and PP41 representations;
* RAW/E8E9/PP41 chunk payload bit-exact agreement with the canonical
  cold-start codec on identical bytes;
* malformed PP41 inverse rejection;
* deterministic exhaustive-policy tie behavior including PP41 identity
  deduplication;
* worker-order wire determinism for identical inputs and layouts;
* nonzero nested arithmetic length, trailing nested registry bytes, nested
  transform selection, truncation, and registry validation rejection;
* CLI/model-header integration and canonical output preservation.

Final validation on the completed branch: `cargo fmt --check` passed and
`cargo test --release` passed with 79 library tests plus 16 CLI/main tests
(95 total, zero failures).  The measurement harness independently reproduced
the canonical lean1m anchor exactly and every PIPRPARC decode row compared
cmp-exactly with its original input.  Final default-mode encodes also exactly
reproduced lean1m 111,512 bytes sha256
`de753c7f7ce6c035c4cec670fc2d5d176584b342b8eca965ba97df0d5a0fd265` and
enwik1m 228,209 bytes sha256
`7437c470b6c0d5d9344f58f3ea891a34788c7a257ff0c4ca606b4ab3be9b1939`.  An early manual nested-metadata mutation
probe during development wrote to the wrong offset and printed `BAD_ACCEPT`;
it was superseded by exact unit coverage at `main.rs` lines 3198-3250, which
mutates the actual length/registry bytes and rejects nonzero nested length,
truncation/trailing bytes, nested PP41, nested E8E9, and nested STORE.

## Measurement method

Measurements were run by `/tmp/p138-parcimpl-work/measure_parc.py`, a
resumable self-driving harness using an interprocess lock and JSON-lines
journal.  Every completed phase is accepted only when a terminal `DONE`
journal record exists; partial output files are never promoted.  Heavy codec
commands are run sequentially and with `nice -n 19`.  Decode phases compare
the complete output with `cmp`.

The measurements intentionally use a raw-store-matched canonical baseline
(`pipr c --no-preproc`) because the measured PARC configurations use the
`raw-store` candidate policy.  This isolates chunk cold-start cost and outer
container overhead from whole-file transform-candidate gains.  Canonical
default output remains separately anchored on lean1m.  The core matrix uses
fixed 1/2/4 MiB chunks with four requested workers and an explicit
1536/384 MiB parallel-memory/worker-memory budget so the memory controller is
not the experimental variable.

The 10 MiB core matrix is supplemented by a bounded worker sweep on lean1m
split into exactly four 256 KiB chunks.  This fixed layout gives clean 1-, 2-,
and 4-worker wave scaling without multiplying the hours-long 10 MiB matrix by
another factor of three.  The harness was restarted once before the enwik10m
canonical encode in order to install this bounded supplemental plan; no
partial killed output was accepted or journaled as done, and the restart
skipped only phases whose terminal DONE records and output hashes already
existed.

Measurement inputs:

| label | bytes | sha256 | source |
|---|---:|---|---|
| lean1m anchor input | 1,048,576 | `f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6` | `/tmp/p30-lean1m.bin` |
| lean10m | 10,485,760 | `a3c2fa2987f06c0d9ddad33c574affe24e2a9c76ed1aaba24f767b542552c40f` | `/tmp/p30-lean10m.bin` |
| enwik10m | 10,000,000 | `5985c81c39d927ae0e169625790ca4d9e7d1531270c8b09ad73176a375bb3d97` | `/tmp/p22-gen/genbench/corpus/enwik8-10mb.bin` |

The host was heavily oversubscribed by unrelated missions.  Wall-clock times
are therefore not clean machine benchmarks.  User CPU, instruction counts, and
peak RSS are the more stable evidence; measured contention snapshots are in
`contention.log` and copied artifacts.

## Results

## Anchor

lean1m canonical encode: 111512 B sha256 `de753c7f7ce6c035c4cec670fc2d5d176584b342b8eca965ba97df0d5a0fd265`; expected match=True wall=59.96s user=31.67s rss=146.0MiB

## Encode core matrix

| input | chunk MiB | workers | canonical wall s | PARC wall s | wall speedup | canonical user s | PARC user s | instr ratio | canonical RSS MiB | PARC RSS MiB | payload inflation B | inflation % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lean10m | 1 | 4 | 480.34 | 106.41 | 4.51 | 317.42 | 264.41 | 0.9561 | 187.5 | 747.4 | 199590 | 23.892 |
| lean10m | 2 | 4 | 480.34 | 150.42 | 3.19 | 317.42 | 285.77 | 1.0048 | 187.5 | 641.8 | 125498 | 15.022 |
| lean10m | 4 | 4 | 480.34 | 174.72 | 2.75 | 317.42 | 298.16 | 1.0042 | 187.5 | 484.5 | 59821 | 7.161 |
| enwik10m | 1 | 4 | 443.75 | 153.83 | 2.88 | 353.99 | 336.13 | 1.0495 | 199.9 | 782.0 | 218262 | 10.501 |
| enwik10m | 2 | 4 | 443.75 | 143.63 | 3.09 | 353.99 | 345.03 | 1.0355 | 199.9 | 769.3 | 128296 | 6.172 |
| enwik10m | 4 | 4 | 443.75 | 155.46 | 2.85 | 353.99 | 336.07 | 1.0127 | 199.9 | 540.5 | 70670 | 3.400 |

## Decode core matrix

| input | chunk MiB | workers | canonical wall s | PARC wall s | wall speedup | canonical user s | PARC user s | instr ratio | canonical RSS MiB | PARC RSS MiB | payload inflation B | inflation % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lean10m | 1 | 4 | 343.89 | 105.45 | 3.26 | 301.39 | 264.14 | 0.9677 | 187.4 | 669.1 | 199590 | 23.892 |
| lean10m | 2 | 4 | 343.89 | 151.82 | 2.27 | 301.39 | 286.33 | 1.0165 | 187.4 | 675.4 | 125498 | 15.022 |
| lean10m | 4 | 4 | 343.89 | 167.96 | 2.05 | 301.39 | 298.41 | 1.0156 | 187.4 | 482.1 | 59821 | 7.161 |
| enwik10m | 1 | 4 | 453.38 | 128.49 | 3.53 | 363.67 | 334.74 | 1.0487 | 199.4 | 765.2 | 218262 | 10.501 |
| enwik10m | 2 | 4 | 453.38 | 150.08 | 3.02 | 363.67 | 344.97 | 1.0391 | 199.4 | 770.7 | 128296 | 6.172 |
| enwik10m | 4 | 4 | 453.38 | 152.03 | 2.98 | 363.67 | 335.48 | 1.0166 | 199.4 | 542.6 | 70670 | 3.400 |

## Worker scaling, lean1m with four 256 KiB chunks

| input | phase | workers | wall s | user s | instructions | RSS MiB | cmp |
|---|---:|---:|---:|---:|---:|---:|---|
| lean1m | encode | 1 | 21.57 | 21.11 | 140037452536 | 197.1 |  |
| lean1m | encode | 2 | 11.70 | 22.14 | 140263310034 | 315.6 |  |
| lean1m | encode | 4 | 8.46 | 24.24 | 140851558255 | 561.3 |  |
| lean1m | decode | 1 | 21.75 | 21.26 | 140984217913 | 225.0 | True |
| lean1m | decode | 2 | 11.77 | 22.25 | 141201676378 | 365.0 | True |
| lean1m | decode | 4 | 7.29 | 23.96 | 141545316083 | 561.3 | True |

### Container sizes and exact inflation

| input | chunk MiB | chunks | canonical container B | PARC container B | container inflation B | container inflation % | payload inflation B | payload inflation % | structural outer bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lean10m | 1 | 10 | 835,418 | 1,035,296 | 199,878 | 23.926 | 199,590 | 23.892 | 305 |
| lean10m | 2 | 5 | 835,418 | 961,084 | 125,666 | 15.042 | 125,498 | 15.022 | 185 |
| lean10m | 4 | 3 | 835,418 | 895,359 | 59,941 | 7.175 | 59,821 | 7.161 | 137 |
| enwik10m | 1 | 10 | 2,078,573 | 2,297,123 | 218,550 | 10.514 | 218,262 | 10.501 | 305 |
| enwik10m | 2 | 5 | 2,078,573 | 2,207,037 | 128,464 | 6.180 | 128,296 | 6.172 | 185 |
| enwik10m | 4 | 3 | 2,078,573 | 2,149,363 | 70,790 | 3.406 | 70,670 | 3.400 | 137 |

All decode rows in the core matrix are `cmp`-exact.  The worker-scaling
outputs are byte-identical across 1, 2, and 4 workers: 129,550 bytes, sha256
`16602efc8f239f69a79fa7c633782edbc34b798664f2125c8c804c6b1d772a9f`.  This is
wire-level evidence that worker scheduling does not change the format.


## Interpretation

The central trade is explicit: smaller independent chunks expose more parallel
work but pay more cold-start modeling cost.  The exact measured inflation
values are in the result tables.  Outer container overhead itself is tiny and
exactly structural (for example 305 bytes for ten chunks: 36-byte fixed header,
17-byte nested model metadata, 240 bytes of chunk table, 4-byte table CRC, and
8-byte end marker).  Almost all of the size increase is per-chunk cold-start
payload inflation, not table or checksum overhead.

Fixed-size chunking also has wave quantization.  On 10 MiB-class input with
four workers, ten 1 MiB chunks schedule as waves of 4+4+2; five 2 MiB chunks
schedule as 4+1, leaving a full 2 MiB single-worker tail; three 4 MiB-or-
remainder chunks avoid that second wave but make the largest single chunk the
wall-clock floor.  Consequently wall speedup is not expected to be linear in
worker count or monotonic in chunk count.  The balanced adaptive default exists
to reduce this tail effect; the measurements intentionally use fixed chunking
because the mission asked for exact 1/2/4 MiB operating points.

Peak RSS scales with active independent codec instances.  The four-worker
1 MiB lean10m point used several hundred MiB more than the canonical serial
codec.  This is the explicit memory-for-speed operating point; the worker and
memory caps are therefore part of the format implementation rather than an
incidental CLI convenience.

Wall-clock speedups on this host must be read with the contention log.  The
canonical lean10m encode ran while one-minute load averages were declining
from roughly 50 toward the high teens, while the first PARC measurements ran
mostly in the mid-teens to mid-20s.  User CPU and instructions are therefore
more reliable for cost, while wall times demonstrate operational behavior on a
loaded shared machine rather than a clean benchmark bound.

Numerically, the best measured wall-clock operating points are not the
smallest-chunk points in every phase.  On lean10m encode, 1 MiB chunks gave
the largest measured speedup (4.51x) but cost 23.892% payload inflation;
4 MiB chunks reduced inflation to 7.161% but speedup fell to 2.75x.  On
enwik10m, the three fixed-chunk wall times cluster around 144-156 seconds
encode and 128-152 seconds decode, while inflation falls cleanly from 10.501%
to 3.400%.  Thus the useful operating-point choice is primarily ratio versus
parallel slack/wave shape, not merely “more chunks are faster.”

The bounded worker sweep shows real scheduler scaling: encode wall time moved
21.57 -> 11.70 -> 8.46 seconds for 1/2/4 workers, and decode wall time moved
21.75 -> 11.77 -> 7.29 seconds.  User CPU rose modestly (21.11 -> 24.24
seconds encode) and instructions rose less than 1%, while RSS rose from about
197/225 MiB to 561 MiB.  The 4-worker point does not reach ideal 4x because
there are only four chunks, codec startup/memory behavior is duplicated, and
the machine is shared; nevertheless the scaling direction and end-to-end cmp
correctness are unambiguous.

The instruction ratios in the 10 MiB matrix are close to unity for the 2/4
MiB chunk rows (approximately 1.003-1.040), showing that parallel independence
does not multiply total model work.  Some 1 MiB lean rows are below 1.0 while
enwik rows are above 1.0; treat small differences as workload/cache/counter
behavior on this shared machine, not as a proof that chunking reduces
fundamental arithmetic work.  The reliable cost result is that user CPU is
roughly flat while wall time falls substantially and memory rises.

Payload inflation is significant and must not be hidden: as much as +23.892%
on lean10m at 1 MiB chunks and +10.501% on enwik10m at 1 MiB chunks.  This is
consistent with the prior PARFORMAT cold-start evidence and is the price of
independent random-access parallel chunks.  PIPRPARC is therefore a positive
speed/random-access operating point, not a ratio improvement.


## API and CLI surface

The library exposes `rustmixer::chunked` with typed encode/decode/extraction
entry points, strict error enums, deterministic chunk-layout construction, and
candidate-policy controls.  The CLI surface is:

```text
pipr c --parallel [N] [--chunk-policy fixed|balanced|throughput]
       [--chunk-size N[KiB|MiB|GiB]]
       [--candidate-policy raw-store|filtered|exhaustive]
       [--parallel-memory-mib N] [--worker-memory-mib N]
       [--parallel-reserve-mib N] input output

pipr d [--parallel [N]] [--extract-chunk N] input output
```

PIPRPARC remains strictly opt-in for encode and self-describing for decode.
Canonical non-PARC input combined with `--extract-chunk` is rejected.

## Known limitations and caveats

* Cold-start chunking has a real ratio cost.  This is a format operating
  point, not an implementation defect.
* Wall-clock speedup is machine- and contention-dependent.  The measurement
  host had high load and large wired memory during the run.
* The adaptive worker controller is conservative under memory pressure and may
  use fewer workers than requested unless explicit memory controls are set.
* Random access is at whole-chunk granularity; extracting one byte still
  requires arithmetic-decoding that byte's containing chunk.
* PIPRPARC is independent of canonical single-stream output and is not meant
  to replace the canonical format.

## Reproduction

The measurement driver and analyzer are copied into
`artifacts/p138-parcimpl/` together with the JSON journal, contention log, and
final generated analysis.  The raw large inputs and compressed outputs remain
in `/tmp/p138-parcimpl-work/measurements` on the measurement machine.

## Verdict

**PASS as an implementation and operating-point measurement, with an
explicit ratio cost.**

PIPRPARC v1 is implemented completely enough for the mission: strict wire
validation, independent cold-start chunks, deterministic candidate policies,
parallel encode/decode, front-table random access, memory/worker caps,
atomic/temp-file output discipline, canonical-output preservation, and broad
roundtrip/corruption tests are present.  Measured end-to-end decode output is
cmp-exact on every completed matrix row.  Worker-order outputs are bit-exact.
The canonical lean1m anchor remains exactly 111,512 bytes with sha256
`de753c7f7ce6c035c4cec670fc2d5d176584b342b8eca965ba97df0d5a0fd265`.

The implementation should be used when wall-clock parallelism or chunk random
access is worth a substantial compressed-size increase and several hundred
MiB of additional resident memory.  It should not be represented as a
compression-ratio win.

