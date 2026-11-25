# GRAND_V3 — PPMD-composed canonical codec

Branch: `grand-v3`  
Base: `grand-v2` (`488328d`)  
Integrated research branch: `p30-ppmd` (`1b9d09c`)  
Status: implemented; correctness and headline measurements are recorded below.

Grand-v3 composes the p30 PPMD-flavored high-order escape cascade into the
grand-v2 feature-composition codec.  This was **not** a cherry-pick: p30 was
based on final-merge and wired its cascade into mixer slot 9, which is already
the causal `MATCH_COPY` input in grand-v2.  Grand-v3 therefore re-specifies the
feature in the unified slot/feature namespace rather than copying the p30
format bits.

## 1. Canonical format change

Grand-v3 continues to write version-2/codec-2 self-describing containers with
the grand-v2 16-bit little-endian feature word in header bytes 6..7.

| bit(s) | meaning |
|---|---|
| 0 | zoo32 order-32 quantized sparse expert |
| 1 | causal match substrate and copy experts |
| 2 | align4 experts |
| 3 | align16 experts |
| 4 | bit-node SSE calibration |
| 5..11 | 7-bit p26 text-expert mask |
| 12..13 | confidence-skip code: 0=off, 1=M64, 2=M128 |
| 14 | **PPMD escape-cascade composition** |
| 15 | reserved; must be zero |

The canonical default feature word is `0x5f7f` (bytes `7f 5f`): the grand-v2
default `0x1f7f` plus bit 14.  `--no-ppmd` writes `0x1f7f` again and is
bit-exactly the canonical grand-v2 stream.  `--legacy` remains the exact
version-1/codec-1 final-merge stream (`ppmd=false`).

The p30 experimental stream used final-merge version-1/codec-1 byte6 bit 1.
That experimental namespace is not claimed here: bit 1 already means `MATCH`
in the grand feature word.  Grand-v3 streams are instead self-describing in
the unified feature-word namespace.

## 2. Slot-allocation decision

Grand-v2's live layout is 0..8 memory-diet experts, 9..15 match/external,
16..21 positional/match expansion, and 22..28 text/structure.  Slots 29..31
were reserved exactly zero and slot 15 is the external ABI hook.

The PPMD cascade is assigned to **slot 29**.  Slots 30..31 remain reserved
zero.  This preserves the 32-input mixer and the exact low-slot assignments of
every legacy feature.

Measurements behind the decision, Lean first 1 MiB complete containers:

| placement | bytes | SHA-256 / note |
|---|---:|---|
| slot 29 | **119,137** | `e639d5343803c7576b90736dfa52581f8e7da81c0ad7d293a770941fad8a4750` |
| slot 30 | 119,138 | one byte worse |
| input 32 of a 33-input mixer | 119,138 | bit-identical to slot 30 |

The 33-input experiment produced the same container hash as slot 30
(`83164a3844054bc6ba62ba75e6baa4173c698647702d67b87b8a7e304caf8ca6`), because
both placements isolate the new input in a zero paired lane.  Retired-machine-
instruction differences were below 0.1%, i.e. input expansion is cheap but not
free of format complexity and is simply unnecessary while reserved lanes exist.
Slot 29 was therefore kept: it is the first previously zero slot, needs no
input-count change, leaves two future zero lanes, and measured best by one
byte on Lean.

## 3. PPMD composition semantics

`rustmixer/src/ppmd_expert.rs` is the p30 cascade, mechanically ported to the
grand-v2 causal state.  It is a byte-distribution expert feeding mixer input
29, not a standalone codec.  Per byte it evaluates, highest order first:

```text
order 32  shared sparse table (when zoo32 is enabled)
order 16  shared sparse table
order 12  owned rolling-hash lane
order 10  owned rolling-hash lane
order 8   shared sparse table
order 7   owned exact-key table
order 6   owned exact-key table
order 5   owned exact-key table
order 4   shared sparse table
order 3   shared backoff table
order 2   shared dense rows
order 1   shared backoff rows
order 0   shared zero-order counts
order -1  remaining mass uniform over all 256 symbols
```

At a level with total continuation count `n`, distinct continuation count `d`,
and symbol count `c`, the symbol receives `c/(n + 4d)` of the mass in flight
and `4d/(n + 4d)` escapes downward.  This is method-C zero-frequency escape
with novel-type weight 4.  The cascade is strictly positive and normalized.
There is no exclusion: p30 implemented exclusion and measured it worse inside
a mixer architecture, so that negative result is preserved rather than
repeated here.

Owned order-5/6/7 tables and order-10/12 rolling lanes use 2^19 slots, cap-2
inline continuations, and count31 saturation.  Their count insertions occur
for every byte.  Shared sparse tables continue to obey grand-v2 confidence
skipping; this causal interaction is part of the stream definition.

### Sparse-expert subordination

The cascade does not merely add independent evidence: it reuses the shared
order-4/8/16 count tables and blends them with better zero-frequency escape
math.  Grand-v3 therefore makes a measured format-level subordination decision:
when feature bit 14 is set, the old fixed-alpha direct mixer inputs
`SPARSE4` (slot 4), `SPARSE8` (slot 5), and `SPARSE16` (slot 6) are exactly
zero.  The tables and exact-match metadata remain active because backoff,
exact-match, and the cascade itself use them.  In `--no-ppmd` streams those
three inputs are unchanged grand-v2 inputs.

This is subordination, not deletion of the underlying state.  It does reduce
per-bit interval evaluation work (especially for orders 8 and 16), but it is
not a table-memory reduction.

## 4. Headline compression measurements

All sizes are complete 16-byte-container sizes.  Lean means the canonical
`data/ns_corpus.bin` prefix.  Enwik means the first 1,048,576 bytes of enwik8
(not a decimal megabyte).

| input | grand-v2 / `--no-ppmd` | grand-v3 default | delta | relative |
|---|---:|---:|---:|---:|
| Lean 1 MiB | 122,736 | **118,837** | **−3,899** | **−3.18%** |
| Lean 10 MiB | 945,145 | **893,476** | **−51,669** | **−5.47%** |
| enwik8 1 MiB | 246,023 | **239,840** | **−6,183** | **−2.51%** |

Final container hashes:

```text
Lean 1 MiB   a1795db7cc4b6add009148eaf2240dfefeed864e6b3d2178369a7d56edce2dfd
Lean 10 MiB  765614d9877ae5e3dd475e79057efad057dde64d7c10c55b26ff7800807025a2
enwik8 1MiB  fabc3a0979417e8d64a5fd49cc5fd5b474e32aa7d14fc2a212b236520267994f
```

Composition ladder:

| configuration | Lean 1 MiB | enwik 1 MiB |
|---|---:|---:|
| grand-v2 `--no-ppmd` | 122,736 | 246,023 |
| PPMD slot 29, no subordination | 119,137 | 240,356 |
| + suppress sparse4/8 | 118,913 | 239,964 |
| + suppress sparse4/8/16 (**final**) | **118,837** | **239,840** |

At Lean 10 MiB the same scale check is decisive in the same direction:
unsubordinated PPMD slot 29 is 895,256 bytes, while final sparse4/8/16
subordination is 893,476 bytes, another **−1,780 bytes**.  The accepted row is
therefore positive on Lean at both scales and on enwik.

## 5. Ablation evidence

### Existing grand features under PPMD

Removing existing grand-v2 features still hurts the PPMD composition on Lean
1 MiB; none is redundant:

| removed/changed feature | bytes | delta vs 119,137 pre-subordination |
|---|---:|---:|
| text experts off | 122,091 | +2,954 |
| match substrate off | 121,202 | +2,065 |
| SSE off | 120,481 | +1,344 |
| zoo32 off | 119,464 | +327 |
| align4/16 off | 119,469 | +332 |
| confidence skipping off | 119,766 | +629 |

`--confskip 128` measured slightly smaller than the inherited conservative M64
default (Lean 118,959; enwik 240,145 in the unsubordinated composition), but
grand-v3 deliberately does not retune that orthogonal grand-v2 default in this
PPMD-only integration branch.

### Sparse/direct expert overlap

Sizes are Lean/enwik first 1 MiB.  Positive overlap removal means smaller is
better; the accepted row is bold.

| direct input(s) forced zero in PPMD streams | Lean | enwik | decision |
|---|---:|---:|---|
| sparse4 | 118,999 | 240,070 | positive but dominated by accepted row |
| sparse8 | 119,056 | 240,234 | positive but dominated by accepted row |
| sparse4+8 | 118,913 | 239,964 | positive but dominated by accepted row |
| sparse16 | 119,071 | 240,213 | positive but dominated by accepted row |
| **sparse4+8+16** | **118,837** | **239,840** | **accepted** |
| sparse2 | 119,255 | not pursued | hurts Lean; keep sparse2 |
| sparse32qs | 119,205 | not pursued | hurts Lean; keep sparse32qs |
| all sparse2/4/8/16/32 | 119,067 | 239,779 | tradeoff: worse than accepted row on Lean; reject |
| backoff | 119,105 | 240,230 | tiny isolated gain, but sparse4/8+backoff was 118,971 on Lean (worse than sparse4/8); reject as unstable interaction |
| exact4/8/16 | 119,212 | not pursued | hurts Lean; keep exact experts |

The all-sparse row is a good warning against greedy over-removal: it is 61
bytes better on enwik but 230 bytes worse on Lean than the accepted
sparse4/8/16 row.  Orders 4/8/16 are the direct overlap with the cascade's
shared continuous-order evidence; order-2 dense statistics and the quantized
order-32 expert remain complementary.

### PPMD-owned table ablations

The owned tables are not redundant in the grand composition either:

| cascade ablation, Lean 1 MiB | bytes | delta vs unsubordinated 119,137 |
|---|---:|---:|
| no order-10/12 rolling lanes | 119,725 | +588 |
| no owned order-5/6/7 tables | 120,149 | +1,012 |
| neither owned 5/6/7 nor lanes 10/12 | 120,886 | +1,749 |

The 2^19-slot owned tables cost real memory, but their compression pays for
it in the canonical ratio-first codec.  Confidence-skipping owned PPMD count
insertions as well as shared sparse insertions measured 119,077/240,339
(Lean/enwik), only a tiny unsubordinated-composition gain and worse than the
accepted sparse4/8/16 composition; the simpler always-update rule is kept.

## 6. Speed and memory cost

Measurements were made on the shared swarm machine with `nice` and other
agents active.  Wall time is therefore noisy; user CPU and retired machine
instructions are the more honest cost evidence.  Peak memory is macOS
`/usr/bin/time -l` peak footprint.

Lean 1 MiB:

| codec | encode user s | decode user s | encode instr. | decode instr. | encode peak MiB | decode peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| grand-v2 `--no-ppmd` | 6.06 | 6.18 | 33.1 G | 35.7 G | 99.9 | 99.9 |
| grand-v3 default | 7.73 | 8.17 | 41.9 G | 43.8 G | 139.8 | 139.7 |
| cost | +27.6% | +32.2% | +26.6% | +22.8% | +39.9 MiB | +39.8 MiB |

enwik8 1 MiB:

| codec | encode user s | decode user s | encode instr. | decode instr. | encode peak MiB | decode peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| grand-v2 `--no-ppmd` | 6.79 | 7.47 | 39.5 G | 41.9 G | 110.5 | 110.4 |
| grand-v3 default | 13.49 | 14.28 | 56.5 G | 59.3 G | 159.5 | 159.4 |
| cost | +98.7%* | +91.2%* | +43.0% | +41.5% | +49.0 MiB | +49.0 MiB |

\* User-time inflation on these enwik runs was worsened by severe machine
contention; the retired-instruction ratios are the stable cost measurement.

Lean 10 MiB:

| codec | encode user s | decode user s | encode instr. | decode instr. | encode peak MiB | decode peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| grand-v2 `--no-ppmd` | 75.10 | 77.36 | 340.5 G | 374.0 G | 131.9 | 132.3 |
| grand-v3 default | 113.32 | 128.39 | 451.3 G | 486.8 G | 193.8 | 195.6 |
| cost | +50.9% | +66.0% | +32.5% | +30.2% | +61.9 MiB | +63.3 MiB |

Wall-clock times were much worse than these user-time figures because the
machine was heavily oversubscribed; they are intentionally not treated as
benchmark-grade numbers.

The fixed logical memory of the five owned PPMD tables starts at 39,321,600
bytes before overflow/full-index arenas.  At 10 MiB four of those tables have
promoted to full-index form (reported as 12,058,624 bytes each), so the owned
PPMD structural allocation is about 55.1 MB before arena growth.  That
explains most of the peak-memory increase.  Sparse4/8/16 subordination does
not remove those shared tables, so it is a speed/ratio decision rather than a
memory reduction.  Grand-v3 remains far below cmix-scale memory, but it is
materially heavier and slower than grand-v2; this is the honest price of the
ratio gain.

## 7. Correctness validation

Completed/pending matrix:

| validation | result |
|---|---|
| `cargo test --release` | **PASS, 19/19 tests** |
| empty/one-byte/small edge inputs | **PASS** in `fixed::tests::grand_ppmd_small_roundtrips` |
| Lean 1 MiB grand-v3 separate-process roundtrip `cmp` | **PASS** |
| enwik8 1 MiB grand-v3 separate-process roundtrip `cmp` | **PASS**, final stream hash `fabc3a09...67994f` |
| Lean 10 MiB grand-v3 separate-process roundtrip `cmp` | **PASS**, size/hash 893,476 / `765614d9...025a2` |
| two independent cross-process Lean 1 MiB encodes byte-identical | **PASS**, both SHA-256 `a1795db7...ce2dfd` |
| `--no-ppmd` Lean 1 MiB equals grand-v2 hash `f070fb5a...` | **PASS** |
| `--legacy` final-merge compatibility | **PASS**, Lean 1 MiB size/hash exactly 135,541 / `5013d7db...29b700` and roundtrip `cmp` |
| p19 variant7/variant35 legacy streams decode | **PASS** on 64 KiB deterministic data |
| p21 SSE-only legacy stream decodes | **PASS** on 64 KiB deterministic data |

## 8. Reproduction

```sh
cd rustmixer
cargo build --release
head -c 1048576 ../data/ns_corpus.bin > /tmp/lean1m.bin
./target/release/pipr c /tmp/lean1m.bin /tmp/out.pz
./target/release/pipr d /tmp/out.pz /tmp/restored.bin
cmp /tmp/lean1m.bin /tmp/restored.bin
./target/release/pipr c --no-ppmd /tmp/lean1m.bin /tmp/grandv2.pz
```

## 9. Caveats

* The cascade's fp64 operation order is part of the bitstream, as in the
  inherited codec.  Reproducibility is same-binary/same-compiler semantics;
  encode and decode replay identical operation order.
* Feature interactions are measured, not proved universal.  The sparse4/8/16
  subordination is positive on both primary 1 MiB texts, but the all-sparse
  row shows corpus-dependent tradeoffs nearby.
* This branch intentionally excludes the parallel p35/p37 work.  It is the
  PPMD composition of grand-v2 only.
* The p30 final-merge experimental container namespace is not a supported
  legacy input.  Canonical legacy support means the streams documented by
  grand-v2: final-merge, p19 compatibility variants, p21 SSE, and grand-v2
  feature-word streams.
