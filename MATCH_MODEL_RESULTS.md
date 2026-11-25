# P25 causal match and alignment experts

Branch: `p25-match-model`

This branch attacks the binary-compression weakness identified in the P22
generality study without giving up the Lean-text advantage of the fixed-point
bit-tree mixer.  The default compressor is now a self-describing **PIPR version
2 / codec 2** stream.  `--legacy` still emits the exact version-1/codec-1
bitstream.

## Implementation

All model logic is causal and lives primarily in `rustmixer/src/fixed.rs`;
container/CLI handling is in `rustmixer/src/main.rs`.

### Long-range exact-copy experts

`MatchCopyExpert` (`fixed.rs`) is a bounded 64K-bucket, 4-way set-associative
substrate for exact trailing-context keys.  Three independent causal copy
inputs are mixed:

* order 8 (`MATCH_COPY`, input slot 9),
* order 6 (`MATCH_MID`, slot 21),
* order 4 (`MATCH_SHORT`, slot 18).

For each key the substrate stores up to four prior start positions.  At a byte
boundary it chooses a candidate using only bytes already known to encoder and
decoder.  Causal backward extension is the primary score; repeated-distance
and mod-4-alignment evidence break ties.  Once activated, the expert follows
the source forward one byte at a time.  A byte mismatch ends the copy before
the next byte; no lookahead is used.

The byte-copy hypothesis is converted to bit probabilities through an exact
bit-tree posterior.  Confidence rises with confirmed copy length using a
rational ramp, with lower initial confidence for order 4 than for order 6/8.
While the already revealed prefix agrees with the predicted byte, the posterior
strengthens bit by bit; after the first contradictory prefix bit the expert
sleeps for the rest of that byte instead of emitting stale low bits.

Additional gated inputs (`MATCH_REP`, `MATCH_ALIGN`, `MATCH_FAR`) reuse the
same copy probability but expose independent causal evidence: whether the
distance occurred in earlier successful copies, whether it preserves mod-4
phase, and whether it is longer than 64 KiB.  Because these are separate
logistic inputs, the integer mixer can learn their reliability rather than
using hard-wired parse rules.

### Position- and alignment-aware bit experts

The original order-1 positional experts are keyed by

`(absolute position mod 4 or 16, previous byte, bit-tree node, revealed prefix)`.

Phase-only variants omit the previous byte and capture strong fixed-record /
interleaved-image statistics with far less fragmentation.

The branch also adds hashed order-2 positional experts (`Pos2BitExpert`) for
mod-4 and mod-16 phase.  The full `(phase, byte-2, byte-1, bit-node)` table
would be too large, so the two previous bytes are reduced to 2048 states.  The
retained layout uses the low eleven bits of the 16-bit two-byte context (full
second-previous byte plus low three bits of the immediately previous byte).
This seemingly simple layout benchmarked better than high-bit multiplicative
mixing, nearest-byte-preserving folding, XOR folding, and a 12-bit table.

All positional counts are updated immediately after each bit is revealed, so
encoder and decoder see exactly the same state.  Counts saturate at 31 with a
deterministic both-sides halving rescale.

### Bitstream compatibility

Default non-raw files contain a 16-byte PIPR header:

* legacy: version 1, codec id 1;
* match/alignment model: version 2, codec id 2;
* flag bits record zoo32, match, align4, and align16.

The order-4/6/8 experts are all governed by the match flag; full, phase-only,
and order-2 positional experts for a modulus are governed by that modulus's
alignment flag.  Raw streams still require the user to supply matching flags
and `--length` on decode.

`MIXER_INPUTS` was extended, but all new inputs are exact zero when features
are disabled.  Zero logistic inputs neither affect the dot product nor train
their weights.  This was verified bitwise: Lean 1 MiB encoded with `--legacy`
is still exactly **135,541 bytes**, SHA-256

`5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700`,

identical to the pre-change baseline.

## One-MiB benchmark results

Sizes below include the 16-byte PIPR header or the complete xz container.
`binary4` is the concatenated Mach-O binary corpus used for local executable
testing; the other rows are first-1MiB slices of silesia/Lean inputs.

| input | legacy pipr | final pipr | xz `-9e` | final vs legacy | final vs xz |
|---|---:|---:|---:|---:|---:|
| binary4 1 MiB | 367,171 | **305,884** | 284,012 | -61,287 B / -16.69% | +21,872 B / +7.70% |
| Lean 1 MiB | 135,541 | **128,851** | 155,720 | -6,690 B / -4.94% | **-26,869 B / -17.25%** |
| ooffice first MiB | 512,038 | **466,854** | 481,088 | -45,184 B / -8.82% | **-14,234 B / -2.96%** |
| osdb first MiB | 331,504 | **302,904** | 314,080 | -28,600 B / -8.63% | **-11,176 B / -3.56%** |
| x-ray first MiB | 548,101 | **473,760** | 536,964 | -74,341 B / -13.56% | **-63,204 B / -11.77%** |

Thus Lean does not regress; it improves by another 4.94% relative to the exact
135,541-byte reference.  On the first MiB of all three silesia binary-like
files, the new codec beats xz.  The concatenated Mach-O corpus is improved
sharply but remains behind xz.

## Full-file silesia results

Full input sizes are 6,183,544 B (`ooffice`), 10,085,684 B (`osdb`), and
8,474,240 B (`x-ray`).  All three final outputs were decoded and compared with
`cmp`; every result was `cmp` status 0.

| full file | final pipr | xz `-9e` | final bpb | xz bpb | result |
|---|---:|---:|---:|---:|---|
| ooffice | **2,453,228** | 2,427,232 | 3.17388 | 3.14025 | xz still lower by 25,996 B / 1.07% |
| osdb | **2,783,961** | 2,844,564 | 2.20825 | 2.25632 | **pipr beats xz by 60,603 B / 2.13%** |
| x-ray | **3,935,210** | 4,491,272 | 3.71499 | 4.23993 | **pipr beats xz by 556,062 B / 12.38%** |

For context, the pre-change full-file pipr sizes reported in P22 were
2,778,660 B (`ooffice`), 3,133,629 B (`osdb`), and 4,783,899 B (`x-ray`).
The full-file gains are therefore 325,432 B, 349,668 B, and 848,689 B,
respectively.  The original xz gap on `ooffice` was about 351 KiB; it is now
only about 25.4 KiB.

## Ablation on first MiB

`matchonly` enables all order-4/6/8 copy inputs and disables positional inputs;
`alignonly` disables copy inputs and enables positional inputs.  Bytes saved
are relative to the legacy sizes in the first table.

| input | match-only size | align-only size | both size | match saving | align saving | combined saving |
|---|---:|---:|---:|---:|---:|---:|
| binary4 | 349,169 | 321,936 | **305,884** | 18,002 | 45,235 | 61,287 |
| Lean | 130,308 | 134,022 | **128,851** | 5,233 | 1,519 | 6,690 |
| ooffice | 498,331 | 477,488 | **466,854** | 13,707 | 34,550 | 45,184 |
| osdb | 320,465 | 312,345 | **302,904** | 11,039 | 19,159 | 28,600 |
| x-ray | 529,775 | 477,581 | **473,760** | 18,326 | 70,520 | 74,341 |

The positional experts supply most of the x-ray/ooffice gain, while the copy
inputs are especially important for Lean and executable/database copies.  The
combined model is consistently better than either alone, showing that the two
mechanisms are complementary rather than merely redundant.

## Verification

* `cargo test --release`: 8/8 tests passed.
* Full-file decode verification: `cmp` status 0 for `ooffice`, `osdb`, and
  `x-ray`.
* Final 1MiB default roundtrips: `cmp` status 0 for binary4, Lean, ooffice,
  osdb, and x-ray.
* Representative match-only and align-only streams roundtripped exactly.
* Two independent encoder processes on the same ooffice first-MiB input
  produced identical SHA-256
  `be3f71fa63f167f7e1c8ca6eecec970b900bbc00846f11938f511553521ee4e9`.
* Smoke roundtrips: empty input -> 17 B container; 64 KiB random input ->
  65,756 B container; 3,400 B repetitive input -> 65 B container.
* Legacy codec output remains bit-identical as described above.

## Cost and remaining gaps

The model is deliberately memory-heavy.  The three match substrates contribute
about 37.95 MiB of logical table memory and the positional/order-2 tables about
23.52 MiB, in addition to the original memory-diet tables.  Full-file encode
speed in this unoptimized implementation is approximately 0.18-0.19 MB/s.

The remaining gaps are now small on silesia executables/databases but not zero:
full-file `ooffice` is still 1.07% behind xz, and the concatenated Mach-O
first-MiB corpus is 7.70% behind xz.  Likely next steps are explicit repeat-
distance modeling, better candidate selection using continuation statistics,
and position-aware copy-confidence interactions.  Those should be investigated
without disturbing the now-verified legacy bitstream or regressing Lean.
