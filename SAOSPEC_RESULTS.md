> **grand-v15 integration note:** this is the p150 branch-local measurement report. Its branch-local byte17-0x40/slot-116 allocation was not retained; grand-v15 centrally assigns byte18 0x10 and mixer lanes 144..151. See `V15INT_RESULTS.md` for integrated measurements.

# SAOSPEC / p150 results

Status: **positive / integrated candidate**.  The strict sleeping sao
fixed-28-record semantic expert captures a large fraction of the NORACLE3 sao
ceiling while remaining byte-identical on the required non-sao neutrality
battery.

## Hypothesis and complementarity boundary

NORACLE3's corrected alignment analysis showed that sao's implementable oracle
mass is not spectral-column noise: RA high-boundary columns 5-7 and the two
proper-motion float32 fields at columns 20-27 dominate the structured gap.
SAOSPEC therefore models those fields semantically:

1. RA/DEC high-boundary bytes are integer carry/boundary positions, not just
   independent byte columns.  When coding column 5, columns 0-4 of the same
   record are already plaintext; when coding column 6, columns 0-5 are known,
   and so on.  Those causal low bytes can propagate borrow/carry into the
   unknown high byte.
2. Proper-motion values are little-endian float32 encodings of a small
   quantized signed-integer family.  Earlier low mantissa bytes strongly
   constrain later low/mid mantissa bytes and the sign/exponent byte.  Vertical
   row-to-row prediction is weak here because adjacent catalog rows have
   independent proper motions.

This is deliberately **not** p133 RECCOL.  RECCOL is a generic fixed-record
same-row bit-history family for any confirmed record length.  SAOSPEC is a
strict fixed-28 sao specialist: it reuses the canonical record detector/ring,
uses byte-valued conditional mass rather than generic independent bit-node
histories, and adds multi-byte integer carry propagation and proper-motion
float field semantics.  Horizontal proper-motion chaining inevitably uses some
of the same information as a generic previous-byte lane; that overlap is
explicitly documented rather than hidden.  SAOSPEC is also distinct from p144
NUMCOL, whose detector/mechanism targets numeric-table exact replication,
small vertical progression, and modular integer carry chains.

## Implemented mechanism

`rustmixer/src/record_experts.rs` adds `SaoSpecCore`, reusing
`RecordDetector`'s causal ring rather than duplicating stride detection.  The
mixer widens from 116 to 124 inputs.  Slots 116..=123 are four evidence pairs:

| lanes | family | target columns | mechanism |
|---|---|---|---|
| 116/117 | BNDREP | RA col5, DEC col14 | vertical-persistence byte residual conditioned on quantized previous same-column motion and current lower-prefix comparison |
| 118/119 | BNDCARRY | RA cols5-7, DEC cols14-15 | vertical linear extrapolation of the complete little-endian RA/DEC bit-pattern integer, corrected by the already decoded current-row lower prefix with exact modular borrow/carry propagation |
| 120/121 | PMLOW | cols20-22 and 24-26 | conditional byte mass for first/low/mid proper-motion bytes; continuation bytes conditioned on the immediately preceding causal byte in the same float32 |
| 122/123 | PMHIGH | cols23 and 27 | conditional byte mass for the proper-motion sign/exponent byte, conditioned on the final low-mantissa byte |

Byte histograms are integer-only and causal.  Counts are stored in units of
16, making the integer Laplace unit an effective 1/16-observation prior for
the near-deterministic quantized-byte maps.  Per-bit zero/one interval masses
are extracted exactly from byte-value cumulative histograms and converted to
the existing scaled/direct evidence-pair form.  Prediction uses are trained
once after the byte is fully revealed.  All eight lanes are zero-initialized;
while asleep or at non-target columns the inputs are exact zero and therefore
neither mix nor train.

## Wake detector

The expert is asleep unless both independent conditions hold causally:

- canonical `RecordDetector` active length is exactly 28; and
- a fixed-28 semantic field signature passes strict ratio tests.

The semantic tests skip row zero and count only already revealed bytes:

- RA/DEC high exponent bytes cols7/15: masked exponent class 0x3f/0x40;
- spectral cols16/17: space, plus, digit, or uppercase ASCII;
- magnitude high byte col19: small (`<=6`);
- proper-motion high bytes cols23/27: zero or small masked exponent classes
  0x30..=0x38.

After at least twelve complete records of evidence, the latch requires 90%
passing in the high-exponent, magnitude, and proper-motion groups and 80% in
the spectral group.  The latch is permanent, but lane activity still requires
the current active record length to remain exactly 28.  On the real sao 1MiB
input it wakes at byte 412.  Final signature counts were high-exponent
74896/74896, spectral 74895/74896, magnitude 37446/37448, and proper-motion
74896/74896.  Active target-byte counts were BNDREP 74868, BNDCARRY 187170,
PMLOW 224609, and PMHIGH 74870.

## Wire integration and registry collision note

Canonical mask 15 is self-described by chained byte17 bit `0x40`; zero is
exact feature-off, and partial `--saospecmask` values are raw-research-only
ablations.  Since canonical grand-v13 already emits byte17, this bit adds no
physical metadata byte.  A tiny default-container smoke test had byte17 0x77
(old canonical 0x37 plus SAOSPEC 0x40), decoded without explicit flags, and
matched the input byte-for-byte.

**Registry collision:** p144 NUMCOL independently allocated the same branch-
local byte17 bit `0x40` on the same p134 base.  SAOSPEC and NUMCOL therefore
cannot be combined without a central registry remap.  This is intentionally
documented here and in `main.rs`; the collision is a branch-integration issue,
not evidence that either implementation is non-self-describing.

## Measurement rows

All rows are raw research payloads on the exact 1,048,576-byte sao input; because canonical byte17 already exists, the canonical bit adds no metadata byte.  Every row below decoded with cmp=0.

| row | compressed bytes | delta vs off | decode cmp |
|---|---:|---:|---:|
| off | 573,825 | +0 | 0 |
| on | 549,689 | -24,136 | 0 |
| bndrep | 563,399 | -10,426 | 0 |
| bndcarry | 563,958 | -9,867 | 0 |
| pmlow | 563,912 | -9,913 | 0 |
| pmhigh | 573,459 | -366 | 0 |

The canonical full-expert row saves **24,136 bytes** (4.21%).  This is 53.2% of NORACLE3's corrected total sao net oracle ceiling (+45,328 B) and 65.1% of the structured non-low/mid ceiling (+37,071 B), although lane/oracle accounting is not a strict partition.  The four solo masks are ablations, not additive marginals: their sum exceeds the all-on saving because BNDREP/BNDCARRY and the proper-motion byte-chain families share some evidence in the mixer.

## Neutrality

First-64KiB raw neutrality battery.  “identical” means the entire feature-off and feature-on compressed payloads are byte-identical, not merely equal-length; every row also decoded cmp=0.  `saospec awake` is parsed specifically from the SAOSPEC report (xray correctly wakes U16RES but not SAOSPEC).

| input | off bytes | on bytes | payload identical | decode cmp | saospec awake |
|---|---:|---:|---:|---:|---|
| enwik64k | 17,913 | 17,913 | True | 0/0 | false |
| lean64k | 10,533 | 10,533 | True | 0/0 | false |
| mozilla64k | 10,843 | 10,843 | True | 0/0 | false |
| nci64k | 2,561 | 2,561 | True | 0/0 | false |
| numeric64k | 7,670 | 7,670 | True | 0/0 | false |
| osdb64k | 21,789 | 21,789 | True | 0/0 | false |
| xray64k | 30,051 | 30,051 | True | 0/0 | false |

Neutrality verdict: PASS.  One nci feature-on encode in the first harness pass was externally SIGTERMed with an empty log/output under heavy host contention; it was rerun unchanged and passed byte-identity plus decode cmp.  No codec defect was indicated.

## Validation

- `cargo fmt` and `git diff --check` clean.
- Full `cargo test --release` passed: 86 library tests and 18 main tests, plus transform binaries.
- Targeted SAOSPEC tests cover a synthetic sao-shaped wake, deterministic batch roundtrip, negative ordinary-text sleeping behavior, and byte17 self-describing parse/validation.
- Tiny default container roundtrip passed; physical byte17 was 0x77 with no extra chained metadata byte.
- The 64KiB `--no-saospec` raw payload is byte-identical to the pre-implementation p134 probe output, sha256 325c67671a3432cfaf7bd9b721426552c1850eb84f5e2eedeb275d1c59f5dc5d.
- Harness/status artifacts are under `/tmp/p150-saospec-work/`; all reported sao rows have encode_rc=0, decode_rc=0, cmp_rc=0.

## Interpretation

The result attacks the exact structured mass identified by NORACLE3 rather
than low/mid mantissa noise.  The remaining oracle mass is not proof of an
easy further gain: RA column5 still has stochastic spacing/acceleration, the
proper-motion sign bit is close to unpredictable, exponent ambiguity is partly
a power-of-two lattice degeneracy, and low/mid mantissa positions are near
random.  The measured savings should therefore be interpreted as a strong
semantic capture, not as exhaustion of the full oracle ceiling.
