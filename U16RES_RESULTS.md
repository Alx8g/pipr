# U16RES / p134 results

Status: positive at the xray 1 MiB frontier; integrated stream decode verified byte-exact.

## Hypothesis

NORACLE2 hypothesis H3 is that xray-class binary data is dense little-endian
u16 sample data.  A byte-oriented compressor can see the stable high-byte
stride-2 sequence, but byte-wise residual maps cannot represent the carry and
joint low/high structure of a 16-bit sample.  U16RES tests that hypothesis as
*supplemental mixer evidence*, not as a replacement residual coder.  This
distinction is important: the direct adaptive residual-only negative control
remains worse than pipr's xray total.

## Implemented mechanism

`rustmixer/src/u16res_experts.rs` implements a sleeping eight-lane family at
final-mixer lanes 108..=115:

- LIN low byte, scaled evidence pair: lanes 108/109;
- LIN high byte, scaled evidence pair: lanes 110/111;
- REP low byte, scaled evidence pair: lanes 112/113;
- REP high byte, scaled evidence pair: lanes 114/115.

LIN is exact integer horizontal extrapolation `2*s1 - s2`; REP is exact sample
persistence `s1`.  Samples are assembled causally in stream order.  At a high
byte position the current low byte has already been decoded and is used in the
target-byte residual mass calculation; the actual current high byte is never
used.

Low-byte lanes use circular modulo-256 low-residual histograms.  High-byte
lanes use signed full-sample residual histograms with exact one-unit resolution
for residuals `-512..=511`.  Out-of-range residuals are not inserted into the
high-byte histograms.  This avoids the uniform noise floor created by broad
outlier bins and avoids the `r +/- 256` aliasing of byte-wise circular residual
maps.

The low-byte residual context is quantized sign+magnitude of the previous
sample delta crossed with a 40-class previous-sample high byte.  The high-byte
residual context is the coarser quantized delta only; offline adaptive residual
measurements showed that richer high-byte keys fragmented the small sample
count.  Low/high byte roles are separate mixer lanes, replacing the shared
byte-position error gate that caused noisy u16 low bytes to hide high-byte
evidence in the older numeric predictor family.

All eight lanes are zero-initialized in the integer mixer and contribute exact
zeros while asleep.  Since the input-driven mixer training delta is zero for an
exact-zero input, asleep lanes neither mix nor train.

## Wake detector

The detector is a causal integer stride/phase test, not a predictor-error
test.  It separately counts byte equality at distance two and distance one for
even and odd absolute byte positions.  After each parity has at least 256
observations, one parity may latch as the u16 high-byte phase only if all of
the following hold:

- lag-2 equality at that parity is at least 0.35;
- lag-2 parity contrast is at least 0.25;
- lag-2 versus lag-1 contrast at that parity is at least 0.20.

This is deliberately stronger than absolute lag-2 equality: mozilla has high
byte repetition in both phases but no meaningful phase contrast, while xray's
high-byte phase is decisive.  The latch and inferred phase are functions only
of already decoded bytes and are therefore identical on encode and decode.

Full-input detector scan:

| input | wake position | high phase | final even lag2 | final odd lag2 | verdict |
|---|---:|---:|---:|---:|---|
| xray | 513 | 1 | 0.019678 | 0.926056 | u16 signature |
| lean1m | none | n/a | 0.086971 | 0.086226 | no wake |
| enwik1m | none | n/a | 0.036898 | 0.037355 | no wake |
| osdb | none | n/a | 0.085449 | 0.113831 | no wake |
| mozilla | none | n/a | 0.135344 | 0.142205 | no wake |
| nci | none | n/a | 0.283080 | 0.287947 | no wake |

## Feature/wire integration

`FixedFeatureOptions::u16res` gates construction of the expert.  CLI flags
`--u16res` and `--no-u16res` are implemented.  Canonical chained byte17 bit
`0x20` denotes U16RES; bit `0x40` remains reserved zero and byte18 escape
`0x80` remains rejected.  U16RES has no partial/ablation masks in the container.
Raw research streams require matching explicit flags as before.

Because grand-v13 already emits chained byte17 for its canonical passengers,
setting the U16RES bit does not add a physical metadata byte to canonical
containers.  Raw payload deltas below are therefore the canonical size deltas.

## Correctness measurements

Targeted tests passed:

- signed residual-bin boundaries;
- MSB-first residual bit-window extraction;
- synthetic u16 detector wake and phase selection;
- flat zero data non-wake despite perfect lag-2 equality;
- u16res batch encode/decode roundtrip and encode determinism;
- byte17 U16RES self-describing registry roundtrip.

xray64k command-line decode verification passed with byte-identical output for
both feature-on and feature-off raw streams.

Feature-off control: the new binary with `--no-u16res` produced a raw xray64k
payload bit-identical to the pre-U16RES grand-v13 anchor (`cmp` exit 0).  This
validates the widened zero-input mixer layout and exact feature-off semantics.

## Compression measurements

All rows are raw arithmetic payloads, preprocessing bypassed by raw mode.  The
comparison base is exact grand-v13 canonical composition; the experimental row
differs only in U16RES.

| input | grand-v13 base | +U16RES | delta | relative |
|---|---:|---:|---:|---:|
| xray 16 KiB | 8,133 B | 7,993 B | -140 B | -1.72% |
| xray 64 KiB | 30,963 B | 30,051 B | **-912 B** | **-2.95%** |
| xray 1 MiB | 444,198 B | 434,899 B | **-9,299 B** | **-2.09%** |

xray64k reports:

- base: `compressed=30963 payload=30963 bpb=3.779663`;
- U16RES: `compressed=30051 payload=30051 bpb=3.668335`;
- U16RES detector: `awake=true highphase=1 bytes=65536 active=65022 low=32511 high=32511 trained=32511`.

xray1m reports:

- base: `compressed=444198 payload=444198 bpb=3.388962`;
- U16RES: `compressed=434899 payload=434899 bpb=3.318016`;
- bit-rate improvement: 0.070946 bits/input-byte;
- U16RES detector: `awake=true highphase=1 bytes=1048576 active=1048062 low=524031 high=524031 trained=524031`.

The 9,299-byte gain is about 31% of NORACLE2's frontier-verified +29.9 KB
xray oracle ceiling and comfortably exceeds the thousands-of-bytes kill gate.
The smaller relative gain at 1 MiB than at 64 KiB is expected because the rest
of pipr also adapts better with scale; the U16RES gain nevertheless remains
large and positive at the frontier.

## Text neutrality

64 KiB feature-on and feature-off outputs are byte-identical, not merely equal
in length:

| input | base payload | +U16RES payload | cmp | detector |
|---|---:|---:|---|---|
| lean64k | 10,533 B | 10,533 B | identical | `awake=false active=0` |
| enwik64k | 17,913 B | 17,913 B | identical | `awake=false active=0` |

The full-input detector scan above additionally shows no wake anywhere in the
1 MiB lean/enwik probes or in osdb/mozilla/nci.

## Non-u16 binary cross-checks

16 KiB codec cross-checks are also byte-identical feature-on versus feature-off
and report `active=0`:

| input | payload each way | cmp | detector |
|---|---:|---|---|
| osdb16k | 8,074 B | identical | `awake=false active=0` |
| mozilla16k | 3,550 B | identical | `awake=false active=0` |
| nci16k | 1,002 B | identical | `awake=false active=0` |

mozilla is the important negative control for high absolute byte repetition:
its lag-2 equality is high in both phases, so the phase-contrast detector does
not wake.  nci has stronger stride structure but no sufficient u16 parity
contrast and likewise remains asleep.

## Interpretation

The integrated result is positive and materially larger than a small
context/mixer artifact: 9,299 bytes at xray1m, about 2.09% of the compressed
payload.  The sign and scale support the central H3 design decision: use
sample-domain carry-aware evidence as supplemental mixer inputs rather than
attempting to replace the codec with a standalone linear residual coder.  The
standalone residual negative control therefore does not contradict the positive
result; the measured value comes from interaction with pipr's incumbent match,
order, numeric, and copy evidence.

The full release test suite passes: 84 library tests plus 17 main/registry
tests, including U16RES roundtrip/determinism and byte17 registry tests.  The
xray64k feature-on and feature-off streams both decode byte-identically.  The
frontier xray1m U16RES stream also decodes byte-identically (`cmp` exit 0;
1,048,576 plaintext bytes from the 434,899-byte payload).

Verdict: **positive / integrate**.  U16RES passes the xray size gate with a
9,299-byte frontier gain and strict bitwise sleep neutrality on text and the
tested non-u16 binary controls.
