# DMC copy-conflict gate (p87)

Branch: `p87-dmcgate`  
Base: `p80-speedmerge` / canonical grand-v10

## Result summary

The p83 offline counterfactual was implemented as an opt-in, self-describing codec feature using only decoder-visible causal state.  The final wire representation uses the reserved byte10 chained-extension escape plus one extension byte; that one-byte container overhead is included in every final size below.

**Kill gate: PASS.**  The gate is positive at both required lean scales:

```text
lean1m:   112,578 -> 112,528 B   -50 B (-0.0444%)
lean10m:  836,242 -> 835,881 B  -361 B (-0.0432%)
```

The scaling percentage is essentially flat (0.0444% at 1 MiB, 0.0432% at 10 MiB), so this is not a small-file-only effect.

Most importantly, the real online implementation exactly reproduces the p83 counterfactual at ideal-cost level on lean1m:

```text
ungated canonical v10 ideal cost:  900,490.538 bits
gated canonical v10 ideal cost:    900,090.342 bits
ideal improvement:                     400.196 bits
p83 counterfactual prediction:         400.195 bits
ideal realization ratio:               1.000002x

ideal improvement in bytes:             50.0245 B
final measured container improvement:      50 B
container realization of ideal gain:     99.95%
```

The gate fires on exactly **203,341 lean1m bits**, the same count as the p83 counterfactual.  The copy-regime decomposition also matches exactly: copycorrect improves by **1,814.559 bits** relative to ungated DMC, while **1,443.557 bits** of the copywrong gain is given up.  The retained copywrong gain is **3,988.307 / 5,431.864 = 73.4%**, as predicted.  Gated copycorrect is **645.730 bits better than the no-DMC reference**, again exactly the p83 value.

There is therefore no material offline/online realization gap on the primary measurement.  The tiny 0.001-bit ideal-cost difference and the integer-byte container rounding are noise at this precision, not a mechanism mismatch.

## Exact mechanism implemented

The implementation follows `bench/interfere_analyze.py` on `p83-interfere`, including bit-level granularity.

Immediately before encoding or decoding each bit, after all causal copy/DMC state for that bit has been computed but before the mixer prediction is made, the gate evaluates:

1. causal copy confidence at least `3584/4096`;
2. copy candidate agreement at least `3072/4096`;
3. the instantaneous unweighted sum of the three canonical DMC mixer inputs conflicts in sign with the copy direction.

The DMC lanes are the canonical slots:

```text
48 = DMC clone threshold 32
49 = DMC clone threshold 128
50 = DMC clone threshold 512
```

Positive stretched mixer evidence supports bit 1.  A zero DMC lane sum is not a conflict.  Copy direction is `copy_p1 > 0.5`.  Copy confidence is computed in the analyzer's quantized form:

```text
copy_q12  = round(copy_p1 * 4096)
conf_q12  = min(2 * abs(copy_q12 - 2048), 4096)
```

When all three conditions hold, the three DMC mixer inputs are replaced by exact zeros **for that bit only**.  This is not a byte-level latch and does not reset or disable the DMC graphs.

The DMC graphs still observe the revealed bit and adapt their graph statistics normally.  Because the mixer input snapshot for that bit contains zeros in the DMC slots, those slots also contribute no mixer-weight training delta on that bit.  Both consequences are the exact online counterpart of the counterfactual measurement.

All predicate inputs are decoder-visible causal state.  No lookahead, file-position oracle, plaintext-correctness oracle, input bytes ahead of the current bit, or encoder-only information is used.

## Codec and chained-registry integration

The feature is controlled by:

```text
--dmcgate     enable the causal DMC/copy-conflict gate
--no-dmcgate  disable it (default)
```

It is deliberately default-off in this branch.  Feature-off canonical streams are unchanged bit-for-bit.

Wire representation:

```text
byte10 0x80       chained-extension escape
byte16 bit 0x02   causal DMC/copy-conflict gate (first chained byte)
```

The first chained byte physically follows the fixed 16-byte base header and precedes the arithmetic payload.  Chained bit `0x01` is reserved for the independently developed p82 substitution-shadow line; it is intentionally not claimed by p87.  In a future integration branch containing both passengers, the bits can coexist as chained byte `0x03` with no additional extension bytes.  Chained bit `0x80` remains the further-chain marker and is rejected by this implementation.

This preserves the repository's registry discipline: byte10 `0x80` remains an escape rather than being permanently consumed as a single-feature bit, and unknown chained bits fail loudly instead of being misparsed.

The gate is container-valid only together with:

* byte10 bit `0x20`, the canonical DMC forest;
* the canonical `copypost full` model;
* `--cp-ablate 4` (`CP_AB_NO_EVIDENCE`), meaning no copy-evidence ablation.

Invalid combinations are rejected rather than silently encoded or decoded with different semantics.  The decoder recovers the feature solely from the self-describing stream; no decode-side command-line flags are required.

## Validation

Final chained-wire code validation:

```text
cargo test --release
50 rustmixer library tests passed
12 main-binary tests passed
0 failures
```

The only compiler warning observed was the pre-existing dead `mode` field warning in `crown2_experts.rs`.

Validation performed with the final rebuilt binary:

* feature-off lean1m anchor exact:
  * size **112,578 B**
  * sha256 **`b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f`**
* feature-off enwik1m anchor exact:
  * size **231,145 B**
  * sha256 **`b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774`**
* final chained-wire lean1m, enwik1m, xray1m, osdb1m, and lean10m decode roundtrips cmp-verified; lean1m and the tiny PP41-path file were directly re-encoded with the final binary, while the larger chained images are the exact one-byte metadata-insertion equivalents of their measured arithmetic payloads as described below;
* repeated lean1m gate-on payloads are deterministic; the final chained lean1m arithmetic payload is byte-identical to that repeated measurement payload, with exactly one chained metadata byte inserted after the fixed header;
* final chained PP41-path tiny-file encode/decode roundtrip cmp-verified;
* malformed chained streams reject loudly:
  * missing extension byte;
  * unknown/reserved chained bit `0x01` in this p87-only implementation;
  * further-chain bit `0x80`;
  * zero chained byte;
* CLI validation rejects `--dmcgate --no-dmc`, `--dmcgate --copypost off`, and noncanonical `--dmcgate --cp-ablate 0`;
* library roundtrip, deterministic repeated encode, and streaming=batch equality are covered by `dmc_copy_gate_roundtrips_determinism_and_streaming`;
* header/extension roundtrip and invalid dmcgate-without-DMC rejection are covered by `grandv10_byte10_passenger_bits_roundtrip_and_dmcgate_is_self_describing`.

Observed final raw gated lean1m prefix:

```text
5049505205027f5fdefbb3000010000002
```

Byte10 is `0xb3 = 0x01 confrows + 0x02 sparsematch + 0x10 pos2lite + 0x20 DMC + 0x80 chained escape`; byte16 is `0x02`, the DMC copy-conflict gate.  The absent byte10 `0x08` means the raw, non-PP41 container was selected/requested.

## Measurements

Canonical baselines are the ungated grand-v10 anchors/artifacts.  Final gate-on sizes include the one-byte chained extension.  The large measurements were first produced with the same model payload before the final chained-registry migration; the final migration inserts exactly one metadata byte before the arithmetic payload and cannot change that payload.  This insertion relation was explicitly verified byte-for-byte on a fresh final lean1m encode, and final chained-wire decode verification was then run on the chained artifacts.

| input | ungated v10 | final `--dmcgate` | delta | gate bits | result |
|---|---:|---:|---:|---:|---|
| lean1m | 112,578 B | **112,528 B** | **-50 B** | 203,341 | positive |
| lean10m | 836,242 B | **835,881 B** | **-361 B** | 1,908,225 | positive, scale pass |
| enwik1m | 231,145 B | **231,126 B** | **-19 B** | 199,110 | positive |
| xray1m | 447,329 B | **447,223 B** | **-106 B** | 29,993 | positive |
| osdb1m | 251,281 B | **251,446 B** | **+165 B** | 45,393 | negative probe |

Final chained-wire artifact hashes:

```text
lean1m   0ceda10fbd749f955983844684cdf2cefa29186c6e10768cc95ab196301656ba
lean10m  78250fb0e131754b12c533e4bda826c7df21b6a12a78f1ee3be614bea36fa933
enwik1m  00e41f967b2f5c6896b7a45c4bfe467029f7fdbed94798af61de5b9710a3da71
xray1m   8e0ff43ea943236ac51b12f4418ae6d5785662cdd7786fceb91bd47850ed891c
osdb1m   51985409dd667220f9309ddf504720142c943807979f8e5a98f9ca0abe079e87
```

Input hashes used:

```text
lean1m   f3ccc4eb9a7e7204013d4627df0ec217fc7e6947a514ee6c33bd7ea973c2c8d6
lean10m  a3c2fa2987f06c0d9ddad33c574affe24e2a9c76ed1aaba24f767b542552c40f
enwik1m  4fb5efa9f35df431737731bf3c8f38a467b69731940ff82a4ee0e218aae58834
xray1m   7d21ad3a7773607c966985ba5abc0919081a8237d76123af1b7a909bbadcc67f
osdb1m   79c5f0f50af5dbb61368cfb91f735545ccc4de12062f6b62cf7f2bcd4290ef14
```

### Ideal-cost detail

lean1m:

```text
                 ungated          gated        delta (ungated-gated)
costbits       900,490.538    900,090.342             +400.196 bits
copycorrect    222,498.200    220,683.641             +1,814.559 bits
copywrong      642,130.857    643,574.414             -1,443.557 bits
nocopy          35,861.480     35,832.287                +29.193 bits
```

Positive delta means the gate improved that row.  The copywrong row is negative because the gate intentionally gives up part of DMC's copywrong gain.  The net remains strongly positive because copycorrect interference removal is larger.

enwik1m:

```text
                 ungated          gated        delta (ungated-gated)
costbits     1,849,029.327  1,848,870.598               +158.729 bits
copycorrect    436,232.116    433,586.318             +2,645.798 bits
copywrong    1,309,449.169  1,311,941.921             -2,492.752 bits
nocopy         103,348.041    103,342.359                 +5.682 bits
```

The enwik ideal improvement is 158.729 bits = 19.841 bytes.  The final chained container improvement is 19 bytes, consistent with integer-byte rounding plus the one-byte self-description cost.

### lean10m PP41 detail

The final lean10m container selected PP41:

```text
fixed header:          16 B
chained extension:      1 B
selected PP41 payload: 835,864 B
final container:       835,881 B

raw candidate payload:   843,142 B
PP41 bundle length:    7,957,016 B
PP41 candidate payload:  835,864 B
```

Ungated canonical v10 is 836,242 B total, or 836,226 B payload.  Thus the gate improves the selected arithmetic payload by **362 B**; the final container improvement is **361 B** after paying exactly one byte for chained self-description.  PP41 remains strongly worthwhile in the gated model, beating the gated raw candidate by 7,278 B.

## Probe interpretation

The probes are deliberately heterogeneous:

* **enwik1m: -19 B.**  The mechanism generalizes to natural-language text, though with a smaller margin than lean1m.
* **xray1m: -106 B.**  The gate is strongly positive on this binary/imaging-like probe despite firing on only 29,993 bits.
* **osdb1m: +165 B.**  The same threshold is harmful on this database-like probe.  This is an important negative control: the gate is not a universal shrinker and its copy-regime tradeoff is corpus-dependent.

Across the five measured files the arithmetic net is **-371 B** (1,878,575 -> 1,878,204 B), with the lean10m result dominating the aggregate; this is a simple byte sum, not an independent-corpus weighting.  The mechanism is therefore real and scale-positive on the canonical lean target, but not pareto-universal.

## Reproduction commands

Representative commands:

```sh
# feature-off canonical control
rustmixer/target/release/pipr c --no-preproc --costdiag input output.pz

# gate-on raw-model probe
rustmixer/target/release/pipr c --no-preproc --costdiag --dmcgate input output.pz

# canonical default mode, including PP41 try-both
rustmixer/target/release/pipr c --dmcgate input output.pz

# self-describing decode; no model flags needed
rustmixer/target/release/pipr d output.pz output.out
cmp input output.out
```

## Adoption recommendation

**Recommendation: adopt as a canonical default candidate in the next integration train.**  The mandated kill gate passes at both lean scales, the implementation exactly realizes the causal counterfactual rather than merely resembling it, enwik and xray are positive, and the registry representation now preserves the chained-extension namespace needed for coordination with other v11 passengers.

The adoption should nevertheless be described as **qualified rather than pareto-universal** because osdb regresses by 165 B.  Before final canonical merge, the integration branch should revalidate the combined passenger set on the broad corpus suite, especially because p82 substitution-shadow uses chained bit `0x01` and p87 uses chained bit `0x02`.  If the canonical policy requires strictly no regression on every binary/database probe, keep `--dmcgate` opt-in instead; under the stated lean-scale kill gate, however, the feature passes and earns canonical consideration.
