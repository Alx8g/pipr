# grand-v11 integration report

grand-v11 composes three measured passengers on the exact-speed `p86-dyadic`
grand-v10 base:

1. **p82 SUBSHADOW** — passive substitution-shadow copy continuation,
2. **p87 DMCGATE** — causal bit-by-bit DMC/copy-conflict gate,
3. **p79 E8E9** — length-preserving x86 CALL/JMP rel32 preprocessing candidate.

The passengers are independent mechanisms in the final composition.  SUBSHADOW
and DMCGATE are canonical model passengers and default-on.  E8E9 is a default
try-both preprocessing candidate, independent of PP41 rather than chained with
it; `--no-e8e9` disables only that candidate while retaining PP41.

## Final wire registry

Byte10 retains the exact canonical grand-v10 allocation:

| bit | meaning |
|---:|---|
| `0x01` | confrows-ppmd |
| `0x02` | sparsematch |
| `0x04` | record |
| `0x08` | PP41 preprocessing selection |
| `0x10` | pos2lite-83 |
| `0x20` | canonical DMC forest |
| `0x40` | numeric umbrella |
| `0x80` | chained-extension escape |

The first chained extension byte is physical byte16, after the fixed 16-byte
header and before the arithmetic payload:

| bit | meaning |
|---:|---|
| `0x01` | SUBSHADOW canonical mode |
| `0x02` | DMCGATE |
| `0x04` | E8E9 preprocessing selection |
| `0x80` | reserved further-chain marker, rejected |

All other byte16 bits are reserved-zero and rejected.  Thus the canonical
v11 model uses byte16 `0x03`; if E8E9 wins preprocessing selection it is
`0x07`.  The p79 branch-local byte10 `0x40` allocation was deliberately not
retained because byte10 `0x40` is already the canonical v10 numeric umbrella.
PP41 remains byte10 `0x08`; PP41 and E8E9 are mutually exclusive selection
metadata, never nested transforms.  E8E9 is length-preserving, so bytes 11..15
remain plaintext length when it is selected.  For PP41 those bytes remain the
transformed bundle length.

Preprocessing candidates are compared by projected total container size,
including whether E8E9 itself forces the chained byte in feature-ablation
configurations.  Ties select raw, then PP41, then E8E9.  In canonical v11 the
model passengers already force byte16 for every candidate, so this reduces to
strict arithmetic-payload comparison.

## Exact compatibility

Exact grand-v10 reproduction uses:

```sh
pipr c --no-subshadow --no-dmcgate --no-e8e9 input output
```

Because the dyadic/speedmerge base is bit-exact and E8E9/PP41 selection is
deterministic, these streams reproduce the canonical v10 anchors exactly.
Adding `--no-pos2lite --no-dmc` reproduces exact grand-v9, and adding
`--no-preproc` reproduces exact grand-v8; older compatibility instructions in
the CLI usage remain unchanged after first disabling the v11 passengers.

## Validation status

- `cargo test --release`: 58 library tests + 13 CLI/container tests pass.
- `cargo fmt --check` and `git diff --check`: clean.
- E8E9 adversarial suite: 10 natural roundtrips, 10 forced-inverse carriers,
  repeat-encode determinism, malformed PP41+E8E9 conflict rejection, all pass.
  Natural repetitive x86 CALL input selects E8E9; repetitive text selects PP41.
  CLI malformed chained bytes `0x00`, `0x40`, `0x80`, and `0xff` reject cleanly.
- Canonical default smoke streams carry byte10 `0xb3` and byte16 `0x03` when
  raw/PP41 wins, or byte16 `0x07` when E8E9 wins.

## Measurements

Detailed final measurements are collected below.  All sizes are compressed
container bytes; anchors were decoded and `cmp`-verified against the original
input.  Timing is noisy because the shared machine was running other heavy
pipr jobs, but compressed sizes are deterministic.

### Canonical anchors and exact v10 reproduction

| input | v10 exact feature-off | v11 canonical | delta | decode |
|---|---:|---:|---:|---|
| lean1m | 112,578 (`b8b1dfe4…`) | 112,351 (`eef29730…`) | **−227** | cmp-ok |
| lean10m | 836,242 (`d3baf4fc…`) | 834,503 (`da11d45a…`) | **−1,739** | cmp-ok |
| enwik1m | 231,145 (`b86c8533…`) | 230,979 (`eb4ae1ff…`) | **−166** | cmp-ok |

The lean1m, lean10m, and enwik1m feature-off streams exactly match their
canonical v10 sizes and SHA-256 anchors and are cmp-verified.  lean1m clears the required 150-byte integration
improvement gate by 77 bytes.

### SUBSHADOW/DMCGATE interaction on lean1m

| configuration | size | increment vs preceding model |
|---|---:|---:|
| v10 exact | 112,578 | — |
| SUBSHADOW only (`--no-dmcgate`) | 112,385 | −193 |
| DMCGATE only (`--no-subshadow`) | 112,528 | −50 |
| both / canonical v11 | 112,351 | −227 vs v10 |

Order-independent decomposition: adding SUBSHADOW after DMCGATE saves 177 B
rather than 193 B alone; adding DMCGATE after SUBSHADOW saves 34 B rather than
50 B alone.  The mutual erosion is therefore 16 B and is explicitly measured,
not hidden.  This is expected because the passive shadow lanes sometimes
continue copylike stretches that the causal DMC/copy gate otherwise corrects,
but the measured composition remains strongly positive.

At lean10m the canonical-preprocessing measurements are:

| configuration | size | increment vs v10 |
|---|---:|---:|
| v10 exact | 836,242 | — |
| SUBSHADOW only (`--no-dmcgate`) | 834,846 | −1,396 |
| DMCGATE only (`--no-subshadow`) | 835,881 | −361 |
| both / canonical v11 | 834,503 | **−1,739** |

Adding SUBSHADOW after DMCGATE saves 1,378 B rather than 1,396 B alone;
adding DMCGATE after SUBSHADOW saves 343 B rather than 361 B alone.  Mutual
erosion is therefore 18 B.  The two ablation hashes exactly reproduce the
passenger-branch measurements (`4d9ddd997b9b…` and `78250fb0e131…`), showing
that the integration preserved their deterministic model semantics.

At enwik1m the same decomposition is v10 231,145; SUBSHADOW-only 230,986
(−159); DMCGATE-only 231,126 (−19); both 230,979 (−166).  Conditional
increments are 147 B and 7 B respectively, so mutual erosion is 12 B.  The
erosion is small, positive-sum, and consistent in sign across lean1m, lean10m,
and enwik1m.

A supplementary raw-substrate lean10m probe (`--no-preproc`, not the canonical
container-selection measurement) gives raw payloads v10 843,659; SUBSHADOW-only
842,294; DMCGATE-only 843,142; both 841,868.  There the mutual erosion is 91 B.
This larger raw-domain erosion is one reason the canonical table above uses the
full preprocessing pipeline rather than the faster no-preproc controls: PP41 is
not a neutral outer wrapper on lean10m and must be part of the measured
composition.

### Probe corpus and preprocessing selection

All probe rows are canonical v11 default encodes, cmp-verified.  Payloads are
from the same encode invocation, so raw/PP41/E8E9 comparisons share exactly
the same model configuration.  Container size is payload + 17 bytes in these
canonical streams (16-byte fixed header plus chained byte16).

| input | container | selected | raw payload | PP41 payload | E8E9 payload | E8E9 vs raw |
|---|---:|---|---:|---:|---:|---:|
| x-ray.1m | 446,898 | raw | 446,881 | 452,106 | 453,365 | +6,484 |
| osdb.1m | 250,216 | raw | 250,199 | 254,498 | 251,675 | +1,476 |
| mozilla.1m | 626,714 | raw | 626,697 | 631,447 | 627,662 | +965 |
| ooffice.1m | **358,610** | **E8E9** | 406,620 | 420,402 | **358,593** | **−48,027** |
| sao.1m | 632,576 | raw | 632,559 | 651,799 | 637,770 | +5,211 |

The x86 `ooffice` kill-gate evidence survives the stronger grand-v11 substrate:
E8E9 remains a 48,027-byte (11.8% of raw payload) win and is naturally selected
(byte16 `0x07`).  Harmful false-positive transforms on x-ray, osdb, mozilla,
and sao are rejected, so their emitted streams are raw-selected.  This is the
intended domain-specialist behavior rather than a universal binary win.

DMCGATE erosion/regression probes used `--no-preproc` for speed.  That is
wire-equivalent here because these inputs select raw in the full try-both
encode; it removes only the two losing preprocessing candidates.

| input | canonical v11 | no-DMCGATE | DMCGATE effect |
|---|---:|---:|---:|
| x-ray.1m | 446,898 | 446,994 | **−96** |
| osdb.1m | 250,216 | 250,053 | **+163 regression** |

### Numeric-table compatibility

`/tmp/p56-work/numeric_table.bin` (1,048,560 B) with canonical v11 plus
`--numeric` compressed to **116,435 B** and cmp-verified (sha256
`c7df3706c977cde61ff65bf48a899341b07d6d0bdaa388c977965a4114e6f48c`).
The canonical v11 default numeric-off control is 128,870 B, so the numeric
umbrella still contributes **−12,435 B** in composition.  For scale, the
published grand-v10 numeric result was 127,026 B.  Numeric is
still default-off and byte10 `0x40` remains its umbrella allocation; the
E8E9 passenger did not consume or alter that bit.

## DMCGATE osdb decision

The isolated p87 passenger already showed a small osdb regression (+165 B).
In the final v11 composition the direct measurement is essentially unchanged:
canonical v11 osdb is 250,216 B, while the no-DMCGATE control is 250,053 B,
so the gate costs **+163 B** there.  This is not noise or a decode artifact;
both streams cmp-verify.  On x-ray the same in-composition measurement saves
96 B (446,898 versus 446,994 without the gate), and on lean10m/lean1m it is
part of a much larger positive composition.

Decision: **accept the osdb tradeoff and document it**, rather than retuning
thresholds without evidence.  The regression is only 0.065% of the osdb stream
and is confined to a false-positive/non-executable recompressed-binary domain,
while the mechanism is positive on the copy-conflict cases it was designed for
and does not threaten exactness.  A threshold sweep would be a separate
passenger experiment; changing the canonical thresholds here without new
measurements would be unjustified.

## Reproduction artifacts

Measurement artifacts and logs are under `/tmp/p94-work/` during the integration
session.  The exact release-tested binary used for measurement was copied to
`/tmp/p94-work/pipr-v11-candidate1` before documentation-only and selection
accounting commits; the final selection-accounting commit does not change
canonical v11 stream generation because byte16 is already mandatory there.
## Artifact hashes

| artifact | bytes | sha256 |
|---|---:|---|
| `lean1m.v11full` | 112,351 | `eef29730e359085860192d1118dbeb0bb3cdc699aa45d6889ca13c33cea5b46c` |
| `lean10m.v11full` | 834,503 | `da11d45aae1d544b2fa3405bdd7bca2b9137eac5b1e164103deaea2c04069faf` |
| `enwik1m.v11full` | 230,979 | `eb4ae1ff1bd46801ef4028656808d46d8bb6b9b97f3c27b0bb932cd5959bbc3e` |
| `x-ray.v11full` | 446,898 | `5b1abf40ced4144f0650186197a3472099f3b91ca06066ee432f55f0605eac05` |
| `osdb.v11full` | 250,216 | `c72719e20fc062c64e33099892d7d2dbe9c77fc37b520dea73f2429229a7ec15` |
| `mozilla.v11full` | 626,714 | `67e40beb288e1051d83583bab9bcd6270e22d2826de53904b85f3e1b5318a8ea` |
| `ooffice.v11full` | 358,610 | `e09b8e69ee4272dfd1fed9b976dc37468d57edd8c7fa9ba9f54d5d1a66d89e9e` |
| `sao.v11full` | 632,576 | `d555471751a661b536a40880410c3cfed0ac35f3fdcc8b94d2602042e500f052` |
| `numeric_table.v11default` | 128,870 | `6bde12225b36ee869c8f4e90d7346939bc1170867b6a2eba143d3be32cc4bfd7` |
| `numeric_table.v11numeric` | 116,435 | `c7df3706c977cde61ff65bf48a899341b07d6d0bdaa388c977965a4114e6f48c` |
| `lean10m.subshadow_preproc` | 834,846 | `4d9ddd997b9bf6c78ba07c3795073a54a83bf0087b65b4474b2d1b6930ff527a` |
| `lean10m.dmcgate_preproc` | 835,881 | `78250fb0e131754b12c533e4bda826c7df21b6a12a78f1ee3be614bea36fa933` |
| `enwik1m.subshadow_only` | 230,986 | `95d3f2206ac87b414be7a28b40f7c8cacb6132a812d47e0a21a2abefc5270df4` |
| `enwik1m.dmcgate_only` | 231,126 | `00e41f967b2f5c6896b7a45c4bfe467029f7fdbed94798af61de5b9710a3da71` |

Canonical exact-v10 reproduction hashes are the anchor hashes already recorded
in `GRAND_V10.md`: lean1m `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f`,
lean10m `d3baf4fc4ca40516888d3e587840811fcc14f983527a9a26d6873b4081d750ad`,
and enwik1m `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774`.
