# LINECAP-lite implementation and measurements

Branch: `p84-linecap`  
Base: canonical `p75-grandv10` (`e00faa3`)  
Mission: implement and independently measure causal LINEMODEL-lite and CAPSTATE-lite sleeping experts.

**Status: complete.  Both families independently pass the kill gate and remain default-off experimental passengers.**

## Wire format and registry reconciliation

The v10 byte10 registry is full, so these passengers use the chained-extension byte already proven by the v11 line.  Byte10 bit `0x80` means that one chained feature byte follows the fixed 16-byte registry header, before the arithmetic payload.  p84 allocates:

```text
chained byte16 0x01  reserved: p82 substitution-shadow
chained byte16 0x02  reserved: p87 causal DMC/copy-conflict gate
chained byte16 0x04  LINEMODEL-lite
chained byte16 0x08  CAPSTATE-lite
chained byte16 0x80  reserved further-chain escape, rejected here
```

An empty byte16, unknown bits, reserved-but-unimplemented p82/p87 bits, and further chains fail loudly.  The decoded-length field remains bytes 11..15 of the fixed base header.  The extension costs exactly one byte in every enabled self-describing stream and that cost is included in every size below.

Mixer width is 68 -> 76.  LINEMODEL uses slots 68..73 as three exact-zero-padded input pairs.  CAPSTATE uses slot 74; slot 75 is the pair firebreak.  All new inputs are exact zeros and zero-weight initialized when disabled.  The canonical feature-off anchors reproduce exactly.

## Implementations

### LINEMODEL-lite

Causal state: current column, bounded cached bytes/hash/length of the previous LF-terminated line, first byte/nonspace of the current line, indentation, XML-like-line bit, previous byte class, and current-vs-previous exact line-prefix match length.  Six sleeping indirect bit-history lanes:

1. `(column-class, byte-above-class)`
2. `(column-class, byte-above, previous-byte-class)`
3. `(line-match-length-class, byte-above)`, inactive after mismatch
4. `(previous-line-length-class, column-class, first-byte-of-line)`
5. XML/wiki indentation-step state
6. `(previous-line-hash, column-class, previous-byte-class)`

Tables are exact-key sleeping binary-context tables.  First-use bit nodes train while contributing exactly zero input.  Lines are cached to 4096 bytes; the rolling hash remains online/full-length.  Logical line-table memory is about 3.13 MiB.  A 4x larger geometry measured only 6 B better on enwik1m (230,683 vs 230,689), so the smaller lite geometry is retained.

### CAPSTATE-lite

Causal state: saturated distance since uppercase, uppercase bitplane of the current token, `mayBeCaps` (two immediately preceding uppercase bytes), and previous/current capitalization class (`lower`, `Capitalized`, `ALLCAPS`, `mixed`).  One sleeping indirect lane keys `(lowercase-curhash, length-class, capstate)` at mixer slot 74; memory is 5.0 MiB.

The mission-directed fold into the legacy `wordcur`/`curprev` byte-continuation keys was implemented and measured, but is deliberately not in the final bit format: even a four-bit gated fold cost hundreds of bytes.  Capitalization is already implicit in the revealed prefix bits available to those continuation tables, so forking them destroys more evidence than it adds.  Final CAPSTATE therefore carries capstate only in the separate sleeping indirect lane.

Fold experiment ablation on enwik1m (same baseline 231,145 B):

| variant | bytes | interpretation |
|---|---:|---|
| full/high-dimensional fold | 231,880 | +735 B regression |
| four-bit fold | 231,295 | +150 B regression |
| four-bit lowercase-gated fold | 231,279 | +134 B regression |
| **no fold, indirect only (final)** | **230,701** | **-444 B gain** |

## Canonical feature-off validation

* lean1m, `--no-linemodel --no-capstate`: **112,578 B**, sha256 `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` — exact canonical v10 anchor.
* enwik1m, `--no-linemodel --no-capstate`: **231,145 B**, sha256 `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774` — exact canonical v10 anchor.
* All measured feature-on 1 MiB streams decoded with `cmp` clean.
* Small linecap streams exercise byte16 values `0x04`, `0x08`, and `0x0c` and roundtrip exactly.
* Rust unit coverage includes line-state causality, sleeping-first-use neutrality, chained-registry rejection, encode determinism, and streaming=batch equality.

## Independent 1 MiB measurements

Inputs are the canonical first-MiB slices.  PP41 try-both remained enabled; every reported lean/enwik stream selected the raw candidate.

| input | config | bytes | delta vs v10 | percent | sha256 |
|---|---|---:|---:|---:|---|
| enwik1m | v10 baseline | 231,145 | — | — | `b86c8533e6ed86e717aeaa639214f44e8c7676eafca92bf74dc26c4ad5eb8774` |
| enwik1m | LINEMODEL only | 230,689 | **-456** | **-0.197%** | `cee3f01d27aa53921beeba7902d2e26c7789fd140980ee6a11b1482ff1d79417` |
| enwik1m | CAPSTATE only | 230,701 | **-444** | **-0.192%** | `d1e0e232809c6e2f3e5b19d0ca4b75faeb69c437ce2622e372f77d84d734249c` |
| enwik1m | both | 230,275 | **-870** | **-0.376%** | `1016930f428789887ad37c949b1badefad4edf4e6c20865f00f72e134bc3a55e` |
| lean1m | v10 baseline | 112,578 | — | — | `b8b1dfe4a8861e64d47871f484f1ed9db3c952a903960c163831747f5f0c1b4f` |
| lean1m | LINEMODEL only | 112,020 | **-558** | **-0.496%** | `d753b635acc30ede83c1f4177c5953a66c119031b11629e1935c8a20a3b239e8` |
| lean1m | CAPSTATE only | 112,518 | **-60** | **-0.053%** | `fb10e8f5ab748814e806f59edbce771cce06c69d9e200fcb5ad43547fdaf5276` |
| lean1m | both | 111,982 | **-596** | **-0.529%** | `87998378edf36851ac359a8ff1a982f7c1a8bcf82a594c0cd014efe5bf2186c5` |

Interaction at 1 MiB: enwik independent sum 900 B vs combined 870 B (30 B erosion using rounded displayed components; exact independent sum is 456+444=900); lean independent sum 618 B vs combined 596 B (22 B erosion).  The families overlap only weakly.

Activity on enwik1m LINEMODEL: byte-above evidence at 257,295/1,048,576 byte positions, live match contexts at 53,394, indentation contexts at 93,684.  On lean1m the corresponding counts are 702,291, 81,696, and 844,282, explaining the stronger Lean-code gain.

## Scale measurements

Encode-only scale measurements (1 MiB roundtrips above validate the decoder path; all streams use the same deterministic replay implementation):

| input | config | bytes | delta vs v10 | percent | sha256 |
|---|---|---:|---:|---:|---|
| enwik10m | v10 baseline | 2,204,547 | — | — | `472f9144e6cee0fc2a38c0d982691d2e9b0197e14af5ef1edf52cc67670d3cc9` |
| enwik10m | LINEMODEL only | 2,198,285 | **-6,262** | **-0.284%** | `116b6599f8a3ba3549c70659fc29735541db757c9ee52f0bf8cb34b7b7f1aaf6` |
| enwik10m | CAPSTATE only | 2,201,764 | **-2,783** | **-0.126%** | `78c1b665958c11cfb490870e1c6f97447b9fb9bb9539a43a4d7dc1a2ccf4ba43` |

| lean10m | v10 baseline | 836,242 | — | — | `d3baf4fc4ca40516888d3e587840811fcc14f983527a9a26d6873b4081d750ad` |
| lean10m | LINEMODEL only | 833,072 | **-3,170** | **-0.379%** | `1512f612a3f3c74d0f8eb38a123ae8ffa79b5e883ebefd53f4cd83821b724aab` |
| lean10m | CAPSTATE only | 836,090 | **-152** | **-0.018%** | `631be27298e845075d94637c569420995fd8b8940530000acc74c5a457bc9eee` |

The lean10m baseline is the canonical p75 artifact, reused after feature-off bit-exactness was proven at both 1 MiB anchors; re-encoding it on the congested host would have been bit-identical but cost another sequential half hour.

## Generality probes

Canonical v10 probe anchors from `GRAND_V10.md` are x-ray1m 447,329 B and osdb1m 251,281 B.  Encode-only probe results:

| probe | config | bytes | delta vs v10 | sha256 |
|---|---|---:|---:|---|
| x-ray1m | LINEMODEL | 446,917 | **-412** | `27412f96a41b970f266c94719f0dcd3e2e7471ee56bb68f6cac31d501f79e666` |
| x-ray1m | CAPSTATE | 447,163 | **-166** | `00feee148bbed8fd5a2035340ff28474f8db708d2de2dfdbe52bc487368e94a5` |
| osdb1m | LINEMODEL | 251,045 | **-236** | `55efe5e0af5ad4a61fe279b74cf3d706046c68b4f7b1e74fe7803d52bc32fa7f` |
| osdb1m | CAPSTATE | 251,226 | **-55** | `5007d97fb4db694246ba9ef25fcf74424b4079efc12b7247c04170d402122dd0` |

Both families are positive even on these binary-leaning probes.  Gains are smaller than on enwik/lean but exceed the one-byte chained-registry cost.

## Runtime and memory

At 1 MiB on the shared measurement host, LINEMODEL encode time increased from 41.7 s to 45.4 s on enwik1m and from 35.7 s to 38.8 s on lean1m (about +9%).  CAPSTATE-only encode was about 44.9 s on enwik1m.  Combined encode was 56.1 s on enwik1m under high load.  Added logical table memory is about 3.1 MiB for LINEMODEL and 5.0 MiB for CAPSTATE, plus the wider fixed mixer rows.

## Kill-gate assessment

Both families pass the mission kill gate independently:

* LINEMODEL: positive on enwik at 1 MiB and 10 MiB (-456 / -6,262 B), and positive on lean at both scales (-558 / -3,170 B).
* CAPSTATE: positive on enwik at 1 MiB and 10 MiB (-444 / -2,783 B), and positive-or-neutral on lean at both scales (-60 / -152 B).

They remain default-off experimental passengers on this branch, matching the p82/p87 passenger-integration pattern: the bits are self-describing and independently toggleable, but central composition with the other chained v11 passengers is a separate integration decision.

## Limitations and interpretation

* The byte16 registry bit costs one byte per enabled container.  This is already included; lean CAPSTATE's 1 MiB payload gain is 61 B and end-to-end gain 60 B.
* The first-MiB enwik gains are positive but below the raid's rough 0.5-1.5% LINEMODEL and 0.3-1.0% CAPSTATE expectations.  Canonical wiki/XML, DMC, sparse-match, and byte contexts already capture part of the paq/cmix line/cap evidence.
* LINEMODEL byte-above is LF-line oriented.  It is inactive before the first newline and has no byte-above cache evidence beyond 4096-byte lines.
* CAPSTATE does not implement cmix's sentence/segment/language machinery; it is deliberately a microstate-only lane.
