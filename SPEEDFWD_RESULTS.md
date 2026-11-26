# SPEEDFWD results

Branch `p148-speedfwd` forward-ports the exact p146 SPEEDINT/SPEEDINT2 stack and opt-in p138 PIPRPARC container onto canonical grand-v13. Canonical single-stream output is bitstream-neutral.

## Exactness

- `cargo test --release`: 105 lib + 17 main tests passed. `cargo fmt --check` and `git diff --check` clean; only pre-existing `WordMatchExpert.mode` dead-code warning.
- Final canonical anchors, all decode-`cmp` exact:
  - lean1m 109,989 sha256 `8c367e4b742dd6ec4e940a2927f2b1a239c8bfddbd49214f37177b12d33fab19`
  - enwik1m 226,093 sha256 `7cc5a915a6c421498cb10f27860cd65481bc7dd10c046e452930a127d616b033`
  - lean10m 820,201 sha256 `72b3a5bc5a2c26d6420de6b386b93120578be12e3c6af8f5442c291b8fb236ee`
- Raw lean1m kernel outputs from preserved v13 baseline and final binary were byte-identical: 109,971 B, sha256 `818e9a32a5e4bfb018fb79bd5a0e40141c638ab7dc97cd1cac87f01af52fb32f`; all decode cmp-ok.
- `--precond-stride` remains raw-research-only and is rejected by container metadata writing.
- PIPRPARC nested canonical metadata is grand-v13-shaped M=18; observed bytes end in canonical byte16 `0xbb`, byte17 `0x17`. Unit tests explicitly roundtrip SYNSKEL/BALANCE/UTF8 plus uniform q4 SSE byte17 and reject truncation/trailing/whole-file representation selections.

## Speed measurements

All measurements were sequential under `nice -n 19`, interleaved/rotated, with per-repetition decode/cmp. Host was time-shared, so user CPU/instructions/cycles are primary and wall is operational evidence.

### lean1m raw kernel, 3 rounds, final vs preserved grand-v13 baseline

- encode user ratio baseline/final: **1.21334x** (28.853s -> 23.780s)
- decode user ratio baseline/final: **1.22369x** (29.340s -> 23.977s)
- combined user CPU speedup: **1.21854x**
- combined instructions speedup: **1.32642x** (316.415G -> 238.548G instructions per encode+decode pair)
- combined cycles speedup: **1.22587x**
- combined wall ratio: 1.20692x

### enwik128 PARCAND container evidence, 2 rounds

Direct final-binary `--cand-threads 1` vs default parallel candidates; outputs byte-identical 32,801 B sha256 `2736dc830bf3f32955f52fa9d4fea4633d43bd36d6ad8938e1a1a277fb61d4c5`, all decode cmp-ok.

- encode wall 11.060s -> 5.035s = **2.19662x**
- encode user CPU ratio 0.98527x (8.025s -> 8.145s, slight cost)
- RSS 205.070MiB -> 455.582MiB (~2.22x); peak 206.750MiB -> 464.700MiB

### lean10m PIPRPARC smoke, fixed 1MiB chunks, requested 4 workers

- 10 chunks; container 1,021,040 B sha256 `68738045d7aa6796e1d98f32054a441a5191967a41475e6410aefc2e59f47165`
- encode 121.29s wall, 242.28s user, RSS 643.924MiB; decode 130.88s wall, 242.84s user, RSS 636.387MiB
- decode `cmp` exact. Codec logs contain `workers=4` for both encode and decode (the small JSON helper looked in stdout logs rather than stderr/time logs, so its boolean is false; the underlying `.time` logs are authoritative).
- This proves the v13 PIPRPARC path and 4-worker scheduling. It is an opt-in parallel/random-access operating point, not ratio-neutral chunking: independent cold starts inflate payload versus canonical single-stream output.

Artifacts: `/tmp/p148-speedfwd-work/composite_raw_1m_x3.json`, `parcand_direct_enwik128_x2.json`, `parc10m_smoke.json`, anchor logs/artifacts.
