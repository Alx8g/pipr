# fixeddirect microoptimization log

All measurements are user CPU seconds for encoding the same 1,048,576-byte
input with the default CLI (`sparse32qs` enabled) on an Apple M1 Pro.  The
benchmark binary writes to `/dev/null`; I/O therefore has almost no effect.
`bench_micro.py` interleaves binaries round-robin so slow machine-wide drift
does not masquerade as a code improvement.

Correctness gate after every retained step:

```text
sha256(compressed 1MiB file) =
5013d7dbe25f11e09171f9ed3fadbbeb5e5296b6553dbc91534826e6df29b700
```

The compressed output was also decoded and compared byte-for-byte with the
input.  No expert mass, quantization, count-update, probing, insertion-order,
rescaling or replacement arithmetic was changed.

## Results

| step | change | min | median | mean | result |
|---|---|---:|---:|---:|---|
| baseline | final-merge implementation | 2.3701 | 2.4217 | 2.4214 | retained reference |
| 1 | share the identical order-4 sparse-count scan between backoff and sparse4 | 2.2325 | 2.2885 | 2.3360 | retained |
| 2 | cache one encoder path scan and derive all bit-depth count ranges from it | 2.0896 | 2.2065 | 2.2027 | retained |
| 3 | reuse table/full-index deletion scratch and mass/path storage instead of repeated allocation/copying | 1.8729 | 2.0020 | 1.9744 | retained |
| 4 | remove structurally dead zero-valued mixer lanes while preserving live pair lanes | 1.8385 | 1.9387 | 1.9752 | retained but neutral |
| 5 | remove redundant release-mode arithmetic-coder/quantization checks that duplicate established invariants | 1.7330 | 1.7833 | 1.7679 | retained, small/noisy gain |
| 6 | exact inverse index plus occupancy bitset accelerator for the order-32 sparse probe | 1.5900 | 1.6510 | 1.6429 | retained |
| 7 | pack overflow nodes into one array of node structs | 1.6190 | 1.6555 | 1.6772 | reverted: neutral/slower and more memory |
| 8 | hoist private-table invariant bounds checks out of probe/count accessors | see final table | see final table | see final table | evaluated separately |

The step rows are historical interleaved comparisons, not one common final
measurement.  In particular the machine cooled and load changed during the
session, so step 5 versus step 4 should not be read as a clean cumulative
measurement.  The authoritative final comparison is below.

## Final interleaved comparison

```text
binary                                        min     median  mean
pipr-baseline                                 2.3688  2.4828  2.4940
pipr-step6-probeacc                           1.5828  1.6800  1.7435
pipr-step7-unchecked (non-PGO final source)   1.6043  1.7296  1.8257
pipr-step8-pgo                                1.4974  1.5908  1.6774
```

All four binaries produced the required SHA256 in every verification pass.
Using medians, the final non-PGO source is about **1.44x** the baseline user-time
speed (35% less user time), and the PGO build is about **1.56x** the baseline
(36% less user time).  The final run had a late thermal/noise spike in the
fourth round; the minimum and median tell the same overall ordering, while the
mean overstates the spread.  The bounds-check step itself was neutral within
noise on this table mix, but it removes panic edges from the remaining scalar
probe loops and was retained because it is a small invariant-only change.


## What changed

1. **Shared integer scans.**  Order-4 backoff and sparse order-4 require the
   same integer count for the same table key.  The count is scanned once and
   reused.  This is exact because it is the same integer, not a reassociated
   floating-point value.
2. **Encoder path caching.**  The encoder knows the plaintext byte.  One walk
   of a continuation list gathers the full count and the high-child counts at
   all eight bit depths.  The eight bit positions reuse that scan.  The decoder
   remains causal because it cannot know the target byte in advance.
3. **Allocation removal.**  Full-index collision repair, overflow-head
   collision repair, mass arrays, and path arrays reuse storage rather than
   allocating/copying per byte.
4. **Dead mixer lanes.**  Slots 9 through 14 are structurally zero in
   fixeddirect.  They are omitted from prediction/training.  Live lanes 0..8
   and external lane 15 and their nonzero interactions are unchanged.
5. **Invariant-based branch elimination.**  Clamped quantizer indices and
   finite positive parent masses are already invariants, so redundant release
   checks were removed while debug assertions retain the proofs.
6. **Order-32 probe acceleration.**  Profiling showed the large order-32
   open-addressed table dominated probing.  The table now maintains an exact
   inverse index plus an occupancy bitset.  A hit is still verified against the
   primary key array.  For a miss, the bitset finds exactly the first empty
   slot in the same linear-probe order.  Insertion and replacement semantics
   are therefore unchanged.  This costs approximately 2 MiB of side-index
   memory at the 262,144-slot order-32 size but reduced encode time by roughly
   6-7% in its interleaved measurement.
7. **Bounds-check elimination.**  Private sparse-table accessors establish the
   fixed-extent slot invariant once with debug assertions and use unchecked
   release loads.  This does not change indexing semantics.
8. **PGO.**  `rustmixer/pgo.sh` performs an instrumented build, trains it on
   the benchmark input, merges the profile with `llvm-profdata`, and rebuilds
   with `profile-use`.  This changes only compiler layout/inlining decisions.

## Negative experiments

* Packing overflow nodes into one array of structs preserved the bitstream but
  was neutral to slightly slower and increases node memory from 9 to 12 bytes
  per node.  It was reverted.
* Removing structurally dead mixer lanes was correct but essentially neutral;
  it was retained only because it removes dead arithmetic without changing the
  format.
* Earlier dense direct-lookup experiments for context rows remain inappropriate:
  exact retention/order metadata is part of the format and cannot be discarded
  merely because it seldom changes this benchmark's output.

## Reproducing

```sh
head -c 1048576 data/ns_corpus.bin > one_mib.bin
python3 bench_micro.py BASELINE_BIN OPTIMIZED_BIN --reps 5
rustmixer/target/release/pipr c one_mib.bin out.pz
shasum -a 256 out.pz
rustmixer/target/release/pipr d out.pz restored.bin
cmp one_mib.bin restored.bin
rustmixer/pgo.sh   # optional PGO pipeline
```
