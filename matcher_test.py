"""Tests and benchmark for matcher.py.

Run the unit tests with:

    python3 matcher_test.py

Run the 1 MiB corpus benchmark with:

    python3 matcher_test.py --bench

The unit tests use only small inputs.  The benchmark is intentionally optional
because the pure-Python context models process about one byte at a time and a
full 1 MiB pass takes much longer than the unit tests.
"""

import math
import os
from pathlib import Path
import sys
import time
import unittest

import numpy as np

import codec
import matcher


TOTAL = matcher.FREQ_TOTAL


def lean_like_block() -> bytes:
    """Repetitive Lean-like synthetic text used for compression sanity."""
    text = """import Breakdown.Defs

open MeasureTheory Set Real
noncomputable section

namespace Breakdown

structure MildFramework (X : Type*) [NormedAddCommGroup X] where
  G : ℝ → X →L[ℝ] X
  G_zero : G 0 = ContinuousLinearMap.id ℝ X
  G_add : ∀ s t, 0 ≤ s → 0 ≤ t → G (s + t) = (G s).comp (G t)

theorem mild_compiletime_bound (X : Type*) [NormedAddCommGroup X]
    [CompleteSpace X] (F : MildFramework X) :
    ∀ x, ContinuousOn (fun t => F.G t x) (Ici 0) := by
  intro x
  exact F.G_cont x

end Breakdown
"""
    return (text * 8).encode("utf-8")


class MixerCorrectnessTests(unittest.TestCase):
    def test_probability_determinism_bitwise(self):
        data = (b"deterministic context mixing test 12345\n" * 20) + bytes(range(64))
        outputs = []
        weights = []
        for _ in range(2):
            mix = matcher.Mixer()
            rows = []
            for b in data:
                p = mix.prob()
                rows.append(p.copy())
                mix.update(b)
            arr = np.asarray(rows)
            outputs.append(arr)
            weights.append(mix.weights.copy())
            del mix
        self.assertTrue(np.array_equal(outputs[0], outputs[1]))
        self.assertTrue(np.array_equal(weights[0], weights[1]))
        self.assertTrue(np.all(outputs[0] > 0.0))
        self.assertTrue(np.allclose(outputs[0].sum(axis=1), 1.0, rtol=0.0, atol=2e-12))

    def test_repetitive_compression_and_exact_roundtrip(self):
        data = lean_like_block()
        encoded1 = matcher.adaptive_encode(data, total=TOTAL)
        encoded2 = matcher.adaptive_encode(data, total=TOTAL)
        self.assertEqual(encoded1, encoded2, "adaptive encoding must be deterministic")
        bits_per_byte = len(encoded1) * 8.0 / len(data)
        self.assertLess(
            bits_per_byte,
            1.5,
            f"repetitive mixer-alone compression is {bits_per_byte:.3f} bits/byte",
        )
        decoded = matcher.adaptive_decode(encoded1, len(data), total=TOTAL)
        self.assertEqual(decoded, data)

    def test_codec_helpers_use_exact_total(self):
        data = lean_like_block()[:2048]
        mix = matcher.Mixer()
        for b in data[:128]:
            table = matcher.prob_to_cumulative(mix.prob(), total=TOTAL)
            self.assertEqual(int(table[-1]), TOTAL)
            self.assertTrue(bool(np.all(np.diff(table) > 0)))
            mix.update(b)
            del table

    def test_rolling_hashes_match_direct_polynomial(self):
        data = bytes((i * 37 + 11) & 0xFF for i in range(128))
        mix = matcher.Mixer()
        for pos, b in enumerate(data):
            contexts = mix.contexts()
            if pos >= 16:
                h = 0
                for x in data[pos - 16:pos]:
                    h = (h * matcher._ROLL_BASE + x) & matcher._MASK64
                self.assertEqual(contexts[5], h)
            if pos >= 32:
                h = 0
                for x in data[pos - 32:pos]:
                    h = (h * matcher._ROLL_BASE + x) & matcher._MASK64
                self.assertEqual(contexts[6], h)
            mix.prob()
            mix.update(b)

    def test_update_requires_prob(self):
        mix = matcher.Mixer()
        with self.assertRaises(RuntimeError):
            mix.update(65)

    def test_external_expert_is_learned(self):
        data = b"\x00" * 256
        mix = matcher.Mixer(external=True, use_exact=False, use_sparse=False)
        initial = float(mix.weights[-1])
        ext = np.full(256, 1e-9, dtype=np.float64)
        ext[0] = 1.0 - 255e-9
        for b in data:
            mix.prob(external=ext)
            mix.update(b)
        self.assertGreater(float(mix.weights[-1]), initial)
        self.assertGreater(float(mix.weights[-1]), float(mix.weights[0]))

    def test_batch_rows_match_independent_serial_mixers(self):
        data0 = (b"row zero abc abc abc\n" * 3)
        data1 = (b"row one xyzzy xyzzy\n" * 3)
        n = min(len(data0), len(data1))
        batch = matcher.MixerBatch(2)
        batch_rows = []
        for i in range(n):
            batch_rows.append((batch.prob(0).copy(), batch.prob(1).copy()))
            batch.update(0, data0[i])
            batch.update(1, data1[i])
        del batch

        serial_rows = []
        for data in (data0[:n], data1[:n]):
            mix = matcher.Mixer()
            rows = []
            for b in data:
                rows.append(mix.prob(copy=True))
                mix.update(b)
            serial_rows.append(rows)
            del mix
        for i in range(n):
            self.assertTrue(np.array_equal(batch_rows[i][0], serial_rows[0][i]))
            self.assertTrue(np.array_equal(batch_rows[i][1], serial_rows[1][i]))


def benchmark_corpus(path="/tmp/nzip/data/ns_corpus.bin", nbytes=1048576):
    """Benchmark mixer-only ideal cost and arithmetic-coded bytes on corpus prefix."""
    raw = Path(path).read_bytes()[:nbytes]
    if not raw:
        raise FileNotFoundError(path)

    mix = matcher.Mixer()
    t0 = time.perf_counter()
    ideal_bits = 0.0
    for b in raw:
        p = mix.prob()
        ideal_bits += -math.log2(float(p[b]))
        mix.update(b)
    model_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    encoded = matcher.adaptive_encode(raw, mixer=matcher.Mixer(), total=TOTAL)
    encode_time = time.perf_counter() - t0

    return {
        "input_bytes": len(raw),
        "ideal_bits_per_byte": ideal_bits / len(raw),
        "model_bytes_per_sec": len(raw) / model_time,
        "model_seconds": model_time,
        "encoded_bytes": len(encoded),
        "coded_bits_per_byte": len(encoded) * 8.0 / len(raw),
        "encode_bytes_per_sec": len(raw) / encode_time,
        "encode_seconds": encode_time,
        "weights": mix.weights.copy(),
    }


def main():
    bench = "--bench" in sys.argv or os.environ.get("MATCHER_BENCH") == "1"
    argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a != "--bench"]
    unittest.main(argv=argv, exit=False)
    if bench:
        result = benchmark_corpus()
        print("\n1 MiB mixer-alone benchmark")
        for key, value in result.items():
            print(f"  {key}: {value}")
        zstd_full = 4445815
        zstd_full_bpb = zstd_full * 8.0 / 34170744
        print(f"  zstd full-corpus baseline: {zstd_full} bytes ({zstd_full_bpb:.3f} bits/byte)")
        print("  zstd first-1MiB reference from LABNOTES: 159061 bytes (1.214 bits/byte)")


if __name__ == "__main__":
    main()
