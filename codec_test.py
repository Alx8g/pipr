"""Correctness fuzz tests and throughput benchmark for codec.py.

Run directly with:

    python3 codec_test.py

The unit tests exercise edge cases and randomized round trips for both the
reference implementation and the optimized power-of-two-total implementation.
After the tests pass, a 100,000-symbol skewed-table workload is benchmarked.
"""

import bisect
import random
import time
import unittest
from array import array

import codec

TOTAL = 4096
VOCAB = 256


# ---------------------------------------------------------------------------
# Random frequency-table generation helpers (stdlib only)
# ---------------------------------------------------------------------------

def _weights_to_counts(weights, total):
    """Convert positive floating-point weights to integer counts summing to total."""
    weight_sum = sum(weights)
    raw = [weight * total / weight_sum for weight in weights]
    counts = [int(x) for x in raw]
    remainder = total - sum(counts)

    # Rounding error is tiny and this loop also handles the normal largest-
    # remainder residue in a deterministic way.  The exact distribution of the
    # final +/-1 counts is irrelevant for correctness testing.
    if remainder < 0:  # defensive; mathematically this should not occur
        raise AssertionError("floating-point rounding produced too much mass")
    for index in range(remainder):
        counts[index % len(counts)] += 1
    return counts


def random_count_table(rng, vocab, total=TOTAL, mode="general"):
    """Make one integer count table summing exactly to total.

    Modes:
      * "uniform":  all entries as equal as integer arithmetic allows
      * "general":  moderately nonuniform random weights, often with zeros
      * "skewed":   highly concentrated random weights, usually with many zeros
      * "extreme":  one symbol has all the frequency mass
    """
    if vocab < 1:
        raise ValueError("vocab must be positive")
    if total < 1:
        raise ValueError("total must be positive")

    if mode == "uniform":
        base, remainder = divmod(total, vocab)
        counts = [base] * vocab
        for index in range(remainder):
            counts[index] += 1
        return counts

    if mode == "extreme":
        counts = [0] * vocab
        counts[rng.randrange(vocab)] = total
        return counts

    if mode == "general":
        exponent = 2.0
    elif mode == "skewed":
        exponent = 12.0
    else:
        raise ValueError(f"unknown mode: {mode}")

    weights = [rng.random() ** exponent + 1e-15 for _ in range(vocab)]
    return _weights_to_counts(weights, total)


def cumulative_from_counts(counts):
    return codec.counts_to_cumulative(counts)


def sample_symbol(rng, cumulative, total=TOTAL):
    """Sample a positive-frequency symbol from a cumulative table."""
    return bisect.bisect_right(cumulative, rng.randrange(total))


def make_random_case(rng, num_symbols, vocab, total=TOTAL, mode="any"):
    """Return (symbols, cumulative_tables) for a random valid coding problem."""
    symbols = []
    tables = []
    for _ in range(num_symbols):
        if mode == "any":
            row_mode = rng.choice(("general", "general", "skewed", "uniform"))
        else:
            row_mode = mode
        counts = random_count_table(rng, vocab, total, row_mode)
        cumulative = cumulative_from_counts(counts)
        tables.append(cumulative)
        symbols.append(sample_symbol(rng, cumulative, total))
    return symbols, tables


# ---------------------------------------------------------------------------
# Unit and fuzz tests
# ---------------------------------------------------------------------------

class ArithmeticCodecTests(unittest.TestCase):
    def assert_power2_roundtrip(self, symbols, tables, total=TOTAL):
        """Check fast/reference bitstream equality and all decode combinations."""
        encoded_fast = codec.encode(
            symbols, tables, total=total, backend="fast", validate=True
        )
        encoded_reference = codec.encode(
            symbols, tables, total=total, backend="reference", validate=True
        )
        self.assertEqual(
            encoded_fast,
            encoded_reference,
            "fast and reference encoders must emit identical bitstreams",
        )

        self.assertEqual(
            codec.decode(encoded_fast, len(symbols), tables, total=total,
                         backend="fast", validate=True),
            symbols,
        )
        self.assertEqual(
            codec.decode(encoded_fast, len(symbols), tables, total=total,
                         backend="reference", validate=True),
            symbols,
        )
        self.assertEqual(
            codec.decode(encoded_reference, len(symbols), tables, total=total,
                         backend="fast", validate=True),
            symbols,
        )
        self.assertEqual(
            codec.decode(encoded_reference, len(symbols), tables, total=total,
                         backend="reference", validate=True),
            symbols,
        )
        return encoded_fast

    def test_empty_sequence(self):
        encoded = codec.encode([], [], total=TOTAL, backend="fast", validate=True)
        # The termination bit is one followed by seven zero padding bits.
        self.assertEqual(encoded, b"\x80")
        self.assertEqual(
            codec.decode(encoded, 0, [], total=TOTAL, backend="fast", validate=True),
            [],
        )
        self.assert_power2_roundtrip([], [], TOTAL)

    def test_single_symbol_and_vocab_one(self):
        row = [TOTAL]  # vocab=1; the only symbol always has all mass
        self.assert_power2_roundtrip([0], [row], TOTAL)
        self.assert_power2_roundtrip([0, 0, 0, 0], [row] * 4, TOTAL)

    def test_assorted_power_of_two_totals(self):
        rng = random.Random(1005)
        for total, vocab in ((1, 1), (16, 7), (256, 256), (1024, 31), (4096, 3)):
            symbols, tables = make_random_case(rng, 120, vocab, total, "any")
            with self.subTest(total=total, vocab=vocab):
                self.assert_power2_roundtrip(symbols, tables, total)

    def test_numpy_two_dimensional_tables_if_available(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed")

        num_symbols = 128
        vocab = 256
        counts = np.ones((num_symbols, vocab), dtype=np.uint32)
        winners = np.arange(num_symbols) % vocab
        counts[np.arange(num_symbols), winners] += TOTAL - vocab
        cumulative = np.cumsum(counts, axis=1, dtype=np.uint32)
        self.assertTrue(bool(np.all(cumulative[:, -1] == TOTAL)))
        symbols = [int(x) for x in winners]
        self.assert_power2_roundtrip(symbols, cumulative, TOTAL)

    def test_extreme_skew_and_zero_frequencies(self):
        rng = random.Random(1001)
        vocab = 256
        symbols = []
        tables = []
        for _ in range(200):
            counts = random_count_table(rng, vocab, TOTAL, "extreme")
            cumulative = cumulative_from_counts(counts)
            tables.append(cumulative)
            # Exactly one symbol has nonzero frequency in every row.
            symbols.append(next(
                index for index in range(vocab)
                if (cumulative[index] - (cumulative[index - 1] if index else 0)) > 0
            ))
        encoded = self.assert_power2_roundtrip(symbols, tables, TOTAL)
        # Rows with one certain symbol should cost essentially zero bits.
        self.assertLessEqual(len(encoded) * 8, len(symbols) // 4 + 16)

    def test_uniform_tables_vocab_256(self):
        rng = random.Random(1002)
        counts = random_count_table(rng, 256, TOTAL, "uniform")
        self.assertEqual(counts, [16] * 256)
        row = cumulative_from_counts(counts)
        symbols = [rng.randrange(256) for _ in range(512)]
        tables = [row] * len(symbols)
        encoded = self.assert_power2_roundtrip(symbols, tables, TOTAL)
        # Uniform 256-symbol coding should be close to 8 bits/symbol.
        self.assertGreaterEqual(len(encoded) * 8, 8 * len(symbols) - 16)
        self.assertLessEqual(len(encoded) * 8, 8 * len(symbols) + 16)

    def test_counts_format_and_callable_tables(self):
        rng = random.Random(1003)
        vocab = 17
        num_symbols = 257
        count_rows = [
            random_count_table(rng, vocab, TOTAL, "general")
            for _ in range(num_symbols)
        ]
        cumulative_rows = [cumulative_from_counts(row) for row in count_rows]
        symbols = [sample_symbol(rng, row, TOTAL) for row in cumulative_rows]

        encoded_counts = codec.encode(
            symbols,
            lambda pos: count_rows[pos],
            total=TOTAL,
            table_format="counts",
            backend="fast",
            validate=True,
        )
        encoded_cumulative = codec.encode(
            symbols,
            lambda pos: cumulative_rows[pos],
            total=TOTAL,
            table_format="cumulative",
            backend="fast",
            validate=True,
        )
        self.assertEqual(encoded_counts, encoded_cumulative)
        self.assertEqual(
            codec.decode(
                encoded_counts,
                len(symbols),
                lambda pos: count_rows[pos],
                total=TOTAL,
                table_format="counts",
                backend="reference",
                validate=True,
            ),
            symbols,
        )

    def test_non_power_of_two_total_uses_reference_in_auto(self):
        rng = random.Random(1004)
        total = 1000
        vocab = 13
        symbols, tables = make_random_case(rng, 300, vocab, total, "general")
        encoded_auto = codec.encode(symbols, tables, total=total, validate=True)
        encoded_reference = codec.encode(
            symbols, tables, total=total, backend="reference", validate=True
        )
        self.assertEqual(encoded_auto, encoded_reference)
        self.assertEqual(
            codec.decode(encoded_auto, len(symbols), tables, total=total, validate=True),
            symbols,
        )
        with self.assertRaises(ValueError):
            codec.encode(symbols, tables, total=total, backend="fast")

    def test_invalid_inputs_are_rejected(self):
        # Symbol 1 has zero frequency in this cumulative table.
        row = [TOTAL, TOTAL]
        with self.assertRaises(ValueError):
            codec.encode([1], [row], total=TOTAL, backend="fast")
        with self.assertRaises(ValueError):
            codec.encode([1], [row], total=TOTAL, backend="reference")

        with self.assertRaises(IndexError):
            codec.encode([2], [row], total=TOTAL, backend="fast")
        with self.assertRaises(IndexError):
            codec.encode([-1], [row], total=TOTAL, backend="fast")
        with self.assertRaises(ValueError):
            codec.encode([0], [], total=TOTAL, backend="fast")
        with self.assertRaises(ValueError):
            codec.encode([0], [[TOTAL - 1]], total=TOTAL, backend="fast", validate=True)
        with self.assertRaises(ValueError):
            codec.encode([0], [[0, TOTAL]], total=TOTAL, backend="fast")

    def test_seeded_fuzz_roundtrips(self):
        """Random round trips up to vocab 256 and sequence length 1000.

        Every trial checks both implementations, requires byte-identical output,
        and cross-decodes both directions.  Tables include uniform, skewed,
        zero-frequency-containing, and sometimes single-symbol vocabularies.
        """
        rng = random.Random(0xC0DEC0DE)
        num_trials = 180

        for trial in range(num_trials):
            vocab = rng.choice((1, 2, 3, 4, 7, 16, 31, 64, 256))
            if trial % 12 == 0:
                num_symbols = rng.randrange(500, 1001)
            elif trial % 5 == 0:
                num_symbols = rng.randrange(50, 250)
            else:
                num_symbols = rng.choice((0, 1, 2, 3, rng.randrange(4, 50)))

            total = rng.choice((16, 256, 1024, TOTAL))
            symbols, tables = make_random_case(rng, num_symbols, vocab, total, "any")
            with self.subTest(trial=trial, vocab=vocab, num_symbols=num_symbols, total=total):
                self.assert_power2_roundtrip(symbols, tables, total)


# ---------------------------------------------------------------------------
# Throughput benchmark
# ---------------------------------------------------------------------------

def benchmark_count_table(rng, vocab=VOCAB, total=TOTAL):
    """Make a skewed count table resembling neural-compression distributions.

    Every symbol receives one count, one random winner receives roughly 80-95%
    of the remaining mass, and the rest is assigned in random chunks.  When
    symbols are sampled from these tables, the entropy is typically around
    1.3-2.0 bits/symbol.
    """
    if total <= vocab:
        raise ValueError("benchmark expects total > vocab")
    counts = [1] * vocab
    remaining = total - vocab

    winner = rng.randrange(vocab)
    share = 0.80 + 0.15 * rng.random()
    winner_extra = int(remaining * share)
    counts[winner] += winner_extra
    remaining -= winner_extra

    while remaining:
        index = rng.randrange(vocab)
        chunk = 1 + int(rng.expovariate(1.0 / 20.0))
        if chunk > remaining:
            chunk = remaining
        counts[index] += chunk
        remaining -= chunk

    return counts


def make_benchmark_workload(num_symbols=100_000, vocab=VOCAB, total=TOTAL,
                            seed=20250308):
    """Create a deterministic skewed-table workload.

    Every position receives an independently generated cumulative table, and
    each symbol is sampled from its position's table.  Rows are compact
    stdlib ``array('H')`` objects rather than lists of Python ints; for the
    default 100,000 x 256 workload this keeps table storage near 51 MiB
    instead of hundreds of MiB.  Table generation is intentionally performed
    before the codec timings.
    """
    if total > 0xFFFF:
        raise ValueError("benchmark tables use array('H') and require total <= 65535")

    rng = random.Random(seed)
    symbols = []
    tables = []
    for _ in range(num_symbols):
        cumulative_list = cumulative_from_counts(
            benchmark_count_table(rng, vocab, total)
        )
        row = array("H", cumulative_list)
        tables.append(row)
        symbols.append(sample_symbol(rng, row, total))
    return symbols, tables


def _median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _time_encode(symbols, tables, backend, repeats=3):
    """Return (payload, median_seconds) over repeated encode measurements."""
    payload = None
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        current = codec.encode(symbols, tables, total=TOTAL, backend=backend)
        times.append(time.perf_counter() - start)
        if payload is None:
            payload = current
        elif current != payload:
            raise AssertionError(f"{backend} encoder produced nondeterministic output")
    return payload, _median(times)


def _time_decode(payload, num_symbols, tables, backend, repeats=3):
    """Return (decoded, median_seconds) over repeated decode measurements."""
    decoded = None
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        current = codec.decode(payload, num_symbols, tables, total=TOTAL, backend=backend)
        times.append(time.perf_counter() - start)
        if decoded is None:
            decoded = current
        elif current != decoded:
            raise AssertionError(f"{backend} decoder produced nondeterministic output")
    return decoded, _median(times)


def run_benchmark(num_symbols=100_000):
    print("\nGenerating benchmark workload ...")
    symbols, tables = make_benchmark_workload(num_symbols=num_symbols)

    print(f"Benchmarking {num_symbols:,} symbols (vocab={VOCAB}, total={TOTAL}) ...")
    reference_payload, reference_encode_time = _time_encode(symbols, tables, "reference")
    fast_payload, fast_encode_time = _time_encode(symbols, tables, "fast")

    if fast_payload != reference_payload:
        raise AssertionError("fast and reference benchmark bitstreams differ")

    fast_decoded, fast_decode_time = _time_decode(fast_payload, num_symbols, tables, "fast")
    if fast_decoded != symbols:
        raise AssertionError("fast benchmark decode round trip failed")
    reference_decoded, reference_decode_time = _time_decode(
        reference_payload, num_symbols, tables, "reference"
    )
    if reference_decoded != symbols:
        raise AssertionError("reference benchmark decode round trip failed")

    compressed_bits = len(fast_payload) * 8
    bits_per_symbol = compressed_bits / num_symbols

    def encode_report(name, elapsed):
        symbols_per_sec = num_symbols / elapsed
        compressed_bits_per_sec = compressed_bits / elapsed
        print(
            f"{name:18s}: {symbols_per_sec:12,.0f} symbols/sec, "
            f"{compressed_bits_per_sec:14,.0f} output bits/sec "
            f"({elapsed:.3f} sec)"
        )
        return symbols_per_sec, compressed_bits_per_sec

    def decode_report(name, elapsed):
        symbols_per_sec = num_symbols / elapsed
        print(f"{name:18s}: {symbols_per_sec:12,.0f} symbols/sec ({elapsed:.3f} sec)")
        return symbols_per_sec

    print(
        f"Compressed size      : {len(fast_payload):,} bytes "
        f"({compressed_bits:,} bits, {bits_per_symbol:.3f} bits/symbol)"
    )
    print("ENCODE THROUGHPUT (median of 3 runs)")
    ref_enc = encode_report("reference encode", reference_encode_time)
    fast_enc = encode_report("fast encode", fast_encode_time)
    print(f"encode speedup       : {fast_enc[0] / ref_enc[0]:.2f}x")

    print("DECODE THROUGHPUT (informational, median of 3 runs)")
    decode_report("reference decode", reference_decode_time)
    decode_report("fast decode", fast_decode_time)

    return {
        "compressed_bits": compressed_bits,
        "bits_per_symbol": bits_per_symbol,
        "reference_encode_symbols_per_sec": ref_enc[0],
        "reference_encode_bits_per_sec": ref_enc[1],
        "fast_encode_symbols_per_sec": fast_enc[0],
        "fast_encode_bits_per_sec": fast_enc[1],
    }


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ArithmeticCodecTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    if not run_tests():
        raise SystemExit(1)
    print("\nALL ROUNDTRIP TESTS PASSED")
    run_benchmark()
