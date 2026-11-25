"""PAQ/cmix-style online context experts and an adaptive byte mixer.

The module is deliberately independent of torch/numba and uses only Python plus
numpy.  It implements three families of online byte predictors:

* exact-match experts for context lengths 4, 8, 16, and 32 bytes;
* sparse continuation-count n-gram experts for orders 2, 4, 8, and 16;
* an interpolated backoff n-gram expert for orders 1 through 4.

The :class:`Mixer` combines those experts (and, optionally, one externally
supplied distribution such as a transformer predictive distribution) by linear
mixing.  After every byte it performs the exponentiated-weights update

    log w_j <- log w_j + eta * log p_j(x)

followed by clipping to a small floor and renormalization.  Everything is
streaming: ``prob()`` never uses the byte being predicted, and ``update(byte)``
is the only operation that reveals that byte to the model.

The implementation is deterministic.  Hash-table probing, collision
replacement, count rescaling, floating-point operations, and tie handling are
all fixed and data-independent in their ordering.  No random number generator
or wall-clock state is used by the model.

Performance notes
-----------------
The hot path uses fixed-size numpy arrays rather than Python dictionaries of
continuations.  Continuation counts are stored sparsely: a small inline array
per hash slot plus a rare overflow dictionary for high-entropy low-order
contexts.  ``prob()`` returns a reference to the mixer's reusable output buffer;
copy it if it must live beyond the next ``prob()`` call.  This avoids a
256-element allocation at every byte.

The rolling hashes for orders 16 and 32 are 64-bit polynomial fingerprints.
Orders 1, 2, 3, 4, and 8 fit exactly in 64 bits and therefore have no key
fingerprint collisions (ordinary hash-table collisions are still resolved).
"""

from __future__ import annotations

import math
from io import BytesIO
from typing import Callable, Iterable, Iterator, Optional, Sequence, Union

import numpy as np


__all__ = [
    "ExactMatchExpert",
    "SparseNGramExpert",
    "BackoffNGramExpert",
    "Mixer",
    "MixerBatch",
    "FREQ_TOTAL",
    "prob_to_counts",
    "prob_to_cumulative",
    "adaptive_encode",
    "adaptive_decode",
]


_MASK64 = (1 << 64) - 1
# FNV's odd prime is a convenient invertible multiplier modulo 2^64.  The
# exact multiplicative constant is not important for correctness, but fixing it
# is essential for cross-process determinism.
_ROLL_BASE = 1099511628211
_ROLL_POW16 = pow(_ROLL_BASE, 15, 1 << 64)
_ROLL_POW32 = pow(_ROLL_BASE, 31, 1 << 64)
_COUNT_MAX = 255

# Arithmetic-coder frequency total shared with the neural codec.  2^24
# keeps every byte positive while making the maximum representable
# probability (FREQ_TOTAL-255)/FREQ_TOTAL = 99.9985%.
FREQ_TOTAL = 1 << 24


def _u64(x: int) -> int:
    return int(x) & _MASK64


def _roll_hash(h: int, outgoing: int, incoming: int, powbase: int) -> int:
    """Slide a polynomial rolling hash by one byte modulo 2^64."""
    return ((int(h) - int(outgoing) * powbase) * _ROLL_BASE + int(incoming)) & _MASK64


def _mix64(x: int) -> int:
    """SplitMix64-style finalizer for open-addressed context-table indices."""
    x = int(x) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


class _ZeroOrderModel:
    """Shared adaptive byte-order-zero prior used as the smooth backoff mass.

    Using a single shared prior is important for both compression and speed:
    every conditional expert can decompose its smooth component as a scalar
    coefficient times this distribution, and the mixer then materializes that
    dense distribution only once per byte instead of once per expert.
    """

    def __init__(self, alpha: float = 0.25):
        self.alpha = float(alpha)
        if self.alpha <= 0.0:
            raise ValueError("zero-order alpha must be positive")
        self.counts = np.zeros(256, dtype=np.uint32)
        self.total = 0
        self.probs = np.full(256, 1.0 / 256.0, dtype=np.float64)

    def compute(self, out: np.ndarray) -> np.ndarray:
        np.add(self.counts, self.alpha, out=out)
        out *= 1.0 / (float(self.total) + 256.0 * self.alpha)
        return out

    def update(self, byte: int) -> None:
        self.counts[int(byte)] = int(self.counts[int(byte)]) + 1
        self.total += 1


class _DenseOrder2Counts:
    """Exact dense continuation counts for two-byte contexts.

    Order 2 is special: there are only 65,536 possible contexts, so an exact
    dense table is smaller and much faster than a sparse hash table with
    high-entropy overflow chains.  Semantically it is the same count model:
    uint8 counts with deterministic halving when a continuation count would
    overflow.  The sparse order-2 expert and the backoff order-2 component
    share one instance so the statistics are updated exactly once.
    """

    def __init__(self):
        self.counts = np.zeros((65536, 256), dtype=np.uint8)
        self.total = np.zeros(65536, dtype=np.uint32)

    def increment(self, context: int, byte: int) -> None:
        context = int(context)
        byte = int(byte)
        row = self.counts[context]
        if int(row[byte]) == _COUNT_MAX:
            row >>= 1
            self.total[context] = int(row.sum())
        row[byte] = int(row[byte]) + 1
        self.total[context] = int(self.total[context]) + 1

class _SparseCountTable:
    """Fixed-memory open-addressed context table with sparse continuations.

    ``keys`` contains exact context keys/fingerprints.  ``total`` doubles as
    the occupied flag because an occupied context always has total >= 1 after
    its first continuation update.  A newly inserted context has total zero for
    the brief interval between insertion and increment, but insertion and
    increment always happen together in :meth:`increment_prepared`, so probing
    never observes that transient state from another call.

    The first ``cap`` distinct continuations are stored inline.  Additional
    continuations go into a per-slot Python dictionary.  Thus counts remain
    sparse but no continuation is silently dropped.  Count bytes are uint8;
    when one would overflow, all counts in that context are halved (an exact,
    deterministic analog of the count rescaling used by PAQ-style models).
    """

    def __init__(self, slots: int, cap: int, match: bool = False):
        slots = int(slots)
        if slots < 16 or slots & (slots - 1):
            raise ValueError("slots must be a power of two and at least 16")
        if not 1 <= int(cap) <= 32:
            raise ValueError("cap must be in [1, 32]")
        self.slots = slots
        self.mask = slots - 1
        self.cap = int(cap)
        self.keys = np.zeros(slots, dtype=np.uint64)
        self.used = np.zeros(slots, dtype=np.uint8)
        self.total = np.zeros(slots, dtype=np.uint32)
        self.nentry = np.zeros(slots, dtype=np.uint8)
        self.ebytes = np.zeros((slots, self.cap), dtype=np.uint8)
        self.ecount = np.zeros((slots, self.cap), dtype=np.uint8)
        self.overflow = {}
        # Optional exact-match metadata.  Sharing these arrays with the
        # continuation table is what allows the exact and count experts for a
        # given order to reuse a single hash probe at every byte.
        if match:
            self.positions = np.zeros(slots, dtype=np.uint64)
            self.confirmations = np.zeros(slots, dtype=np.uint8)
        else:
            self.positions = None
            self.confirmations = None

        # Probe cache.  prepare/prob operations are always followed by at most
        # one update for the same key on a given stream, so retaining the probe
        # result avoids a second hash-table walk in the hot update path without
        # making prediction itself mutating.
        self._probe_key = -1
        self._probe_slot = -1
        self._probe_insert = -1
        self._probe_replace = False

    def probe(self, key: int) -> int:
        """Return the slot for ``key`` or -1, and cache insertion information."""
        key = int(key) & _MASK64
        # Exact, sparse, and backoff views over the same table often prepare the
        # same context key several times for one byte.  Updates never relocate a
        # key, so this one-entry cache is valid and eliminates those duplicate
        # probe chains.
        if key == self._probe_key:
            return self._probe_slot
        i0 = _mix64(key) & self.mask
        i = i0
        keys = self.keys
        used = self.used
        mask = self.mask
        while True:
            if used[i] == 0:
                self._probe_key = key
                self._probe_slot = -1
                self._probe_insert = i
                self._probe_replace = False
                return -1
            if keys[i] == key:
                self._probe_key = key
                self._probe_slot = i
                self._probe_insert = i
                self._probe_replace = False
                return i
            i = (i + 1) & mask
            if i == i0:
                # The table is completely full.  Reuse the initial probe slot.
                # Replacement never creates an empty cell, so existing linear
                # probe chains remain traversable; the evicted context simply
                # loses its counts.  This bounded-memory policy is deterministic.
                self._probe_key = key
                self._probe_slot = -1
                self._probe_insert = i0
                self._probe_replace = True
                return -1

    def slot_for_update(self, key: int) -> int:
        """Return an occupied slot for key, inserting/replacing if needed."""
        key = int(key) & _MASK64
        if self._probe_key != key:
            self.probe(key)
        slot = self._probe_slot
        if slot >= 0:
            return slot

        slot = self._probe_insert
        if self._probe_replace:
            self.overflow.pop(slot, None)
        self.keys[slot] = key
        self.used[slot] = 1
        self.total[slot] = 0
        self.nentry[slot] = 0
        if self.positions is not None:
            self.positions[slot] = 0
            self.confirmations[slot] = 0
        # Mark the probe cache as a hit now that the key has been inserted.
        self._probe_slot = slot
        self._probe_replace = False
        return slot

    def entries(self, slot: int):
        """Yield (byte, count) pairs for an occupied slot."""
        m = int(self.nentry[slot])
        bs = self.ebytes[slot]
        cs = self.ecount[slot]
        for r in range(m):
            yield int(bs[r]), int(cs[r])
        over = self.overflow.get(slot)
        if over is not None:
            for item in over.items():
                yield item

    def entry_count(self, slot: int, byte: int) -> int:
        """Return the count for one continuation byte in a slot."""
        byte = int(byte)
        m = int(self.nentry[slot])
        bs = self.ebytes[slot]
        cs = self.ecount[slot]
        for r in range(m):
            if int(bs[r]) == byte:
                return int(cs[r])
        over = self.overflow.get(slot)
        if over is not None:
            return int(over.get(byte, 0))
        return 0

    def _rescale(self, slot: int) -> None:
        """Halve all counts in one context, dropping zero-count entries."""
        bs = self.ebytes[slot]
        cs = self.ecount[slot]
        m = int(self.nentry[slot])
        write = 0
        newtotal = 0
        for r in range(m):
            c = int(cs[r]) >> 1
            if c:
                if write != r:
                    bs[write] = bs[r]
                # Always store the halved count, including the write == r case.
                cs[write] = c
                newtotal += c
                write += 1
        self.nentry[slot] = write

        over = self.overflow.get(slot)
        if over is not None:
            for b, old in list(over.items()):
                c = int(old) >> 1
                if c:
                    over[b] = c
                    newtotal += c
                else:
                    del over[b]
            if not over:
                self.overflow.pop(slot, None)

        # A rescale is triggered only when one count is at _COUNT_MAX, so at
        # least that halved count remains and newtotal cannot be zero.
        self.total[slot] = newtotal

    def increment(self, slot: int, byte: int) -> None:
        """Add one observation of ``byte`` in an already occupied slot."""
        byte = int(byte)
        m = int(self.nentry[slot])
        bs = self.ebytes[slot]
        cs = self.ecount[slot]

        fixed_index = -1
        fixed_count = 0
        for r in range(m):
            if int(bs[r]) == byte:
                fixed_index = r
                fixed_count = int(cs[r])
                break

        if fixed_index >= 0:
            if fixed_count == _COUNT_MAX:
                self._rescale(slot)
                self.increment(slot, byte)
                return
            cs[fixed_index] = fixed_count + 1
            self.total[slot] = int(self.total[slot]) + 1
            return

        over = self.overflow.get(slot)
        if over is not None and byte in over:
            over[byte] = int(over[byte]) + 1
            self.total[slot] = int(self.total[slot]) + 1
            return

        if m < self.cap:
            bs[m] = byte
            cs[m] = 1
            self.nentry[slot] = m + 1
        else:
            if over is None:
                over = {}
                self.overflow[slot] = over
            over[byte] = 1
        self.total[slot] = int(self.total[slot]) + 1


class ExactMatchExpert:
    """Exact-match predictor for one context length.

    The underlying table is the same fixed-size hash table used by the sparse
    continuation-count experts.  In addition to counts it stores the most
    recent starting position of the context and a small count of consecutive
    successful confirmations.  On a hit, the byte following that previous
    occurrence is used as the point prediction.  The concentration is a
    logistic function of ``log(order)`` and ``log(1+confirmations)``, so
    confidence increases smoothly but never quite reaches certainty.
    """

    _CTX_INDEX = {4: 3, 8: 4, 16: 5, 32: 6}

    def __init__(
        self,
        order: int,
        slots: int = 1 << 19,
        logit_per_hit: float = 0.85,
        table: Optional[_SparseCountTable] = None,
        update_match: bool = True,
    ):
        if order not in self._CTX_INDEX:
            raise ValueError("exact-match order must be one of 4, 8, 16, 32")
        self.order = int(order)
        self.name = f"exact{order}"
        self.table = table if table is not None else _SparseCountTable(slots, 1, match=True)
        if self.table.positions is None:
            raise ValueError("exact-match table must have match metadata")
        self.update_match = bool(update_match)
        self.logit_per_hit = float(logit_per_hit)
        self._order_logit = math.log(float(order) / 3.0)

        self.valid = False
        self.key = 0
        self.slot = -1
        self.base_coeff = 1.0
        self.spike_mass = 0.0
        self.pred_byte = -1
        self.q0 = None

    def prepare(self, contexts, pos: int, history: bytearray, prior=None) -> None:
        self.q0 = prior
        self.valid = pos >= self.order
        self.key = contexts[self._CTX_INDEX[self.order]]
        self.base_coeff = 1.0
        self.spike_mass = 0.0
        self.pred_byte = -1
        self.slot = -1
        if not self.valid:
            return

        if self.order == 2:
            dense = self.dense2
            row = dense.counts[self.key]
            self.n = int(dense.total[self.key])
            pseudototal = 256.0 * self.alpha
            self.den = float(self.n) + pseudototal
            basecoeff = pseudototal / self.den
            self.raw_base_coeff = basecoeff
            self.base_coeff = basecoeff
            self.slot = self.key if self.n else -1
            if self.log_bias:
                # Optional dense evaluation used only for order 2.  It is slower
                # than the sparse path but exactly implements the requested
                # delta_j = lambda*log(1+c_j/alpha) log-space bias.
                if self.q0 is None:
                    self.dense_dist.fill(basecoeff / 256.0)
                else:
                    np.multiply(self.q0, basecoeff, out=self.dense_dist)
                np.multiply(row, 1.0 / self.den, out=self.dense_tmp)
                self.dense_dist += self.dense_tmp
                if self.log_bias:
                    # multiplier is exactly one for c=0, so applying it densely
                    # does not alter zero-count bytes.
                    np.multiply(row, 1.0 / self.alpha, out=self.dense_tmp)
                    self.dense_tmp += 1.0
                    np.log(self.dense_tmp, out=self.dense_tmp)
                    self.dense_tmp *= self.log_bias
                    np.exp(self.dense_tmp, out=self.dense_tmp)
                    self.dense_dist *= self.dense_tmp
                z = float(self.dense_dist.sum())
                self.dense_dist *= 1.0 / z
                self.base_coeff = 0.0
            return

        slot = self.table.probe(self.key)
        if slot < 0:
            return
        self.slot = slot
        start = int(self.table.positions[slot]) - 1
        following = start + self.order
        # The guard is redundant for uncorrupted streams but prevents an
        # overlapped/not-yet-known continuation from being used if a caller
        # violates the update protocol.  It also handles exact-only slots whose
        # position metadata was just cleared by collision replacement.
        if start < 0 or following >= pos:
            return

        pred = int(history[following])
        hits = int(self.table.confirmations[slot])
        logit = self._order_logit + self.logit_per_hit * math.log1p(hits)
        q = 1.0 / (1.0 + math.exp(-logit))
        if q > 0.995:
            q = 0.995
        self.pred_byte = pred
        self.spike_mass = q
        self.base_coeff = 1.0 - q

    def add_mix(self, out: np.ndarray, weight: float, scratch: np.ndarray) -> None:
        if self.pred_byte >= 0:
            out[self.pred_byte] += weight * self.spike_mass

    def prob_byte(self, byte: int) -> float:
        byte = int(byte)
        smooth = float(self.q0[byte]) if self.q0 is not None else (1.0 / 256.0)
        p = self.base_coeff * smooth
        if byte == self.pred_byte:
            p += self.spike_mass
        return p

    def update(self, byte: int, pos: int, history: bytearray) -> None:
        if not self.valid or not self.update_match:
            return
        byte = int(byte)
        table = self.table
        slot = table.slot_for_update(self.key)
        old_start = int(table.positions[slot]) - 1
        old_following = old_start + self.order
        good = False
        if old_start >= 0 and old_following < pos:
            good = int(history[old_following]) == byte
        if good:
            hits = int(table.confirmations[slot])
            table.confirmations[slot] = min(255, hits + 1)
        else:
            table.confirmations[slot] = 0
        table.positions[slot] = pos - self.order + 1


class SparseNGramExpert:
    """Sparse continuation-count n-gram expert.

    The base distribution is add-alpha smoothed, ``(c_j+alpha)/(n+256 alpha)``.
    If ``log_bias`` is nonzero, the log probability of continuation ``j`` is
    additionally biased by ``log_bias * log(1+c_j/alpha)`` and the distribution
    is renormalized, implementing the optional log-scale bias delta_j requested
    by the project specification.
    """

    _CTX_INDEX = {2: 1, 4: 3, 8: 4, 16: 5}
    _DEFAULT_SLOTS = {2: 1 << 20, 4: 1 << 20, 8: 1 << 20, 16: 1 << 21}
    _DEFAULT_CAP = {2: 4, 4: 2, 8: 1, 16: 1}

    def __init__(
        self,
        order: int,
        slots: Optional[int] = None,
        cap: Optional[int] = None,
        alpha: float = 0.0005,
        log_bias: float = 0.0,
        table: Optional[_SparseCountTable] = None,
        update_counts: bool = True,
        dense2: Optional[_DenseOrder2Counts] = None,
    ):
        if order not in self._CTX_INDEX:
            raise ValueError("sparse n-gram order must be one of 2, 4, 8, 16")
        self.order = int(order)
        self.name = f"sparse{order}"
        self.alpha = float(alpha)
        if self.alpha <= 0.0:
            raise ValueError("alpha must be positive")
        self.log_bias = float(log_bias)
        self.dense2 = dense2 if dense2 is not None else (_DenseOrder2Counts() if order == 2 else None)
        if order == 2:
            self.table = None
        else:
            self.table = table if table is not None else _SparseCountTable(
                self._DEFAULT_SLOTS[order] if slots is None else slots,
                self._DEFAULT_CAP[order] if cap is None else cap,
            )
        self.update_counts = bool(update_counts)
        self.dense_dist = np.empty(256, dtype=np.float64) if order == 2 and self.log_bias else None
        self.dense_tmp = np.empty(256, dtype=np.float64) if order == 2 and self.log_bias else None

        self.valid = False
        self.key = 0
        self.slot = -1
        self.n = 0
        self.base_coeff = 1.0
        self.den = 256.0 * self.alpha
        self.entries_list = []
        self.renorm = 1.0
        self.boosts = []
        self.q0 = None
        self.raw_base_coeff = 1.0

    def prepare(self, contexts, pos: int, history: bytearray, prior=None) -> None:
        del history  # continuation-count experts need only the streamed context
        self.q0 = prior
        self.valid = pos >= self.order
        self.key = contexts[self._CTX_INDEX[self.order]]
        self.slot = -1
        self.n = 0
        self.base_coeff = 1.0
        self.raw_base_coeff = 1.0
        self.den = 256.0 * self.alpha
        self.entries_list = []
        self.renorm = 1.0
        self.boosts = []
        if not self.valid:
            return

        if self.order == 2:
            dense = self.dense2
            row = dense.counts[self.key]
            self.n = int(dense.total[self.key])
            pseudototal = 256.0 * self.alpha
            self.den = float(self.n) + pseudototal
            basecoeff = pseudototal / self.den
            self.raw_base_coeff = basecoeff
            self.base_coeff = basecoeff
            self.slot = self.key if self.n else -1
            if self.log_bias:
                if self.q0 is None:
                    self.dense_dist.fill(basecoeff / 256.0)
                else:
                    np.multiply(self.q0, basecoeff, out=self.dense_dist)
                np.multiply(row, 1.0 / self.den, out=self.dense_tmp)
                self.dense_dist += self.dense_tmp
                np.multiply(row, 1.0 / self.alpha, out=self.dense_tmp)
                self.dense_tmp += 1.0
                np.log(self.dense_tmp, out=self.dense_tmp)
                self.dense_tmp *= self.log_bias
                np.exp(self.dense_tmp, out=self.dense_tmp)
                self.dense_dist *= self.dense_tmp
                z = float(self.dense_dist.sum())
                self.dense_dist *= 1.0 / z
                self.base_coeff = 0.0
            return

        slot = self.table.probe(self.key)
        if slot < 0:
            return
        self.slot = slot
        self.n = int(self.table.total[slot])
        pseudototal = 256.0 * self.alpha
        self.den = float(self.n) + pseudototal
        # Dirichlet-smoothed count distribution with total pseudocount
        # 256*alpha distributed according to the shared order-zero prior:
        #     p_j = (c_j + alpha*q0_j*256) / (n + 256*alpha)
        # For log_bias=0 this decomposes exactly into
        # base_coeff*q0 plus sparse nonnegative continuation extras.
        basecoeff = pseudototal / self.den
        self.raw_base_coeff = basecoeff
        self.base_coeff = basecoeff

        # The common zero-log-bias path intentionally does not materialize the
        # continuation list: iterating the fixed numpy rows twice is much
        # cheaper than constructing a Python list and generator at every byte.
        if self.log_bias:
            self.entries_list = list(self.table.entries(slot))
            self.boosts = []
            occupied_prior = 0.0
            boosted_sum = 0.0
            for b, c in self.entries_list:
                q = float(self.q0[b]) if self.q0 is not None else (1.0 / 256.0)
                boost = math.exp(self.log_bias * math.log1p(float(c) / self.alpha))
                self.boosts.append(boost)
                occupied_prior += q
                boosted_sum += (basecoeff * q + float(c) / self.den) * boost
            z = basecoeff * (1.0 - occupied_prior) + boosted_sum
            self.renorm = 1.0 / z
            self.base_coeff = basecoeff * self.renorm
        else:
            self.entries_list = []

    def add_mix(self, out: np.ndarray, weight: float, scratch: np.ndarray) -> None:
        if self.order == 2:
            if self.log_bias:
                np.multiply(self.dense_dist, weight, out=scratch)
                out += scratch
            elif self.slot >= 0:
                np.multiply(self.dense2.counts[self.key], weight / self.den, out=scratch)
                out += scratch
            return
        slot = self.slot
        if slot < 0:
            return
        table = self.table
        if self.log_bias:
            basecoeff = self.raw_base_coeff
            renorm = self.renorm
            for idx, (b, c) in enumerate(self.entries_list):
                q = float(self.q0[b]) if self.q0 is not None else (1.0 / 256.0)
                boost = self.boosts[idx]
                extra = ((boost - 1.0) * basecoeff * q + boost * float(c) / self.den) * renorm
                out[b] += weight * extra
            return

        scale = weight / self.den
        m = int(table.nentry[slot])
        bs = table.ebytes[slot]
        cs = table.ecount[slot]
        for r in range(m):
            out[int(bs[r])] += scale * int(cs[r])
        over = table.overflow.get(slot)
        if over is not None:
            for b, c in over.items():
                out[b] += scale * c

    def prob_byte(self, byte: int) -> float:
        byte = int(byte)
        smooth = float(self.q0[byte]) if self.q0 is not None else (1.0 / 256.0)
        p = self.base_coeff * smooth
        if self.order == 2:
            if self.log_bias:
                return float(self.dense_dist[byte])
            if self.slot >= 0:
                c = int(self.dense2.counts[self.key, byte])
                if c:
                    p += float(c) / self.den
            return p
        slot = self.slot
        if slot < 0:
            return p
        if self.log_bias:
            for idx, (b, c) in enumerate(self.entries_list):
                if b == byte:
                    q = smooth
                    boost = self.boosts[idx]
                    extra = ((boost - 1.0) * self.raw_base_coeff * q + boost * float(c) / self.den) * self.renorm
                    p += extra
                    break
            return p

        table = self.table
        m = int(table.nentry[slot])
        bs = table.ebytes[slot]
        cs = table.ecount[slot]
        c = 0
        for r in range(m):
            if int(bs[r]) == byte:
                c = int(cs[r])
                break
        else:
            over = table.overflow.get(slot)
            if over is not None:
                c = int(over.get(byte, 0))
        if c:
            p += float(c) / self.den
        return p

    def update(self, byte: int, pos: int, history: bytearray) -> None:
        del pos, history
        if not self.valid or not self.update_counts:
            return
        if self.order == 2:
            self.dense2.increment(self.key, int(byte))
            return
        slot = self.table.slot_for_update(self.key)
        self.table.increment(slot, int(byte))


class BackoffNGramExpert:
    """Jelinek-Mercer interpolated backoff expert for orders 1..4.

    For order k, ``lambda_k = n_k/(n_k+5)``.  The recursive interpolation is
    algebraically expanded into a uniform component plus four count/MLE
    components.  Orders 1 and 2 use dense byte-count rows; orders 3 and 4 use
    sparse hash tables.  Counts are uint8 with deterministic halving on
    overflow, just as in the sparse experts.
    """

    def __init__(
        self,
        sparse_slots: int = 1 << 19,
        table4: Optional[_SparseCountTable] = None,
        update_table4: bool = True,
        dense2: Optional[_DenseOrder2Counts] = None,
        update_dense2: bool = True,
    ):
        self.name = "backoff1-4"
        self.count1 = np.zeros((256, 256), dtype=np.uint8)
        self.n1 = np.zeros(256, dtype=np.uint32)
        self.dense2 = dense2 if dense2 is not None else _DenseOrder2Counts()
        self.count2 = self.dense2.counts
        self.n2 = self.dense2.total
        self.update_dense2 = bool(update_dense2)
        self.table3 = _SparseCountTable(sparse_slots, 2)
        self.table4 = table4 if table4 is not None else _SparseCountTable(sparse_slots, 2)
        self.update_table4 = bool(update_table4)

        self.valid_mask = 0
        self.k1 = self.k2 = self.k3 = self.k4 = 0
        self.n = [0, 0, 0, 0, 0]
        self.coef = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.mlecoef = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.base_coeff = 1.0
        self.q0 = None
        self.entries3 = []
        self.entries4 = []
        self.slot3 = -1
        self.slot4 = -1

    @staticmethod
    def _bump_dense(counts: np.ndarray, totals: np.ndarray, context: int, byte: int) -> None:
        row = counts[context]
        if int(row[byte]) == _COUNT_MAX:
            row >>= 1
            totals[context] = int(row.sum())
        row[byte] = int(row[byte]) + 1
        totals[context] = int(totals[context]) + 1

    def prepare(self, contexts, pos: int, history: bytearray, prior=None) -> None:
        del history
        self.q0 = prior
        self.k1 = contexts[0]
        self.k2 = contexts[1]
        self.k3 = contexts[2]
        self.k4 = contexts[3]

        n1 = int(self.n1[self.k1]) if pos >= 1 else 0
        n2 = int(self.n2[self.k2]) if pos >= 2 else 0
        self.slot3 = self.table3.probe(self.k3) if pos >= 3 else -1
        self.slot4 = self.table4.probe(self.k4) if pos >= 4 else -1
        n3 = int(self.table3.total[self.slot3]) if self.slot3 >= 0 else 0
        n4 = int(self.table4.total[self.slot4]) if self.slot4 >= 0 else 0
        self.n = [0, n1, n2, n3, n4]

        # Expand the recursive interpolation:
        # p = l4*m4 + (1-l4)*(l3*m3 + (1-l3)*(l2*m2 + (1-l2)*(l1*m1 + (1-l1)*U)))
        rem = 1.0
        coef = [0.0, 0.0, 0.0, 0.0, 0.0]
        for k in (4, 3, 2, 1):
            nk = self.n[k]
            lam = float(nk) / (float(nk) + 5.0) if nk else 0.0
            coef[k] = rem * lam
            rem *= (1.0 - lam)
        self.coef = coef
        self.base_coeff = rem
        self.mlecoef = [0.0] + [
            coef[k] / float(self.n[k]) if self.n[k] else 0.0
            for k in (1, 2, 3, 4)
        ]

    def add_mix(self, out: np.ndarray, weight: float, scratch: np.ndarray) -> None:
        c = self.mlecoef[1] * weight
        if c:
            np.multiply(self.count1[self.k1], c, out=scratch)
            out += scratch
        c = self.mlecoef[2] * weight
        if c:
            np.multiply(self.count2[self.k2], c, out=scratch)
            out += scratch
        c = self.mlecoef[3] * weight
        if c and self.slot3 >= 0:
            table = self.table3
            slot = self.slot3
            m = int(table.nentry[slot])
            bs = table.ebytes[slot]
            cs = table.ecount[slot]
            for r in range(m):
                out[int(bs[r])] += c * int(cs[r])
            over = table.overflow.get(slot)
            if over is not None:
                for b, cnt in over.items():
                    out[b] += c * cnt
        c = self.mlecoef[4] * weight
        if c and self.slot4 >= 0:
            table = self.table4
            slot = self.slot4
            m = int(table.nentry[slot])
            bs = table.ebytes[slot]
            cs = table.ecount[slot]
            for r in range(m):
                out[int(bs[r])] += c * int(cs[r])
            over = table.overflow.get(slot)
            if over is not None:
                for b, cnt in over.items():
                    out[b] += c * cnt

    def prob_byte(self, byte: int) -> float:
        byte = int(byte)
        smooth = float(self.q0[byte]) if self.q0 is not None else (1.0 / 256.0)
        p = self.base_coeff * smooth
        if self.mlecoef[1]:
            p += self.mlecoef[1] * int(self.count1[self.k1, byte])
        if self.mlecoef[2]:
            p += self.mlecoef[2] * int(self.count2[self.k2, byte])
        if self.mlecoef[3] and self.slot3 >= 0:
            c3 = self.table3.entry_count(self.slot3, byte)
            if c3:
                p += self.mlecoef[3] * c3
        if self.mlecoef[4] and self.slot4 >= 0:
            c4 = self.table4.entry_count(self.slot4, byte)
            if c4:
                p += self.mlecoef[4] * c4
        return p

    def update(self, byte: int, pos: int, history: bytearray) -> None:
        del history
        byte = int(byte)
        if pos >= 1:
            self._bump_dense(self.count1, self.n1, self.k1, byte)
        if pos >= 2 and self.update_dense2:
            self.dense2.increment(self.k2, byte)
        if pos >= 3:
            slot = self.table3.slot_for_update(self.k3)
            self.table3.increment(slot, byte)
        if pos >= 4 and self.update_table4:
            slot = self.table4.slot_for_update(self.k4)
            self.table4.increment(slot, byte)


class Mixer:
    """Streaming adaptive linear mixture of byte-context experts.

    Parameters
    ----------
    eta:
        Exponentiated-weights learning rate.  Values around 0.5-1.0 adapt
        quickly; smaller values are smoother.
    weight_floor:
        Minimum unnormalized weight applied after every exponentiated update.
        This keeps every expert recoverable/alive in the linear mixture.
    external:
        If true, reserve one additional expert slot for an externally supplied
        256-way distribution (for example a transformer output).  If no
        distribution is supplied at a position, that expert is exactly uniform.
    use_exact, use_sparse, use_backoff:
        Enable the built-in expert families.

    Streaming protocol
    ------------------
    ``p = mixer.prob(external=None)`` returns the distribution for the next
    byte.  After coding/decoding that byte, call ``mixer.update(byte)`` exactly
    once.  Calling ``update`` without a preceding ``prob`` raises an error;
    this prevents accidental encode/decode skew.

    The returned array is the mixer's internal reusable buffer and remains
    valid only until the next ``prob`` call.  Pass ``copy=True`` if ownership is
    required.  The distribution is always strictly positive because every
    built-in expert retains a uniform component.
    """

    def __init__(
        self,
        eta: float = 0.7,
        weight_floor: float = 0.02,
        external: bool = False,
        use_exact: bool = True,
        use_sparse: bool = True,
        use_backoff: bool = True,
        sparse_alpha: float = 0.0005,
        sparse_log_bias: float = 0.0,
        exact_slots: Optional[dict] = None,
        sparse_slots: Optional[dict] = None,
    ):
        self.eta = float(eta)
        if self.eta < 0.0:
            raise ValueError("eta must be nonnegative")
        self.weight_floor = float(weight_floor)
        if not 0.0 <= self.weight_floor < 0.25:
            raise ValueError("weight_floor must be in [0, 0.25)")

        self.history = bytearray()
        self.pos = 0
        self._c8 = 0
        self._h16 = 0
        self._h32 = 0

        exact_slots = {} if exact_slots is None else dict(exact_slots)
        sparse_slots = {} if sparse_slots is None else dict(sparse_slots)

        # Exact and continuation-count experts for the same order share one
        # fixed-size open-addressed table.  Besides halving memory, this means
        # exact4/sparse4 (etc.) all reuse the same probe result at a position.
        # Continuation counts are sufficient statistics and hence are updated
        # exactly once centrally, even when both a sparse expert and backoff
        # expert read them.
        table_orders = set()
        if use_exact:
            table_orders.update((4, 8, 16, 32))
        if use_sparse:
            table_orders.update((4, 8, 16))
        if use_backoff:
            table_orders.add(4)
        default_slots = {
            2: 1 << 20,
            4: 1 << 20,
            8: 1 << 20,
            16: 1 << 21,
            32: 1 << 20,
        }
        default_cap = {2: 4, 4: 2, 8: 1, 16: 1, 32: 1}
        self.tables = {}
        for order in sorted(table_orders):
            slots = sparse_slots.get(order, exact_slots.get(order, default_slots[order]))
            self.tables[order] = _SparseCountTable(
                slots,
                default_cap[order],
                match=(use_exact and order in (4, 8, 16, 32)),
            )

        self.dense2 = _DenseOrder2Counts() if (use_sparse or use_backoff) else None

        self.experts = []
        if use_exact:
            for order in (4, 8, 16, 32):
                self.experts.append(ExactMatchExpert(order, table=self.tables[order], update_match=False))
        if use_sparse:
            for order in (2, 4, 8, 16):
                self.experts.append(SparseNGramExpert(
                    order,
                    alpha=sparse_alpha,
                    log_bias=sparse_log_bias,
                    table=(self.tables[order] if order != 2 else None),
                    update_counts=False,
                    dense2=self.dense2,
                ))
        self.backoff_index = -1
        if use_backoff:
            self.backoff_index = len(self.experts)
            self.experts.append(BackoffNGramExpert(
                table4=self.tables[4],
                update_table4=False,
                dense2=self.dense2,
                update_dense2=False,
            ))
        if not self.experts and not external:
            raise ValueError("at least one expert is required")

        count_orders = set()
        if use_sparse:
            count_orders.update((2, 4, 8, 16))
        if use_backoff:
            count_orders.add(4)
        self._count_orders = tuple(sorted(count_orders))
        self._count_order_set = frozenset(count_orders)
        self._match_orders = frozenset((4, 8, 16, 32) if use_exact else ())
        self._central_orders = tuple(sorted(table_orders))
        self._contexts_current = None

        self.external_enabled = bool(external)
        self.n_internal = len(self.experts)
        self.n_experts = self.n_internal + (1 if self.external_enabled else 0)
        self.log_weights = np.zeros(self.n_experts, dtype=np.float64)
        self.weights = np.full(self.n_experts, 1.0 / self.n_experts, dtype=np.float64)
        self._loss_inc = np.zeros(self.n_experts, dtype=np.float64)

        self._out = np.empty(256, dtype=np.float64)
        self._scratch = np.empty(256, dtype=np.float64)
        self._prior = np.empty(256, dtype=np.float64)
        self._cond_prior = np.empty(256, dtype=np.float64)
        self.zero_order = _ZeroOrderModel()
        self._external_dist = np.full(256, 1.0 / 256.0, dtype=np.float64)
        self._external_supplied = False
        self._prepared = False

    def contexts(self):
        """Return the exact/fingerprint context keys for the next byte."""
        c8 = self._c8
        return (
            c8 & 0xFF,
            c8 & 0xFFFF,
            c8 & 0xFFFFFF,
            c8 & 0xFFFFFFFF,
            c8,
            self._h16,
            self._h32,
        )

    def prob(self, external: Optional[Union[np.ndarray, Sequence[float]]] = None,
             copy: bool = False) -> np.ndarray:
        """Compute the next-byte probability vector.

        ``external`` must be a nonnegative 256-element distribution when the
        mixer was constructed with ``external=True``.  It is copied before any
        user-supplied byte is revealed, so later caller mutation cannot affect
        the weight update.  The return value is normalized in float64.
        """
        pos = self.pos
        contexts = self.contexts()
        self._contexts_current = contexts
        hist = self.history

        prior = self.zero_order.compute(self._prior)
        uniform_base = 0.0
        weights = self.weights
        experts = self.experts
        bi = self.backoff_index
        scratch = self._scratch

        if bi >= 0:
            # Conditional experts are much more useful in a global linear
            # mixture when their "no evidence" distribution is the strongest
            # low-order predictor rather than a uniform or bare unigram.  We
            # therefore materialize the backoff expert once and use it as the
            # Dirichlet prior for exact/sparse experts.  This is strictly
            # causal and one-way: backoff itself depends only on order-zero
            # and orders 1..4, never on the higher-order experts.
            backoff = experts[bi]
            backoff.prepare(contexts, pos, hist, prior)
            smooth_prior = self._cond_prior
            np.multiply(prior, backoff.base_coeff, out=smooth_prior)
            backoff.add_mix(smooth_prior, 1.0, scratch)
            smooth_coeff = float(weights[bi])
            for i, expert in enumerate(experts):
                if i == bi:
                    continue
                expert.prepare(contexts, pos, hist, smooth_prior)
                smooth_coeff += float(weights[i]) * expert.base_coeff
        else:
            smooth_prior = prior
            smooth_coeff = 0.0
            for i, expert in enumerate(experts):
                expert.prepare(contexts, pos, hist, prior)
                smooth_coeff += float(weights[i]) * expert.base_coeff

        external_index = -1
        self._external_supplied = False
        if self.external_enabled:
            external_index = self.n_experts - 1
            ew = float(weights[external_index])
            if external is None:
                uniform_base += ew / 256.0
                # _external_dist already contains the previous/uniform vector;
                # reset it in case a nonuniform distribution was used earlier.
                if self._external_dist[0] != 1.0 / 256.0 or float(self._external_dist.sum()) != 1.0:
                    self._external_dist.fill(1.0 / 256.0)
            else:
                ext = np.asarray(external, dtype=np.float64)
                if ext.shape != (256,):
                    raise ValueError("external distribution must have shape (256,)")
                if not bool(np.all(np.isfinite(ext))) or bool(np.any(ext < 0.0)):
                    raise ValueError("external distribution must be finite and nonnegative")
                s = float(ext.sum())
                if s <= 0.0:
                    raise ValueError("external distribution must have positive mass")
                self._external_dist[:] = ext
                if s != 1.0:
                    self._external_dist /= s
                self._external_supplied = True
        elif external is not None:
            raise ValueError("external distribution supplied but external=False")

        out = self._out
        if smooth_coeff:
            np.multiply(smooth_prior, smooth_coeff, out=out)
            if uniform_base:
                out += uniform_base
        else:
            out.fill(uniform_base)
        for i, expert in enumerate(experts):
            # The backoff expert is already incorporated at full strength in
            # smooth_prior; other experts contribute only their sparse/exact
            # excess mass above that shared backoff prior.
            if i == bi:
                continue
            expert.add_mix(out, float(weights[i]), scratch)

        if external_index >= 0 and self._external_supplied:
            np.multiply(self._external_dist, float(weights[external_index]), out=scratch)
            out += scratch

        # Renormalize away the last few ulps of floating-point error.  The
        # unrenormalized vector is already a convex combination mathematically;
        # this step only makes the invariant exact for downstream quantization.
        total = float(out.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise FloatingPointError("mixture produced a non-finite or zero distribution")
        out *= 1.0 / total

        self._prepared = True
        return out.copy() if copy else out

    def update(self, byte: int) -> None:
        """Reveal one byte, update expert counts and mixture weights, and advance."""
        if not self._prepared:
            raise RuntimeError("prob() must be called before update(byte)")
        byte = int(byte)
        if not 0 <= byte <= 255:
            raise ValueError("byte must be in [0, 255]")

        loss = self._loss_inc
        pos_before = self.pos
        single_expert = self.n_experts == 1
        for i, expert in enumerate(self.experts):
            if not single_expert:
                p = float(expert.prob_byte(byte))
                loss[i] = math.log(max(p, 1e-300))
            expert.update(byte, pos_before, self.history)

        # Continuation counts are shared sufficient statistics.  Increment each
        # order exactly once after every expert has made its pre-update
        # prediction.  The probe/insertion slot is normally already cached from
        # prepare (or from the exact-match metadata update), so this is cheap.
        if self._central_orders:
            ctx_index = {2: 1, 4: 3, 8: 4, 16: 5, 32: 6}
            contexts = self._contexts_current
            hist = self.history
            count_orders = self._count_order_set
            match_orders = self._match_orders
            if self.dense2 is not None and pos_before >= 2:
                self.dense2.increment(contexts[1], byte)
            for order in self._central_orders:
                if pos_before < order:
                    continue
                table = self.tables[order]
                slot = table.slot_for_update(contexts[ctx_index[order]])
                if order in match_orders:
                    old_start = int(table.positions[slot]) - 1
                    old_following = old_start + order
                    good = False
                    if old_start >= 0 and old_following < pos_before:
                        good = int(hist[old_following]) == byte
                    if good:
                        hits = int(table.confirmations[slot])
                        table.confirmations[slot] = min(255, hits + 1)
                    else:
                        table.confirmations[slot] = 0
                    table.positions[slot] = pos_before - order + 1
                if order in count_orders:
                    table.increment(slot, byte)

        if self.external_enabled:
            if self._external_supplied:
                pe = float(self._external_dist[byte])
            else:
                pe = 1.0 / 256.0
            loss[self.n_experts - 1] = math.log(max(pe, 1e-300))

        # Exponentiated weights.  Subtracting the max only prevents overflow;
        # it does not change the normalized result mathematically.  With a
        # single expert the normalized weight is identically one, so all of
        # this work can be skipped without changing the model.
        if not single_expert:
            self.log_weights += self.eta * loss
            self.log_weights -= float(self.log_weights.max())
            w = self.weights
            np.exp(self.log_weights, out=w)
            if self.weight_floor:
                np.maximum(w, self.weight_floor, out=w)
            w /= float(w.sum())

        # Reveal the byte to the shared order-zero prior only after all expert
        # probabilities and exponentiated-weight losses have been evaluated.
        self.zero_order.update(byte)

        # Append the byte and roll all context windows forward by one byte.
        oldpos = self.pos
        self.history.append(byte)
        self._c8 = ((self._c8 << 8) | byte) & _MASK64

        out16 = int(self.history[oldpos - 16]) if oldpos >= 16 else 0
        out32 = int(self.history[oldpos - 32]) if oldpos >= 32 else 0
        self._h16 = _roll_hash(self._h16, out16, byte, _ROLL_POW16)
        self._h32 = _roll_hash(self._h32, out32, byte, _ROLL_POW32)
        self.pos = oldpos + 1
        self._prepared = False

    def ideal_bits(self, data: Union[bytes, bytearray, memoryview, Iterable[int]]) -> float:
        """Return idealized negative log2 mixture likelihood for ``data``.

        This helper is useful for diagnostics.  It updates the mixer, so use a
        fresh instance for measurements that must be independent.
        """
        bits = 0.0
        log2 = math.log(2.0)
        for raw in data:
            b = int(raw)
            p = self.prob()
            bits += -math.log(float(p[b]), 2.0)
            self.update(b)
        return bits


class MixerBatch:
    """Convenience container for position-aligned independent streams.

    Each row has completely independent expert state and mixture weights.  The
    class exposes row-wise and lockstep APIs.  Python-level expert updates are
    inherently serial; batching still helps integration code because external
    neural network distributions for all rows can be computed in one wide
    forward pass and then supplied row by row without changing strict serial
    semantics within each stream.
    """

    def __init__(self, rows: int, **mixer_kwargs):
        rows = int(rows)
        if rows < 1:
            raise ValueError("rows must be positive")
        self.rows = [Mixer(**mixer_kwargs) for _ in range(rows)]

    def __len__(self) -> int:
        return len(self.rows)

    def prob(self, row: int, external=None, copy: bool = False) -> np.ndarray:
        return self.rows[int(row)].prob(external=external, copy=copy)

    def update(self, row: int, byte: int) -> None:
        self.rows[int(row)].update(byte)

    def prob_all(self, externals: Optional[Sequence] = None) -> np.ndarray:
        """Return a [rows, 256] matrix for the next position in every stream."""
        out = np.empty((len(self.rows), 256), dtype=np.float64)
        for r, mixer in enumerate(self.rows):
            ext = None if externals is None else externals[r]
            out[r] = mixer.prob(external=ext)
        return out

    def update_all(self, bytes_row: Sequence[int]) -> None:
        if len(bytes_row) != len(self.rows):
            raise ValueError("bytes_row length must equal number of rows")
        for r, b in enumerate(bytes_row):
            self.rows[r].update(int(b))


def prob_to_counts(prob: Union[np.ndarray, Sequence[float]], total: int = FREQ_TOTAL) -> np.ndarray:
    """Quantize one 256-way probability vector to integer counts summing to total.

    Every byte first receives one count.  The remaining ``total-256`` counts
    are distributed by deterministic largest remainder.  This is both closer
    to the requested probabilities than round-then-clamp and guarantees the
    positive frequencies required by the arithmetic coder.  The returned array
    has dtype int64.
    """
    total = int(total)
    if total < 256:
        raise ValueError("total must be at least 256 to keep every byte positive")
    p = np.asarray(prob, dtype=np.float64)
    if p.shape != (256,):
        raise ValueError("prob must have shape (256,)")
    if not bool(np.all(np.isfinite(p))) or bool(np.any(p < 0.0)):
        raise ValueError("prob must be finite and nonnegative")
    s = float(p.sum())
    if s <= 0.0:
        raise ValueError("prob must have positive mass")
    if s != 1.0:
        p = p / s

    raw = p * float(total - 256)
    floors = np.floor(raw)
    frac = raw - floors
    counts = 1 + floors.astype(np.int64)
    err = total - int(counts.sum())
    # err is in [0, 255] because the fractional parts sum to an integer.
    if err:
        idx = np.argpartition(-frac, err - 1)[:err]
        counts[idx] += 1

    if int(counts.sum()) != total or int(counts.min()) < 1:
        raise AssertionError("frequency quantization failed")
    return counts


def prob_to_cumulative(prob: Union[np.ndarray, Sequence[float]], total: int = FREQ_TOTAL) -> np.ndarray:
    """Quantize a probability vector and return cumulative frequencies."""
    return np.cumsum(prob_to_counts(prob, total=total), dtype=np.int64)


def adaptive_encode(
    data: Union[bytes, bytearray, memoryview, Sequence[int]],
    mixer: Optional[Mixer] = None,
    *,
    total: int = FREQ_TOTAL,
    externals: Optional[Union[Sequence, Callable[[int], object]]] = None,
    backend: str = "fast",
) -> bytes:
    """Encode bytes with :mod:`codec` and adaptive mixer tables.

    ``externals`` may be a sequence shaped ``[len(data), 256]`` or a callable
    ``externals(pos) -> distribution``.  It is intended for integration tests;
    omit it for mixer-alone compression.  The compressed bitstream does not
    include the original length (consistent with codec.py's API).
    """
    import codec  # local project module; imported lazily so matcher stays standalone

    if mixer is None:
        mixer = Mixer(external=externals is not None)
    seq = data if isinstance(data, (bytes, bytearray, memoryview, list, tuple)) else list(data)

    updates_done = 0

    def rows() -> Iterator[np.ndarray]:
        nonlocal updates_done
        for pos, raw in enumerate(seq):
            ext = None
            if externals is not None:
                ext = externals(pos) if callable(externals) else externals[pos]
            table = prob_to_cumulative(mixer.prob(external=ext), total=total)
            yield table
            mixer.update(int(raw))
            updates_done += 1

    encoded = codec.encode(seq, rows(), total=total, table_format="cumulative", backend=backend)
    # zip() stops when the symbol iterator is exhausted, so the generator is
    # closed at the final yield before its post-yield update executes.  The
    # compressed stream does not depend on that final state, but a caller-owned
    # mixer must nevertheless obey the exact streaming protocol and end fully
    # trained on all input bytes.  Only the final update can be missing; its
    # prediction state (including any external distribution) is still cached.
    if updates_done < len(seq):
        mixer.update(int(seq[updates_done]))
        updates_done += 1
    if updates_done != len(seq):
        raise AssertionError("adaptive encoder lost streaming updates")
    return encoded


def adaptive_decode(
    encoded: bytes,
    num_symbols: int,
    *,
    mixer: Optional[Mixer] = None,
    total: int = FREQ_TOTAL,
    externals: Optional[Union[Sequence, Callable[[int], object]]] = None,
    backend: str = "fast",
) -> bytes:
    """Decode bytes written by :func:`adaptive_encode` using codec.decode.

    codec.py's streaming decode API intentionally does not feed decoded symbols
    back into the table generator.  To use its public ``decode`` entry point in
    an adaptive setting, the generator therefore maintains a shadow arithmetic
    decoder over the same immutable input bytes.  It decodes each already-yielded
    position only when the outer decoder requests the next table, so causality is
    preserved exactly.  The outer ``codec.decode`` still performs the authoritative
    decode used for the returned bytes.
    """
    import codec  # local project module; imported lazily so matcher stays standalone

    if mixer is None:
        mixer = Mixer(external=externals is not None)
    num_symbols = int(num_symbols)

    def rows() -> Iterator[np.ndarray]:
        bitin = codec.BitInputStream(BytesIO(encoded))
        shadow = codec.ArithmeticDecoder(32, bitin)
        for pos in range(num_symbols):
            ext = None
            if externals is not None:
                ext = externals(pos) if callable(externals) else externals[pos]
            table = prob_to_cumulative(mixer.prob(external=ext), total=total)
            yield table
            # At this point the outer decoder has necessarily consumed the
            # table just yielded.  Decode the same symbol in the shadow decoder
            # to learn the byte before constructing the next table.
            sym = shadow.read(table)
            mixer.update(int(sym))

    result = codec.decode(
        encoded,
        num_symbols,
        rows(),
        total=total,
        table_format="cumulative",
        backend=backend,
    )
    return bytes(result)
