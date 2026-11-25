# Arithmetic-coding core adapted from Project Nayuki's MIT-licensed
# Reference arithmetic coding implementation:
# https://github.com/nayuki/Reference-arithmetic-coding
# Copyright (c) Project Nayuki.  The surrounding adaptation in this file is
# likewise provided under the MIT license terms of the source project.

"""Standalone bit-oriented arithmetic coding codec.

This module is a cleaned-up, dependency-free adaptation of Project Nayuki's
reference arithmetic coder (https://github.com/nayuki/Reference-arithmetic-coding).
It contains both the original object-oriented implementation and a fast
integer-only implementation specialized for power-of-two frequency totals.

Frequency-table format
----------------------
The preferred table format is *cumulative frequencies*.  For vocabulary size
``vocab``, a cumulative table is an integer sequence of length ``vocab`` where

``table[s] == count(0) + count(1) + ... + count(s)``.

Thus ``table`` is nondecreasing and ``table[-1] == total``.  The frequency of
symbol ``s`` is ``table[s] - (table[s-1] if s else 0)``.  Zero-frequency
symbols are permitted in a table, but the symbol actually coded at that
position must have positive frequency.

The ``tables`` argument to :func:`encode` and :func:`decode` may be either

* a sequence/iterable of per-position tables (for example a list of rows or a
  2-D numpy array of shape ``[num_symbols, vocab]``), or
* a callable ``tables(pos) -> table`` which returns the table for a zero-based
  position.  This is convenient for predictive compression, where encoder and
  decoder independently recompute the same table sequence.

Rows containing ordinary (non-cumulative) counts can be converted with
:func:`counts_to_cumulative`, or passed directly by setting
``table_format="counts"``.  The default is ``table_format="cumulative"``.

All positions use the same fixed integer total, normally a power of two such
as 4096.  With ``backend="auto"`` (the default), power-of-two totals use a
fast path that replaces division by the total with shifts, keeps arithmetic
in small Python integers, and writes bits directly into a ``bytearray``.
Other totals use the slower reference implementation.  ``validate=True``
checks every table entry but costs O(vocab) work per position; it is off by
default because table validation is normally outside the coding hot path in
a predictive compressor.  Even with validation off, the fast path checks that
the coded symbol is in range and has positive frequency.

Arithmetic-coded streams are not self-delimiting: the number of symbols must
be stored or transmitted separately and supplied as ``num_symbols`` to
:func:`decode`.

Example
-------
    >>> counts = [2048, 1024, 1024]
    >>> row = counts_to_cumulative(counts)   # [2048, 3072, 4096]
    >>> symbols = [0, 1, 1, 2, 0]
    >>> tables = [row] * len(symbols)
    >>> encoded = encode(symbols, tables, total=4096)
    >>> decode(encoded, len(symbols), tables, total=4096) == symbols
    True

The arithmetic-coder core is adapted from Project Nayuki's MIT-licensed
reference implementation.  No torch, numpy, numba, or other third-party
package is required.
"""

from bisect import bisect_right
from io import BytesIO
from itertools import count as _count

__all__ = [
    "ArithmeticCoderBase",
    "ArithmeticEncoder",
    "ArithmeticDecoder",
    "BitInputStream",
    "BitOutputStream",
    "FastBitInputStream",
    "FastBitOutputStream",
    "FastArithmeticEncoder",
    "FastArithmeticDecoder",
    "counts_to_cumulative",
    "encode",
    "decode",
]


# ---------------------------------------------------------------------------
# Reference arithmetic-coding core (adapted from Project Nayuki)
# ---------------------------------------------------------------------------

class ArithmeticCoderBase:
    """State and range-update logic shared by the reference encoder/decoder.

    Frequency tables supplied to :meth:`update` must be cumulative tables as
    described in the module docstring.  The implementation uses inclusive
    ``low``/``high`` integer endpoints of ``num_state_bits`` bits each.
    """

    def __init__(self, numbits):
        if numbits < 1:
            raise ValueError("State size out of range")

        self.num_state_bits = numbits
        self.full_range = 1 << numbits
        self.half_range = self.full_range >> 1
        self.quarter_range = self.half_range >> 1
        self.minimum_range = self.quarter_range + 2
        self.maximum_total = self.minimum_range
        self.state_mask = self.full_range - 1

        # Inclusive endpoints of the current range.
        self.low = 0
        self.high = self.state_mask

    def update(self, freqs, symbol):
        """Update the range for ``symbol`` using cumulative table ``freqs``."""
        if not 0 <= symbol < len(freqs):
            raise IndexError("Symbol out of range")

        low = self.low
        high = self.high
        rng = high - low + 1

        total = int(freqs[-1])
        symlow = int(freqs[symbol - 1]) if symbol > 0 else 0
        symhigh = int(freqs[symbol])

        if total < 1 or total > self.maximum_total:
            raise ValueError("Frequency table total is out of range")
        if symlow >= symhigh:
            raise ValueError("Symbol has zero frequency")

        # Division by a power-of-two total is exact integer arithmetic whether
        # written as floor division or as a shift (all operands are nonnegative).
        # The shift form is measurably cheaper in the predictive-codec hot loop
        # and produces exactly the same low/high integer sequence.
        if total & (total - 1) == 0:
            total_shift = total.bit_length() - 1
            newlow = low + ((symlow * rng) >> total_shift)
            newhigh = low + ((symhigh * rng) >> total_shift) - 1
        else:
            newlow = low + symlow * rng // total
            newhigh = low + symhigh * rng // total - 1
        self.low = newlow
        self.high = newhigh

        # Emit/drop equal top bits.
        while ((self.low ^ self.high) & self.half_range) == 0:
            self.shift()
            self.low = (self.low << 1) & self.state_mask
            self.high = ((self.high << 1) & self.state_mask) | 1

        # Handle near-underflow in the middle two quarters.
        while (self.low & ~self.high & self.quarter_range) != 0:
            self.underflow()
            self.low = (self.low << 1) ^ self.half_range
            self.high = ((self.high ^ self.half_range) << 1) | self.half_range | 1

    def shift(self):
        """Handle equal top bits of low and high (subclass responsibility)."""
        raise NotImplementedError()

    def underflow(self):
        """Handle low=01... and high=10... (subclass responsibility)."""
        raise NotImplementedError()

    def state_dict(self):
        """Return the minimal exact state needed to continue coding."""
        return {
            "num_state_bits": self.num_state_bits,
            "low": self.low,
            "high": self.high,
        }

    def load_state_dict(self, state):
        if state["num_state_bits"] != self.num_state_bits:
            raise ValueError("Arithmetic coder state width does not match")
        self.low = int(state["low"])
        self.high = int(state["high"])


class ArithmeticEncoder(ArithmeticCoderBase):
    """Reference arithmetic encoder writing to a bit output stream."""

    def __init__(self, numbits, bitout):
        super().__init__(numbits)
        self.output = bitout
        self.num_underflow = 0

    def write(self, freqs, symbol):
        """Encode one symbol using cumulative frequency table ``freqs``."""
        self.update(freqs, symbol)

    def finish(self):
        """Terminate the arithmetic-coded stream.

        The Nayuki termination rule writes a single 1 bit.  Because the
        encoder invariant guarantees low < 1/2 <= high, this is sufficient to
        select a code inside the final interval; pending underflow bits do not
        need to be materialized.
        """
        self.output.write(1)

    def shift(self):
        bit = self.low >> (self.num_state_bits - 1)
        self.output.write(bit)

        inverse = bit ^ 1
        for _ in range(self.num_underflow):
            self.output.write(inverse)
        self.num_underflow = 0

    def underflow(self):
        self.num_underflow += 1

    def state_dict(self):
        state = super().state_dict()
        state["num_underflow"] = self.num_underflow
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.num_underflow = int(state["num_underflow"])


class ArithmeticDecoder(ArithmeticCoderBase):
    """Reference arithmetic decoder reading from a bit input stream."""

    def __init__(self, numbits, bitin):
        super().__init__(numbits)
        self.input = bitin
        self.code = 0
        for _ in range(self.num_state_bits):
            self.code = (self.code << 1) | self.read_code_bit()

    def read(self, freqs):
        """Decode one symbol using cumulative frequency table ``freqs``."""
        total = int(freqs[-1])
        if total < 1 or total > self.maximum_total:
            raise ValueError("Frequency table total is out of range")

        rng = self.high - self.low + 1
        offset = self.code - self.low
        if total & (total - 1) == 0:
            value = (((offset + 1) << (total.bit_length() - 1)) - 1) // rng
        else:
            value = ((offset + 1) * total - 1) // rng

        # Find the first cumulative entry strictly greater than value.  This is
        # exactly the manual binary-search predicate previously written out here,
        # but uses the C bisect implementation when available.
        symbol = bisect_right(freqs, value)
        self.update(freqs, symbol)
        return symbol

    def shift(self):
        self.code = ((self.code << 1) & self.state_mask) | self.read_code_bit()

    def underflow(self):
        self.code = (
            (self.code & self.half_range)
            | ((self.code << 1) & (self.state_mask >> 1))
            | self.read_code_bit()
        )

    def read_code_bit(self):
        """Read one input bit, treating end-of-stream as zero padding."""
        bit = self.input.read()
        return 0 if bit == -1 else bit

    def state_dict(self):
        state = super().state_dict()
        state["code"] = self.code
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.code = int(state["code"])


# ---------------------------------------------------------------------------
# Bit-oriented I/O streams used by the reference implementation
# ---------------------------------------------------------------------------

class BitInputStream:
    """Read bits, most-significant-bit first, from a binary byte stream."""

    def __init__(self, inp):
        self.input = inp
        self.currentbyte = 0       # byte value, or -1 after end of stream
        self.numbitsremaining = 0  # number of unconsumed bits in currentbyte

    def read(self):
        """Return the next bit (0 or 1), or -1 at end of stream."""
        if self.currentbyte == -1:
            return -1
        if self.numbitsremaining == 0:
            temp = self.input.read(1)
            if len(temp) == 0:
                self.currentbyte = -1
                return -1
            self.currentbyte = temp[0]
            self.numbitsremaining = 8
        self.numbitsremaining -= 1
        return (self.currentbyte >> self.numbitsremaining) & 1

    def read_no_eof(self):
        """Read one bit or raise EOFError."""
        result = self.read()
        if result == -1:
            raise EOFError()
        return result

    def close(self):
        self.input.close()
        self.currentbyte = -1
        self.numbitsremaining = 0

    def state_dict(self):
        return {
            "file_position": self.input.tell(),
            "currentbyte": self.currentbyte,
            "numbitsremaining": self.numbitsremaining,
        }

    def load_state_dict(self, state):
        self.input.seek(int(state["file_position"]))
        self.currentbyte = int(state["currentbyte"])
        self.numbitsremaining = int(state["numbitsremaining"])


class BitOutputStream:
    """Write bits, most-significant-bit first, to a binary byte stream."""

    def __init__(self, out):
        self.output = out
        self.currentbyte = 0   # accumulated bits in the low bits
        self.numbitsfilled = 0 # number of valid bits, 0..7

    def write(self, bit):
        """Write one bit, which must be 0 or 1."""
        if bit not in (0, 1):
            raise ValueError("Argument must be 0 or 1")
        self.currentbyte = (self.currentbyte << 1) | bit
        self.numbitsfilled += 1
        if self.numbitsfilled == 8:
            self.output.write(bytes((self.currentbyte,)))
            self.currentbyte = 0
            self.numbitsfilled = 0

    def finish(self):
        """Pad with zero bits to a byte boundary without closing the output."""
        while self.numbitsfilled != 0:
            self.write(0)

    def close(self):
        """Pad to a byte boundary and close the underlying byte stream."""
        self.finish()
        self.output.close()

    def state_dict(self):
        return {
            "file_position": self.output.tell(),
            "currentbyte": self.currentbyte,
            "numbitsfilled": self.numbitsfilled,
        }

    def load_state_dict(self, state):
        position = int(state["file_position"])
        self.output.seek(position)
        self.output.truncate(position)
        self.currentbyte = int(state["currentbyte"])
        self.numbitsfilled = int(state["numbitsfilled"])



# ---------------------------------------------------------------------------
# Streaming fast paths used by the predictive codec
# ---------------------------------------------------------------------------

class FastBitOutputStream:
    """Buffered drop-in replacement for BitOutputStream (identical bit order)."""

    def __init__(self, out, flush_bytes=65536):
        self.output = out
        self.currentbyte = 0
        self.numbitsfilled = 0
        self.buf = bytearray()
        self.flush_bytes = int(flush_bytes)

    def write(self, bit):
        self.currentbyte = (self.currentbyte << 1) | bit
        self.numbitsfilled += 1
        if self.numbitsfilled == 8:
            self.buf.append(self.currentbyte)
            self.currentbyte = 0
            self.numbitsfilled = 0
            if len(self.buf) >= self.flush_bytes:
                self.output.write(self.buf)
                self.buf.clear()

    def finish(self):
        while self.numbitsfilled != 0:
            self.write(0)
        if self.buf:
            self.output.write(self.buf)
            self.buf.clear()


class FastBitInputStream:
    """Memory-buffered drop-in replacement for BitInputStream.

    Predictive decoding is dominated by model work; keeping the relatively small
    compressed byte string in memory avoids one Python file-object interaction
    per bit while preserving the exact MSB-first bit order and EOF behavior.
    """

    def __init__(self, inp):
        self.data = inp.read()
        self.bitpos = 0

    def read(self):
        byte_index = self.bitpos >> 3
        if byte_index >= len(self.data):
            self.bitpos += 1
            return -1
        bit = (self.data[byte_index] >> (7 - (self.bitpos & 7))) & 1
        self.bitpos += 1
        return bit


class FastArithmeticEncoder:
    """Streaming version of codec._encode_fast for power-of-two totals.

    Emits bitwise the same stream as ArithmeticEncoder(32, ...) but keeps state in
    locals during each update and uses shifts rather than division by the total.
    """

    def __init__(self, numbits, bitout):
        if numbits != 32:
            raise ValueError("FastArithmeticEncoder currently implements 32-bit state")
        self.output = bitout
        self.low = 0
        self.high = _FAST_MASK
        self.pending = 0

    def write(self, freqs, symbol):
        total = int(freqs[-1])
        if total & (total - 1):
            raise ValueError("fast streaming encoder requires power-of-two total")
        total_shift = total.bit_length() - 1
        symbol = int(symbol)
        if symbol < 0 or symbol >= len(freqs):
            raise IndexError("Symbol out of range")
        symlow = int(freqs[symbol - 1]) if symbol else 0
        symhigh = int(freqs[symbol])
        if symhigh <= symlow:
            raise ValueError("Symbol has zero frequency")

        low = self.low
        high = self.high
        pending = self.pending
        rng = high - low + 1
        oldlow = low
        low = oldlow + ((symlow * rng) >> total_shift)
        high = oldlow + ((symhigh * rng) >> total_shift) - 1

        write = self.output.write
        half = _FAST_HALF
        quarter = _FAST_QUARTER
        mask = _FAST_MASK
        while ((low ^ high) & half) == 0:
            bit = low >> 31
            write(bit)
            inverse = bit ^ 1
            while pending:
                write(inverse)
                pending -= 1
            low = (low << 1) & mask
            high = ((high << 1) & mask) | 1
        while (low & ~high & quarter) != 0:
            pending += 1
            low = (low << 1) ^ half
            high = ((high ^ half) << 1) | half | 1
        self.low = low
        self.high = high
        self.pending = pending

    def finish(self):
        self.output.write(1)


class FastArithmeticDecoder:
    """Streaming version of codec._decode_fast for power-of-two totals."""

    def __init__(self, numbits, bitin):
        if numbits != 32:
            raise ValueError("FastArithmeticDecoder currently implements 32-bit state")
        self.input = bitin
        self.low = 0
        self.high = _FAST_MASK
        code = 0
        read = bitin.read
        for _ in range(32):
            bit = read()
            code = (code << 1) | (0 if bit == -1 else bit)
        self.code = code

    def read(self, freqs):
        total = int(freqs[-1])
        if total & (total - 1):
            raise ValueError("fast streaming decoder requires power-of-two total")
        total_shift = total.bit_length() - 1
        low = self.low
        high = self.high
        code = self.code
        rng = high - low + 1
        value = (((code - low + 1) << total_shift) - 1) // rng
        symbol = bisect_right(freqs, value)
        if symbol >= len(freqs):
            raise ValueError("Compressed stream is inconsistent")
        symlow = int(freqs[symbol - 1]) if symbol else 0
        symhigh = int(freqs[symbol])
        if symhigh <= symlow:
            raise ValueError("Decoded zero-frequency symbol")

        oldlow = low
        low = oldlow + ((symlow * rng) >> total_shift)
        high = oldlow + ((symhigh * rng) >> total_shift) - 1
        read = self.input.read
        mask = _FAST_MASK
        half = _FAST_HALF
        quarter = _FAST_QUARTER
        while ((low ^ high) & half) == 0:
            bit = read()
            code = ((code << 1) & mask) | (0 if bit == -1 else bit)
            low = (low << 1) & mask
            high = ((high << 1) & mask) | 1
        while (low & ~high & quarter) != 0:
            bit = read()
            code = ((code & half) | ((code << 1) & (mask >> 1)) |
                    (0 if bit == -1 else bit))
            low = (low << 1) ^ half
            high = ((high ^ half) << 1) | half | 1
        self.low = low
        self.high = high
        self.code = code
        return int(symbol)


# ---------------------------------------------------------------------------
# Table handling shared by the public encode/decode functions
# ---------------------------------------------------------------------------

def counts_to_cumulative(counts):
    """Convert one non-cumulative count table to cumulative form.

    Negative counts are rejected.  The returned row is a plain list of Python
    ints, even if the input was a numpy array or another integer sequence.
    """
    result = []
    running = 0
    for value in counts:
        value = int(value)
        if value < 0:
            raise ValueError("Frequency counts must be nonnegative")
        running += value
        result.append(running)
    return result


def _validate_cumulative_rows(rows, total):
    """Yield rows after checking monotonicity, bounds, length, and total."""
    for pos, row in enumerate(rows):
        try:
            vocab = len(row)
        except TypeError as exc:
            raise TypeError(f"Frequency table at position {pos} has no length") from exc
        if vocab == 0:
            raise ValueError(f"Frequency table at position {pos} is empty")

        previous = 0
        saw_nonzero_count = False
        for index, raw_value in enumerate(row):
            value = int(raw_value)
            if value < previous:
                raise ValueError(
                    f"Cumulative frequency table at position {pos} decreases "
                    f"at index {index}"
                )
            if value > total:
                raise ValueError(
                    f"Cumulative frequency table at position {pos} exceeds "
                    f"the fixed total at index {index}"
                )
            if value > previous:
                saw_nonzero_count = True
            previous = value

        if previous != total:
            raise ValueError(
                f"Cumulative frequency table at position {pos} ends at "
                f"{previous}, not fixed total {total}"
            )
        if not saw_nonzero_count:
            raise ValueError(f"Frequency table at position {pos} has no mass")
        yield row


def _table_rows(tables, num_symbols):
    """Return an iterator of rows from a sequence/iterable or callable."""
    if callable(tables):
        # map() stops being consumed when the caller stops; count() is infinite.
        return map(tables, _count())

    try:
        available = len(tables)
    except TypeError:
        return iter(tables)

    if available < num_symbols:
        raise ValueError(
            f"Need at least {num_symbols} frequency tables, got {available}"
        )
    return iter(tables)


def _prepare_rows(tables, num_symbols, table_format, total, validate):
    rows = _table_rows(tables, num_symbols)

    if table_format == "counts":
        rows = (counts_to_cumulative(row) for row in rows)
    elif table_format != "cumulative":
        raise ValueError("table_format must be 'cumulative' or 'counts'")

    if validate:
        rows = iter(_validate_cumulative_rows(rows, total))
    return rows


def _check_total(total):
    total = int(total)
    # With 32-bit low/high state, Nayuki's minimum-range constraint allows
    # totals up to 2^30 + 2.  The fast path further requires a power of two.
    if not 1 <= total <= (1 << 30) + 2:
        raise ValueError("total must be in the range 1..2^30+2")
    return total


def _select_backend(backend, total):
    if backend not in ("auto", "reference", "fast"):
        raise ValueError("backend must be 'auto', 'reference', or 'fast'")
    if backend == "auto":
        return "fast" if total & (total - 1) == 0 else "reference"
    if backend == "fast" and total & (total - 1) != 0:
        raise ValueError("backend='fast' requires total to be a power of two")
    return backend


# ---------------------------------------------------------------------------
# Fast power-of-two-total implementation
# ---------------------------------------------------------------------------

# Constants for 32-bit state.  Keeping them local in the hot functions avoids
# repeated attribute/global lookups and keeps every intermediate small.
_FAST_HALF = 1 << 31
_FAST_QUARTER = 1 << 30
_FAST_MASK = (1 << 32) - 1


def _encode_fast(symbols, rows, total):
    """Encode using 32-bit integer arithmetic and direct bytearray output."""
    total_shift = total.bit_length() - 1
    low = 0
    high = _FAST_MASK
    pending = 0

    out = bytearray()
    append = out.append
    byte_acc = 0
    numbits = 0

    half = _FAST_HALF
    quarter = _FAST_QUARTER
    mask = _FAST_MASK

    coded_positions = 0
    for raw_symbol, cum in zip(symbols, rows):
        pos = coded_positions
        symbol = int(raw_symbol)
        vocab = len(cum)
        if symbol < 0 or symbol >= vocab:
            raise IndexError(f"Symbol {symbol} out of range at position {pos}")

        if symbol:
            symlow = int(cum[symbol - 1])
        else:
            symlow = 0
        symhigh = int(cum[symbol])
        if symhigh <= symlow:
            raise ValueError(f"Symbol {symbol} has zero frequency at position {pos}")

        rng = high - low + 1
        oldlow = low
        # total is a power of two, so floor-division by total is a shift.
        low = oldlow + ((symlow * rng) >> total_shift)
        high = oldlow + ((symhigh * rng) >> total_shift) - 1

        # Emit equal top bits, followed by any saved opposite underflow bits.
        while ((low ^ high) & half) == 0:
            bit = low >> 31

            byte_acc = (byte_acc << 1) | bit
            numbits += 1
            if numbits == 8:
                append(byte_acc)
                byte_acc = 0
                numbits = 0

            inverse = bit ^ 1
            while pending:
                byte_acc = (byte_acc << 1) | inverse
                numbits += 1
                if numbits == 8:
                    append(byte_acc)
                    byte_acc = 0
                    numbits = 0
                pending -= 1

            low = (low << 1) & mask
            high = ((high << 1) & mask) | 1

        # Count and remove middle-quarter underflow bits.
        while (low & ~high & quarter) != 0:
            pending += 1
            low = (low << 1) ^ half
            high = ((high ^ half) << 1) | half | 1

        coded_positions += 1

    if coded_positions != len(symbols):
        raise ValueError(f"Missing frequency table at position {coded_positions}")

    # Nayuki termination: a single 1 bit selects a code inside the final range.
    byte_acc = (byte_acc << 1) | 1
    numbits += 1
    if numbits == 8:
        append(byte_acc)
        byte_acc = 0
        numbits = 0
    if numbits:
        append(byte_acc << (8 - numbits))

    return bytes(out)


def _decode_fast(data, num_symbols, rows, total):
    """Decode using the fast 32-bit integer arithmetic implementation."""
    total_shift = total.bit_length() - 1
    low = 0
    high = _FAST_MASK
    mask = _FAST_MASK
    half = _FAST_HALF
    quarter = _FAST_QUARTER

    data_len = len(data)
    bitpos = 0

    def read_bit():
        nonlocal bitpos
        byte_index = bitpos >> 3
        if byte_index < data_len:
            bit = (data[byte_index] >> (7 - (bitpos & 7))) & 1
        else:
            bit = 0
        bitpos += 1
        return bit

    code = 0
    for _ in range(32):
        code = (code << 1) | read_bit()

    result = []
    append_result = result.append
    search = bisect_right

    decoded_positions = 0
    for pos, cum in zip(range(num_symbols), rows):
        rng = high - low + 1
        # Same frequency-scale inverse as the reference implementation, with
        # multiplication by total replaced by a left shift.
        value = (((code - low + 1) << total_shift) - 1) // rng

        symbol = search(cum, value)
        vocab = len(cum)
        if symbol >= vocab:
            raise ValueError(f"Compressed stream is inconsistent at position {pos}")
        append_result(symbol)

        if symbol:
            symlow = int(cum[symbol - 1])
        else:
            symlow = 0
        symhigh = int(cum[symbol])
        if symhigh <= symlow:
            raise ValueError(f"Decoded zero-frequency symbol at position {pos}")

        oldlow = low
        low = oldlow + ((symlow * rng) >> total_shift)
        high = oldlow + ((symhigh * rng) >> total_shift) - 1

        while ((low ^ high) & half) == 0:
            code = ((code << 1) & mask) | read_bit()
            low = (low << 1) & mask
            high = ((high << 1) & mask) | 1

        while (low & ~high & quarter) != 0:
            code = (
                (code & half)
                | ((code << 1) & (mask >> 1))
                | read_bit()
            )
            low = (low << 1) ^ half
            high = ((high ^ half) << 1) | half | 1

        decoded_positions += 1

    if decoded_positions != num_symbols:
        raise ValueError(f"Missing frequency table at position {decoded_positions}")

    return result


# ---------------------------------------------------------------------------
# Reference implementation wrappers
# ---------------------------------------------------------------------------

def _encode_reference(symbols, rows):
    byte_output = BytesIO()
    bit_output = BitOutputStream(byte_output)
    encoder = ArithmeticEncoder(32, bit_output)

    coded_positions = 0
    for symbol, cum in zip(symbols, rows):
        encoder.write(cum, int(symbol))
        coded_positions += 1

    if coded_positions != len(symbols):
        raise ValueError(f"Missing frequency table at position {coded_positions}")

    encoder.finish()
    bit_output.finish()
    return byte_output.getvalue()


def _decode_reference(data, num_symbols, rows):
    byte_input = BytesIO(data)
    bit_input = BitInputStream(byte_input)
    decoder = ArithmeticDecoder(32, bit_input)

    result = []
    decoded_positions = 0
    for _pos, cum in zip(range(num_symbols), rows):
        result.append(decoder.read(cum))
        decoded_positions += 1

    if decoded_positions != num_symbols:
        raise ValueError(f"Missing frequency table at position {decoded_positions}")
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def encode(
    symbols,
    tables,
    *,
    total=4096,
    table_format="cumulative",
    backend="auto",
    validate=False,
):
    """Encode a sequence of integer symbols and return compressed bytes.

    Parameters
    ----------
    symbols:
        Iterable of integer symbol IDs.  Its length determines how many table
        rows are consumed.
    tables:
        Sequence/iterable of per-position frequency tables, or callable
        ``tables(pos) -> table``.  Rows are cumulative by default; set
        ``table_format="counts"`` for rows containing ordinary counts.
    total:
        Fixed total frequency for every row.  Power-of-two totals use the
        fast backend when ``backend='auto'``.
    table_format:
        ``"cumulative"`` (default) or ``"counts"``.
    backend:
        ``"auto"``, ``"fast"``, or ``"reference"``.  ``"fast"`` requires a
        power-of-two total.
    validate:
        If true, fully validate every frequency row.  This is O(vocab) per
        position and therefore intentionally separate from the hot path.
    """
    total = _check_total(total)
    backend = _select_backend(backend, total)

    try:
        num_symbols = len(symbols)
    except TypeError:
        symbols = list(symbols)
        num_symbols = len(symbols)

    rows = _prepare_rows(tables, num_symbols, table_format, total, validate)
    if backend == "fast":
        return _encode_fast(symbols, rows, total)
    return _encode_reference(symbols, rows)


def decode(
    data,
    num_symbols,
    tables,
    *,
    total=4096,
    table_format="cumulative",
    backend="auto",
    validate=False,
):
    """Decode ``num_symbols`` symbols from bytes produced by :func:`encode`.

    The same table sequence, table format, fixed total, and arithmetic backend
    bitstream format must be used as during encoding.  (The reference and fast
    backends produce/consume the same bitstream format; they differ only in
    implementation speed.)  ``num_symbols`` is not embedded in the compressed
    bytes and must be supplied externally.
    """
    total = _check_total(total)
    backend = _select_backend(backend, total)
    num_symbols = int(num_symbols)
    if num_symbols < 0:
        raise ValueError("num_symbols must be nonnegative")

    rows = _prepare_rows(tables, num_symbols, table_format, total, validate)
    if backend == "fast":
        return _decode_fast(data, num_symbols, rows, total)
    return _decode_reference(data, num_symbols, rows)
