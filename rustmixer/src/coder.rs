//! Bit-exact port of the 32-bit power-of-two-total arithmetic coder in
//! `codec.py` (itself adapted from Project Nayuki's reference implementation).
//!
//! The hot fixed-point codec only ever codes a binary alphabet.  In addition
//! to the generic table interface, this module therefore has specialized
//! binary entry points.  They are algebraic identities of the generic path,
//! not a changed format: the decoder compares the code value directly with
//! the binary interval split and therefore avoids both a division and a
//! two-entry binary search for every coded bit.

const HALF: u32 = 1 << 31;
const QUARTER: u32 = 1 << 30;
const MASK: u32 = u32::MAX;
const LOWER31: u32 = MASK >> 1;

/// MSB-first bit packer.  Bits are accumulated in the low bits of a 64-bit
/// word in write order; when the word fills, its eight big-endian bytes are
/// appended in one vector operation.  This keeps the exact reference bit order
/// while reducing byte-at-a-time `Vec::push` traffic and letting pending
/// underflow runs be written in wide chunks rather than one bit at a time.
struct BitPacker {
    out: Vec<u8>,
    acc: u64,
    nbits: u8,
}

impl BitPacker {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    #[inline(always)]
    fn flush_word(&mut self) {
        debug_assert_eq!(self.nbits, 64);
        self.out.extend_from_slice(&self.acc.to_be_bytes());
        self.acc = 0;
        self.nbits = 0;
    }

    #[inline(always)]
    fn write_bit(&mut self, bit: u8) {
        debug_assert!(bit <= 1);
        self.acc = (self.acc << 1) | u64::from(bit);
        self.nbits += 1;
        if self.nbits == 64 {
            self.flush_word();
        }
    }

    /// Append `count` copies of one bit in MSB-first write order.
    #[inline]
    fn write_repeated(&mut self, bit: u8, mut count: u64) {
        debug_assert!(bit <= 1);
        while count != 0 {
            let space = u64::from(64 - self.nbits);
            let take = space.min(count);
            if take == 64 {
                // This can only happen with an empty accumulator.  A shift by
                // the word width would be invalid, so materialize the run
                // directly.
                self.acc = if bit != 0 { u64::MAX } else { 0 };
            } else {
                self.acc <<= take;
                if bit != 0 {
                    self.acc |= (1u64 << take) - 1;
                }
            }
            self.nbits += take as u8;
            if self.nbits == 64 {
                self.flush_word();
            }
            count -= take;
        }
    }

    /// Append the low `count` bits of `bits`, most-significant of those bits
    /// first.  `count` must be in 1..=32 (zero is simply a no-op here).
    #[inline]
    fn write_bits_msb(&mut self, bits: u32, mut count: u32) {
        debug_assert!(count <= 32);
        while count != 0 {
            let space = (64 - self.nbits) as u32;
            let take = space.min(count);
            let shift = count - take;
            let chunk = u64::from(bits >> shift) & ((1u64 << take) - 1);
            self.acc = (self.acc << take) | chunk;
            self.nbits += take as u8;
            if self.nbits == 64 {
                self.flush_word();
            }
            count -= take;
        }
    }

    /// Pad the final partial byte with zero bits, exactly like the reference
    /// bit output stream.  Bits below 64 are in the low `nbits` positions, so
    /// whole bytes are peeled from the top of that nonempty bit sequence.
    fn finish(mut self) -> Vec<u8> {
        while self.nbits >= 8 {
            let shift = self.nbits - 8;
            self.out.push((self.acc >> shift) as u8);
            self.nbits -= 8;
            if self.nbits == 0 {
                self.acc = 0;
            } else {
                self.acc &= (1u64 << self.nbits) - 1;
            }
        }
        if self.nbits != 0 {
            self.out.push((self.acc << (8 - self.nbits)) as u8);
        }
        self.out
    }
}

/// MSB-first bit reader with a 64-bit in-memory window.  Bytes after EOF are
/// treated as zero, matching the reference decoder's infinite-zero bit input.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bits: u64,
    nbits: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bits: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        let available = self.data.len().saturating_sub(self.pos);
        if available >= 8 {
            // The common full-width refill is one fixed-size conversion, which
            // compiles to a single unaligned load plus byte swap on aarch64.
            let bytes: [u8; 8] = self.data[self.pos..self.pos + 8].try_into().unwrap();
            self.pos += 8;
            self.bits = u64::from_be_bytes(bytes);
        } else {
            let mut bytes = [0u8; 8];
            bytes[..available].copy_from_slice(&self.data[self.pos..self.pos + available]);
            self.pos += available;
            self.bits = u64::from_be_bytes(bytes);
        }
        // Zero padding in the high-order window is semantically indistinguishable
        // from the reference infinite-zero EOF behavior, so count all 64 bits.
        self.nbits = 64;
    }

    #[inline(always)]
    fn read_bit(&mut self) -> u8 {
        if self.nbits == 0 {
            self.refill();
        }
        let bit = (self.bits >> 63) as u8;
        self.bits <<= 1;
        self.nbits -= 1;
        bit
    }

    /// Read up to 32 bits and return them in the low bits of the result,
    /// first-read bit at the most-significant of those low positions.
    #[inline]
    fn read_bits_msb(&mut self, mut count: u32) -> u32 {
        debug_assert!(count <= 32);
        if count == 1 {
            return u32::from(self.read_bit());
        }
        let mut result = 0u32;
        while count != 0 {
            if self.nbits == 0 {
                self.refill();
            }
            let take = count.min(self.nbits as u32);
            let chunk = (self.bits >> (64 - take)) as u32;
            // A 32-bit shift by 32 is not a valid u32 operation.  That case
            // can only occur on the first chunk (the decoder's initial code
            // word), where shifting the zero accumulator is unnecessary.
            result = if take == 32 {
                chunk
            } else {
                (result << take) | chunk
            };
            self.bits <<= take;
            self.nbits -= take as u8;
            count -= take;
        }
        result
    }
}

#[inline(always)]
fn low_bits_mask(n: u32) -> u32 {
    debug_assert!((1..=32).contains(&n));
    if n == 32 {
        u32::MAX
    } else {
        (1u32 << n) - 1
    }
}

/// MSB-first arithmetic encoder for cumulative frequency tables whose total is
/// a power of two.  The state update and renormalization are integer-for-integer
/// identical to codec.py's `_encode_fast` when called with a 32-bit state.
pub struct ArithmeticEncoder {
    low: u32,
    high: u32,
    pending: u64,
    bits: BitPacker,
    total_shift: u32,
}

impl ArithmeticEncoder {
    pub fn new(total: u32) -> Self {
        Self::with_capacity(total, 0)
    }

    pub fn with_capacity(total: u32, compressed_capacity: usize) -> Self {
        assert!(
            total.is_power_of_two(),
            "fast arithmetic total must be a power of two"
        );
        assert!(total <= (1 << 30) + 1, "frequency total out of range");
        let mut bits = BitPacker::new();
        bits.out = Vec::with_capacity(compressed_capacity);
        Self {
            low: 0,
            high: MASK,
            pending: 0,
            bits,
            total_shift: total.trailing_zeros(),
        }
    }

    #[inline(always)]
    fn write_bit_with_pending(&mut self, bit: u8) {
        self.bits.write_bit(bit);
        if self.pending != 0 {
            self.bits.write_repeated(bit ^ 1, self.pending);
            self.pending = 0;
        }
    }

    /// Emit the shared top-bit prefix of length `count` from `low`.  Pending
    /// inverse underflow bits belong immediately after the first emitted bit,
    /// exactly as in the iterative reference loop.
    #[inline(always)]
    fn write_shared_prefix(&mut self, low: u32, count: u32) {
        debug_assert!((1..=32).contains(&count));
        let first = (low >> 31) as u8;
        self.write_bit_with_pending(first);
        let remaining = count - 1;
        if remaining != 0 {
            let shift = 32 - count;
            let prefix = (low >> shift) & low_bits_mask(remaining);
            self.bits.write_bits_msb(prefix, remaining);
        }
    }

    /// Renormalize an updated inclusive range.  Equal top bits are a contiguous
    /// prefix of `low ^ high`, so counting leading zeros is exactly the iterative
    /// E1/E2 loop.  Consecutive underflow iterations are precisely consecutive
    /// one bits of `(low & !high)` scanned downward from bit 30; batching them is
    /// likewise an integer identity and does not alter emitted bits.
    #[inline(always)]
    fn renormalize(&mut self, mut low: u32, mut high: u32) {
        if ((low ^ high) & HALF) == 0 {
            let emit_count = (low ^ high).leading_zeros();
            self.write_shared_prefix(low, emit_count);
            low = ((low as u64) << emit_count) as u32;
            high = (((high as u64) << emit_count) | u64::from(low_bits_mask(emit_count))) as u32;
        }

        if (low & !high & QUARTER) != 0 {
            let underflow_count = ((low & !high) << 1).leading_ones();
            self.pending += u64::from(underflow_count);
            // Each underflow step removes a low=1/high=0 bit.  Low's shifted-in
            // bits are zero; high keeps a forced leading one and receives ones at
            // the bottom.  These are the n-fold compositions of the reference
            // integer updates.
            low = (low << underflow_count) & LOWER31;
            high = (((high ^ HALF) << underflow_count) | low_bits_mask(underflow_count)) | HALF;
        }

        self.low = low;
        self.high = high;
    }

    /// Encode one symbol.  `cum` is the inclusive cumulative table used by the
    /// Python codec: symbol `s` occupies `(cum[s-1], cum[s]]` (with zero as the
    /// lower endpoint for symbol zero).
    pub fn write<const N: usize>(&mut self, cum: &[u32; N], symbol: usize) {
        assert!(symbol < N, "symbol out of range");
        let symlow = if symbol == 0 { 0 } else { cum[symbol - 1] };
        let symhigh = cum[symbol];
        assert!(symhigh > symlow, "symbol has zero frequency");

        let oldlow = self.low as u64;
        let rng = self.high as u64 - self.low as u64 + 1;
        let low64 = oldlow + (((symlow as u64) * rng) >> self.total_shift);
        let high64 = oldlow + (((symhigh as u64) * rng) >> self.total_shift) - 1;
        self.renormalize(low64 as u32, high64 as u32);
    }

    /// Encode one binary symbol with P(1)=p1 on a `1 << SHIFT` total.  Because
    /// the total is an exact power of two, the high endpoint is unchanged for a
    /// one and the low endpoint is unchanged for a zero; only the interval split
    /// product is needed.  This is algebraically identical to
    /// `write(&[total-p1,total], bit)`.
    #[inline(always)]
    pub(crate) fn write_binary<const SHIFT: u32>(&mut self, p1: u32, bit: u8) {
        debug_assert_eq!(self.total_shift, SHIFT);
        debug_assert!(bit <= 1);
        let total = 1u32 << SHIFT;
        debug_assert!(p1 > 0 && p1 < total);
        let zero_cum = total - p1;

        let mut low = self.low;
        let mut high = self.high;
        let rng = high as u64 - low as u64 + 1;
        let split = ((zero_cum as u64 * rng) >> SHIFT) as u32;
        debug_assert!(split > 0 && (split as u64) < rng);
        let boundary = low.wrapping_add(split);
        if bit == 0 {
            high = boundary.wrapping_sub(1);
        } else {
            low = boundary;
        }
        self.renormalize(low, high);
    }

    /// Finish using Nayuki's one-bit termination rule and zero-pad to a byte.
    pub fn finish(mut self) -> Vec<u8> {
        self.bits.write_bit(1);
        self.bits.finish()
    }
}

/// MSB-first arithmetic decoder matching codec.py's `_decode_fast`.
pub struct ArithmeticDecoder<'a> {
    bits: BitReader<'a>,
    low: u32,
    high: u32,
    code: u32,
    total_shift: u32,
}

impl<'a> ArithmeticDecoder<'a> {
    pub fn new(data: &'a [u8], total: u32) -> Self {
        assert!(
            total.is_power_of_two(),
            "fast arithmetic total must be a power of two"
        );
        assert!(total <= (1 << 30) + 1, "frequency total out of range");
        let mut bits = BitReader::new(data);
        let code = bits.read_bits_msb(32);
        Self {
            bits,
            low: 0,
            high: MASK,
            code,
            total_shift: total.trailing_zeros(),
        }
    }

    /// Decoder renormalization.  Unlike the encoder, most decode-side runs in
    /// the bit-tree workload have length one; measurements showed that counting
    /// and batching them cost more than it saved.  The loops therefore keep the
    /// reference operation order exactly, while the 64-bit bit reader avoids
    /// per-bit byte-index calculation.
    #[inline(always)]
    fn renormalize(&mut self, mut low: u32, mut high: u32, mut code: u32) {
        while ((low ^ high) & HALF) == 0 {
            code = (code << 1) | u32::from(self.bits.read_bit());
            low <<= 1;
            high = (high << 1) | 1;
        }
        while (low & !high & QUARTER) != 0 {
            code = (code & HALF) | ((code << 1) & LOWER31) | u32::from(self.bits.read_bit());
            low = (low << 1) ^ HALF;
            high = ((high ^ HALF) << 1) | HALF | 1;
        }

        self.low = low;
        self.high = high;
        self.code = code;
    }

    /// Decode one symbol from an inclusive cumulative table.
    pub fn read<const N: usize>(&mut self, cum: &[u32; N]) -> usize {
        let rng = self.high as u64 - self.low as u64 + 1;
        let value64 = ((((self.code - self.low) as u64 + 1) << self.total_shift) - 1) / rng;
        let value = value64 as u32;

        // bisect_right(cum, value): first cumulative entry strictly above value.
        let mut lo = 0usize;
        let mut hi = N;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if cum[mid] <= value {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let symbol = lo;
        assert!(symbol < N, "compressed stream is inconsistent");

        let symlow = if symbol == 0 { 0 } else { cum[symbol - 1] };
        let symhigh = cum[symbol];
        assert!(symhigh > symlow, "decoded zero-frequency symbol");

        let oldlow = self.low as u64;
        let low64 = oldlow + (((symlow as u64) * rng) >> self.total_shift);
        let high64 = oldlow + (((symhigh as u64) * rng) >> self.total_shift) - 1;
        self.renormalize(low64 as u32, high64 as u32, self.code);
        symbol
    }

    /// Decode one binary symbol with P(1)=p1 on a `1 << SHIFT` total.
    ///
    /// The generic decoder computes floor((((code-low+1)<<SHIFT)-1)/rng) and
    /// bisects it against `zero_cum`.  For positive integers that comparison is
    /// exactly `code - low < floor(zero_cum*rng >> SHIFT)`.  Using the split
    /// directly removes the per-bit division and bisection without changing the
    /// selected symbol or any subsequent state.
    #[inline(always)]
    pub(crate) fn read_binary<const SHIFT: u32>(&mut self, p1: u32) -> u8 {
        debug_assert_eq!(self.total_shift, SHIFT);
        let total = 1u32 << SHIFT;
        debug_assert!(p1 > 0 && p1 < total);
        let zero_cum = total - p1;

        let mut low = self.low;
        let mut high = self.high;
        let rng = high as u64 - low as u64 + 1;
        let split = ((zero_cum as u64 * rng) >> SHIFT) as u32;
        debug_assert!(split > 0 && (split as u64) < rng);

        // `code` always lies in the inclusive [low,high] interval for a valid
        // stream, so wrapping_sub is exact subtraction here.  (EOF zero padding
        // still preserves that invariant because every state update is total.)
        let bit = if self.code.wrapping_sub(low) < split {
            0u8
        } else {
            1u8
        };
        let boundary = low.wrapping_add(split);
        if bit == 0 {
            high = boundary.wrapping_sub(1);
        } else {
            low = boundary;
        }
        self.renormalize(low, high, self.code);
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stream_is_0x80() {
        let enc = ArithmeticEncoder::new(8192);
        assert_eq!(enc.finish(), vec![0x80]);
    }

    #[test]
    fn uniform_roundtrip() {
        let mut cum = [0u32; 256];
        for (i, x) in cum.iter_mut().enumerate() {
            *x = (i as u32 + 1) * 32;
        }
        let symbols: Vec<usize> = (0..1000).map(|i| (i * 37 + 11) & 255).collect();
        let mut enc = ArithmeticEncoder::new(8192);
        for &s in &symbols {
            enc.write(&cum, s);
        }
        let payload = enc.finish();
        let mut dec = ArithmeticDecoder::new(&payload, 8192);
        let roundtrip: Vec<usize> = (0..symbols.len()).map(|_| dec.read(&cum)).collect();
        assert_eq!(roundtrip, symbols);
    }

    #[test]
    fn bitpacker_matches_naive_msb_first_model() {
        let mut x = 0xabcdef01u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut naive = Vec::new();
        let mut packer = BitPacker::new();
        for _ in 0..997 {
            match next() % 5 {
                0 => {
                    let bit = (next() & 1) as u8;
                    naive.push(bit);
                    packer.write_bit(bit);
                }
                1 => {
                    let count = 1 + (next() % 32) as usize;
                    let bits = next();
                    for j in 0..count {
                        naive.push(((bits >> (count - 1 - j)) & 1) as u8);
                    }
                    packer.write_bits_msb(bits, count as u32);
                }
                _ => {
                    let bit = (next() & 1) as u8;
                    let count = u64::from(next() % 173);
                    for _ in 0..count {
                        naive.push(bit);
                    }
                    packer.write_repeated(bit, count);
                }
            }
        }
        while naive.len() % 8 != 0 {
            naive.push(0);
        }
        let want: Vec<u8> = naive
            .chunks_exact(8)
            .map(|bits| bits.iter().fold(0u8, |a, &b| (a << 1) | b))
            .collect();
        assert_eq!(packer.finish(), want);
    }

    /// Independent copy of the original iterative binary arithmetic encoding
    /// logic.  This intentionally does not share the production renormalization
    /// or bit-packing code, so it is a meaningful bitstream oracle.
    fn reference_binary_payload(cases: &[(u32, u8)]) -> Vec<u8> {
        let mut low = 0u32;
        let mut high = MASK;
        let mut pending = 0u64;
        let mut bits = Vec::new();
        for &(p1, bit) in cases {
            let zero_cum = 4096u32 - p1;
            let (symlow, symhigh) = if bit == 0 {
                (0, zero_cum)
            } else {
                (zero_cum, 4096)
            };
            let oldlow = low as u64;
            let rng = high as u64 - low as u64 + 1;
            low = (oldlow + ((symlow as u64 * rng) >> 12)) as u32;
            high = (oldlow + ((symhigh as u64 * rng) >> 12) - 1) as u32;
            while ((low ^ high) & HALF) == 0 {
                let outbit = low >> 31;
                bits.push(outbit as u8);
                for _ in 0..pending {
                    bits.push((outbit ^ 1) as u8);
                }
                pending = 0;
                low <<= 1;
                high = (high << 1) | 1;
            }
            while (low & !high & QUARTER) != 0 {
                pending += 1;
                low = (low << 1) ^ HALF;
                high = ((high ^ HALF) << 1) | HALF | 1;
            }
        }
        bits.push(1);
        while bits.len() % 8 != 0 {
            bits.push(0);
        }
        bits.chunks_exact(8)
            .map(|byte| byte.iter().fold(0u8, |a, &b| (a << 1) | b))
            .collect()
    }

    #[test]
    fn binary_fast_path_matches_independent_iterative_oracle() {
        let mut state = 0x31415926u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let cases: Vec<(u32, u8)> = (0..8192)
            .map(|i| {
                let p1 = match i % 113 {
                    0 => 1,
                    1 => 4094,
                    2 => 2048,
                    _ => 1 + next() % 4094,
                };
                (p1, ((next() >> 9) & 1) as u8)
            })
            .collect();
        let mut fast = ArithmeticEncoder::new(4096);
        for &(p1, bit) in &cases {
            fast.write_binary::<12>(p1, bit);
        }
        assert_eq!(fast.finish(), reference_binary_payload(&cases));
    }

    #[test]
    fn binary_fast_path_matches_generic_stream_and_decode() {
        // Deterministic varied binary probabilities and symbols, including very
        // skewed frequencies that exercise long pending-underflow runs.
        let mut state = 0x12345678u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let cases: Vec<(u32, u8)> = (0..4096)
            .map(|i| {
                let p1 = 1 + (next() % 4094);
                let bit = ((next() >> 8) & 1) as u8;
                if i % 97 == 0 {
                    (1, bit)
                } else if i % 131 == 0 {
                    (4094, bit)
                } else {
                    (p1, bit)
                }
            })
            .collect();

        let mut generic = ArithmeticEncoder::new(4096);
        let mut fast = ArithmeticEncoder::new(4096);
        for &(p1, bit) in &cases {
            let cum = [4096 - p1, 4096];
            generic.write(&cum, bit as usize);
            fast.write_binary::<12>(p1, bit);
        }
        let generic_payload = generic.finish();
        let fast_payload = fast.finish();
        assert_eq!(fast_payload, generic_payload);

        let mut generic_dec = ArithmeticDecoder::new(&generic_payload, 4096);
        let mut fast_dec = ArithmeticDecoder::new(&generic_payload, 4096);
        for &(p1, bit) in &cases {
            let cum = [4096 - p1, 4096];
            assert_eq!(generic_dec.read(&cum) as u8, bit);
            assert_eq!(fast_dec.read_binary::<12>(p1), bit);
        }
    }

    #[test]
    fn bit_reader_eof_zeros() {
        let mut r = BitReader::new(&[0xa5]);
        assert_eq!(r.read_bits_msb(8), 0xa5);
        assert_eq!(r.read_bits_msb(32), 0);
        assert_eq!(r.read_bits_msb(1), 0);
    }
}
