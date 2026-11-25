//! Bit-exact port of the 32-bit power-of-two-total arithmetic coder in
//! `codec.py` (itself adapted from Project Nayuki's reference implementation).

const HALF: u32 = 1 << 31;
const QUARTER: u32 = 1 << 30;
const MASK: u32 = u32::MAX;

/// MSB-first arithmetic encoder for cumulative frequency tables whose total is
/// a power of two.  The state update and renormalization are integer-for-integer
/// identical to codec.py's `_encode_fast` when called with a 32-bit state.
pub struct ArithmeticEncoder {
    low: u32,
    high: u32,
    pending: u64,
    out: Vec<u8>,
    byte_acc: u8,
    numbits: u8,
    total_shift: u32,
}

impl ArithmeticEncoder {
    pub fn new(total: u32) -> Self {
        assert!(
            total.is_power_of_two(),
            "fast arithmetic total must be a power of two"
        );
        assert!(total <= (1 << 30) + 1, "frequency total out of range");
        Self {
            low: 0,
            high: MASK,
            pending: 0,
            out: Vec::new(),
            byte_acc: 0,
            numbits: 0,
            total_shift: total.trailing_zeros(),
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: u8) {
        debug_assert!(bit <= 1);
        self.byte_acc = (self.byte_acc << 1) | bit;
        self.numbits += 1;
        if self.numbits == 8 {
            self.out.push(self.byte_acc);
            self.byte_acc = 0;
            self.numbits = 0;
        }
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
        let mut low = low64 as u32;
        let mut high = high64 as u32;

        // Emit equal top bits, followed by saved inverse underflow bits.
        while ((low ^ high) & HALF) == 0 {
            let bit = low >> 31;
            self.write_bit(bit as u8);
            let inverse = (bit ^ 1) as u8;
            while self.pending != 0 {
                self.write_bit(inverse);
                self.pending -= 1;
            }
            low = low.wrapping_shl(1) & MASK;
            high = (high.wrapping_shl(1) & MASK) | 1;
        }

        // Count and remove middle-quarter underflow bits.
        while (low & !high & QUARTER) != 0 {
            self.pending += 1;
            low = low.wrapping_shl(1) ^ HALF;
            high = ((high ^ HALF).wrapping_shl(1)) | HALF | 1;
        }

        self.low = low;
        self.high = high;
    }

    /// Finish using Nayuki's one-bit termination rule and zero-pad to a byte.
    pub fn finish(mut self) -> Vec<u8> {
        self.write_bit(1);
        if self.numbits != 0 {
            self.byte_acc <<= 8 - self.numbits;
            self.out.push(self.byte_acc);
        }
        self.out
    }
}

/// MSB-first arithmetic decoder matching codec.py's `_decode_fast`.
pub struct ArithmeticDecoder<'a> {
    data: &'a [u8],
    bitpos: usize,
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
        let mut dec = Self {
            data,
            bitpos: 0,
            low: 0,
            high: MASK,
            code: 0,
            total_shift: total.trailing_zeros(),
        };
        for _ in 0..32 {
            dec.code = (dec.code << 1) | dec.read_bit() as u32;
        }
        dec
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        let byte_index = self.bitpos >> 3;
        let bit = if byte_index < self.data.len() {
            (self.data[byte_index] >> (7 - (self.bitpos & 7))) & 1
        } else {
            0
        };
        self.bitpos += 1;
        bit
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
        let mut low = low64 as u32;
        let mut high = high64 as u32;
        let mut code = self.code;

        while ((low ^ high) & HALF) == 0 {
            code = (code.wrapping_shl(1) & MASK) | self.read_bit() as u32;
            low = low.wrapping_shl(1) & MASK;
            high = (high.wrapping_shl(1) & MASK) | 1;
        }
        while (low & !high & QUARTER) != 0 {
            code = (code & HALF) | (code.wrapping_shl(1) & (MASK >> 1)) | self.read_bit() as u32;
            low = low.wrapping_shl(1) ^ HALF;
            high = ((high ^ HALF).wrapping_shl(1)) | HALF | 1;
        }

        self.low = low;
        self.high = high;
        self.code = code;
        symbol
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
}
