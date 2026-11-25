//! Fixed-point log-odds bitwise mixer over the memory-dieted context state.
//!
//! This module is the capstone codec core.  It combines:
//!
//! * the p9 bounded-memory/count31 exact+sparse+backoff context state;
//! * the p10 MSB-first bit-tree representation and paq8l integer logistic
//!   mixer;
//! * a direct interval-mass evaluator which avoids materializing nine dense
//!   256-way expert distributions per byte.
//!
//! The bitstream is a new format.  It is not byte-compatible with either the
//! legacy fp64 byte mixer or the p10 memory-heavy fixed-point prototype.
//! Coefficient arithmetic for the context experts is deterministic fp64 in the
//! same operation order on encode and decode; the mixing, weight adaptation,
//! bit-probability quantization, and arithmetic coding are integer.

use crate::coder::{ArithmeticDecoder, ArithmeticEncoder};
use crate::diet_experts::{pow2_count_weight, ExactMatchExpert, SparseCountTable};
use crate::diet_mixer::Mixer as ByteMixer;

/// Fixed slots in the paq input vector.  Inputs 9..15 are reserved for optional
/// experts.  A zero input is neutral in the logit dot product and does not
/// train (paq's training delta for t=0 is zero), so optional sleeping experts
/// can be represented exactly by leaving their input zero.
pub const MIXER_INPUTS: usize = 16;
const BIT_CONTEXTS: usize = 8;
const TOTAL_SHIFT: u32 = 12;
const TOTAL: u32 = 1 << TOTAL_SHIFT;

// Canonical expert slots.  The first eight are the memory-diet expert set in
// construction order.  SPARSE32QS is optional/sleeping; EXTERNAL is the neural
// hybrid hook.  Keeping these at fixed positions prevents optional experts
// from changing the pairwise rounding positions of the base experts.
pub const EXACT4: usize = 0;
pub const EXACT8: usize = 1;
pub const EXACT16: usize = 2;
pub const SPARSE2: usize = 3;
pub const SPARSE4: usize = 4;
pub const SPARSE8: usize = 5;
pub const SPARSE16: usize = 6;
pub const BACKOFF: usize = 7;
pub const SPARSE32QS: usize = 8;
pub const EXTERNAL: usize = 15;

// paq8l logistic interpolation table.  Input logits are scaled by 256 and
// output probabilities by 4096.
const SQUASH_BASE: [i32; 33] = [
    1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348,
    3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094,
];

#[inline]
pub fn squash(d: i32) -> i32 {
    if d > 2047 {
        return 4095;
    }
    if d < -2047 {
        return 0;
    }
    let w = d & 127;
    let i = ((d >> 7) + 16) as usize;
    (SQUASH_BASE[i] * (128 - w) + SQUASH_BASE[i + 1] * w + 64) >> 7
}

fn make_stretch() -> [i16; 4096] {
    // Exactly the inversion loop in paq8l's Stretch constructor.
    let mut t = [0i16; 4096];
    let mut pi = 0usize;
    for x in -2047i32..=2047 {
        let i = squash(x) as usize;
        while pi <= i {
            t[pi] = x as i16;
            pi += 1;
        }
    }
    t[4095] = 2047;
    t
}

#[inline]
fn train_delta(t: i32, err: i32) -> i32 {
    // paq8l NOASM train(): w[i]+((t[i]*err*2>>16)+1>>1).
    (((t * err * 2) >> 16) + 1) >> 1
}

/// Direct paq8l-style integer logistic mixer with one weight vector per bit position.
pub struct PaqLogitMixer {
    weights: [i16; BIT_CONTEXTS * MIXER_INPUTS],
    tx: [i16; MIXER_INPUTS],
    cxt: usize,
    pr: i32,
    active: bool,
}

impl PaqLogitMixer {
    pub fn new(initial_weight: i16) -> Self {
        Self {
            weights: [initial_weight; BIT_CONTEXTS * MIXER_INPUTS],
            tx: [0; MIXER_INPUTS],
            cxt: 0,
            pr: 2048,
            active: false,
        }
    }

    pub fn predict(&mut self, inputs: &[i16; MIXER_INPUTS], cxt: usize) -> i32 {
        assert!(cxt < BIT_CONTEXTS);
        self.tx.copy_from_slice(inputs);
        let base = cxt * MIXER_INPUTS;
        let mut sum = 0i32;
        let mut i = 0usize;
        while i < MIXER_INPUTS {
            let t0 = self.tx[i] as i32;
            let w0 = self.weights[base + i] as i32;
            let (t1, w1) = if i + 1 < MIXER_INPUTS {
                (self.tx[i + 1] as i32, self.weights[base + i + 1] as i32)
            } else {
                (0, 0)
            };
            sum += (t0 * w0 + t1 * w1) >> 8;
            i += 2;
        }
        self.pr = squash(sum >> 8);
        self.cxt = cxt;
        self.active = true;
        self.pr
    }

    pub fn update(&mut self, y: u8) {
        assert!(self.active, "predict must precede update");
        assert!(y <= 1);
        let err = (((y as i32) << 12) - self.pr) * 7;
        assert!((-32768..32768).contains(&err));
        let base = self.cxt * MIXER_INPUTS;
        for i in 0..MIXER_INPUTS {
            let wt = self.weights[base + i] as i32 + train_delta(self.tx[i] as i32, err);
            self.weights[base + i] = wt.clamp(-32768, 32767) as i16;
        }
        self.active = false;
    }

    #[cfg(test)]
    pub fn weights(&self) -> &[i16] {
        &self.weights
    }
}

#[inline]
fn sum_u8_range(row: &[u8], lo: usize, hi: usize) -> u32 {
    row[lo..hi].iter().map(|&x| x as u32).sum()
}

#[inline]
fn sum_u32_range(row: &[u32], lo: usize, hi: usize) -> u32 {
    row[lo..hi].iter().sum()
}

fn sparse_count_range(table: &SparseCountTable, slot: isize, lo: usize, hi: usize) -> u32 {
    if slot < 0 {
        return 0;
    }
    let slot = slot as usize;
    let mut sum = 0u32;
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        let b = b as usize;
        if b >= lo && b < hi {
            sum += c as u32;
        }
    }
    table.for_each_overflow(slot, |b, c| {
        let bu = b as usize;
        if bu >= lo && bu < hi {
            sum += c;
        }
    });
    sum
}

/// Quantized sparse32qs continuation evidence in a byte interval.
/// Iteration order is the table's deterministic inline-then-overflow insertion
/// order; the summed values are exact powers of two in fp64.
fn sparse32qs_count_range(table: &SparseCountTable, slot: isize, lo: usize, hi: usize) -> f64 {
    if slot < 0 {
        return 0.0;
    }
    let slot = slot as usize;
    let mut sum = 0.0f64;
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        let b = b as usize;
        if b >= lo && b < hi {
            sum += pow2_count_weight(c as u32);
        }
    }
    table.for_each_overflow(slot, |b, c| {
        let bu = b as usize;
        if bu >= lo && bu < hi {
            sum += pow2_count_weight(c);
        }
    });
    sum
}

#[inline]
fn exact_mass(expert: &ExactMatchExpert, backoff_mass: f64, lo: usize, hi: usize) -> f64 {
    let mut p = expert.base_coeff * backoff_mass;
    let pred = expert.pred_byte;
    if pred >= 0 {
        let pu = pred as usize;
        if pu >= lo && pu < hi {
            p += expert.spike_mass;
        }
    }
    p
}

#[inline]
fn quantize_f64_ratio_p12(one: f64, parent: f64) -> u16 {
    assert!(parent.is_finite() && parent > 0.0);
    let q = (one / parent * 4095.0 + 0.5).floor();
    q.clamp(0.0, 4095.0) as u16
}

/// Fixed-point bitwise mixer over the bounded-memory dieted context experts.
///
/// Expert probabilities are evaluated only on the binary interval needed at
/// the current bit node.  The interval masses are deterministic fp64 because
/// the underlying memory-diet expert coefficients are fp64; every quantity
/// entering the adaptive mixer and arithmetic coder is then quantized through
/// paq's integer 12-bit/logit representation.
pub struct DirectFixedPointByteMixer {
    byte_mixer: ByteMixer,
    logit_mixer: PaqLogitMixer,
    stretch: [i16; 4096],
    parent: [f64; MIXER_INPUTS],
    one: [f64; MIXER_INPUTS],
    lo: usize,
    size: usize,
    mid: usize,
    bitpos: usize,
    partial_byte: u8,
    byte_prepared: bool,
    external: Option<Box<[f64; 256]>>,
    external_required: bool,
}

impl DirectFixedPointByteMixer {
    pub fn new() -> Self {
        Self::with_zoo32(false)
    }

    pub fn with_zoo32(zoo32: bool) -> Self {
        Self::with_options(zoo32, false)
    }

    pub fn with_options(zoo32: bool, external_required: bool) -> Self {
        Self {
            byte_mixer: ByteMixer::with_zoo32(zoo32),
            logit_mixer: PaqLogitMixer::new(128),
            stretch: make_stretch(),
            parent: [0.0; MIXER_INPUTS],
            one: [0.0; MIXER_INPUTS],
            lo: 0,
            size: 256,
            mid: 128,
            bitpos: 0,
            partial_byte: 0,
            byte_prepared: false,
            external: None,
            external_required,
        }
    }

    /// Compute the memory-diet byte experts' masses in byte-value interval [lo,hi).
    /// Unused optional mixer inputs remain exactly zero.
    fn masses_in_range(&self, lo: usize, hi: usize) -> [f64; MIXER_INPUTS] {
        let bm = &self.byte_mixer;
        let bo = &bm.backoff;
        let len = (hi - lo) as f64;

        // Zero-order prior mass.  alpha=0.25 exactly, so the numerator needs
        // only an integer count sum plus len/4.
        let zcounts = sum_u32_range(&bm.zero_counts, lo, hi);
        let zmass = (zcounts as f64 + 0.25 * len) / (bm.zero_total as f64 + 64.0);
        let mut backoff_mass = bo.base_coeff * zmass;

        if bo.mlecoef[1] != 0.0 {
            let base = bo.k1 << 8;
            let c1 = sum_u8_range(&bo.count1[base..base + 256], lo, hi);
            backoff_mass += bo.mlecoef[1] * c1 as f64;
        }
        let c2 = sum_u8_range(bm.dense2.row_slice(bo.k2), lo, hi);
        if bo.mlecoef[2] != 0.0 {
            backoff_mass += bo.mlecoef[2] * c2 as f64;
        }
        if bo.mlecoef[3] != 0.0 {
            let c3 = sparse_count_range(&bo.table3, bo.slot3, lo, hi);
            backoff_mass += bo.mlecoef[3] * c3 as f64;
        }
        if bo.mlecoef[4] != 0.0 {
            let c4 = sparse_count_range(&bm.table4, bo.slot4, lo, hi);
            backoff_mass += bo.mlecoef[4] * c4 as f64;
        }

        let mut out = [0.0f64; MIXER_INPUTS];
        out[EXACT4] = exact_mass(&bm.exact4, backoff_mass, lo, hi);
        out[EXACT8] = exact_mass(&bm.exact8, backoff_mass, lo, hi);
        out[EXACT16] = exact_mass(&bm.exact16, backoff_mass, lo, hi);

        out[SPARSE2] = bm.sparse2.base_coeff * backoff_mass;
        if bm.sparse2.slot >= 0 {
            out[SPARSE2] += c2 as f64 / bm.sparse2.den;
        }
        out[SPARSE4] = bm.sparse4.base_coeff * backoff_mass;
        if bm.sparse4.slot >= 0 {
            out[SPARSE4] +=
                sparse_count_range(&bm.table4, bm.sparse4.slot, lo, hi) as f64 / bm.sparse4.den;
        }
        out[SPARSE8] = bm.sparse8.base_coeff * backoff_mass;
        if bm.sparse8.slot >= 0 {
            out[SPARSE8] +=
                sparse_count_range(&bm.table8, bm.sparse8.slot, lo, hi) as f64 / bm.sparse8.den;
        }
        out[SPARSE16] = bm.sparse16.base_coeff * backoff_mass;
        if bm.sparse16.slot >= 0 {
            out[SPARSE16] +=
                sparse_count_range(&bm.table16, bm.sparse16.slot, lo, hi) as f64 / bm.sparse16.den;
        }
        if bm.zoo32 && bm.sparse32qs.participating {
            if let Some(table32) = bm.table32.as_ref() {
                out[SPARSE32QS] = bm.sparse32qs.base_coeff * backoff_mass;
                out[SPARSE32QS] +=
                    sparse32qs_count_range(table32, bm.sparse32qs.slot, lo, hi) / bm.sparse32qs.den;
            }
        }
        out[BACKOFF] = backoff_mass;
        if let Some(ext) = self.external.as_ref() {
            out[EXTERNAL] = ext[lo..hi].iter().sum();
        }
        out
    }

    fn prepare_byte(&mut self) {
        if self.external_required && self.external.is_none() {
            panic!("external-expert mixer requires set_external before every byte");
        }
        self.byte_mixer.prepare_keys_only();
        self.parent = self.masses_in_range(0, 256);
        self.lo = 0;
        self.size = 256;
        self.mid = 128;
        self.bitpos = 0;
        self.partial_byte = 0;
        self.byte_prepared = true;
    }

    /// Return P(next bit=1) as a 12-bit integer for the current bit position.
    pub fn bit_prob(&mut self) -> i32 {
        if !self.byte_prepared {
            self.prepare_byte();
        }
        let half = self.size >> 1;
        self.mid = self.lo + half;
        let hi = self.lo + self.size;
        self.one = self.masses_in_range(self.mid, hi);
        let mut inputs = [0i16; MIXER_INPUTS];
        for e in 0..MIXER_INPUTS {
            if self.parent[e] != 0.0 {
                let q = quantize_f64_ratio_p12(self.one[e], self.parent[e]);
                inputs[e] = self.stretch[q as usize];
            }
        }
        self.logit_mixer.predict(&inputs, self.bitpos)
    }

    /// Reveal one bit, train the integer mixer, and update byte state after
    /// the eighth bit.  This is exactly the streaming operation available to
    /// both encoder and decoder.
    pub fn update_bit(&mut self, bit: u8) {
        assert!(bit <= 1);
        self.logit_mixer.update(bit);
        self.partial_byte = (self.partial_byte << 1) | bit;
        let half = self.size >> 1;
        if bit == 1 {
            self.parent = self.one;
            self.lo = self.mid;
        } else {
            for e in 0..MIXER_INPUTS {
                if self.parent[e] != 0.0 {
                    self.parent[e] -= self.one[e];
                    // Roundoff can produce a tiny negative residual for a nearly
                    // empty lower interval.  The exact mathematical mass remains
                    // positive because every base expert has smoothed support.
                    if self.parent[e] <= 0.0 {
                        self.parent[e] = f64::MIN_POSITIVE;
                    }
                }
            }
        }
        self.size = half;
        self.bitpos += 1;
        if self.bitpos == 8 {
            let byte = self.partial_byte;
            self.byte_mixer.update_statistics(byte);
            self.bitpos = 0;
            self.partial_byte = 0;
            self.lo = 0;
            self.size = 256;
            self.byte_prepared = false;
            self.external = None;
        }
    }

    /// Supply the external neural expert's normalized byte distribution for
    /// the next byte.  The distribution is copied; caller mutation cannot
    /// affect the replayed model.  Values must be finite and nonnegative.
    pub fn set_external(&mut self, dist: &[f64; 256]) -> Result<(), &'static str> {
        if self.byte_prepared {
            return Err("external distribution must be supplied before the byte is prepared");
        }
        let mut total = 0.0f64;
        for &x in dist.iter() {
            if !x.is_finite() || x < 0.0 {
                return Err("external distribution must be finite and nonnegative");
            }
            total += x;
        }
        if !(total > 0.0) || !total.is_finite() {
            return Err("external distribution must have positive finite mass");
        }
        self.external = Some(Box::new(*dist));
        Ok(())
    }

    pub fn clear_external(&mut self) {
        if !self.byte_prepared {
            self.external = None;
        }
    }

    /// Logical table-memory report forwarded from the memory-diet state.
    pub fn memory_report(&self) -> String {
        self.byte_mixer.memory_report()
    }
}

impl Default for DirectFixedPointByteMixer {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn coding_p12(pr: i32) -> u32 {
    (pr as u32).clamp(1, TOTAL - 2)
}

/// Encode with the direct-segment fixed-point evaluator.
pub fn adaptive_encode_fixed_direct(data: &[u8]) -> Vec<u8> {
    adaptive_encode_fixed_direct_with_options(data, false)
}

pub fn adaptive_encode_fixed_direct_with_options(data: &[u8], zoo32: bool) -> Vec<u8> {
    adaptive_encode_fixed_direct_with_report_options(data, zoo32).0
}

/// Encode and retain a memory report.  The report is diagnostic only; it is
/// not part of the bitstream.
pub fn adaptive_encode_fixed_direct_with_report(data: &[u8]) -> (Vec<u8>, String) {
    adaptive_encode_fixed_direct_with_report_options(data, false)
}

pub fn adaptive_encode_fixed_direct_with_report_options(
    data: &[u8],
    zoo32: bool,
) -> (Vec<u8>, String) {
    let mut model = DirectFixedPointByteMixer::with_zoo32(zoo32);
    let mut encoder = ArithmeticEncoder::new(TOTAL);
    for &byte in data {
        for bitpos in 0..8 {
            let bit = (byte >> (7 - bitpos)) & 1;
            let p1 = coding_p12(model.bit_prob());
            let cum = [TOTAL - p1, TOTAL];
            encoder.write(&cum, bit as usize);
            model.update_bit(bit);
        }
    }
    let report = model.memory_report();
    (encoder.finish(), report)
}

/// Decode exactly `num_bytes` bytes from a fixed-point bitwise payload.
pub fn adaptive_decode_fixed_direct(encoded: &[u8], num_bytes: usize) -> Vec<u8> {
    adaptive_decode_fixed_direct_with_options(encoded, num_bytes, false)
}

pub fn adaptive_decode_fixed_direct_with_options(
    encoded: &[u8],
    num_bytes: usize,
    zoo32: bool,
) -> Vec<u8> {
    let mut model = DirectFixedPointByteMixer::with_zoo32(zoo32);
    let mut decoder = ArithmeticDecoder::new(encoded, TOTAL);
    let mut result = Vec::with_capacity(num_bytes);
    for _ in 0..num_bytes {
        let mut byte = 0u8;
        for _ in 0..8 {
            let p1 = coding_p12(model.bit_prob());
            let cum = [TOTAL - p1, TOTAL];
            let bit = decoder.read(&cum) as u8;
            byte = (byte << 1) | bit;
            model.update_bit(bit);
        }
        result.push(byte);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squash_reference_values() {
        assert_eq!(squash(-5000), 0);
        assert_eq!(squash(-2047), 1);
        assert_eq!(squash(-256), 1101);
        assert_eq!(squash(0), 2047);
        assert_eq!(squash(256), 2994);
        assert_eq!(squash(2048), 4095);
    }

    #[test]
    fn train_delta_zero_input_is_exactly_zero() {
        for err in [-28665, -7, 0, 7, 28665] {
            assert_eq!(train_delta(0, err), 0);
        }
    }

    #[test]
    fn small_roundtrips() {
        for data in [
            &b""[..],
            &b"\0"[..],
            &b"A"[..],
            &b"hello world hello world hello world"[..],
            &[0, 1, 2, 3, 250, 251, 252, 253, 254, 255][..],
        ] {
            let enc = adaptive_encode_fixed_direct(data);
            assert_eq!(adaptive_decode_fixed_direct(&enc, data.len()), data);
        }
    }

    #[test]
    fn deterministic_repeated_encode() {
        let data = b"the same deterministic bytes the same deterministic bytes";
        let a = adaptive_encode_fixed_direct(data);
        let b = adaptive_encode_fixed_direct(data);
        assert_eq!(a, b);
    }
}
