//! p73 numeric/structured-binary experts: fixed-point linear prediction and
//! integer-exact residual histograms.
//!
//! This module is a mechanism reimplementation of two paq8px v217 ideas
//! inventoried in PAQINV section O:
//!
//! * `model/LinearPredictionModel.cpp`: adaptive linear predictors at several
//!   byte strides plus cheap hand-coded extrapolations;
//! * `ResidualMap.cpp`: circular cumulative residual histograms queried in
//!   next-bit-consistent windows.
//!
//! It is deliberately **not** a source port.  paq8px v217 uses floating-point
//! online least squares.  Floating point is forbidden here because pipr's
//! container contract requires bit-exact cross-process/cross-platform replay.
//! The adaptive predictors are therefore normalized-LMS filters implemented
//! entirely in integer fixed point.  The exact rounding rules are documented
//! below and in `FixedLms`; no `f32` or `f64` appears anywhere in this module.
//!
//! # Fixed-point LMS arithmetic (bitstream-defining)
//!
//! Each LMS predictor has 32 byte tap inputs `x[k] = byte(pos - stride*(k+1))`
//! plus one bias tap whose constant input is 256.  Weights are signed Q15
//! coefficients.  The prediction accumulator is the exact integer dot product
//! `sum(weight[i] * x[i])`, still in Q15 byte units.  Conversion to an integer
//! byte prediction uses division by 32768 with round-to-nearest, ties away
//! from zero (`round_div_nearest_away`).  The residual histogram is circular
//! modulo 256, so the prediction is finally reduced modulo 256; adding or
//! subtracting any multiple of 256 before that reduction cannot change either
//! the histogram bin or the circular error.
//!
//! After the actual byte `y` is revealed, the signed circular error is the
//! low-byte two's-complement difference `int8(y - prediction)`, in -128..=127.
//! The update is the normalized LMS rule
//!
//! ```text
//! delta_weight[i] = round((mu_q15 * error * x[i]) / (256^2 + sum x[k]^2))
//! weight[i]      = clamp(weight[i] + delta_weight[i], -32768, 32767)
//! ```
//!
//! with `mu_q15 = 8192` (mu = 1/4) and the same round-to-nearest, ties away
//! from zero rule.  The bias denominator term is its constant input squared,
//! 256^2.  There is no leakage/forgetting factor: normalization bounds the
//! step, while exact zero error produces an exact zero update.  This is a
//! simpler and cheaper mechanism than paq's OLS covariance+Cholesky solve.
//!
//! # ResidualMap arithmetic (paq-compatible integer spec)
//!
//! `ResidualMap` stores circular cumulative residual histograms exactly in the
//! paq8px representation: for each context/histogram, `sums[k]` is the number
//! of observations with residual bin <= k, modulo the circular-bin geometry.
//! Updating residual bin `r` increments the suffix `sums[r..256]`; when the
//! total reaches 65535 every prefix entry is halved in place by floor shift.
//! At bit position `bitpos` (0=MSB) with already revealed MSB prefix
//! `partial`, the byte values consistent with next bit zero and next bit one
//! form two circular residual windows of length `1 << (7 - bitpos)`.  Their
//! masses n0/n1 are read by four prefix lookups exactly as in paq.  The
//! probability is the integer-exact Laplace estimate
//!
//! ```text
//! shift     = max(0, bit_length(n0+n1) - 10)
//! sum_small = (n0+n1) >> shift
//! n1s       = (n1 >> shift) + 1
//! p1        = ((n1s << 12) * floor(2^30/(sum_small+2))) >> 30
//! ```
//!
//! where every shift/division is integer floor arithmetic.  The two mixer
//! inputs are paq's scaled evidence channels `(stretch(p1)*128)>>8` and
//! `((p1-2048)*128)>>9`, using arithmetic signed shifts.  Thus byte-valued
//! predictions become bit evidence without paying a bit-tree context-table
//! cost for every byte-valued predictor.
//!
//! # Sleeping discipline
//!
//! Each predictor carries paq's circular absolute-error integrator
//! `errbuf = ((errbuf*15)>>4) + circular_abs_error`.  At steady error E the
//! integrator is approximately 16E, so `errbuf>>4` is an integer error class.
//! The integrators start at 256 (class 16, capped to histogram class 15), not
//! at paq's zero: new evidence is trained but inputs sleep until a predictor
//! demonstrates low error.  Inputs are exactly zero whenever the current error
//! class is greater than 7.  High-error histograms are still trained, so a
//! predictor can wake when its causal error decayed; disabled or inactive
//! predictors neither emit nor train.  This is the main text-safety mechanism
//! and is part of the bitstream definition.
//!
//! # Predictor inventory
//!
//! * contexts 0..2: normalized-LMS order-32 predictors at strides 1, 2, 4;
//! * context 3: horizontal linear extrapolation `2*x1-x2` (stride 1);
//! * context 4: stride-2 linear extrapolation `2*x2-x4`;
//! * context 5: stride-4 linear extrapolation `2*x4-x8`;
//! * context 6: vertical linear extrapolation `2*N-NN`, where `N=byte(pos-R)`
//!   and `NN=byte(pos-2R)` for the independently replayed paq-style record
//!   detector inside this module;
//! * context 7: record-row interpolation `W+N-NW`, with `W=byte(pos-1)`,
//!   `N=byte(pos-R)`, and `NW=byte(pos-R-1)`, again active only when the
//!   detector has confirmed a period R.
//!
//! Contexts 6/7 are sleeping when no record length is confirmed.  They are the
//! row-aware cheap companions described in paq's RecordModel (`maps[3]` and
//! `maps[1]`), while the stride predictors remain useful when no fixed record
//! period exists.

use crate::record_experts::RecordDetector;
use std::array;

pub const NUMERIC_CONTEXTS: usize = 8;
pub const NUMERIC_LMS_CONTEXTS: usize = 3;
const LMS_ORDER: usize = 32;
const LMS_TAPS: usize = LMS_ORDER + 1; // bias tap plus byte taps
const LMS_Q: i64 = 32768;
const LMS_MU_Q15: i64 = 8192; // mu = 1/4
const RESIDUAL_BINS: usize = 256;
const RESIDUAL_HISTOGRAMS: usize = 32;
const RESIDUAL_SCALE: i32 = 128;
const INPUT_ERRBIN_MAX: u32 = 7;
const INITIAL_ERRBUF: u32 = 256;

/// Signed division by a positive integer with round-to-nearest, ties away
/// from zero.  This is deliberately explicit: Rust `/` truncates toward zero
/// and `>>` is a floor shift for negative values, neither of which is the
/// rounding rule used by the LMS filters.
#[inline]
fn round_div_nearest_away(numer: i64, denom: i64) -> i64 {
    debug_assert!(denom > 0);
    if numer >= 0 {
        (numer + denom / 2) / denom
    } else {
        -((-numer + denom / 2) / denom)
    }
}

/// Low-byte circular signed difference in -128..=127.  This is exactly the
/// interpretation of paq's `int8_t(x1-x2)` and is the natural error metric for
/// least-significant bytes of wrapping integer counters.
#[inline]
fn circular_signed_error(actual: u8, prediction: i32) -> i32 {
    (actual as i32).wrapping_sub(prediction) as i8 as i32
}

#[inline]
fn circular_abs_error(actual: u8, prediction: i32) -> u32 {
    let e = circular_signed_error(actual, prediction);
    e.unsigned_abs()
}

/// One integer normalized-LMS byte predictor.  All state transitions are
/// deterministic integer operations in a fixed order.
pub struct FixedLms {
    stride: usize,
    /// Q15 weights.  Index 0 is the bias tap (constant x=256); indices
    /// 1..=32 correspond to byte taps x[0] = byte(pos-stride), then older.
    weights: [i32; LMS_TAPS],
    x: [u8; LMS_ORDER],
    prediction: i32,
}

impl FixedLms {
    pub fn new(stride: usize) -> Self {
        assert!(matches!(stride, 1 | 2 | 4));
        Self {
            stride,
            weights: [0; LMS_TAPS],
            x: [0; LMS_ORDER],
            prediction: 0,
        }
    }

    /// Build the causal tap vector and compute the integer prediction for the
    /// byte at absolute position `pos`.  Bytes before the stream start read as
    /// zero, matching paq's zero-filled ring startup and pipr's other experts.
    pub fn prepare(&mut self, pos: usize, det: &RecordDetector) -> i32 {
        for k in 0..LMS_ORDER {
            self.x[k] = det.byte_at(pos, self.stride * (k + 1));
        }
        let mut acc = self.weights[0] as i64 * 256i64;
        for k in 0..LMS_ORDER {
            acc += self.weights[k + 1] as i64 * self.x[k] as i64;
        }
        let rounded = round_div_nearest_away(acc, LMS_Q);
        self.prediction = rounded.rem_euclid(256) as i32;
        self.prediction
    }

    /// Train on the byte for which `prepare` most recently produced the
    /// prediction.  Both encoder and decoder call this exactly once per byte
    /// in the same model order.
    pub fn update(&mut self, actual: u8) {
        let err = circular_signed_error(actual, self.prediction) as i64;
        if err == 0 {
            return;
        }
        let mut power = 256i64 * 256i64;
        for &x in self.x.iter() {
            let x = x as i64;
            power += x * x;
        }
        let delta0 = round_div_nearest_away(LMS_MU_Q15 * err * 256i64, power);
        self.weights[0] = (self.weights[0] as i64 + delta0).clamp(-32768, 32767) as i32;
        for k in 0..LMS_ORDER {
            let delta = round_div_nearest_away(LMS_MU_Q15 * err * self.x[k] as i64, power);
            self.weights[k + 1] = (self.weights[k + 1] as i64 + delta).clamp(-32768, 32767) as i32;
        }
    }
}

/// Circular cumulative residual histogram collection, integer-exact in the
/// paq8px v217 representation.  Contexts are direct indices (no hashing);
/// each context has 32 independent histograms selected by the caller.
pub struct ResidualMap {
    /// Prefix-sum histograms laid out as
    /// `[context][histogram][bin]`, with `sums[.., k] = count[0]+...+count[k]`.
    sums: Vec<u16>,
    predictions: [i32; NUMERIC_CONTEXTS],
    bases: [u32; NUMERIC_CONTEXTS],
}

impl ResidualMap {
    pub const SKIPPED: u32 = u32::MAX;

    pub fn new() -> Self {
        Self {
            sums: vec![0; NUMERIC_CONTEXTS * RESIDUAL_HISTOGRAMS * RESIDUAL_BINS],
            predictions: [0; NUMERIC_CONTEXTS],
            bases: [Self::SKIPPED; NUMERIC_CONTEXTS],
        }
    }

    /// Select the histogram and byte prediction for one context at the current
    /// byte boundary.  The prediction is stored modulo-free as an integer;
    /// all uses reduce the difference to its low eight bits.
    #[inline]
    pub fn set(&mut self, context: usize, prediction: i32, histogram_id: usize) {
        debug_assert!(context < NUMERIC_CONTEXTS);
        debug_assert!(histogram_id < RESIDUAL_HISTOGRAMS);
        self.predictions[context] = prediction;
        self.bases[context] =
            ((context * RESIDUAL_HISTOGRAMS + histogram_id) * RESIDUAL_BINS) as u32;
    }

    #[inline]
    pub fn skip(&mut self, context: usize) {
        debug_assert!(context < NUMERIC_CONTEXTS);
        self.bases[context] = Self::SKIPPED;
    }

    /// Circular-window mass in `[offset, offset+len)` modulo 256.  `len` is
    /// always 1..=128 here.  This implements the exact prefix arithmetic in
    /// paq's comments: no wrap is `s[a+len-1]-s[a-1]`; wrap is
    /// `s[255]-s[a-1]+s[a+len-256-1]`, with `s[-1]` treated as zero.
    #[inline]
    fn circular_window_mass(s: &[u16], offset: usize, len: usize) -> u32 {
        debug_assert!(offset < RESIDUAL_BINS);
        debug_assert!((1..=128).contains(&len));
        let before = if offset == 0 {
            0u32
        } else {
            s[offset - 1] as u32
        };
        if offset + len <= RESIDUAL_BINS {
            s[offset + len - 1] as u32 - before
        } else {
            s[RESIDUAL_BINS - 1] as u32 - before + s[offset + len - RESIDUAL_BINS - 1] as u32
        }
    }

    /// Return paq's two scaled mixer inputs for this context at the current
    /// bit node, or exact zeros for a skipped context.  `partial` contains the
    /// already revealed MSB-first bits in its low `bitpos` positions (no
    /// sentinel); bitpos 0 means no bits are known.
    pub fn inputs(
        &self,
        context: usize,
        bitpos: usize,
        partial: u8,
        stretch: &[i16; 4096],
    ) -> (i16, i16) {
        debug_assert!(context < NUMERIC_CONTEXTS);
        debug_assert!(bitpos < 8);
        let base = self.bases[context];
        if base == Self::SKIPPED {
            return (0, 0);
        }
        let sbase = base as usize;
        let s = &self.sums[sbase..sbase + RESIDUAL_BINS];
        // paq computes uint8_t(c0 << (8-bpos)) where c0 has a sentinel leading
        // one.  The sentinel overflows out of the byte; what remains is exactly
        // the revealed prefix shifted into the high positions.
        let prefix_high = if bitpos == 0 {
            0i32
        } else {
            ((partial as u32) << (8 - bitpos)) as u8 as i32
        };
        let range = 1usize << (7 - bitpos);
        let bin0 = (192i32 + prefix_high - self.predictions[context]) & 255;
        let bin1 = (bin0 + range as i32) & 255;
        let n0 = Self::circular_window_mass(s, bin0 as usize, range) as u64;
        let n1 = Self::circular_window_mass(s, bin1 as usize, range) as u64;
        let raw_sum = n0 + n1;
        // bit_length(raw_sum)-10, floored at zero.  paq uses clz with an
        // or-one guard; this branch-free-in-effect formulation is the same
        // integer result including raw_sum=0.
        let bits = 64 - raw_sum.leading_zeros();
        let shift = bits.saturating_sub(10);
        let sum_small = raw_sum >> shift;
        let n1s = (n1 >> shift) + 1;
        debug_assert!(sum_small < 1024);
        // DivisionTable::getDT()[n] = floor(2^30/(n+2)).  Compute the same
        // integer floor directly; the table is only a speed cache in paq.
        let dt = (1u64 << 30) / (sum_small + 2);
        let p1 = ((n1s << 12) * dt) >> 30;
        debug_assert!(p1 <= 4096);
        let p1c = p1.min(4095) as usize;
        let stretched = stretch[p1c] as i32;
        let a = (stretched * RESIDUAL_SCALE) >> 8;
        let b = (((p1c as i32) - 2048) * RESIDUAL_SCALE) >> 9;
        (a as i16, b as i16)
    }

    /// Add one fully revealed byte observation to every non-skipped context.
    /// The residual bin is centered at 192 exactly as in paq, reducing the
    /// expected suffix length and keeping query windows cache-friendly.
    pub fn update_byte(&mut self, actual: u8) {
        for context in 0..NUMERIC_CONTEXTS {
            let base = self.bases[context];
            if base == Self::SKIPPED {
                continue;
            }
            let bin = (192i32 + actual as i32 - self.predictions[context]) & 255;
            let start = base as usize;
            let s = &mut self.sums[start..start + RESIDUAL_BINS];
            for k in bin as usize..RESIDUAL_BINS {
                s[k] = s[k].wrapping_add(1);
            }
            if s[RESIDUAL_BINS - 1] == u16::MAX {
                for k in 0..RESIDUAL_BINS {
                    s[k] >>= 1;
                }
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.sums.len() * 2
    }
}

/// Numeric/structured-binary predictor collection.  The two feature families
/// are independently self-describing: LMS contexts 0..2 and hand-extrapolation
/// contexts 3..7.  Both share the same ResidualMap implementation but train
/// disjoint contexts.
pub struct NumericModel {
    det: RecordDetector,
    lms: [FixedLms; NUMERIC_LMS_CONTEXTS],
    map: ResidualMap,
    preds: [i32; NUMERIC_CONTEXTS],
    enabled: [bool; NUMERIC_CONTEXTS],
    awake: [bool; NUMERIC_CONTEXTS],
    errbuf: [u32; NUMERIC_CONTEXTS],
    pub stat_bytes: u64,
    pub stat_awake_inputs: u64,
    pub stat_vertical_active: u64,
}

impl NumericModel {
    pub fn new(lms_enabled: bool, hand_enabled: bool) -> Self {
        let strides = [1usize, 2, 4];
        let mut enabled = [false; NUMERIC_CONTEXTS];
        if lms_enabled {
            enabled[0] = true;
            enabled[1] = true;
            enabled[2] = true;
        }
        if hand_enabled {
            for x in enabled.iter_mut().skip(NUMERIC_LMS_CONTEXTS) {
                *x = true;
            }
        }
        Self {
            det: RecordDetector::new(),
            lms: array::from_fn(|i| FixedLms::new(strides[i])),
            map: ResidualMap::new(),
            preds: [0; NUMERIC_CONTEXTS],
            enabled,
            awake: [false; NUMERIC_CONTEXTS],
            errbuf: [INITIAL_ERRBUF; NUMERIC_CONTEXTS],
            stat_bytes: 0,
            stat_awake_inputs: 0,
            stat_vertical_active: 0,
        }
    }

    /// Byte-boundary causal preparation for absolute position `pos`.  This
    /// uses only bytes already revealed before `pos`.  The internal record
    /// detector is independent of the grand-v8 record feature so the numeric
    /// experiment remains composable in either direction.
    pub fn prepare(&mut self, pos: usize) {
        if self.enabled[0] {
            self.preds[0] = self.lms[0].prepare(pos, &self.det);
        }
        if self.enabled[1] {
            self.preds[1] = self.lms[1].prepare(pos, &self.det);
        }
        if self.enabled[2] {
            self.preds[2] = self.lms[2].prepare(pos, &self.det);
        }

        let x1 = self.det.byte_at(pos, 1) as i32;
        let x2 = self.det.byte_at(pos, 2) as i32;
        let x4 = self.det.byte_at(pos, 4) as i32;
        let x8 = self.det.byte_at(pos, 8) as i32;
        if self.enabled[3] {
            self.preds[3] = 2 * x1 - x2;
        }
        if self.enabled[4] {
            self.preds[4] = 2 * x2 - x4;
        }
        if self.enabled[5] {
            self.preds[5] = 2 * x4 - x8;
        }

        let r = self.det.active_length() as usize;
        let vertical = self.enabled[6] && r != 0;
        if vertical {
            let n = self.det.byte_at(pos, r) as i32;
            let nn = self.det.byte_at(pos, 2 * r) as i32;
            let nw = self.det.byte_at(pos, r + 1) as i32;
            self.preds[6] = 2 * n - nn;
            self.preds[7] = x1 + n - nw;
            self.stat_vertical_active += 1;
        }

        let parity = (pos & 1) as u32;
        for c in 0..NUMERIC_CONTEXTS {
            // Contexts 6/7 are a pair controlled by the same hand feature and
            // by vertical availability.  Context 7 has no independent enable
            // bit in the family layout; mirror context 6's activity.
            let family_enabled = self.enabled[c];
            let active = if c >= 6 {
                self.enabled[6] && r != 0
            } else {
                family_enabled
            };
            if active {
                let errbin = (self.errbuf[c] >> 4).min(15);
                let hist = ((errbin << 1) | parity) as usize;
                self.map.set(c, self.preds[c], hist);
                self.awake[c] = errbin <= INPUT_ERRBIN_MAX;
                if self.awake[c] {
                    self.stat_awake_inputs += 1;
                }
            } else {
                self.map.skip(c);
                self.awake[c] = false;
            }
        }
        self.stat_bytes += 1;
    }

    /// Return the two paq ResidualMap evidence channels for one context, with
    /// the p73 high-error sleep rule applied.  The histogram itself remains
    /// trained even while asleep, allowing later wake-up without rewriting the
    /// past.
    #[inline]
    pub fn input_pair(
        &self,
        context: usize,
        bitpos: usize,
        partial: u8,
        stretch: &[i16; 4096],
    ) -> (i16, i16) {
        if !self.awake[context] {
            (0, 0)
        } else {
            self.map.inputs(context, bitpos, partial, stretch)
        }
    }

    /// Reveal the complete byte.  Train residual histograms, error-integrator
    /// state, adaptive LMS weights, and the independent period detector in a
    /// fixed encoder/decoder-shared order.
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        self.map.update_byte(byte);
        for c in 0..NUMERIC_CONTEXTS {
            let active = if c >= 6 {
                self.enabled[6] && self.det.active_length() != 0
            } else {
                self.enabled[c]
            };
            if active {
                let err = circular_abs_error(byte, self.preds[c]);
                self.errbuf[c] = ((self.errbuf[c] * 15) >> 4) + err;
            }
        }
        for (i, lms) in self.lms.iter_mut().enumerate() {
            if self.enabled[i] {
                lms.update(byte);
            }
        }
        self.det.update_byte(byte, pos);
    }

    pub fn memory_bytes(&self) -> usize {
        self.map.memory_bytes()
            + self.det.cpos_len() * 4
            + self.det.ring_len()
            + LMS_TAPS * 4 * NUMERIC_LMS_CONTEXTS
    }

    pub fn report(&self) -> String {
        format!(
            "numericmem={}B bytes={} awake={} vertical={} rlen={}",
            self.memory_bytes(),
            self.stat_bytes,
            self.stat_awake_inputs,
            self.stat_vertical_active,
            self.det.active_length(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stretch_table() -> [i16; 4096] {
        // The exact inversion of fixed.rs::squash, duplicated here only for a
        // small unit-test oracle.  Integration uses the codec's single table.
        fn squash(d: i32) -> i32 {
            const SQUASH_BASE: [i32; 33] = [
                1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549,
                2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093,
                4094,
            ];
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

    #[test]
    fn residual_empty_is_exactly_neutral() {
        let stretch = stretch_table();
        let mut map = ResidualMap::new();
        map.set(0, 42, 0);
        for bitpos in 0..8 {
            assert_eq!(map.inputs(0, bitpos, 0, &stretch), (0, 0));
        }
    }

    #[test]
    fn residual_exact_zero_msb_prediction_becomes_low_p1() {
        let stretch = stretch_table();
        let mut map = ResidualMap::new();
        map.set(0, 42, 0);
        for _ in 0..20 {
            map.update_byte(42);
        }
        let (_, lin0) = map.inputs(0, 0, 0, &stretch);
        assert!(
            lin0 < -100,
            "zero-msb exact residual should vote bit0, got {lin0}"
        );
        // A separate context with an exact high-MSB byte prediction must vote
        // in the opposite direction.  This also verifies that context lanes do
        // not share histogram state.
        map.set(1, 200, 0);
        for _ in 0..20 {
            map.update_byte(200);
        }
        let (_, lin1) = map.inputs(1, 0, 0, &stretch);
        assert!(
            lin1 > 100,
            "one-msb exact residual should vote bit1, got {lin1}"
        );
    }

    #[test]
    fn rounding_and_circular_error_are_exact() {
        assert_eq!(round_div_nearest_away(32768, 32768), 1);
        assert_eq!(round_div_nearest_away(16384, 32768), 1);
        assert_eq!(round_div_nearest_away(-16384, 32768), -1);
        assert_eq!(round_div_nearest_away(16383, 32768), 0);
        assert_eq!(circular_signed_error(0, 255), 1);
        assert_eq!(circular_signed_error(255, 0), -1);
        assert_eq!(circular_abs_error(0, 128), 128);
    }
}
