//! p134 u16 sample-domain residual experts (oracle hypothesis H3).
//!
//! The grand-v12 numeric specialist already contains byte-domain stride-2
//! linear predictors, but its error integrator is shared across both byte
//! positions.  On dense little-endian u16 sample data the low bytes are noisy
//! enough that this aggregate error gate hides the much more predictable high
//! bytes, and byte-wise extrapolation cannot represent the carry interaction
//! inside a 16-bit sample.  This module therefore assembles causal u16 samples
//! explicitly.
//!
//! Two exact-integer predictors are maintained:
//!
//! * LIN: horizontal linear extrapolation `2*s1 - s2`;
//! * REP: sample persistence `s1`.
//!
//! Low-byte lanes use circular low-byte residual histograms.  High-byte lanes
//! use signed full-sample residual histograms with exact one-unit resolution
//! in `-512..=511`; outside residuals are not inserted into the high-byte
//! histograms.  This asymmetry is deliberate.  Modulo-byte residual maps
//! cannot distinguish `r` from `r +/- 256`, while those carries are precisely
//! the high-bit events the oracle measured.  Coarse outlier bins are not used
//! either: empirically their small but broad mass forms a uniform noise floor
//! over all high-byte values and destroys the sharp small-residual evidence.
//!
//! Histogram contexts follow the mission mechanism:
//!
//! * low-byte residual histograms: quantized sign+magnitude of the previous
//!   sample delta and a quantized previous-sample high byte;
//! * high-byte residual histograms: the coarser quantized delta only.  The
//!   high-byte target is already conditioned on the fully decoded current low
//!   byte at query time, so richer high-byte histogram keys were measured to
//!   fragment the small sample count without improving causal evidence.
//!
//! Sleeping discipline is domain detection rather than prediction error: byte
//! equality at distance two is counted separately for even and odd absolute
//! byte positions, with distance-one equality as a control.  Dense u16 sample
//! data has a large equality excess in exactly one phase (the high-byte phase;
//! xray is about 90% there while text is phase-symmetric).  The family wakes
//! only after each phase has at least 256 observations and one phase exceeds
//! all of: lag-2 equality >= 0.35, parity contrast >= 0.25, and lag-1 contrast
//! >= 0.20.  Before the latch every mixer input is exactly zero.  The detector
//! latch and phase inference are encoder/decoder-shared integer functions of
//! already decoded bytes only.
//!
//! All arithmetic is deterministic integer arithmetic.  There is no floating
//! point in the bitstream-defining path.

const RING_BITS: usize = 4;
const RING: usize = 1 << RING_BITS;
const RES_RADIUS: i32 = 512;
const RES_BINS: usize = 1025; // exact signed residuals -512..=511
const LOW_BINS: usize = 256;
const LOW_HCLASS: usize = 40;
const LOW_QD: usize = 16;
const LOW_CONTEXTS: usize = LOW_QD * LOW_HCLASS; // 640
const HIGH_CONTEXTS: usize = LOW_QD; // quantized delta only
const SCALE_TOTAL: u32 = 4096;
const RESIDUAL_SCALE: i32 = 128;

/// Quantized sample delta: sign in bit 3, magnitude class in the low bits.
/// Classes are 0, 1, 2..3, 4..7, 8..15, 16..31, 32..63, and >=64.
#[inline]
fn quantized_delta(delta: i32) -> usize {
    let ad = delta.unsigned_abs();
    let mag = if ad == 0 {
        0
    } else if ad == 1 {
        1
    } else if ad < 4 {
        2
    } else if ad < 8 {
        3
    } else if ad < 16 {
        4
    } else if ad < 32 {
        5
    } else if ad < 64 {
        6
    } else {
        7
    };
    (if delta < 0 { 8 } else { 0 }) | mag
}

/// High-byte quantization measured for xray-like data: exact for the densely
/// populated 0..31 range, then eight coarse high-intensity classes.
#[inline]
fn high_class(h: i32) -> usize {
    if h < 32 {
        h.max(0) as usize
    } else {
        32 + (((h - 32) >> 3).min(7) as usize)
    }
    .min(LOW_HCLASS - 1)
}

// Error-adaptive residual-map gating was measured but not retained: the
// byte-position split is the dominant reliability distinction on u16 sample
// data, while adding even one smooth error class fragmented the small causal
// histograms and slightly worsened adaptive residual cost.

#[inline]
fn residual_bin(r: i32) -> Option<usize> {
    if (-RES_RADIUS..RES_RADIUS).contains(&r) {
        Some((r + RES_RADIUS) as usize)
    } else {
        None
    }
}

/// Return the integer-exact paq ResidualMap evidence pair for two next-bit
/// masses.  This is the same Laplace/division arithmetic as the numeric
/// specialist, but operates on already materialized target-byte masses rather
/// than circular residual windows.
#[inline]
fn evidence_pair(n0: u64, n1: u64, stretch: &[i16; 4096]) -> (i16, i16) {
    let raw_sum = n0 + n1;
    let bits = 64 - raw_sum.leading_zeros();
    let shift = bits.saturating_sub(10);
    let sum_small = raw_sum >> shift;
    let n1s = (n1 >> shift) + 1;
    debug_assert!(sum_small < 1024);
    let dt = (1u64 << 30) / (sum_small + 2);
    let p1 = ((n1s << 12) * dt) >> 30;
    debug_assert!(p1 <= 4096);
    let p1c = p1.min(4095) as usize;
    let stretched = stretch[p1c] as i32;
    let a = (stretched * RESIDUAL_SCALE) >> 8;
    let b = (((p1c as i32) - 2048) * RESIDUAL_SCALE) >> 9;
    (a as i16, b as i16)
}

/// Extract the two bit-window masses for a complete byte-value cumulative
/// distribution.  `partial` is the already revealed MSB-first prefix without a
/// sentinel, exactly as in the codec bit tree.
#[inline]
fn bit_window_masses(cum: &[u32; 257], bitpos: usize, partial: u8) -> (u64, u64) {
    debug_assert!(bitpos < 8);
    let range = 1usize << (7 - bitpos);
    let base = if bitpos == 0 {
        0usize
    } else {
        ((partial as usize) << (8 - bitpos)) & 0xff
    };
    let n0 = (cum[base + range] - cum[base]) as u64;
    let n1 = (cum[base + 2 * range] - cum[base + range]) as u64;
    (n0, n1)
}

#[derive(Clone, Copy)]
struct PredictorState {
    prediction: i32,
    low_context: usize,
    high_context: usize,
    low_cum: [u32; 257],
    high_cum: [u32; 257],
}

impl PredictorState {
    fn new() -> Self {
        Self {
            prediction: 0,
            low_context: 0,
            high_context: 0,
            low_cum: [0; 257],
            high_cum: [0; 257],
        }
    }
}

/// One residual predictor family.  LIN and REP have independent histograms;
/// their mixer lanes are also independent.
struct ResidualPredictor {
    // Low-byte circular residual histograms: [context][residual byte].
    low_counts: Vec<u16>,
    low_totals: Vec<u32>,
    // High-byte signed full-sample residual histograms: [context][signed bin].
    high_counts: Vec<u16>,
    high_totals: Vec<u32>,
}

impl ResidualPredictor {
    fn new() -> Self {
        Self {
            low_counts: vec![0; LOW_CONTEXTS * LOW_BINS],
            low_totals: vec![0; LOW_CONTEXTS],
            high_counts: vec![0; HIGH_CONTEXTS * RES_BINS],
            high_totals: vec![0; HIGH_CONTEXTS],
        }
    }

    #[inline]
    fn low_slice(&self, context: usize) -> &[u16] {
        let base = context * LOW_BINS;
        &self.low_counts[base..base + LOW_BINS]
    }

    #[inline]
    fn high_slice(&self, context: usize) -> &[u16] {
        let base = context * RES_BINS;
        &self.high_counts[base..base + RES_BINS]
    }

    fn update(&mut self, low_context: usize, high_context: usize, prediction: i32, actual: u16) {
        let actual_i = actual as i32;
        let low_res = (actual_i - prediction) & 255;
        let lbase = low_context * LOW_BINS;
        self.low_counts[lbase + low_res as usize] += 1;
        self.low_totals[low_context] += 1;
        if self.low_totals[low_context] >= SCALE_TOTAL {
            let start = lbase;
            for x in &mut self.low_counts[start..start + LOW_BINS] {
                *x >>= 1;
            }
            self.low_totals[low_context] >>= 1;
        }

        let r = actual_i - prediction;
        if let Some(bin) = residual_bin(r) {
            let hbase = high_context * RES_BINS;
            self.high_counts[hbase + bin] += 1;
        }
        self.high_totals[high_context] += 1;
        if self.high_totals[high_context] >= SCALE_TOTAL {
            let start = high_context * RES_BINS;
            for x in &mut self.high_counts[start..start + RES_BINS] {
                *x >>= 1;
            }
            self.high_totals[high_context] >>= 1;
        }
    }

    fn memory_bytes(&self) -> usize {
        (self.low_counts.len() + self.high_counts.len()) * 2
            + (self.low_totals.len() + self.high_totals.len()) * 4
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ByteRole {
    Low,
    High,
}

/// Sleeping u16 sample-domain residual expert collection.
pub struct U16ResExperts {
    ring: [u8; RING],
    eq2_hits: [u32; 2],
    eq1_hits: [u32; 2],
    totals: [u32; 2],
    awake: bool,
    /// Absolute byte-position parity that carries u16 high bytes.  Low bytes
    /// are the opposite parity.  Meaningful only once `awake` is set.
    high_phase: usize,
    pending_low: u8,
    role: Option<ByteRole>,
    lin: ResidualPredictor,
    rep: ResidualPredictor,
    lin_state: PredictorState,
    rep_state: PredictorState,
    stat_bytes: u64,
    stat_awake_bytes: u64,
    stat_low_bytes: u64,
    stat_high_bytes: u64,
    stat_samples_trained: u64,
}

impl U16ResExperts {
    pub fn new() -> Self {
        Self {
            ring: [0; RING],
            eq2_hits: [0; 2],
            eq1_hits: [0; 2],
            totals: [0; 2],
            awake: false,
            high_phase: 0,
            pending_low: 0,
            role: None,
            lin: ResidualPredictor::new(),
            rep: ResidualPredictor::new(),
            lin_state: PredictorState::new(),
            rep_state: PredictorState::new(),
            stat_bytes: 0,
            stat_awake_bytes: 0,
            stat_low_bytes: 0,
            stat_high_bytes: 0,
            stat_samples_trained: 0,
        }
    }

    #[inline]
    fn byte_at(&self, pos: usize, back: usize) -> u8 {
        if back == 0 || back > pos || back > RING {
            0
        } else {
            self.ring[(pos - back) & (RING - 1)]
        }
    }

    /// Assemble the two most recent complete u16 samples relative to the
    /// current byte role.  Missing startup bytes read as zero, exactly like
    /// pipr's other causal zero-filled byte-history experts.
    fn previous_samples(&self, pos: usize, role: ByteRole) -> (i32, i32) {
        let (l1, h1, l2, h2) = match role {
            ByteRole::Low => (
                self.byte_at(pos, 2),
                self.byte_at(pos, 1),
                self.byte_at(pos, 4),
                self.byte_at(pos, 3),
            ),
            ByteRole::High => (
                self.byte_at(pos, 3),
                self.byte_at(pos, 2),
                self.byte_at(pos, 5),
                self.byte_at(pos, 4),
            ),
        };
        (
            l1 as i32 | ((h1 as i32) << 8),
            l2 as i32 | ((h2 as i32) << 8),
        )
    }

    fn prepare_predictor(
        pred: &ResidualPredictor,
        state: &mut PredictorState,
        s1: i32,
        s2: i32,
        linear: bool,
        role: ByteRole,
        current_low: u8,
    ) {
        let prediction = if linear { 2 * s1 - s2 } else { s1 };
        let delta = s1 - s2;
        let qd = quantized_delta(delta);
        let h1 = s1 >> 8;
        state.prediction = prediction;
        state.low_context = qd * LOW_HCLASS + high_class(h1);
        state.high_context = qd;
        debug_assert!(state.low_context < LOW_CONTEXTS);
        debug_assert!(state.high_context < HIGH_CONTEXTS);

        match role {
            ByteRole::Low => {
                let mut acc = 0u32;
                let counts = pred.low_slice(state.low_context);
                let pred_low = prediction & 255;
                for v in 0..256usize {
                    state.low_cum[v] = acc;
                    acc += counts[(v as i32 - pred_low) as u8 as usize] as u32;
                }
                state.low_cum[256] = acc;
            }
            ByteRole::High => {
                let mut acc = 0u32;
                let counts = pred.high_slice(state.high_context);
                let low = current_low as i32;
                for v in 0..256usize {
                    state.high_cum[v] = acc;
                    let r = ((v as i32) << 8) + low - prediction;
                    if let Some(bin) = residual_bin(r) {
                        acc += counts[bin] as u32;
                    }
                }
                state.high_cum[256] = acc;
            }
        }
    }

    /// Byte-boundary preparation for absolute byte position `pos`.  No future
    /// byte is read: the ring contains only positions `< pos` at this point.
    pub fn prepare(&mut self, pos: usize) {
        self.role = None;
        if !self.awake {
            return;
        }
        let low_phase = self.high_phase ^ 1;
        let role = if (pos & 1) == low_phase {
            ByteRole::Low
        } else {
            ByteRole::High
        };
        // A high byte needs the preceding low byte and two complete samples;
        // a low byte needs two complete samples.  The zero-filled ring rule
        // above is exact, but requiring the predictor span avoids wasting the
        // first handful of post-wake observations on synthetic zero samples.
        let needed = match role {
            ByteRole::Low => 4,
            ByteRole::High => 5,
        };
        if pos < needed {
            return;
        }
        self.role = Some(role);
        self.stat_awake_bytes += 1;
        match role {
            ByteRole::Low => self.stat_low_bytes += 1,
            ByteRole::High => self.stat_high_bytes += 1,
        }
        let (s1, s2) = self.previous_samples(pos, role);
        Self::prepare_predictor(
            &self.lin,
            &mut self.lin_state,
            s1,
            s2,
            true,
            role,
            self.pending_low,
        );
        Self::prepare_predictor(
            &self.rep,
            &mut self.rep_state,
            s1,
            s2,
            false,
            role,
            self.pending_low,
        );
    }

    #[inline]
    fn pair_from_cum(
        active: bool,
        cum: &[u32; 257],
        bitpos: usize,
        partial: u8,
        stretch: &[i16; 4096],
    ) -> (i16, i16) {
        if !active {
            return (0, 0);
        }
        let (n0, n1) = bit_window_masses(cum, bitpos, partial);
        evidence_pair(n0, n1, stretch)
    }

    /// Four evidence pairs in lane order:
    /// LIN low, LIN high, REP low, REP high.  Exactly one byte role is active
    /// at a time; the other role's pair is exact zero.
    pub fn input_pairs(
        &self,
        bitpos: usize,
        partial: u8,
        stretch: &[i16; 4096],
    ) -> [(i16, i16); 4] {
        let low = self.role == Some(ByteRole::Low);
        let high = self.role == Some(ByteRole::High);
        [
            Self::pair_from_cum(low, &self.lin_state.low_cum, bitpos, partial, stretch),
            Self::pair_from_cum(high, &self.lin_state.high_cum, bitpos, partial, stretch),
            Self::pair_from_cum(low, &self.rep_state.low_cum, bitpos, partial, stretch),
            Self::pair_from_cum(high, &self.rep_state.high_cum, bitpos, partial, stretch),
        ]
    }

    /// Reveal one complete byte at absolute position `pos`.  This updates the
    /// causal ring and detector, keeps the current sample's low byte for the
    /// immediately following high byte, and trains the residual histograms
    /// when a complete sample is revealed.  The order is fixed and identical
    /// on encode and decode.
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        // Domain detection examines equality of this just-revealed byte with
        // causal bytes already in the ring, before this byte is inserted.
        if pos >= 2 {
            let phase = pos & 1;
            let e2 = (byte == self.byte_at(pos, 2)) as u32;
            let e1 = (byte == self.byte_at(pos, 1)) as u32;
            self.eq2_hits[phase] += e2;
            self.eq1_hits[phase] += e1;
            self.totals[phase] += 1;
            if !self.awake && self.totals[0].min(self.totals[1]) >= 256 {
                let mut best_phase = usize::MAX;
                let mut best_margin = 0i32;
                for hp in 0..2 {
                    let lp = hp ^ 1;
                    let q2h = ((self.eq2_hits[hp] as u64) << 12) / self.totals[hp] as u64;
                    let q2l = ((self.eq2_hits[lp] as u64) << 12) / self.totals[lp] as u64;
                    let q1h = ((self.eq1_hits[hp] as u64) << 12) / self.totals[hp] as u64;
                    let pass = q2h >= 1434
                        && q2h as i64 - q2l as i64 >= 1024
                        && q2h as i64 - q1h as i64 >= 819;
                    if pass {
                        let margin = (q2h as i64 - q2l as i64) as i32;
                        if margin > best_margin {
                            best_margin = margin;
                            best_phase = hp;
                        }
                    }
                }
                if best_phase != usize::MAX {
                    self.awake = true;
                    self.high_phase = best_phase;
                }
            }
        }

        // Train a complete sample at its high byte.  The prediction and
        // context were fixed at this byte's prepare(), before any bit of the
        // high byte was revealed, and the low byte is already causal plaintext.
        if self.role == Some(ByteRole::High) {
            let actual = ((byte as u16) << 8) | self.pending_low as u16;
            self.lin.update(
                self.lin_state.low_context,
                self.lin_state.high_context,
                self.lin_state.prediction,
                actual,
            );
            self.rep.update(
                self.rep_state.low_context,
                self.rep_state.high_context,
                self.rep_state.prediction,
                actual,
            );
            self.stat_samples_trained += 1;
        }

        // The detector may latch while revealing the low byte itself.  Record
        // every post-latch low-phase byte, not only bytes that were already
        // active at prepare(), so the immediately following high byte always
        // uses the true causal current low byte.
        if self.awake && (pos & 1) == (self.high_phase ^ 1) {
            self.pending_low = byte;
        }

        self.ring[pos & (RING - 1)] = byte;
        self.stat_bytes += 1;
    }

    pub fn awake(&self) -> bool {
        self.awake
    }

    pub fn memory_bytes(&self) -> usize {
        self.lin.memory_bytes() + self.rep.memory_bytes() + RING
    }

    pub fn report(&self) -> String {
        format!(
            "u16resmem={}B awake={} highphase={} bytes={} active={} low={} high={} trained={}",
            self.memory_bytes(),
            self.awake,
            self.high_phase,
            self.stat_bytes,
            self.stat_awake_bytes,
            self.stat_low_bytes,
            self.stat_high_bytes,
            self.stat_samples_trained,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_bins_are_exact_inside_radius_only() {
        assert_eq!(residual_bin(-512), Some(0));
        assert_eq!(residual_bin(0), Some(512));
        assert_eq!(residual_bin(511), Some(1023));
        assert_eq!(residual_bin(512), None);
        assert_eq!(residual_bin(-513), None);
    }

    #[test]
    fn bit_windows_follow_msb_tree() {
        let mut cum = [0u32; 257];
        for i in 0..256 {
            cum[i + 1] = cum[i] + (i as u32 + 1);
        }
        // At bitpos zero the lower/upper halves are windows 0..127/128..255.
        let (n0, n1) = bit_window_masses(&cum, 0, 0);
        assert_eq!(n0, cum[128] as u64);
        assert_eq!(n1, (cum[256] - cum[128]) as u64);
        // Prefix one at bitpos one selects 128..191 versus 192..255.
        let (z, o) = bit_window_masses(&cum, 1, 1);
        assert_eq!(z, (cum[192] - cum[128]) as u64);
        assert_eq!(o, (cum[256] - cum[192]) as u64);
    }

    #[test]
    fn detector_wakes_on_synthetic_u16_phase_contrast() {
        let mut x = U16ResExperts::new();
        // Odd positions are a nearly constant high byte; even positions are
        // varying low bytes.  This is the xray detector signature.
        for pos in 0..2048usize {
            let b = if pos & 1 == 1 { 7 } else { (pos / 2) as u8 };
            x.update_byte(b, pos);
        }
        assert!(x.awake());
        assert_eq!(x.high_phase, 1);
    }

    #[test]
    fn flat_zero_data_does_not_wake_despite_high_lag2_equality() {
        let mut x = U16ResExperts::new();
        for pos in 0..4096usize {
            x.update_byte(0, pos);
        }
        assert!(!x.awake());
    }
}
