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

/// p145/XRAY2D raw-research lane mask bits.  Canonical containers use the
/// full mask behind one byte17 umbrella bit; partial masks exist so the lane
/// ablations can be measured without inventing more wire namespace.
pub const XRAY2D_GAP_LOW_ACT: u8 = 1;
pub const XRAY2D_GAP_HIGH_ACT: u8 = 2;
pub const XRAY2D_GAP_LOW_FOLD365: u8 = 4;
pub const XRAY2D_GAP_HIGH_FOLD365: u8 = 8;
pub const XRAY2D_CANONICAL_MASK: u8 =
    XRAY2D_GAP_LOW_ACT | XRAY2D_GAP_HIGH_ACT | XRAY2D_GAP_LOW_FOLD365 | XRAY2D_GAP_HIGH_FOLD365;
pub const XRAY2D_OFF: u8 = 0;

// Raster detector geometry.  Sample index zero is the first complete u16
// sample after the stride/phase detector wakes.  The horizontal-difference
// ring is exactly large enough for 64 row periods at WMAX=4096.
const RASTER_WMAX: usize = 4096;
const RASTER_SAMPLE_RING: usize = 8192;
const RASTER_COARSE_WIDTHS: usize = 241; // 256 + 16*k, k=0..=240
const RASTER_COARSE_SAMPLES: usize = 20_480;
const RASTER_REFINE_SAMPLES: usize = 4_096;
const RASTER_MAX_CANDIDATES: usize = 66; // two inclusive width-33 windows
const RASTER_PHASE_ROWS: usize = 64;
const RASTER_PHASE_RING: usize = RASTER_PHASE_ROWS * RASTER_WMAX;
const RASTER_ACTIVITY: usize = 13;
const RASTER_FOLD_CONTEXTS: usize = 365;
const RASTER_LOW_ACT_CONTEXTS: usize = RASTER_ACTIVITY * LOW_HCLASS; // 520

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

/// JPEG-LS/FFV1 signed gradient quantization: zero, then magnitude bins
/// 1..2, 3..6, 7..20, and >=21.  The result is in -4..=4.
#[inline]
fn quantized_gradient(g: i32) -> i32 {
    let a = g.abs();
    let mag = if a == 0 {
        0
    } else if a <= 2 {
        1
    } else if a <= 6 {
        2
    } else if a <= 20 {
        3
    } else {
        4
    };
    if g < 0 {
        -mag
    } else {
        mag
    }
}

/// Exact dense-rank sign fold for the three 9-valued quantized gradients.
/// Negating all three inputs maps raw to 728-raw, so min(raw, 728-raw) has
/// exactly 365 states without a lookup table.
#[inline]
fn folded_gradient_context(q1: i32, q2: i32, q3: i32) -> (usize, bool) {
    debug_assert!((-4..=4).contains(&q1));
    debug_assert!((-4..=4).contains(&q2));
    debug_assert!((-4..=4).contains(&q3));
    let u1 = (q1 + 4) as usize;
    let u2 = (q2 + 4) as usize;
    let u3 = (q3 + 4) as usize;
    let raw = u1 + 9 * u2 + 81 * u3;
    debug_assert!(raw <= 728);
    (raw.min(728 - raw), raw > 364)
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

#[inline]
fn raster_pair_from_cum(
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

#[derive(Clone, Copy)]
struct RasterPrepState {
    active: bool,
    role: ByteRole,
    prediction: i32,
    low_act_context: usize,
    high_act_context: usize,
    low_fold_context: usize,
    high_fold_context: usize,
    fold_signflip: bool,
    low_act_cum: [u32; 257],
    high_act_cum: [u32; 257],
    low_fold_cum: [u32; 257],
    high_fold_cum: [u32; 257],
}

impl RasterPrepState {
    fn new() -> Self {
        Self {
            active: false,
            role: ByteRole::Low,
            prediction: 0,
            low_act_context: 0,
            high_act_context: 0,
            low_fold_context: 0,
            high_fold_context: 0,
            fold_signflip: false,
            low_act_cum: [0; 257],
            high_act_cum: [0; 257],
            low_fold_cum: [0; 257],
            high_fold_cum: [0; 257],
        }
    }
}

/// Compact residual histograms for the raster GAP predictor.  Each mask bit
/// owns an independent exact-context histogram; disabled masks have empty
/// vectors and exact-zero mixer inputs.  Low residuals remain circular modulo
/// 256, while high residuals are signed full-sample residuals conditioned on
/// the already decoded low byte.
struct RasterTables {
    low_act_counts: Vec<u16>,
    low_act_totals: Vec<u32>,
    high_act_counts: Vec<u16>,
    high_act_totals: Vec<u32>,
    low_fold_counts: Vec<u16>,
    low_fold_totals: Vec<u32>,
    high_fold_counts: Vec<u16>,
    high_fold_totals: Vec<u32>,
}

#[inline]
fn raster_count_row(counts: &[u16], context: usize, bins: usize) -> &[u16] {
    let base = context * bins;
    &counts[base..base + bins]
}

#[inline]
fn raster_insert(counts: &mut [u16], totals: &mut [u32], context: usize, bins: usize, bin: usize) {
    debug_assert!(context < totals.len());
    debug_assert!(bin < bins);
    let base = context * bins;
    counts[base + bin] += 1;
    totals[context] += 1;
    if totals[context] >= SCALE_TOTAL {
        for x in &mut counts[base..base + bins] {
            *x >>= 1;
        }
        totals[context] >>= 1;
    }
}

impl RasterTables {
    fn new(mask: u8) -> Self {
        let low_act = mask & XRAY2D_GAP_LOW_ACT != 0;
        let high_act = mask & XRAY2D_GAP_HIGH_ACT != 0;
        let low_fold = mask & XRAY2D_GAP_LOW_FOLD365 != 0;
        let high_fold = mask & XRAY2D_GAP_HIGH_FOLD365 != 0;
        Self {
            low_act_counts: if low_act {
                vec![0; RASTER_LOW_ACT_CONTEXTS * LOW_BINS]
            } else {
                Vec::new()
            },
            low_act_totals: if low_act {
                vec![0; RASTER_LOW_ACT_CONTEXTS]
            } else {
                Vec::new()
            },
            high_act_counts: if high_act {
                vec![0; RASTER_ACTIVITY * RES_BINS]
            } else {
                Vec::new()
            },
            high_act_totals: if high_act {
                vec![0; RASTER_ACTIVITY]
            } else {
                Vec::new()
            },
            low_fold_counts: if low_fold {
                vec![0; RASTER_FOLD_CONTEXTS * LOW_BINS]
            } else {
                Vec::new()
            },
            low_fold_totals: if low_fold {
                vec![0; RASTER_FOLD_CONTEXTS]
            } else {
                Vec::new()
            },
            high_fold_counts: if high_fold {
                vec![0; RASTER_FOLD_CONTEXTS * RES_BINS]
            } else {
                Vec::new()
            },
            high_fold_totals: if high_fold {
                vec![0; RASTER_FOLD_CONTEXTS]
            } else {
                Vec::new()
            },
        }
    }

    fn update(&mut self, prep: &RasterPrepState, actual: u16) {
        let actual_i = actual as i32;
        let low_res = (actual_i - prep.prediction) & 255;
        if !self.low_act_counts.is_empty() {
            raster_insert(
                &mut self.low_act_counts,
                &mut self.low_act_totals,
                prep.low_act_context,
                LOW_BINS,
                low_res as usize,
            );
        }
        if !self.low_fold_counts.is_empty() {
            raster_insert(
                &mut self.low_fold_counts,
                &mut self.low_fold_totals,
                prep.low_fold_context,
                LOW_BINS,
                low_res as usize,
            );
        }

        let r = actual_i - prep.prediction;
        if !self.high_act_counts.is_empty() {
            self.high_act_totals[prep.high_act_context] += 1;
            if let Some(bin) = residual_bin(r) {
                let base = prep.high_act_context * RES_BINS;
                self.high_act_counts[base + bin] += 1;
            }
            let context = prep.high_act_context;
            if self.high_act_totals[context] >= SCALE_TOTAL {
                let base = context * RES_BINS;
                for x in &mut self.high_act_counts[base..base + RES_BINS] {
                    *x >>= 1;
                }
                self.high_act_totals[context] >>= 1;
            }
        }
        if !self.high_fold_counts.is_empty() {
            let rf = if prep.fold_signflip { -r } else { r };
            self.high_fold_totals[prep.high_fold_context] += 1;
            if let Some(bin) = residual_bin(rf) {
                let base = prep.high_fold_context * RES_BINS;
                self.high_fold_counts[base + bin] += 1;
            }
            let context = prep.high_fold_context;
            if self.high_fold_totals[context] >= SCALE_TOTAL {
                let base = context * RES_BINS;
                for x in &mut self.high_fold_counts[base..base + RES_BINS] {
                    *x >>= 1;
                }
                self.high_fold_totals[context] >>= 1;
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        (self.low_act_counts.len()
            + self.high_act_counts.len()
            + self.low_fold_counts.len()
            + self.high_fold_counts.len())
            * 2
            + (self.low_act_totals.len()
                + self.high_act_totals.len()
                + self.low_fold_totals.len()
                + self.high_fold_totals.len())
                * 4
    }
}

/// Causal raster-width/row-phase detector plus GAP residual evidence.  The
/// detector consumes only complete post-U16-wake samples.  Coarse scanning
/// starts after a full WMAX lookback guard so every candidate receives the
/// same number of probes; exact refinement includes a small neighborhood of
/// the harmonic because a two-row lag is genuinely competitive on raster
/// imagery and must be rejected by measurement rather than hidden by the scan.
struct Raster2D {
    mask: u8,
    samples: usize,
    sample_ring: Vec<u16>,
    hdiff_ring: Vec<u16>,
    coarse_acc: [u64; RASTER_COARSE_WIDTHS],
    coarse_cnt: [u32; RASTER_COARSE_WIDTHS],
    coarse_done: bool,
    coarse_width: usize,
    refine_widths: [u16; RASTER_MAX_CANDIDATES],
    refine_len: usize,
    refine_primary_lo: usize,
    refine_primary_hi: usize,
    refine_acc: [u64; RASTER_MAX_CANDIDATES],
    refine_cnt: [u32; RASTER_MAX_CANDIDATES],
    refine_active: bool,
    refine_done: bool,
    width: usize,
    phase_evaluated: bool,
    latched: bool,
    rejected: bool,
    phase: usize,
    tables: RasterTables,
    prep: RasterPrepState,
    stat_prepared_samples: u64,
    stat_boundary_suppressed: u64,
}

impl Raster2D {
    fn new(mask: u8) -> Self {
        Self {
            mask,
            samples: 0,
            sample_ring: vec![0; RASTER_SAMPLE_RING],
            hdiff_ring: vec![0; RASTER_PHASE_RING],
            coarse_acc: [0; RASTER_COARSE_WIDTHS],
            coarse_cnt: [0; RASTER_COARSE_WIDTHS],
            coarse_done: false,
            coarse_width: 0,
            refine_widths: [0; RASTER_MAX_CANDIDATES],
            refine_len: 0,
            refine_primary_lo: 0,
            refine_primary_hi: 0,
            refine_acc: [0; RASTER_MAX_CANDIDATES],
            refine_cnt: [0; RASTER_MAX_CANDIDATES],
            refine_active: false,
            refine_done: false,
            width: 0,
            phase_evaluated: false,
            latched: false,
            rejected: false,
            phase: 0,
            tables: RasterTables::new(mask),
            prep: RasterPrepState::new(),
            stat_prepared_samples: 0,
            stat_boundary_suppressed: 0,
        }
    }

    #[inline]
    fn sample_back(&self, n: usize, back: usize) -> i32 {
        debug_assert!(n >= back);
        debug_assert!(back < RASTER_SAMPLE_RING || back == RASTER_SAMPLE_RING);
        self.sample_ring[(n - back) & (RASTER_SAMPLE_RING - 1)] as i32
    }

    #[inline]
    fn coarse_end() -> usize {
        RASTER_WMAX + RASTER_COARSE_SAMPLES
    }

    #[inline]
    fn refine_end() -> usize {
        Self::coarse_end() + RASTER_REFINE_SAMPLES
    }

    fn push_refine_width(&mut self, width: usize) {
        if !(256..=RASTER_WMAX).contains(&width) {
            return;
        }
        for i in 0..self.refine_len {
            if self.refine_widths[i] as usize == width {
                return;
            }
        }
        debug_assert!(self.refine_len < RASTER_MAX_CANDIDATES);
        self.refine_widths[self.refine_len] = width as u16;
        self.refine_len += 1;
    }

    fn evaluate_coarse(&mut self) {
        self.coarse_done = true;
        let mut best = 0usize;
        for i in 1..RASTER_COARSE_WIDTHS {
            if self.coarse_acc[i] < self.coarse_acc[best] {
                best = i;
            }
        }
        let best_width = 256 + 16 * best;
        let best_acc = self.coarse_acc[best];
        let harmonic = 2 * best_width;
        let mut second: Option<u64> = None;
        for i in 0..RASTER_COARSE_WIDTHS {
            if i == best {
                continue;
            }
            let w = 256 + 16 * i;
            // A two-row lag is systematically correlated in raster data and
            // is explicitly scored in exact refinement.  Excluding only the
            // immediate coarse harmonic neighborhood here prevents that
            // known degeneracy from masking the non-harmonic margin measured
            // by XRAYRAID.
            if w.abs_diff(harmonic) <= 32 {
                continue;
            }
            second = Some(match second {
                None => self.coarse_acc[i],
                Some(x) => x.min(self.coarse_acc[i]),
            });
        }
        let pass = second.is_some_and(|s| best_acc * 5 <= s * 4);
        if !pass {
            self.rejected = true;
            return;
        }

        self.coarse_width = best_width;
        self.refine_len = 0;
        self.refine_primary_lo = best_width.saturating_sub(16).max(256);
        self.refine_primary_hi = (best_width + 16).min(RASTER_WMAX);
        for w in self.refine_primary_lo..=self.refine_primary_hi {
            self.push_refine_width(w);
        }
        let hlo = harmonic.saturating_sub(16).max(256);
        let hhi = (harmonic + 16).min(RASTER_WMAX);
        for w in hlo..=hhi {
            self.push_refine_width(w);
        }
        self.refine_active = true;
    }

    fn refine_score(&self, width: usize) -> Option<u64> {
        for i in 0..self.refine_len {
            if self.refine_widths[i] as usize == width {
                return Some(self.refine_acc[i]);
            }
        }
        None
    }

    #[inline]
    fn margin_90(best: u64, competitor: u64) -> bool {
        best * 10 <= competitor * 9
    }

    fn evaluate_refine(&mut self) {
        self.refine_active = false;
        self.refine_done = true;
        let mut best = 0usize;
        for i in 1..self.refine_len {
            if self.refine_acc[i] < self.refine_acc[best] {
                best = i;
            }
        }
        let width = self.refine_widths[best] as usize;
        let best_acc = self.refine_acc[best];
        let mut pass = width > self.refine_primary_lo
            && width < self.refine_primary_hi
            && width >= 257
            && width < RASTER_WMAX;
        if pass {
            for neighbor in [width - 1, width + 1] {
                match self.refine_score(neighbor) {
                    Some(acc) => pass &= Self::margin_90(best_acc, acc),
                    None => pass = false,
                }
            }
            let harmonic = 2 * width;
            if harmonic <= RASTER_WMAX {
                match self.refine_score(harmonic) {
                    Some(acc) => pass &= Self::margin_90(best_acc, acc),
                    None => pass = false,
                }
            }
        }
        if !pass {
            self.rejected = true;
            return;
        }
        self.width = width;
    }

    fn evaluate_phase(&mut self) {
        self.phase_evaluated = true;
        let width = self.width;
        if width == 0 || self.rejected {
            return;
        }
        let total = RASTER_PHASE_ROWS * width;
        let mut sums = vec![0u64; width];
        for i in 0..total {
            sums[i % width] += self.hdiff_ring[i & (RASTER_PHASE_RING - 1)] as u64;
        }
        let mut max_phase = 0usize;
        for i in 1..width {
            if sums[i] > sums[max_phase] {
                max_phase = i;
            }
        }
        let mut ordered = sums.clone();
        ordered.sort_unstable();
        let median = if width & 1 != 0 {
            ordered[width / 2]
        } else {
            (ordered[width / 2 - 1] + ordered[width / 2]) / 2
        };
        let maxv = sums[max_phase];
        let pass = if median == 0 {
            maxv > 0
        } else {
            maxv >= 4 * median
        };
        if pass {
            self.phase = max_phase;
            self.latched = true;
        } else {
            self.rejected = true;
        }
    }

    /// Consume one just-completed u16 sample.  The sample first trains the
    /// byte-boundary residual prediction prepared before its high byte, then
    /// enters the causal detector/raster history.  This ordering is identical
    /// on encode and decode and never uses the current sample to predict itself.
    fn complete_sample(&mut self, actual: u16) {
        if self.prep.active {
            self.tables.update(&self.prep, actual);
        }

        let n = self.samples;
        if !self.coarse_done
            && !self.rejected
            && n >= RASTER_WMAX
            && n < Self::coarse_end()
            && (n - RASTER_WMAX) % 4 == 0
        {
            for k in 0..RASTER_COARSE_WIDTHS {
                let w = 256 + 16 * k;
                let d = (actual as i32 - self.sample_back(n, w)).abs().min(255) as u64;
                self.coarse_acc[k] += d;
                self.coarse_cnt[k] += 1;
            }
        }
        if self.refine_active && !self.rejected && n >= Self::coarse_end() && n < Self::refine_end()
        {
            for i in 0..self.refine_len {
                let w = self.refine_widths[i] as usize;
                let d = (actual as i32 - self.sample_back(n, w)).abs().min(255) as u64;
                self.refine_acc[i] += d;
                self.refine_cnt[i] += 1;
            }
        }

        let hdiff = if n == 0 {
            0u16
        } else {
            let prev = self.sample_ring[(n - 1) & (RASTER_SAMPLE_RING - 1)] as i32;
            (actual as i32 - prev).abs() as u16
        };
        self.hdiff_ring[n & (RASTER_PHASE_RING - 1)] = hdiff;
        self.sample_ring[n & (RASTER_SAMPLE_RING - 1)] = actual;
        self.samples += 1;

        if !self.coarse_done && !self.rejected && self.samples == Self::coarse_end() {
            self.evaluate_coarse();
        }
        if self.refine_active && !self.rejected && self.samples == Self::refine_end() {
            self.evaluate_refine();
        }
        if self.refine_done
            && !self.phase_evaluated
            && !self.rejected
            && self.width != 0
            && self.samples >= RASTER_PHASE_ROWS * self.width
        {
            self.evaluate_phase();
        }
    }

    #[inline]
    fn fill_low_cum(counts: &[u16], prediction: i32, out: &mut [u32; 257]) {
        let mut acc = 0u32;
        let pred_low = prediction & 255;
        for v in 0..256usize {
            out[v] = acc;
            acc += counts[(v as i32 - pred_low) as u8 as usize] as u32;
        }
        out[256] = acc;
    }

    #[inline]
    fn fill_high_cum(
        counts: &[u16],
        prediction: i32,
        low: u8,
        signflip: bool,
        out: &mut [u32; 257],
    ) {
        let mut acc = 0u32;
        let low = low as i32;
        for v in 0..256usize {
            out[v] = acc;
            let r = ((v as i32) << 8) + low - prediction;
            let r = if signflip { -r } else { r };
            if let Some(bin) = residual_bin(r) {
                acc += counts[bin] as u32;
            }
        }
        out[256] = acc;
    }

    /// Prepare the exact integer CALIC-style GAP predictor for the current
    /// raster sample.  Full-template lanes are suppressed at row boundaries;
    /// missing neighbors are never fabricated by wrapping a row tail.
    fn prepare(&mut self, role: ByteRole, current_low: u8) {
        self.prep.active = false;
        if !self.latched || self.rejected || self.mask == XRAY2D_OFF {
            return;
        }
        let n = self.samples;
        let width = self.width;
        if width == 0 || n < 2 * width + 1 {
            self.stat_boundary_suppressed += 1;
            return;
        }
        let col = (n + width - self.phase) % width;
        if col < 2 || col >= width - 1 {
            self.stat_boundary_suppressed += 1;
            return;
        }

        let a = self.sample_back(n, 1);
        let aa = self.sample_back(n, 2);
        let t = self.sample_back(n, width);
        let nw = self.sample_back(n, width + 1);
        let ne = self.sample_back(n, width - 1);
        let nn = self.sample_back(n, 2 * width);
        let nne = self.sample_back(n, 2 * width - 1);

        let dh = (a - aa).abs() + (t - nw).abs() + (t - ne).abs();
        let dv = (a - nw).abs() + (t - nn).abs() + (ne - nne).abs();
        let d = dv - dh;
        let base = ((a + t) >> 1) + ((ne - nw) >> 2);
        let prediction = if d > 80 {
            a
        } else if d < -80 {
            t
        } else if d > 32 {
            (base + a) >> 1
        } else if d > 8 {
            (3 * base + a) >> 2
        } else if d < -32 {
            (base + t) >> 1
        } else if d < -8 {
            (3 * base + t) >> 2
        } else {
            base
        };

        let g1 = ne - t;
        let g2 = t - nw;
        let g3 = nw - a;
        let q1 = quantized_gradient(g1);
        let q2 = quantized_gradient(g2);
        let q3 = quantized_gradient(g3);
        let qa = (q1.abs() + q2.abs() + q3.abs()).min(12) as usize;
        let (folded, signflip) = folded_gradient_context(q1, q2, q3);

        self.prep.active = true;
        self.prep.role = role;
        self.prep.prediction = prediction;
        self.prep.low_act_context = qa * LOW_HCLASS + high_class(a >> 8);
        self.prep.high_act_context = qa;
        self.prep.low_fold_context = folded;
        self.prep.high_fold_context = folded;
        self.prep.fold_signflip = signflip;
        debug_assert!(self.prep.low_act_context < RASTER_LOW_ACT_CONTEXTS);
        debug_assert!(qa < RASTER_ACTIVITY);
        debug_assert!(folded < RASTER_FOLD_CONTEXTS);

        match role {
            ByteRole::Low => {
                if self.mask & XRAY2D_GAP_LOW_ACT != 0 {
                    let counts = raster_count_row(
                        &self.tables.low_act_counts,
                        self.prep.low_act_context,
                        LOW_BINS,
                    );
                    Self::fill_low_cum(counts, prediction, &mut self.prep.low_act_cum);
                }
                if self.mask & XRAY2D_GAP_LOW_FOLD365 != 0 {
                    let counts = raster_count_row(
                        &self.tables.low_fold_counts,
                        self.prep.low_fold_context,
                        LOW_BINS,
                    );
                    Self::fill_low_cum(counts, prediction, &mut self.prep.low_fold_cum);
                }
            }
            ByteRole::High => {
                if self.mask & XRAY2D_GAP_HIGH_ACT != 0 {
                    let counts = raster_count_row(
                        &self.tables.high_act_counts,
                        self.prep.high_act_context,
                        RES_BINS,
                    );
                    Self::fill_high_cum(
                        counts,
                        prediction,
                        current_low,
                        false,
                        &mut self.prep.high_act_cum,
                    );
                }
                if self.mask & XRAY2D_GAP_HIGH_FOLD365 != 0 {
                    let counts = raster_count_row(
                        &self.tables.high_fold_counts,
                        self.prep.high_fold_context,
                        RES_BINS,
                    );
                    Self::fill_high_cum(
                        counts,
                        prediction,
                        current_low,
                        signflip,
                        &mut self.prep.high_fold_cum,
                    );
                }
            }
        }
        self.stat_prepared_samples += 1;
    }

    fn input_pairs(&self, bitpos: usize, partial: u8, stretch: &[i16; 4096]) -> [(i16, i16); 4] {
        if !self.prep.active {
            return [(0, 0); 4];
        }
        let low = self.prep.role == ByteRole::Low;
        let high = self.prep.role == ByteRole::High;
        [
            raster_pair_from_cum(
                low && self.mask & XRAY2D_GAP_LOW_ACT != 0,
                &self.prep.low_act_cum,
                bitpos,
                partial,
                stretch,
            ),
            raster_pair_from_cum(
                high && self.mask & XRAY2D_GAP_HIGH_ACT != 0,
                &self.prep.high_act_cum,
                bitpos,
                partial,
                stretch,
            ),
            raster_pair_from_cum(
                low && self.mask & XRAY2D_GAP_LOW_FOLD365 != 0,
                &self.prep.low_fold_cum,
                bitpos,
                partial,
                stretch,
            ),
            raster_pair_from_cum(
                high && self.mask & XRAY2D_GAP_HIGH_FOLD365 != 0,
                &self.prep.high_fold_cum,
                bitpos,
                partial,
                stretch,
            ),
        ]
    }

    fn memory_bytes(&self) -> usize {
        self.tables.memory_bytes()
            + self.sample_ring.len() * 2
            + self.hdiff_ring.len() * 2
            + (self.coarse_acc.len() + self.refine_acc.len()) * 8
            + (self.coarse_cnt.len() + self.refine_cnt.len()) * 4
    }

    fn report(&self) -> String {
        format!(
            " xray2dmem={}B latched={} rejected={} width={} phase={} samples={} prepared={} suppressed={}",
            self.memory_bytes(),
            self.latched,
            self.rejected,
            self.width,
            self.phase,
            self.samples,
            self.stat_prepared_samples,
            self.stat_boundary_suppressed,
        )
    }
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
    raster_mask: u8,
    raster: Option<Box<Raster2D>>,
    raster_have_low: bool,
    stat_bytes: u64,
    stat_awake_bytes: u64,
    stat_low_bytes: u64,
    stat_high_bytes: u64,
    stat_samples_trained: u64,
}

impl U16ResExperts {
    /// Construct the p134 horizontal-only family.  This is intentionally the
    /// zero-raster form so older tests and any accidental default construction
    /// preserve the exact pre-p145 behavior.
    pub fn new() -> Self {
        Self::with_raster_mask(XRAY2D_OFF)
    }

    pub fn with_raster_mask(raster_mask: u8) -> Self {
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
            raster_mask,
            raster: None,
            raster_have_low: false,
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
        if let Some(raster) = self.raster.as_mut() {
            raster.prepare(role, self.pending_low);
        }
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

    /// XRAY2D raster evidence pairs in lane order: GAP low compact-activity,
    /// GAP high compact-activity, GAP low folded-365, GAP high folded-365.
    /// The raster detector owns the sleep decision; every absent/disabled lane
    /// is exact zero.
    pub fn raster_input_pairs(
        &self,
        bitpos: usize,
        partial: u8,
        stretch: &[i16; 4096],
    ) -> [(i16, i16); 4] {
        self.raster
            .as_ref()
            .map_or([(0, 0); 4], |r| r.input_pairs(bitpos, partial, stretch))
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
                    if self.raster_mask != XRAY2D_OFF && self.raster.is_none() {
                        self.raster = Some(Box::new(Raster2D::new(self.raster_mask)));
                    }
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
            self.raster_have_low = true;
        }

        // Complete the same causal sample lattice for the raster detector.
        // If the U16 detector latches on a high byte, the preceding low byte
        // was not part of the post-wake sequence and is deliberately skipped;
        // the next low/high pair becomes raster sample zero.  Training uses
        // the prediction fixed before this high byte, then the sample enters
        // the detector history.
        if self.awake && (pos & 1) == self.high_phase && self.raster_have_low {
            let actual = ((byte as u16) << 8) | self.pending_low as u16;
            if let Some(raster) = self.raster.as_mut() {
                raster.complete_sample(actual);
            }
            self.raster_have_low = false;
        }

        self.ring[pos & (RING - 1)] = byte;
        self.stat_bytes += 1;
    }

    pub fn awake(&self) -> bool {
        self.awake
    }

    pub fn memory_bytes(&self) -> usize {
        self.lin.memory_bytes()
            + self.rep.memory_bytes()
            + RING
            + self.raster.as_ref().map_or(0, |r| r.memory_bytes())
    }

    pub fn report(&self) -> String {
        let mut out = format!(
            "u16resmem={}B awake={} highphase={} bytes={} active={} low={} high={} trained={}",
            self.memory_bytes(),
            self.awake,
            self.high_phase,
            self.stat_bytes,
            self.stat_awake_bytes,
            self.stat_low_bytes,
            self.stat_high_bytes,
            self.stat_samples_trained,
        );
        if let Some(raster) = self.raster.as_ref() {
            out.push_str(&raster.report());
        }
        out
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
    fn folded365_is_exact_sign_fold() {
        assert_eq!(folded_gradient_context(0, 0, 0).0, 364);
        let mut seen = std::collections::BTreeSet::new();
        for q1 in -4..=4 {
            for q2 in -4..=4 {
                for q3 in -4..=4 {
                    let (f, flip) = folded_gradient_context(q1, q2, q3);
                    let (nf, nflip) = folded_gradient_context(-q1, -q2, -q3);
                    assert!(f < 365);
                    assert_eq!(f, nf);
                    let u1 = (q1 + 4) as usize;
                    let raw = u1 + 9 * (q2 + 4) as usize + 81 * (q3 + 4) as usize;
                    if raw != 364 {
                        assert_ne!(flip, nflip);
                    }
                    seen.insert(f);
                }
            }
        }
        assert_eq!(seen.len(), 365);
    }

    #[test]
    fn raster_detector_latches_width_and_phase_on_synthetic_raster() {
        fn noise_at(row: usize, col: usize, span: u16) -> i32 {
            let mut x = (row as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add((col as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .wrapping_add(0x12345);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            (x % span as u64) as i32 - span as i32 / 2
        }

        let width = 304usize;
        let rows = 110usize;
        let mut samples = vec![0u16; rows * width];
        let mut state = 1u64;
        let mut cur = 2400i32;
        for c in 0..width {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            cur = (cur + ((state >> 32) % 9) as i32 - 4).clamp(1000, 5000);
            samples[c] = cur as u16;
        }
        for r in 1..rows {
            for c in 0..width {
                let prior = samples[(r - 1) * width + c] as i32;
                samples[r * width + c] = (prior + noise_at(r, c, 7)).clamp(0, 65535) as u16;
            }
        }
        let mut raster = Raster2D::new(XRAY2D_CANONICAL_MASK);
        for &s in &samples {
            raster.complete_sample(s);
        }
        assert!(
            raster.latched,
            "rejected={} width={}",
            raster.rejected, raster.width
        );
        assert_eq!(raster.width, width);
        assert_eq!(raster.phase, 0);
        raster.prepare(ByteRole::Low, 0);
        let n = raster.samples;
        let col = (n + width - raster.phase) % width;
        if (2..width - 1).contains(&col) {
            assert!(raster.prep.active);
        }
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
