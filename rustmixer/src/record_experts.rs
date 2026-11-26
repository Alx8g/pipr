//! p56 binary-structure experts: reduced ports of paq8px v217's RecordModel
//! and SparseMatchModel mechanisms into pipr's sleeping-expert bit-tree
//! architecture.  These are mechanism reimplementations, not source ports;
//! every family is documented with its paq8px origin in RECORD_RESULTS.md.
//!
//! # Record model lineage (paq8px v217 `model/RecordModel.cpp`)
//!
//! paq8px detects fixed-length record structure online: for each byte value
//! it keeps the last four occurrence positions, and when the spacing between
//! consecutive occurrences repeats identically three times (four positions;
//! twice for spacing above 32) the spacing becomes a candidate record length.
//! Two candidate lengths carry confirmation counters; a candidate whose
//! counter exceeds `max(0, 12 - ilog2(len))` is promoted to the active record
//! length, with a small-multiple rejection heuristic for immediate doubling
//! of large established lengths.  pipr's reduced port keeps the detector
//! almost exactly, with these documented reductions:
//!
//! * candidate spacings are restricted to 4..=1024 (mission range; pipr's
//!   align4/align16 experts already cover periods 4/16, and bounding the
//!   range bounds the column quantization);
//! * the initial active record length is 0 (sleeping) rather than paq's 2:
//!   pipr's experts contribute exactly zero mixer input until a period is
//!   confirmed, instead of spending cold-start budget on a default period;
//! * the padding-run transition model, the image-24bpp special case, the
//!   word-position contexts, and the linear-extrapolation stationary maps
//!   are all out of scope for this reduced round.
//!
//! The two implemented context families are columnar bit-history experts in
//! the mission-specified form:
//!
//! * RECORD_COL: keyed by `(col = pos % R quantized, byte-at-R-back high
//!   bits)`.  Column quantization is paq's `mxCtx` rule: exact column when
//!   R <= 128, otherwise `min(0x7F, col / (R / 128))`.  The vertical byte N
//!   contributes its top five bits.
//! * RECORD_VERT: keyed by `(R-class, vertical byte pairs)` — a hash of the
//!   active record length with the two vertical neighbours N = byte(pos-R)
//!   and NN = byte(pos-2R), exactly the family of paq's `cp` context
//!   `hash(rLength[0] | N << 10 | NN << 18)`.
//!
//! Both are per-bit binary-count experts over the paq-style sentinel bit
//! context (bit position plus revealed prefix), reusing pipr's bounded
//! BinaryContextTable, sleeping exactly when their bit-context has no
//! evidence.
//!
//! # Sparse match lineage (paq8px v217 `model/SparseMatchModel.cpp`)
//!
//! paq8px keeps approximate-match hashes: the last minLen bytes masked
//! per-configuration (0xDF case-insensitive, 0x0F low-nibble among others)
//! index a hash->position table.  A hit is verified byte-by-byte under the
//! mask, the match is then followed forward byte by byte, and while the
//! masked comparison holds the expected source byte's bits are fed to the
//! mixer with length-scaled confidence.  pipr's lite port implements the two
//! mission configurations `{offset 0, stride 1, deletions 0, minLen 5,
//! mask 0xDF}` and `{0, 1, 0, 5, 0x0F}` as two independent experts rather
//! than paq's single MTF-arbitrated model: in pipr's mixture architecture
//! each mask family is a separate logistic input so the mixer learns their
//! reliabilities independently (documented deviation).  The per-bit input is
//! the sum of paq's three additive confidence terms — direct logit-domain
//! evidence `sign * ((min(len-1,64)<<4) + ((1<<min(len-2,3))*min(len-1,8)<<4)
//! + 512)` — which the single-input mixer weight rescales freely.
//!
//! paq's masked-bit kill rule is replicated exactly, including its edge
//! semantics: a mismatching bit position is only tested while it is part of
//! the revealed prefix of later bits in the same byte, so the final bit of a
//! byte never kills the match (paq checks the prefix before each bit of the
//! same byte; bit 7 is never in any prefix).  Bits outside the mask never
//! kill.
//!
//! Everything here is deterministic integer arithmetic replayed in the same
//! order by encoder and decoder.  Tables are bounded; positions are u32 with
//! the same <4 GiB stream-position caveat as pipr's other match substrates.

use crate::diet_experts::mix64;
use crate::history::ByteHistoryStorage;
use crate::text_experts::BinaryContextTable;

#[inline]
fn ilog2(x: u32) -> u32 {
    debug_assert!(x != 0);
    31 - x.leading_zeros()
}

#[inline]
fn combine2(a: u64, b: u64, namespace: u64) -> u64 {
    mix64(
        mix64(a ^ namespace)
            .wrapping_add(b)
            .wrapping_add(namespace.rotate_left(17)),
    )
}

#[inline]
fn combine3(a: u64, b: u64, c: u64, namespace: u64) -> u64 {
    mix64(
        mix64(a ^ namespace)
            .wrapping_add(b.wrapping_mul(0x9E3779B97F4A7C15))
            .wrapping_add(c.wrapping_mul(0xC2B2AE3D27D4EB4F))
            .wrapping_add(namespace.rotate_left(23)),
    )
}

// ---------------------------------------------------------------------------
// p150 SAOSPEC semantic fixed-record byte-mass experts
// ---------------------------------------------------------------------------
//
// These experts deliberately reuse the RecordDetector below rather than
// maintaining a second period detector.  They are complementary to p133's
// generic RECCOL lanes: RECCOL keys generic same-row cross-column bit
// histories for any confirmed period, while SAOSPEC is a strict sao-shaped
// fixed-28-byte-record specialist.  Its contexts encode the field semantics
// measured in NORACLE3: RA/DEC high-boundary vertical carry propagation and
// proper-motion float32 byte chaining.  The horizontal proper-motion byte
// chain necessarily overlaps the *information* used by RECCOL's generic
// previous-byte lane, but the mechanism is different: byte-valued conditional
// histograms are converted directly into next-bit interval masses instead of
// training independent bit-node histories, and the family is inactive unless
// the strict sao semantic detector wakes.

/// SAOSPEC family mask bits.  Canonical self-describing streams use only
/// SAOSPEC_ALL; partial masks are raw-research ablations.
pub const SAOSPEC_BNDREP: u8 = 1;
pub const SAOSPEC_BNDCARRY: u8 = 2;
pub const SAOSPEC_PMLOW: u8 = 4;
pub const SAOSPEC_PMHIGH: u8 = 8;
pub const SAOSPEC_ALL: u8 = SAOSPEC_BNDREP | SAOSPEC_BNDCARRY | SAOSPEC_PMLOW | SAOSPEC_PMHIGH;
pub const SAOSPEC_OFF: u8 = 0;

const SAO_SCALE: u16 = 16;
const SAO_TOTAL_RESCALE: u32 = 61_440;
const SAO_BNDREP_CONTEXTS: usize = 2 * 11 * 3;
const SAO_CARRY_CONTEXTS: usize = 5 * 3 * 5;
const SAO_PMLOW_CONTEXTS: usize = 2 + 2 * 2 * 256;
const SAO_PMHIGH_CONTEXTS: usize = 2 * 256;
const SAO_FAMILIES: usize = 4;

/// Signed small-delta classes shared by the boundary/carry contexts.  Exact
/// zero and one-step motion are distinguished, then geometric positive and
/// negative magnitude classes.  Input is the circular byte delta in -128..=127.
#[inline]
fn sao_delta_class(delta: i32) -> usize {
    debug_assert!((-128..=127).contains(&delta));
    match delta {
        0 => 0,
        1 => 1,
        -1 => 2,
        2..=4 => 3,
        -4..=-2 => 4,
        5..=16 => 5,
        -16..=-5 => 6,
        17..=64 => 7,
        -64..=-17 => 8,
        65..=127 => 9,
        -128..=-65 => 10,
        _ => unreachable!(),
    }
}

/// One conditional byte histogram.  Counts are stored in units of 16 so the
/// integer Laplace unit in `evidence_pair` is an effective prior of 1/16
/// observation.  This sharpening is important for the near-deterministic
/// proper-motion byte chains; the exact scaling is part of the bitstream.
struct SaoByteHistogram {
    counts: Vec<u16>,
    totals: Vec<u32>,
    contexts: usize,
}

impl SaoByteHistogram {
    fn new(contexts: usize) -> Self {
        Self {
            counts: vec![0; contexts * 256],
            totals: vec![0; contexts],
            contexts,
        }
    }

    /// Materialize target-byte cumulative masses for a residual predictor.
    /// Histogram bin r is evidence for byte value `(prediction + r) mod 256`.
    /// Absolute-byte histograms simply pass prediction zero.
    fn prepare(&self, context: usize, prediction: i32) -> [u32; 257] {
        debug_assert!(context < self.contexts);
        let base = context * 256;
        let pred = prediction.rem_euclid(256);
        let mut cum = [0u32; 257];
        let mut acc = 0u32;
        for v in 0..256usize {
            cum[v] = acc;
            let bin = (v as i32 - pred).rem_euclid(256) as usize;
            acc += self.counts[base + bin] as u32;
        }
        cum[256] = acc;
        cum
    }

    fn update(&mut self, context: usize, prediction: i32, actual: u8) {
        debug_assert!(context < self.contexts);
        if self.totals[context] >= SAO_TOTAL_RESCALE {
            let base = context * 256;
            let mut total = 0u32;
            for x in &mut self.counts[base..base + 256] {
                *x >>= 1;
                total += *x as u32;
            }
            self.totals[context] = total;
        }
        let pred = prediction.rem_euclid(256);
        let bin = (actual as i32 - pred).rem_euclid(256) as usize;
        let idx = context * 256 + bin;
        self.counts[idx] = self.counts[idx].saturating_add(SAO_SCALE);
        self.totals[context] = self.totals[context].saturating_add(SAO_SCALE as u32);
    }

    fn memory_bytes(&self) -> usize {
        self.counts.len() * 2 + self.totals.len() * 4
    }
}

/// Integer-exact paq ResidualMap evidence pair, identical in arithmetic to
/// the u16res/numeric specialists.  The scaled-count interpretation is the
/// only SAOSPEC-specific difference and lives in SaoByteHistogram.
#[inline]
fn sao_evidence_pair(n0: u64, n1: u64, stretch: &[i16; 4096]) -> (i16, i16) {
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
    let a = (stretched * 128) >> 8;
    let b = (((p1c as i32) - 2048) * 128) >> 9;
    (a as i16, b as i16)
}

/// Extract next-bit zero/one byte-value window masses.  `partial` is the
/// already revealed MSB-first prefix without a sentinel.
#[inline]
fn sao_bit_window_masses(cum: &[u32; 257], bitpos: usize, partial: u8) -> (u64, u64) {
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
struct SaoFamilyState {
    active: bool,
    context: usize,
    prediction: i32,
    cum: [u32; 257],
}

impl SaoFamilyState {
    const fn inactive() -> Self {
        Self {
            active: false,
            context: 0,
            prediction: 0,
            cum: [0; 257],
        }
    }
}

/// Strictly sleeping sao record-semantic expert collection.  All byte-mass
/// outputs are exact zero until the fixed-28 stride and the independent field
/// signature are both causally established.
pub struct SaoSpecCore {
    awake: bool,
    wake_pos: usize,
    high_total: u32,
    high_pass: u32,
    spec_total: u32,
    spec_pass: u32,
    mag_total: u32,
    mag_pass: u32,
    pm_total: u32,
    pm_pass: u32,
    bndrep_hist: SaoByteHistogram,
    carry_hist: SaoByteHistogram,
    pmlow_hist: SaoByteHistogram,
    pmhigh_hist: SaoByteHistogram,
    states: [SaoFamilyState; SAO_FAMILIES],
    stat_prepare_active: [u64; SAO_FAMILIES],
    stat_trained: [u64; SAO_FAMILIES],
}

impl SaoSpecCore {
    pub fn new() -> Self {
        Self {
            awake: false,
            wake_pos: 0,
            high_total: 0,
            high_pass: 0,
            spec_total: 0,
            spec_pass: 0,
            mag_total: 0,
            mag_pass: 0,
            pm_total: 0,
            pm_pass: 0,
            bndrep_hist: SaoByteHistogram::new(SAO_BNDREP_CONTEXTS),
            carry_hist: SaoByteHistogram::new(SAO_CARRY_CONTEXTS),
            pmlow_hist: SaoByteHistogram::new(SAO_PMLOW_CONTEXTS),
            pmhigh_hist: SaoByteHistogram::new(SAO_PMHIGH_CONTEXTS),
            states: [SaoFamilyState::inactive(); SAO_FAMILIES],
            stat_prepare_active: [0; SAO_FAMILIES],
            stat_trained: [0; SAO_FAMILIES],
        }
    }

    #[inline]
    fn spectral_ok(b: u8) -> bool {
        b == b' ' || b == b'+' || b.is_ascii_uppercase() || b.is_ascii_digit()
    }

    #[inline]
    fn high_exp_ok(b: u8) -> bool {
        matches!(b & 0x7f, 0x3f | 0x40)
    }

    #[inline]
    fn pm_exp_ok(b: u8) -> bool {
        let e = b & 0x7f;
        e == 0 || (0x30..=0x38).contains(&e)
    }

    /// Compare the already decoded lower little-endian integer prefix of the
    /// current row with the same prefix in the previous row.  Comparison is
    /// most-significant byte first because the integer is little-endian.
    fn lower_cmp(
        det: &RecordDetector,
        pos: usize,
        r: usize,
        col: usize,
        target: usize,
        start: usize,
    ) -> i32 {
        let mut j = target;
        while j > start {
            j -= 1;
            let back_cur = col - j;
            let cur = det.byte_at(pos, back_cur);
            let prev = det.byte_at(pos, back_cur + r);
            if cur < prev {
                return -1;
            }
            if cur > prev {
                return 1;
            }
        }
        0
    }

    #[inline]
    fn row_field_byte(
        det: &RecordDetector,
        pos: usize,
        rows_back: usize,
        r: usize,
        col: usize,
        j: usize,
    ) -> u8 {
        det.byte_at(pos, rows_back * r + (col - j))
    }

    /// Carry-corrected vertical-linear prediction of one high-boundary byte.
    /// First vertically extrapolate the complete little-endian field integer,
    /// then replace the already decoded low prefix of the current row while
    /// propagating the modular borrow/carry into the unknown high bytes.  This
    /// is the central multi-byte carry mechanism missing from byte-wise
    /// W+N-NW predictors.
    fn carry_prediction(
        det: &RecordDetector,
        pos: usize,
        r: usize,
        col: usize,
        start: usize,
        end: usize,
    ) -> (i32, i128) {
        let mut x1 = 0u64;
        let mut x2 = 0u64;
        for j in start..end {
            let sh = 8 * (j - start);
            x1 |= (Self::row_field_byte(det, pos, 1, r, col, j) as u64) << sh;
            x2 |= (Self::row_field_byte(det, pos, 2, r, col, j) as u64) << sh;
        }
        let pred = 2i128 * (x1 as i128) - (x2 as i128);
        let lowbits = 8 * (col - start);
        let modulus = 1i128 << lowbits;
        let mut actual_low = 0i128;
        for j in start..col {
            actual_low |= (det.byte_at(pos, col - j) as i128) << (8 * (j - start));
        }
        let pred_low = pred.rem_euclid(modulus);
        let mut err = actual_low - pred_low;
        if err >= modulus / 2 {
            err -= modulus;
        }
        let adjusted = pred + err;
        let shift = 8 * (col - start);
        let pred_byte = (adjusted >> shift).rem_euclid(256) as i32;
        (pred_byte, err)
    }

    #[inline]
    fn carry_colidx(col: usize) -> usize {
        match col {
            5 => 0,
            6 => 1,
            7 => 2,
            14 => 3,
            15 => 4,
            _ => unreachable!(),
        }
    }

    /// Byte-boundary preparation.  Every byte used here is strictly before
    /// `pos`; already decoded same-record lower columns are explicitly causal.
    pub fn prepare(&mut self, pos: usize, det: &RecordDetector, mask: u8) {
        self.states = [SaoFamilyState::inactive(); SAO_FAMILIES];
        let r = det.active_length() as usize;
        if !self.awake || r != 28 || pos < 2 * r {
            return;
        }
        let col = pos % 28;

        // Family 0: high-boundary persistence residual, keyed by quantized
        // same-column vertical motion and the current lower-prefix comparison.
        if mask & SAOSPEC_BNDREP != 0 && matches!(col, 5 | 14) {
            let n = det.byte_at(pos, r);
            let nn = det.byte_at(pos, 2 * r);
            let d = (n as i32).wrapping_sub(nn as i32) as i8 as i32;
            let q = sao_delta_class(d);
            let (start, field_col) = if col == 5 { (0, 0) } else { (8, 1) };
            let cmp = Self::lower_cmp(det, pos, r, col, col, start);
            let cmpi = (cmp + 1) as usize;
            let context = ((field_col * 11 + q) * 3) + cmpi;
            let cum = self.bndrep_hist.prepare(context, n as i32);
            self.states[0] = SaoFamilyState {
                active: true,
                context,
                prediction: n as i32,
                cum,
            };
            self.stat_prepare_active[0] += 1;
        }

        // Family 1: carry-corrected vertical-linear prediction over the full
        // RA/DEC bit-pattern integer.  The low-prefix error class is part of
        // the key but exact byte evidence remains a residual histogram.
        if mask & SAOSPEC_BNDCARRY != 0 && matches!(col, 5 | 6 | 7 | 14 | 15) {
            let (start, end) = if col < 8 { (0, 8) } else { (8, 16) };
            let (prediction, err) = Self::carry_prediction(det, pos, r, col, start, end);
            let ae = err.abs();
            let mag = if err == 0 {
                0
            } else if ae < 16 {
                1
            } else if ae < 256 {
                2
            } else if ae < 4096 {
                3
            } else {
                4
            };
            let sign = if err == 0 {
                0
            } else if err > 0 {
                1
            } else {
                2
            };
            let context = (Self::carry_colidx(col) * 3 + sign) * 5 + mag;
            let cum = self.carry_hist.prepare(context, prediction);
            self.states[1] = SaoFamilyState {
                active: true,
                context,
                prediction,
                cum,
            };
            self.stat_prepare_active[1] += 1;
        }

        // Family 2: proper-motion low/mid mantissa byte chain.  First bytes
        // get a pure column histogram; continuation bytes are conditioned on
        // the immediately preceding causal byte in the same float32.
        if mask & SAOSPEC_PMLOW != 0 && matches!(col, 20 | 21 | 22 | 24 | 25 | 26) {
            let field = if col >= 24 { 1usize } else { 0usize };
            let basecol = if col >= 24 { 24 } else { 20 };
            let off = col - basecol;
            let context = if off == 0 {
                field
            } else {
                let prev = det.byte_at(pos, 1) as usize;
                2 + (field * 2 + (off - 1)) * 256 + prev
            };
            let cum = self.pmlow_hist.prepare(context, 0);
            self.states[2] = SaoFamilyState {
                active: true,
                context,
                prediction: 0,
                cum,
            };
            self.stat_prepare_active[2] += 1;
        }

        // Family 3: proper-motion sign/exponent high byte, conditioned on the
        // final low mantissa byte.  This byte carries the sign bit and the
        // small-magnitude exponent range of the quantized signed-small-int
        // proper-motion representation.
        if mask & SAOSPEC_PMHIGH != 0 && matches!(col, 23 | 27) {
            let field = if col == 27 { 1usize } else { 0usize };
            let prev = det.byte_at(pos, 1) as usize;
            let context = field * 256 + prev;
            let cum = self.pmhigh_hist.prepare(context, 0);
            self.states[3] = SaoFamilyState {
                active: true,
                context,
                prediction: 0,
                cum,
            };
            self.stat_prepare_active[3] += 1;
        }
    }

    /// Four evidence pairs in family order BNDREP, BNDCARRY, PMLOW, PMHIGH.
    pub fn input_pairs(
        &self,
        bitpos: usize,
        partial: u8,
        stretch: &[i16; 4096],
    ) -> [(i16, i16); SAO_FAMILIES] {
        let mut out = [(0i16, 0i16); SAO_FAMILIES];
        for (i, state) in self.states.iter().enumerate() {
            if state.active {
                let (n0, n1) = sao_bit_window_masses(&state.cum, bitpos, partial);
                out[i] = sao_evidence_pair(n0, n1, stretch);
            }
        }
        out
    }

    /// Reveal a complete byte.  Prediction uses are trained first from the
    /// prepare-time context; semantic validation then observes the same byte
    /// strictly causally.  RecordModelLite inserts the byte into its detector
    /// after this call.
    pub fn update_byte(&mut self, byte: u8, pos: usize, det: &RecordDetector) {
        for family in 0..SAO_FAMILIES {
            let state = self.states[family];
            if state.active {
                match family {
                    0 => self
                        .bndrep_hist
                        .update(state.context, state.prediction, byte),
                    1 => self
                        .carry_hist
                        .update(state.context, state.prediction, byte),
                    2 => self
                        .pmlow_hist
                        .update(state.context, state.prediction, byte),
                    3 => self
                        .pmhigh_hist
                        .update(state.context, state.prediction, byte),
                    _ => unreachable!(),
                }
                self.stat_trained[family] += 1;
            }
        }

        let row = pos / 28;
        let col = pos % 28;
        if row >= 1 {
            match col {
                7 | 15 => {
                    self.high_total += 1;
                    self.high_pass += Self::high_exp_ok(byte) as u32;
                }
                16 | 17 => {
                    self.spec_total += 1;
                    self.spec_pass += Self::spectral_ok(byte) as u32;
                }
                19 => {
                    self.mag_total += 1;
                    self.mag_pass += (byte <= 6) as u32;
                }
                23 | 27 => {
                    self.pm_total += 1;
                    self.pm_pass += Self::pm_exp_ok(byte) as u32;
                }
                _ => {}
            }
        }

        if !self.awake
            && det.active_length() == 28
            && self.high_total >= 24
            && self.spec_total >= 24
            && self.mag_total >= 12
            && self.pm_total >= 24
            && self.high_pass * 10 >= self.high_total * 9
            && self.spec_pass * 10 >= self.spec_total * 8
            && self.mag_pass * 10 >= self.mag_total * 9
            && self.pm_pass * 10 >= self.pm_total * 9
        {
            self.awake = true;
            self.wake_pos = pos;
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.bndrep_hist.memory_bytes()
            + self.carry_hist.memory_bytes()
            + self.pmlow_hist.memory_bytes()
            + self.pmhigh_hist.memory_bytes()
    }

    pub fn report(&self) -> String {
        format!(
            "saospecmem={}B awake={} wakepos={} sig={}/{},{}/{}, {}/{}, {}/{} active={}/{}/{}/{} trained={}/{}/{}/{}",
            self.memory_bytes(),
            self.awake,
            self.wake_pos,
            self.high_pass,
            self.high_total,
            self.spec_pass,
            self.spec_total,
            self.mag_pass,
            self.mag_total,
            self.pm_pass,
            self.pm_total,
            self.stat_prepare_active[0],
            self.stat_prepare_active[1],
            self.stat_prepare_active[2],
            self.stat_prepare_active[3],
            self.stat_trained[0],
            self.stat_trained[1],
            self.stat_trained[2],
            self.stat_trained[3],
        )
    }
}

// ---------------------------------------------------------------------------
// Online fixed-record-length detector (paq8px RecordModel lineage, reduced)
// ---------------------------------------------------------------------------

/// Maximum byte lookback the detector/contexts ever need: the small-period
/// verification reads `6 * r` back for r up to 1024.
const RECORD_RING: usize = 8192;
const RECORD_MIN: u32 = 4;
const RECORD_MAX: u32 = 1024;

pub struct RecordDetector {
    /// Last four occurrence positions per byte value, most recent first,
    /// packed as [byte * 4 + age].  Zero-initialized exactly like paq's
    /// arrays; position zero is a real position, so the initial zeros act as
    /// a harmless phantom occurrence at the stream start (paq has the same
    /// property).
    cpos: Vec<u32>,
    /// rlength[0] is the active record length (0 = none, experts sleep);
    /// rlength[1..3] are the two candidates with counters rcount[0..2].
    rlength: [u32; 3],
    rcount: [u32; 2],
    ring: Vec<u8>,
    pub stat_promotions: u32,
}

impl RecordDetector {
    pub fn new() -> Self {
        Self {
            cpos: vec![0; 256 * 4],
            rlength: [0, 0, 0],
            rcount: [0, 0],
            ring: vec![0; RECORD_RING],
            stat_promotions: 0,
        }
    }

    /// Byte `back` positions before absolute position `pos`, or zero when
    /// outside the causal/bounded window.  Callers only ever ask about
    /// positions before `pos`, which the ring still holds because the maximum
    /// lookback (6144) is below the ring size.
    #[inline]
    pub fn byte_at(&self, pos: usize, back: usize) -> u8 {
        if back == 0 || back > pos || back >= RECORD_RING {
            0
        } else {
            self.ring[(pos - back) & (RECORD_RING - 1)]
        }
    }

    #[inline]
    pub fn active_length(&self) -> u32 {
        self.rlength[0]
    }

    /// Bounded table sizes used by downstream numeric-model memory accounting.
    #[inline]
    pub fn cpos_len(&self) -> usize {
        self.cpos.len()
    }

    #[inline]
    pub fn ring_len(&self) -> usize {
        self.ring.len()
    }

    /// Reveal byte `v` at exact stream position `p`.  Runs the spacing
    /// detection for this occurrence, then records the occurrence and the
    /// byte.  Encoder and decoder replay exactly this ordering.
    pub fn update_byte(&mut self, v: u8, p: usize) {
        let c = v as usize;
        let base = c * 4;
        let p1 = self.cpos[base];
        let p2 = self.cpos[base + 1];
        let p3 = self.cpos[base + 2];
        let p4 = self.cpos[base + 3];
        let pu = p as u32;
        let r = pu.wrapping_sub(p1);
        if (RECORD_MIN..=RECORD_MAX).contains(&r)
            && r == p1.wrapping_sub(p2)
            && r == p2.wrapping_sub(p3)
            && (r > 32 || r == p3.wrapping_sub(p4))
            && (r > 10
                || (self.byte_at(p, 5 * r as usize) == v && self.byte_at(p, 6 * r as usize) == v))
        {
            // Identical spacing repeated: candidate confirmation, paq's exact
            // two-candidate replacement rule.
            if r == self.rlength[1] {
                self.rcount[0] = self.rcount[0].wrapping_add(1);
            } else if r == self.rlength[2] {
                self.rcount[1] = self.rcount[1].wrapping_add(1);
            } else if self.rcount[0] > self.rcount[1] {
                self.rlength[2] = r;
                self.rcount[1] = 1;
            } else {
                self.rlength[1] = r;
                self.rcount[0] = 1;
            }
        }

        // Candidate promotion, paq's exact threshold and doubling rejection.
        for i in 0..2 {
            let cand = self.rlength[i + 1];
            if cand == 0 {
                continue;
            }
            let thresh = (12i32 - ilog2(cand) as i32).max(0);
            if (self.rcount[i] as i32) > thresh {
                if self.rlength[0] != cand {
                    if cand > self.rlength[0]
                        && self.rlength[0] != 0
                        && cand % self.rlength[0] == 0
                        && self.rlength[0] > 32
                        && cand == self.rlength[0] * 2
                    {
                        // Probably an immediate multiple of the real record
                        // size; keep looking (paq halves both counters).
                        self.rcount[0] >>= 1;
                        self.rcount[1] >>= 1;
                        continue;
                    }
                    self.rlength[0] = cand;
                    self.rcount[i] = 0;
                    self.stat_promotions += 1;
                } else {
                    // Same length reconfirmed: small positive reinforcement.
                    self.rcount[i] >>= 2;
                }
                if cand << 4 > self.rlength[1 + (i ^ 1)] {
                    self.rcount[i ^ 1] = 0;
                }
            }
        }

        self.cpos[base + 3] = p3;
        self.cpos[base + 2] = p2;
        self.cpos[base + 1] = p1;
        self.cpos[base] = pu;
        self.ring[p & (RECORD_RING - 1)] = v;
    }
}

// ---------------------------------------------------------------------------
// Reduced record model: detector plus two columnar bit-history experts
// ---------------------------------------------------------------------------

const COL_NS: u64 = 0x5EC0_5EC0_5EC0_5EC0;
const VERT_NS: u64 = 0x5EC1_5EC1_5EC1_5EC1;

/// The two-family reduced record model.  Byte-boundary contexts are computed
/// in `prepare` strictly from bytes before the position being coded; the
/// per-bit tables are consulted exactly once per bit through `col_input` /
/// `vert_input` and trained exactly once per bit through `update_bit`,
/// mirroring the p26/crown2 indirect-expert discipline.
pub struct RecordModelLite {
    det: RecordDetector,
    col_table: BinaryContextTable,
    vert_table: BinaryContextTable,
    col_base: u64,
    col_active: bool,
    vert_base: u64,
    vert_active: bool,
    saospec_mask: u8,
    saospec: SaoSpecCore,
}

impl RecordModelLite {
    pub fn new() -> Self {
        Self::new_with_saospec(SAOSPEC_OFF)
    }

    pub fn new_with_saospec(saospec_mask: u8) -> Self {
        assert_eq!(saospec_mask & !SAOSPEC_ALL, 0);
        Self {
            det: RecordDetector::new(),
            col_table: BinaryContextTable::new(1 << 16, 2),
            vert_table: BinaryContextTable::new(1 << 16, 2),
            col_base: 0,
            col_active: false,
            vert_base: 0,
            vert_active: false,
            saospec_mask,
            saospec: SaoSpecCore::new(),
        }
    }

    /// Byte-boundary preparation for absolute position `pos`.  Only detector
    /// state describing bytes before `pos` is used.
    pub fn prepare(&mut self, pos: usize) {
        let r = self.det.active_length() as usize;
        if r == 0 {
            self.col_active = false;
            self.vert_active = false;
            self.saospec.prepare(pos, &self.det, self.saospec_mask);
            return;
        }
        let col = pos % r;
        // paq's mxCtx column quantization: exact below 129, scaled into
        // 128 bins otherwise.
        let colq = if r > 128 {
            (col / (r / 128).max(1)).min(0x7F)
        } else {
            col
        };
        let n = self.det.byte_at(pos, r);
        let nn = self.det.byte_at(pos, 2 * r);
        self.col_base = combine2(colq as u64, (n >> 3) as u64, COL_NS);
        self.vert_base = combine3(r as u64, n as u64, nn as u64, VERT_NS);
        self.col_active = true;
        self.vert_active = true;
        self.saospec.prepare(pos, &self.det, self.saospec_mask);
    }

    /// Four byte-mass evidence pairs in SAOSPEC family order.  Inactive or
    /// non-sao positions contribute exact zeros.
    #[inline]
    pub fn saospec_input_pairs(
        &self,
        bitpos: usize,
        partial: u8,
        stretch: &[i16; 4096],
    ) -> [(i16, i16); 4] {
        self.saospec.input_pairs(bitpos, partial, stretch)
    }

    /// Quantized P(next bit = 1) for the columnar context at this bit-tree
    /// node, or None when the exact context has no evidence (sleeping zero).
    #[inline]
    pub fn col_input(&mut self, bitctx: u8) -> Option<u16> {
        self.col_table
            .prepare(self.col_base, self.col_active, bitctx);
        self.col_table.prediction_q12()
    }

    #[inline]
    pub fn vert_input(&mut self, bitctx: u8) -> Option<u16> {
        self.vert_table
            .prepare(self.vert_base, self.vert_active, bitctx);
        self.vert_table.prediction_q12()
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        self.col_table.update(bit);
        self.vert_table.update(bit);
    }

    /// Reveal the completed byte at position `pos` into the semantic expert
    /// and then into the detector.  The SAOSPEC observer therefore sees only
    /// strictly causal detector bytes while still validating this byte itself.
    #[inline]
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        self.saospec.update_byte(byte, pos, &self.det);
        self.det.update_byte(byte, pos);
    }

    pub fn memory_bytes(&self) -> usize {
        self.det.cpos.len() * 4
            + self.det.ring.len()
            + self.col_table.memory_bytes()
            + self.vert_table.memory_bytes()
            + if self.saospec_mask == SAOSPEC_OFF {
                0
            } else {
                self.saospec.memory_bytes()
            }
    }

    pub fn report(&self) -> String {
        format!(
            "recordmem={}B rlen={} promotions={} {}",
            self.memory_bytes(),
            self.det.active_length(),
            self.det.stat_promotions,
            self.saospec.report(),
        )
    }
}

// ---------------------------------------------------------------------------
// Sparse approximate-match expert (paq8px SparseMatchModel lineage, lite)
// ---------------------------------------------------------------------------

const SPARSE_MAXLEN: u32 = 0xFFFF;

/// One masked approximate-match configuration.  paq runs a single model with
/// an MTF-arbitrated config list; pipr's lite port instantiates independent
/// experts so the mixer weights each mask family directly.
pub struct SparseMatchExpert {
    bit_mask: u8,
    min_len: usize,
    table: Vec<u32>,
    hash_mask: usize,
    length: u32,
    index: u32,
    expected_byte: u8,
    valid: bool,
    pub stat_active_bytes: u64,
    pub stat_correct_bits: u64,
    pub stat_predicted_bits: u64,
}

impl SparseMatchExpert {
    pub fn new(bit_mask: u8, min_len: usize, table_bits: usize) -> Self {
        assert!(table_bits >= 8 && table_bits <= 20);
        let size = 1usize << table_bits;
        Self {
            bit_mask,
            min_len,
            table: vec![0; size],
            hash_mask: size - 1,
            length: 0,
            index: 0,
            expected_byte: 0,
            valid: false,
            stat_active_bytes: 0,
            stat_correct_bits: 0,
            stat_predicted_bits: 0,
        }
    }

    /// Masked rolling hash of the last `min_len` bytes before position `pos`
    /// in paq's coverage order (buf(1) first).  Missing pre-zero bytes read
    /// as zero, matching paq's zero-filled ring start-up.
    #[inline]
    fn hash_of<H: ByteHistoryStorage>(&self, pos: usize, history: &H) -> usize {
        let mut h: u64 = 0x243F6A8885A308D3 ^ (self.bit_mask as u64);
        for j in 0..self.min_len {
            let k = j + 1;
            let b = if pos >= k {
                history.get(pos - k).unwrap_or(0) & self.bit_mask
            } else {
                0
            };
            h = h
                .wrapping_mul(0x100000001B3)
                .wrapping_add(b as u64)
                .wrapping_add(1);
        }
        (mix64(h) as usize) & self.hash_mask
    }

    /// Byte-boundary preparation for position `pos`.  `history` represents
    /// exactly the causal bytes at positions `< pos` (or a strict suffix in
    /// raw windowed experiments, whose evicted positions read as zero in both
    /// encoder and decoder).  Order is paq's: extend a live match or search
    /// for a new one against the stale table, then insert the current position.
    pub fn prepare<H: ByteHistoryStorage>(&mut self, pos: usize, history: &H) {
        let hash = self.hash_of(pos, history);
        if self.length != 0 {
            self.index = self.index.wrapping_add(1);
            if self.length < SPARSE_MAXLEN {
                self.length += 1;
            }
            self.stat_active_bytes += 1;
        } else {
            let idx = self.table[hash];
            let mut accepted = false;
            if idx != 0 {
                let idxu = idx as usize;
                // Verify the anchor bytes pairwise under the mask, paq's
                // exact backward scan buf(1), buf(2), ... while len < minLen.
                let mut len = 0usize;
                let mut off = 1usize;
                while len < self.min_len {
                    let a = if pos >= off {
                        history.get(pos - off).unwrap_or(0)
                    } else {
                        0
                    };
                    let b = if idxu >= off {
                        history.get(idxu - off).unwrap_or(0)
                    } else {
                        0
                    };
                    if (a ^ b) & self.bit_mask == 0 {
                        len += 1;
                        off += 1;
                    } else {
                        break;
                    }
                }
                if len >= self.min_len {
                    // paq rebases: length one at the first continuation byte.
                    self.length = (len - (self.min_len - 1)) as u32;
                    self.index = idx;
                    accepted = true;
                    self.stat_active_bytes += 1;
                }
            }
            if !accepted {
                self.length = 0;
                self.index = 0;
            }
        }
        self.table[hash] = pos as u32;
        self.expected_byte = if self.length != 0 {
            history.get(self.index as usize).unwrap_or(0)
        } else {
            0
        };
        self.valid = self.length > 1;
    }

    /// Direct logit-domain evidence for this bit: paq's three additive
    /// confidence terms summed into one input.  Exactly zero while sleeping,
    /// while the match is too young, or while this bit position is outside
    /// the configuration's bit mask.
    #[inline]
    pub fn input(&self, bitpos: usize) -> i16 {
        if self.valid && self.length > 1 && bitpos < 8 && (self.bit_mask >> (7 - bitpos)) & 1 == 1 {
            let ebit = (self.expected_byte >> (7 - bitpos)) & 1;
            let sign: i32 = 2 * ebit as i32 - 1;
            let l = self.length as i32;
            let t1 = (l - 1).min(64) << 4;
            let t2 = ((1i32 << (l - 2).min(3)) * (l - 1).min(8)) << 4;
            let t3 = 512;
            (sign * (t1 + t2 + t3)) as i16
        } else {
            0
        }
    }

    /// Reveal one bit at bit position `bitpos` (0 = MSB).  A bit constrained
    /// by the mask that contradicts the expected byte kills the match.
    /// Replicates paq's edge semantics: bit 7 is never tested because it is
    /// not part of any same-byte revealed prefix.
    #[inline]
    pub fn update_bit(&mut self, bit: u8, bitpos: usize) {
        if self.length != 0 && bitpos < 7 {
            let shift = 7 - bitpos;
            if (self.bit_mask >> shift) & 1 == 1 {
                let eb = (self.expected_byte >> shift) & 1;
                self.stat_predicted_bits += 1;
                if eb == bit {
                    self.stat_correct_bits += 1;
                } else {
                    self.length = 0;
                }
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.table.len() * 4
    }

    pub fn report(&self) -> String {
        format!(
            "sparsemem={}B activebytes={} correctbits={}/{}",
            self.memory_bytes(),
            self.stat_active_bytes,
            self.stat_correct_bits,
            self.stat_predicted_bits,
        )
    }
}
