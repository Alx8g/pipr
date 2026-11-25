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
use crate::diet_experts::{mix64, pow2_count_weight, ExactMatchExpert, SparseCountTable};
use crate::diet_mixer::Mixer as ByteMixer;

/// Fixed slots in the paq input vector.  Inputs 9..15 are reserved for optional
/// experts.  A zero input is neutral in the logit dot product and does not
/// train (paq's training delta for t=0 is zero), so optional sleeping experts
/// can be represented exactly by leaving their input zero.
pub const MIXER_INPUTS: usize = 22;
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
/// Causal long-range copy-continuation expert (dynamic bit-tree input).
pub const MATCH_COPY: usize = 9;
/// Position-aware bit-context experts.  Their contexts include the absolute
/// byte offset modulo 4/16, the previous byte, the bit-tree node, and the
/// already revealed bits of the current byte.
pub const ALIGN4: usize = 10;
pub const ALIGN16: usize = 11;
/// Feature expansions of the same causal copy hypothesis.  They are separate
/// logistic inputs so the mixer can learn that distances repeated from earlier
/// successful copies, phase-preserving distances, and very long-range distances
/// have different reliability.  They share the copy bit probability but are
/// gated by independent causal evidence bits.
pub const MATCH_REP: usize = 12;
pub const MATCH_ALIGN: usize = 13;
pub const MATCH_FAR: usize = 14;
pub const EXTERNAL: usize = 15;
/// Phase-only positional bit inputs (no previous-byte state).  Inputs 16 and
/// 17 occupy the extended input vector; legacy disabled inputs remain exact
/// zeroes and therefore do not perturb codec-id-1 bitstreams.
pub const POS4: usize = 16;
pub const POS16: usize = 17;
/// Lower-order causal copy input.  Order 8 captures long unique anchors; order
/// 4 is noisier but can enter short executable/database copies several bytes
/// earlier.  It is a separate substrate and logistic input, letting the mixer
/// learn its lower reliability.
pub const MATCH_SHORT: usize = 18;
/// Hashed two-byte positional contexts, again split by mod-4 and mod-16 phase.
pub const POS2_4: usize = 19;
pub const POS2_16: usize = 20;
/// Intermediate-order copy input; less sparse than order 8 and much more
/// reliable than order 4 on executable/database data.
pub const MATCH_MID: usize = 21;

/// Optional model features in the experimental fixeddirect bitstreams.
///
/// The default construction used by the pre-match legacy codec has all three
/// features disabled.  Standalone codec-id-2 files enable them explicitly in
/// header flags; the neural fixed-hybrid ABI continues to use the legacy
/// feature set so its bitstream is unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedFeatureOptions {
    pub match_model: bool,
    pub align4: bool,
    pub align16: bool,
}

impl FixedFeatureOptions {
    pub const fn legacy() -> Self {
        Self {
            match_model: false,
            align4: false,
            align16: false,
        }
    }

    pub const fn match_aligned() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
        }
    }

    pub const fn any(self) -> bool {
        self.match_model || self.align4 || self.align16
    }
}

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

    /// Set one expert input's initial weight in all eight bit-position
    /// contexts.  This is only meaningful before the first prediction.  New
    /// optional experts use zero initial weights: a zero weight contributes
    /// nothing, yet paq's input-driven update can still grow it when the
    /// expert supplies non-neutral evidence.  Legacy disabled slots supply an
    /// exactly zero input, so their initial weight is bit-invisible.
    pub fn set_initial_input_weight(&mut self, input: usize, weight: i16) {
        assert!(input < MIXER_INPUTS);
        for bitpos in 0..BIT_CONTEXTS {
            self.weights[bitpos * MIXER_INPUTS + input] = weight;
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

// ---------------------------------------------------------------------------
// Experimental binary-domain experts
// ---------------------------------------------------------------------------

/// Saturating bit-node counts conditioned on absolute position alignment.
///
/// The context is `(pos mod 2^shift, previous byte, bit-tree node)`, where the
/// bit-tree node implicitly contains both bitpos and the already revealed
/// prefix bits of the current byte.  Position zero uses a synthetic previous
/// byte state 256 so it cannot alias byte 0x00.  Counts saturate at 31 with a
/// deterministic both-sides halving rescale.  This is a bit-tree analogue of
/// the alignment-conditioned literal contexts used by LZMA-family coders, but
/// it is fully causal and is mixed only as evidence, never as a parse decision.
struct PositionBitExpert {
    shift: u32,
    use_prev: bool,
    prev_states: usize,
    n0: Vec<u8>,
    n1: Vec<u8>,
}

impl PositionBitExpert {
    const TREE_NODES: usize = 255;
    const COUNT_MAX: u8 = 31;

    fn new(shift: u32) -> Self {
        Self::with_prev(shift, true)
    }

    fn phase_only(shift: u32) -> Self {
        Self::with_prev(shift, false)
    }

    fn with_prev(shift: u32, use_prev: bool) -> Self {
        assert!(matches!(shift, 2 | 4));
        let phases = 1usize << shift;
        let prev_states = if use_prev { 257 } else { 1 };
        let len = phases * prev_states * Self::TREE_NODES;
        Self {
            shift,
            use_prev,
            prev_states,
            n0: vec![0; len],
            n1: vec![0; len],
        }
    }

    #[inline]
    fn index(&self, pos: usize, prev_byte: u8, bitpos: usize, partial: u8) -> usize {
        debug_assert!(bitpos < 8);
        debug_assert_eq!(partial >> bitpos, 0);
        let phase = pos & ((1usize << self.shift) - 1);
        let prev = if self.use_prev {
            if pos == 0 {
                256usize
            } else {
                prev_byte as usize
            }
        } else {
            0
        };
        let node = ((1usize << bitpos) - 1) + partial as usize;
        (phase * self.prev_states + prev) * Self::TREE_NODES + node
    }

    /// Return the expert's conditional P(next bit=1), or None when this exact
    /// bit context has never been observed.  None means a sleeping exactly-zero
    /// mixer input; the mass bookkeeping still uses the neutral probability
    /// one half so later, more specific nodes can wake up coherently.
    #[inline]
    fn bit_p1(&self, pos: usize, prev_byte: u8, bitpos: usize, partial: u8) -> Option<f64> {
        let idx = self.index(pos, prev_byte, bitpos, partial);
        let z = self.n0[idx] as u32;
        let o = self.n1[idx] as u32;
        if z + o == 0 {
            None
        } else {
            Some((o as f64 + 0.5) / (z as f64 + o as f64 + 1.0))
        }
    }

    #[inline]
    fn observe(&mut self, pos: usize, prev_byte: u8, bitpos: usize, partial: u8, bit: u8) {
        let idx = self.index(pos, prev_byte, bitpos, partial);
        if self.n0[idx] == Self::COUNT_MAX || self.n1[idx] == Self::COUNT_MAX {
            self.n0[idx] >>= 1;
            self.n1[idx] >>= 1;
        }
        if bit == 1 {
            self.n1[idx] = self.n1[idx].wrapping_add(1);
        } else {
            self.n0[idx] = self.n0[idx].wrapping_add(1);
        }
    }

    fn memory_bytes(&self) -> usize {
        self.n0.len() + self.n1.len()
    }
}

/// Hashed order-2 positional bit expert.  The full `(position phase,
/// byte-2, byte-1, bit-tree node)` context is too large for a dense u8 table,
/// so the two previous bytes are mixed to a fixed 11-bit state.  This is not a
/// replacement for the exact-order experts: it captures the large residual
/// `H(byte|order2,phase)` structure in executable code and fixed-length
/// database records even when no long exact copy is active.
struct Pos2BitExpert {
    shift: u32,
    n0: Vec<u8>,
    n1: Vec<u8>,
}

impl Pos2BitExpert {
    const STATE_BITS: usize = 11;
    const STATES: usize = 1 << Self::STATE_BITS;
    const TREE_NODES: usize = 255;
    const COUNT_MAX: u8 = 31;

    fn new(shift: u32) -> Self {
        assert!(matches!(shift, 2 | 4));
        let len = (1usize << shift) * Self::STATES * Self::TREE_NODES;
        Self {
            shift,
            n0: vec![0; len],
            n1: vec![0; len],
        }
    }

    #[inline]
    fn hash2(prev1: u8, prev2: u8) -> usize {
        let x = ((prev1 as usize) << 8) | prev2 as usize;
        x.wrapping_mul(0x9E79) & (Self::STATES - 1)
    }

    #[inline]
    fn index(
        &self,
        pos: usize,
        prev_byte: u8,
        prev2_byte: u8,
        bitpos: usize,
        partial: u8,
    ) -> usize {
        let phase = pos & ((1usize << self.shift) - 1);
        let state = Self::hash2(prev_byte, prev2_byte);
        let node = ((1usize << bitpos) - 1) + partial as usize;
        (phase * Self::STATES + state) * Self::TREE_NODES + node
    }

    fn bit_p1(
        &self,
        pos: usize,
        prev_byte: u8,
        prev2_byte: u8,
        bitpos: usize,
        partial: u8,
    ) -> Option<f64> {
        let idx = self.index(pos, prev_byte, prev2_byte, bitpos, partial);
        let n0 = self.n0[idx] as u32;
        let n1 = self.n1[idx] as u32;
        if n0 + n1 == 0 {
            None
        } else {
            Some((n1 as f64 + 0.5) / (n0 as f64 + n1 as f64 + 1.0))
        }
    }

    #[inline]
    fn observe(
        &mut self,
        pos: usize,
        prev_byte: u8,
        prev2_byte: u8,
        bitpos: usize,
        partial: u8,
        bit: u8,
    ) {
        let idx = self.index(pos, prev_byte, prev2_byte, bitpos, partial);
        if bit == 1 {
            self.n1[idx] = self.n1[idx].saturating_add(1);
        } else {
            self.n0[idx] = self.n0[idx].saturating_add(1);
        }
        if self.n0[idx] >= Self::COUNT_MAX || self.n1[idx] >= Self::COUNT_MAX {
            self.n0[idx] = (self.n0[idx] + 1) >> 1;
            self.n1[idx] = (self.n1[idx] + 1) >> 1;
        }
    }

    fn memory_bytes(&self) -> usize {
        self.n0.len() + self.n1.len()
    }
}

const MATCH_ORDER: usize = 8;
const SHORT_MATCH_ORDER: usize = 4;
const MID_MATCH_ORDER: usize = 6;
const MATCH_BUCKETS: usize = 1 << 16;
const MATCH_WAYS: usize = 4;
const MATCH_CHAIN: usize = 4;
const MATCH_BACKWARD_CAP: usize = 64;

#[derive(Clone)]
struct MatchWay {
    key: u64,
    positions: [u64; MATCH_CHAIN],
    len: u8,
    occupied: bool,
}

impl MatchWay {
    fn empty() -> Self {
        Self {
            key: 0,
            positions: [0; MATCH_CHAIN],
            len: 0,
            occupied: false,
        }
    }
}

/// Causal exact-match copy substrate.
///
/// This is the bit-tree descendant of p11's Python LZ expert.  A trailing
/// exact eight-byte key activates a prior occurrence; the active source is
/// then followed online until the revealed byte contradicts it.  Unlike the
/// order-8 exact-match metadata already present in the diet tables, this
/// substrate keeps a four-deep candidate chain per key, scores candidates by
/// causal backward extension, and survives table collisions better through a
/// four-way associative cache.  It never uses future target bytes: backward
/// extension inspects only positions before the byte currently being coded.
///
/// The important bit-tree property is that confidence is a *byte-copy*
/// posterior reinterpreted bitwise.  At bitpos k with all prior bits equal to
/// the predicted byte prefix, the probability that the next bit continues the
/// copy rises as a posterior exact-byte hypothesis; once a prefix bit
/// contradicts the prediction the expert sleeps for the rest of that byte
/// instead of charging the remaining bits with a stale point mass.
struct MatchCopyExpert {
    order: usize,
    ways: Vec<MatchWay>,
    victims: Vec<u8>,

    active_src_next: isize,
    active_len: usize,
    active_distance: usize,
    active_target_start: isize,
    active_rep: bool,
    recent_distances: [usize; 4],
    recent_len: usize,

    valid: bool,
    key: u64,
    pred_byte: i32,
    pred_len: usize,
    pred_distance: usize,
    byte_confidence: f64,

    stat_positions: usize,
    stat_predictions: usize,
    stat_correct: usize,
    stat_mismatch: usize,
    stat_activations: usize,
    stat_max_len: usize,
}

impl MatchCopyExpert {
    fn new(order: usize) -> Self {
        assert!(matches!(
            order,
            SHORT_MATCH_ORDER | MID_MATCH_ORDER | MATCH_ORDER
        ));
        Self {
            order,
            ways: vec![MatchWay::empty(); MATCH_BUCKETS * MATCH_WAYS],
            victims: vec![0; MATCH_BUCKETS],
            active_src_next: -1,
            active_len: 0,
            active_distance: 0,
            active_target_start: -1,
            active_rep: false,
            recent_distances: [0; 4],
            recent_len: 0,
            valid: false,
            key: 0,
            pred_byte: -1,
            pred_len: 0,
            pred_distance: 0,
            byte_confidence: 0.0,
            stat_positions: 0,
            stat_predictions: 0,
            stat_correct: 0,
            stat_mismatch: 0,
            stat_activations: 0,
            stat_max_len: 0,
        }
    }

    #[inline]
    fn bucket_index(key: u64) -> usize {
        (mix64(key) as usize) & (MATCH_BUCKETS - 1)
    }

    fn find_way(&self, key: u64) -> Option<usize> {
        let base = Self::bucket_index(key) * MATCH_WAYS;
        for w in 0..MATCH_WAYS {
            let idx = base + w;
            let way = &self.ways[idx];
            if way.occupied && way.key == key {
                return Some(idx);
            }
        }
        None
    }

    fn insert(&mut self, key: u64, pos: usize) {
        let bucket = Self::bucket_index(key);
        let base = bucket * MATCH_WAYS;
        let mut empty = None;
        for w in 0..MATCH_WAYS {
            let idx = base + w;
            if self.ways[idx].occupied && self.ways[idx].key == key {
                let way = &mut self.ways[idx];
                let pos64 = pos as u64;
                if way.len == 0 || way.positions[(way.len - 1) as usize] != pos64 {
                    if (way.len as usize) < MATCH_CHAIN {
                        way.positions[way.len as usize] = pos64;
                        way.len += 1;
                    } else {
                        way.positions.copy_within(1..MATCH_CHAIN, 0);
                        way.positions[MATCH_CHAIN - 1] = pos64;
                    }
                }
                return;
            }
            if empty.is_none() && !self.ways[idx].occupied {
                empty = Some(idx);
            }
        }

        let idx = if let Some(idx) = empty {
            idx
        } else {
            let victim = self.victims[bucket] as usize;
            self.victims[bucket] = ((victim + 1) & (MATCH_WAYS - 1)) as u8;
            base + victim
        };
        let way = &mut self.ways[idx];
        way.key = key;
        way.positions = [0; MATCH_CHAIN];
        way.positions[0] = pos as u64;
        way.len = 1;
        way.occupied = true;
    }

    #[inline]
    fn confidence(&self, len: usize) -> f64 {
        // Measured order-8 continuation accuracy is roughly 0.66-0.80 for the
        // first few copied bytes on the binary benchmarks and rises above 0.95
        // only after tens of confirmations.  This is the same rational ramp
        // shape as p11, with a slightly lower initial posterior for order 8.
        const MAXQ: f64 = 0.995;
        // Order-4 activation is much noisier than order-8 activation.  Keep
        // the same confirmation ramp shape, but start from the measured
        // short-match posterior rather than the long-match posterior.
        let initial = match self.order {
            SHORT_MATCH_ORDER => 0.58,
            MID_MATCH_ORDER => 0.68,
            _ => 0.76,
        };
        let l = len.max(self.order) as f64;
        MAXQ - (MAXQ - initial) * (self.order as f64 / l)
    }

    fn set_prediction(&mut self, byte: u8, distance: usize, len: usize) {
        self.pred_byte = byte as i32;
        self.pred_distance = distance;
        self.pred_len = len;
        self.byte_confidence = self.confidence(len);
        self.stat_predictions += 1;
    }

    fn prepare(&mut self, key: u64, pos: usize, history: &[u8]) {
        self.valid = pos >= self.order;
        self.key = key;
        self.pred_byte = -1;
        self.pred_len = 0;
        self.pred_distance = 0;
        self.byte_confidence = 0.0;
        self.stat_positions += 1;
        if !self.valid {
            return;
        }

        if self.active_src_next >= 0 {
            let src = self.active_src_next as usize;
            if src < pos && src < history.len() {
                self.set_prediction(history[src], self.active_distance, self.active_len);
                return;
            }
            self.active_src_next = -1;
            self.active_len = 0;
            self.active_distance = 0;
            self.active_target_start = -1;
        }

        let current_start = pos - self.order;
        let Some(way_index) = self.find_way(key) else {
            return;
        };
        let way = &self.ways[way_index];
        let mut best_start = usize::MAX;
        let mut best_back = 0usize;
        let mut best_distance = 0usize;
        for ri in (0..way.len as usize).rev() {
            let cand = way.positions[ri] as usize;
            if cand >= current_start {
                continue;
            }
            let distance = current_start - cand;
            let lim = MATCH_BACKWARD_CAP.min(cand).min(current_start);
            let mut back = 0usize;
            while back < lim && history[current_start - 1 - back] == history[cand - 1 - back] {
                back += 1;
            }
            // Longer causal backward extension is the primary evidence.  Ties
            // keep the nearer candidate because iteration is newest-to-oldest;
            // an aligned-distance tie is preferred as a weak binary-structure
            // prior but never overrides a longer exact backward match.
            let aligned = distance & 3 == 0;
            let repeated = self.have_recent_distance(distance);
            let best_aligned = best_distance != 0 && (best_distance & 3) == 0;
            let best_repeated = best_distance != 0 && self.have_recent_distance(best_distance);
            if best_start == usize::MAX
                || back > best_back
                || (back == best_back && repeated && !best_repeated)
                || (back == best_back && repeated == best_repeated && aligned && !best_aligned)
            {
                best_start = cand;
                best_back = back;
                best_distance = distance;
            }
        }
        if best_start == usize::MAX {
            return;
        }
        let src_next = best_start + self.order;
        if src_next >= pos || src_next >= history.len() {
            return;
        }
        self.active_src_next = src_next as isize;
        self.active_len = self.order + best_back;
        self.active_distance = best_distance;
        self.active_target_start = current_start as isize;
        self.active_rep = self.have_recent_distance(best_distance);
        self.stat_activations += 1;
        self.set_prediction(history[src_next], best_distance, self.active_len);
    }

    #[inline]
    fn have_recent_distance(&self, distance: usize) -> bool {
        distance != 0 && self.recent_distances[..self.recent_len].contains(&distance)
    }

    #[inline]
    fn note_distance(&mut self, distance: usize) {
        if distance == 0 {
            return;
        }
        if let Some(i) = self.recent_distances[..self.recent_len]
            .iter()
            .position(|&d| d == distance)
        {
            self.recent_distances[..=i].rotate_right(1);
            return;
        }
        if self.recent_len < self.recent_distances.len() {
            self.recent_len += 1;
        }
        self.recent_distances[..self.recent_len].rotate_right(1);
        self.recent_distances[0] = distance;
    }

    #[inline]
    fn rep_evidence(&self) -> bool {
        self.pred_byte >= 0 && self.active_rep
    }

    #[inline]
    fn align_evidence(&self) -> bool {
        self.pred_byte >= 0 && self.pred_distance != 0 && (self.pred_distance & 3) == 0
    }

    #[inline]
    fn far_evidence(&self) -> bool {
        self.pred_byte >= 0 && self.pred_distance > 65536
    }

    /// Conditional P(next bit=1) under the copy hypothesis, or None when the
    /// expert is asleep.  A contradictory prefix puts it to sleep for the
    /// remainder of the byte: at that point the exact-byte copy hypothesis is
    /// already false, so continuing to emit the predicted byte's lower bits
    /// would only double-pay the endpoint error.
    fn bit_p1(&self, bitpos: usize, partial: u8) -> Option<f64> {
        if self.pred_byte < 0 || bitpos >= 8 {
            return None;
        }
        let pred = self.pred_byte as u8;
        if bitpos != 0 {
            let pred_prefix = pred >> (8 - bitpos);
            if partial != pred_prefix {
                return None;
            }
        }
        // Exact-byte posterior after k matching prefix bits, assuming the
        // alternative is non-copy bit noise.  This deliberately avoids a hard
        // parse decision: it is only the shape of this expert's evidence.
        const INV2POW: [f64; 8] = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125];
        let r = self.byte_confidence;
        let posterior = r / (r + (1.0 - r) * INV2POW[bitpos]);
        let p_matches_pred_bit = 0.5 + 0.5 * posterior;
        let pred_bit = (pred >> (7 - bitpos)) & 1;
        Some(if pred_bit == 1 {
            p_matches_pred_bit
        } else {
            1.0 - p_matches_pred_bit
        })
    }

    fn update(&mut self, byte: u8, pos: usize) {
        if self.pred_byte >= 0 {
            if byte as i32 == self.pred_byte {
                self.stat_correct += 1;
                if self.active_src_next >= 0 {
                    self.active_src_next += 1;
                    self.active_len += 1;
                    self.stat_max_len = self.stat_max_len.max(self.active_len);
                }
            } else {
                self.stat_mismatch += 1;
                if self.active_len >= self.order + 2 {
                    self.note_distance(self.active_distance);
                }
                self.active_src_next = -1;
                self.active_len = 0;
                self.active_distance = 0;
                self.active_target_start = -1;
                self.active_rep = false;
            }
        }

        if self.valid {
            let start = pos - self.order;
            self.insert(self.key, start);
        }
    }

    fn memory_bytes(&self) -> usize {
        // Logical fixed table bytes, excluding Vec object overhead.
        self.ways.len() * std::mem::size_of::<MatchWay>() + self.victims.len()
    }

    fn report(&self) -> String {
        format!(
            "matchmem={}B activations={} predictions={} correct={} mismatch={} acc={:.4} maxlen={}",
            self.memory_bytes(),
            self.stat_activations,
            self.stat_predictions,
            self.stat_correct,
            self.stat_mismatch,
            if self.stat_predictions != 0 {
                self.stat_correct as f64 / self.stat_predictions as f64
            } else {
                0.0
            },
            self.stat_max_len,
        )
    }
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
    match_model: Option<MatchCopyExpert>,
    short_match_model: Option<MatchCopyExpert>,
    mid_match_model: Option<MatchCopyExpert>,
    align4: Option<PositionBitExpert>,
    align16: Option<PositionBitExpert>,
    pos4: Option<PositionBitExpert>,
    pos16: Option<PositionBitExpert>,
    pos2_4: Option<Pos2BitExpert>,
    pos2_16: Option<Pos2BitExpert>,
    // Causal byte history exists only when the match substrate is enabled.
    // It is needed by both encoder and decoder and contains bytes before the
    // current position only; no future input bytes are visible to prepare().
    history: Vec<u8>,
    prev_byte: u8,
    prev2_byte: u8,
}

impl DirectFixedPointByteMixer {
    pub fn new() -> Self {
        Self::with_zoo32(false)
    }

    pub fn with_zoo32(zoo32: bool) -> Self {
        Self::with_options(zoo32, false)
    }

    pub fn with_options(zoo32: bool, external_required: bool) -> Self {
        Self::with_feature_options(zoo32, external_required, FixedFeatureOptions::legacy())
    }

    pub fn with_feature_options(
        zoo32: bool,
        external_required: bool,
        features: FixedFeatureOptions,
    ) -> Self {
        let mut logit_mixer = PaqLogitMixer::new(128);
        // New experts start at zero weight.  Because paq training depends on
        // the input rather than the old weight, useful evidence can grow these
        // weights quickly, while a harmful expert begins exactly neutral instead
        // of taxing the vulnerable cold-start region.  When a feature is off its
        // input is always zero, so these assignments are invisible in legacy
        // bitstreams.
        logit_mixer.set_initial_input_weight(MATCH_COPY, 0);
        logit_mixer.set_initial_input_weight(ALIGN4, 0);
        logit_mixer.set_initial_input_weight(ALIGN16, 0);
        logit_mixer.set_initial_input_weight(MATCH_REP, 0);
        logit_mixer.set_initial_input_weight(MATCH_ALIGN, 0);
        logit_mixer.set_initial_input_weight(MATCH_FAR, 0);
        logit_mixer.set_initial_input_weight(POS4, 0);
        logit_mixer.set_initial_input_weight(POS16, 0);
        logit_mixer.set_initial_input_weight(MATCH_SHORT, 0);
        logit_mixer.set_initial_input_weight(POS2_4, 0);
        logit_mixer.set_initial_input_weight(POS2_16, 0);
        logit_mixer.set_initial_input_weight(MATCH_MID, 0);
        Self {
            byte_mixer: ByteMixer::with_zoo32(zoo32),
            logit_mixer,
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
            match_model: features
                .match_model
                .then(|| MatchCopyExpert::new(MATCH_ORDER)),
            short_match_model: features
                .match_model
                .then(|| MatchCopyExpert::new(SHORT_MATCH_ORDER)),
            mid_match_model: features
                .match_model
                .then(|| MatchCopyExpert::new(MID_MATCH_ORDER)),
            align4: features.align4.then(|| PositionBitExpert::new(2)),
            align16: features.align16.then(|| PositionBitExpert::new(4)),
            pos4: features.align4.then(|| PositionBitExpert::phase_only(2)),
            pos16: features.align16.then(|| PositionBitExpert::phase_only(4)),
            pos2_4: features.align4.then(|| Pos2BitExpert::new(2)),
            pos2_16: features.align16.then(|| Pos2BitExpert::new(4)),
            history: Vec::new(),
            prev_byte: 0,
            prev2_byte: 0,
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

        // Dynamic bit-tree experts are represented by a coherent product of
        // binary conditional probabilities along the coded prefix.  At the
        // byte root their parent mass is one.  At each child node the upper-half
        // mass is parent*P(bit=1); the generic reveal update then leaves
        // parent*P(bit=0) or parent*P(bit=1) on the selected path.  Only ratios
        // enter quantization, so this is exactly the desired binary expert
        // input without materializing 256 byte probabilities.  Sleeping
        // experts use p=1/2 for mass bookkeeping but are forced to an exactly
        // zero mixer input in bit_prob().
        let root = lo == 0 && hi == 256;
        if let Some(mm) = self.match_model.as_ref() {
            if root {
                out[MATCH_COPY] = 1.0;
                out[MATCH_REP] = 1.0;
                out[MATCH_ALIGN] = 1.0;
                out[MATCH_FAR] = 1.0;
            } else {
                let p1 = mm.bit_p1(self.bitpos, self.partial_byte).unwrap_or(0.5);
                out[MATCH_COPY] = self.parent[MATCH_COPY] * p1;
                out[MATCH_REP] = self.parent[MATCH_REP] * p1;
                out[MATCH_ALIGN] = self.parent[MATCH_ALIGN] * p1;
                out[MATCH_FAR] = self.parent[MATCH_FAR] * p1;
            }
        }
        if let Some(mm) = self.short_match_model.as_ref() {
            if root {
                out[MATCH_SHORT] = 1.0;
            } else {
                let p1 = mm.bit_p1(self.bitpos, self.partial_byte).unwrap_or(0.5);
                out[MATCH_SHORT] = self.parent[MATCH_SHORT] * p1;
            }
        }
        if let Some(mm) = self.mid_match_model.as_ref() {
            if root {
                out[MATCH_MID] = 1.0;
            } else {
                let p1 = mm.bit_p1(self.bitpos, self.partial_byte).unwrap_or(0.5);
                out[MATCH_MID] = self.parent[MATCH_MID] * p1;
            }
        }
        if let Some(align) = self.align4.as_ref() {
            if root {
                out[ALIGN4] = 1.0;
            } else {
                let p1 = align
                    .bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.bitpos,
                        self.partial_byte,
                    )
                    .unwrap_or(0.5);
                out[ALIGN4] = self.parent[ALIGN4] * p1;
            }
        }
        if let Some(align) = self.align16.as_ref() {
            if root {
                out[ALIGN16] = 1.0;
            } else {
                let p1 = align
                    .bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.bitpos,
                        self.partial_byte,
                    )
                    .unwrap_or(0.5);
                out[ALIGN16] = self.parent[ALIGN16] * p1;
            }
        }
        if let Some(posexp) = self.pos4.as_ref() {
            if root {
                out[POS4] = 1.0;
            } else {
                let p1 = posexp
                    .bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.bitpos,
                        self.partial_byte,
                    )
                    .unwrap_or(0.5);
                out[POS4] = self.parent[POS4] * p1;
            }
        }
        if let Some(posexp) = self.pos16.as_ref() {
            if root {
                out[POS16] = 1.0;
            } else {
                let p1 = posexp
                    .bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.bitpos,
                        self.partial_byte,
                    )
                    .unwrap_or(0.5);
                out[POS16] = self.parent[POS16] * p1;
            }
        }
        for (expert, slot) in [
            (self.pos2_4.as_ref(), POS2_4),
            (self.pos2_16.as_ref(), POS2_16),
        ] {
            if let Some(p2) = expert {
                if root {
                    out[slot] = 1.0;
                } else {
                    let p1 = p2
                        .bit_p1(
                            self.byte_mixer.position(),
                            self.prev_byte,
                            self.prev2_byte,
                            self.bitpos,
                            self.partial_byte,
                        )
                        .unwrap_or(0.5);
                    out[slot] = self.parent[slot] * p1;
                }
            }
        }
        out
    }

    fn prepare_byte(&mut self) {
        if self.external_required && self.external.is_none() {
            panic!("external-expert mixer requires set_external before every byte");
        }
        self.byte_mixer.prepare_keys_only();
        if let Some(mm) = self.match_model.as_mut() {
            // contexts().4 is the exact trailing eight bytes.  prepare_keys_only
            // has already established the same causal context ordering as the
            // memory-diet experts; the match table probe itself does not mutate.
            let key = self.byte_mixer.contexts().4;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if let Some(mm) = self.short_match_model.as_mut() {
            let key = self.byte_mixer.contexts().3;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if let Some(mm) = self.mid_match_model.as_mut() {
            // contexts().2 is the trailing six-byte key.
            let key = self.byte_mixer.contexts().2;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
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
        // Force sleeping dynamic experts to exact zero.  Their mass tree still
        // uses one half at unobserved nodes, preserving coherent probabilities
        // if a more specific descendant wakes later in the same byte; the zero
        // input itself neither affects the mixed logit nor trains its weight.
        if let Some(mm) = self.match_model.as_ref() {
            let asleep = mm.bit_p1(self.bitpos, self.partial_byte).is_none();
            if asleep {
                inputs[MATCH_COPY] = 0;
            }
            if asleep || !mm.rep_evidence() {
                inputs[MATCH_REP] = 0;
            }
            if asleep || !mm.align_evidence() {
                inputs[MATCH_ALIGN] = 0;
            }
            if asleep || !mm.far_evidence() {
                inputs[MATCH_FAR] = 0;
            }
        }
        if let Some(mm) = self.short_match_model.as_ref() {
            if mm.bit_p1(self.bitpos, self.partial_byte).is_none() {
                inputs[MATCH_SHORT] = 0;
            }
        }
        if let Some(mm) = self.mid_match_model.as_ref() {
            if mm.bit_p1(self.bitpos, self.partial_byte).is_none() {
                inputs[MATCH_MID] = 0;
            }
        }
        if let Some(align) = self.align4.as_ref() {
            if align
                .bit_p1(
                    self.byte_mixer.position(),
                    self.prev_byte,
                    self.bitpos,
                    self.partial_byte,
                )
                .is_none()
            {
                inputs[ALIGN4] = 0;
            }
        }
        if let Some(align) = self.align16.as_ref() {
            if align
                .bit_p1(
                    self.byte_mixer.position(),
                    self.prev_byte,
                    self.bitpos,
                    self.partial_byte,
                )
                .is_none()
            {
                inputs[ALIGN16] = 0;
            }
        }
        if let Some(posexp) = self.pos4.as_ref() {
            if posexp
                .bit_p1(
                    self.byte_mixer.position(),
                    self.prev_byte,
                    self.bitpos,
                    self.partial_byte,
                )
                .is_none()
            {
                inputs[POS4] = 0;
            }
        }
        if let Some(posexp) = self.pos16.as_ref() {
            if posexp
                .bit_p1(
                    self.byte_mixer.position(),
                    self.prev_byte,
                    self.bitpos,
                    self.partial_byte,
                )
                .is_none()
            {
                inputs[POS16] = 0;
            }
        }
        for (expert, slot) in [
            (self.pos2_4.as_ref(), POS2_4),
            (self.pos2_16.as_ref(), POS2_16),
        ] {
            if let Some(p2) = expert {
                if p2
                    .bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.prev2_byte,
                        self.bitpos,
                        self.partial_byte,
                    )
                    .is_none()
                {
                    inputs[slot] = 0;
                }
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

        // Bit-level positional statistics are updated immediately after the
        // bit is revealed, before the partial-byte prefix advances.  Encoder
        // and decoder replay exactly this ordering.
        let pos_before = self.byte_mixer.position();
        let prev_byte = self.prev_byte;
        if let Some(align) = self.align4.as_mut() {
            align.observe(pos_before, prev_byte, self.bitpos, self.partial_byte, bit);
        }
        if let Some(align) = self.align16.as_mut() {
            align.observe(pos_before, prev_byte, self.bitpos, self.partial_byte, bit);
        }
        if let Some(posexp) = self.pos4.as_mut() {
            posexp.observe(pos_before, prev_byte, self.bitpos, self.partial_byte, bit);
        }
        if let Some(posexp) = self.pos16.as_mut() {
            posexp.observe(pos_before, prev_byte, self.bitpos, self.partial_byte, bit);
        }
        let prev2_before = self.prev2_byte;
        if let Some(p2) = self.pos2_4.as_mut() {
            p2.observe(
                pos_before,
                prev_byte,
                prev2_before,
                self.bitpos,
                self.partial_byte,
                bit,
            );
        }
        if let Some(p2) = self.pos2_16.as_mut() {
            p2.observe(
                pos_before,
                prev_byte,
                prev2_before,
                self.bitpos,
                self.partial_byte,
                bit,
            );
        }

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
            if let Some(mm) = self.match_model.as_mut() {
                mm.update(byte, pos_before);
            }
            if let Some(mm) = self.short_match_model.as_mut() {
                mm.update(byte, pos_before);
            }
            if let Some(mm) = self.mid_match_model.as_mut() {
                mm.update(byte, pos_before);
            }
            if self.match_model.is_some() {
                self.history.push(byte);
            }
            self.prev2_byte = self.prev_byte;
            self.prev_byte = byte;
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

    /// Logical table-memory report forwarded from the memory-diet state, with
    /// diagnostic counters for the experimental binary-domain experts.  The
    /// report is stderr-side metadata only and is not represented in the stream.
    pub fn memory_report(&self) -> String {
        let mut out = self.byte_mixer.memory_report();
        if let Some(mm) = self.match_model.as_ref() {
            out.push_str(" ");
            out.push_str(&mm.report());
        }
        if let Some(mm) = self.short_match_model.as_ref() {
            out.push_str(" short");
            out.push_str(&mm.report());
        }
        if let Some(mm) = self.mid_match_model.as_ref() {
            out.push_str(" mid");
            out.push_str(&mm.report());
        }
        let a4 = self
            .align4
            .as_ref()
            .map_or(0, PositionBitExpert::memory_bytes);
        let a16 = self
            .align16
            .as_ref()
            .map_or(0, PositionBitExpert::memory_bytes);
        let p4 = self
            .pos4
            .as_ref()
            .map_or(0, PositionBitExpert::memory_bytes);
        let p16 = self
            .pos16
            .as_ref()
            .map_or(0, PositionBitExpert::memory_bytes);
        let q4 = self.pos2_4.as_ref().map_or(0, Pos2BitExpert::memory_bytes);
        let q16 = self.pos2_16.as_ref().map_or(0, Pos2BitExpert::memory_bytes);
        if a4 + a16 + p4 + p16 + q4 + q16 != 0 {
            out.push_str(&format!(" alignmem={}B", a4 + a16 + p4 + p16 + q4 + q16));
        }
        out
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
    adaptive_encode_fixed_direct_with_report_feature_options(
        data,
        zoo32,
        FixedFeatureOptions::legacy(),
    )
}

pub fn adaptive_encode_fixed_direct_with_report_feature_options(
    data: &[u8],
    zoo32: bool,
    features: FixedFeatureOptions,
) -> (Vec<u8>, String) {
    let mut model = DirectFixedPointByteMixer::with_feature_options(zoo32, false, features);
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
    adaptive_decode_fixed_direct_with_feature_options(
        encoded,
        num_bytes,
        zoo32,
        FixedFeatureOptions::legacy(),
    )
}

pub fn adaptive_decode_fixed_direct_with_feature_options(
    encoded: &[u8],
    num_bytes: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
) -> Vec<u8> {
    let mut model = DirectFixedPointByteMixer::with_feature_options(zoo32, false, features);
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
