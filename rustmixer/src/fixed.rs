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
use crate::crown2_experts::{
    Crown2Lexical, DoubleIndirectExpert, WordIndirectExpert, WordIndirectKey, WordMatchExpert,
    WordMatchKey,
};
use crate::diet_experts::{mix64, pow2_count_weight, ExactMatchExpert, SparseCountTable};
use crate::diet_mixer::{DietProfile, Mixer as ByteMixer};
use crate::ppmd_expert::PpmdExpert;
use crate::text_experts::{sleeping_byte_mass, TextByteExperts, TEXT_DEFAULT};

/// Fixed slots in the unified paq input vector.  A zero input is neutral in
/// the logit dot product and does not train (paq's training delta for t=0 is
/// zero), so optional sleeping experts are represented exactly by leaving
/// their input zero.  Slots 0..=21 retain the p25 assignments exactly; the
/// text experts are appended at 22..=28 rather than overlaid on the p25
/// slots.  Slot 29 is the grand-v3 PPMD escape-cascade input.  Crown2's
/// default indirect additions occupy slots 32..=37, its optional word-match
/// inputs use slots 30, 31, and 38 (slot 29 collided with PPMD in the
/// experimental branch and is remapped here), and slot 39 remains reserved.
///
/// The vector is widened from 32 to 40 inputs for this composition.  This is
/// bit-invisible for every pre-crown2 stream: the mixer layout is indexed by
/// input position, weight initialization is uniform, zero inputs contribute
/// exactly zero to the pairwise logit accumulation, and paq's input-driven
/// training delta is exactly zero for a zero input, so encode/decode replay
/// is unchanged whenever the new slots are disabled.
pub const MIXER_INPUTS: usize = 40;
const BIT_CONTEXTS: usize = 8;
const TOTAL_SHIFT: u32 = 12;
const TOTAL: u32 = 1 << TOTAL_SHIFT;

// Canonical expert slots.  The first eight are the memory-diet expert set in
// construction order.  SPARSE32QS is optional/sleeping; EXTERNAL is the neural
// hybrid hook.  Keeping these at fixed positions prevents optional experts
// from changing the pairwise rounding positions of the base experts.  When
// FLAG_PPMD is active, slots SPARSE4/SPARSE8/SPARSE16 are intentionally zero:
// the escape cascade subsumes those fixed-alpha count inputs while reusing the
// same shared tables.  They remain live in legacy/no-ppmd streams.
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

// Unified text/structure slots.  p26 originally placed these at 9..=14 and
// 16, colliding with the independently developed p25 match/alignment slots.
// The grand format appends them in this compact block instead.  This is a
// deliberate format-design break from the experimental p26 layout, while the
// expert state machines and count arithmetic are unchanged.
pub const WORD_CUR: usize = 22;
pub const WORD_PREV: usize = 23;
pub const WORD_BIGRAM: usize = 24;
pub const WORD_CURPREV: usize = 25;
pub const TEXT_NEST: usize = 26;
pub const TEXT_TAG: usize = 27;
pub const TEXT_INDIRECT16: usize = 28;
/// PPMD-style high-order escape-cascade byte-distribution expert.  This slot
/// was reserved-zero in grand-v2, so placing the cascade here avoids every
/// p25/p26/live external-slot collision while preserving the 32-input mixer.
pub const PPMD: usize = 29;

// Crown2 slots: cmix word-match copy continuation, additional double-indirect
// configurations, and sparse-word indirect bit-history experts.  Each family
// is exactly zero unless its extended feature bit is enabled.  The indirect
// slots retain the experimental crown2 positions.  Word-match current-word is
// remapped from the experimental slot 29 (now PPMD) to slot 38; the other two
// word-match inputs remain in formerly reserved slots 30/31.
pub const WMATCH_CUR: usize = 38;
pub const WMATCH_CURPREV: usize = 30;
pub const WMATCH_BIGRAM: usize = 31;
pub const DBLIND_A: usize = 32;
pub const DBLIND_B: usize = 33;
pub const WORDIND_CUR: usize = 34;
pub const WORDIND_PREV: usize = 35;
pub const WORDIND_BIGRAM: usize = 36;
pub const DBLIND_C: usize = 37;

/// Crown2 extended feature bits, stored in the version-3 header's extended
/// feature byte (header byte 8).  These are independent composable families.
pub const CROWN2_WORDMATCH: u8 = 1;
pub const CROWN2_DBLIND: u8 = 2;
pub const CROWN2_WORDIND: u8 = 4;
pub const CROWN2_MIXER2L: u8 = 8;
/// Experimental third double-indirect configuration {2,8,1,8} in slot 37.
pub const CROWN2_DBLIND3: u8 = 16;
/// Experimental large-table (2^18-entry) wordmatch variant.  Requires
/// CROWN2_WORDMATCH; changes the wordmatch model and therefore the stream.
pub const CROWN2_WMATCHBIG: u8 = 32;
pub const CROWN2_ALL: u8 = CROWN2_WORDMATCH | CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L;
pub const CROWN2_KNOWN: u8 =
    CROWN2_ALL | CROWN2_DBLIND3 | CROWN2_WMATCHBIG;

/// Optional model features in the unified fixeddirect bitstreams.
///
/// `legacy()` is the exact final-merge fixeddirect model.  The standalone
/// grand-v2 codec normally uses `grand()`; the neural fixed-hybrid ABI
/// continues to use the legacy feature set unless its caller explicitly
/// requests otherwise, so the pre-integration hybrid bitstream is unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedFeatureOptions {
    pub match_model: bool,
    pub align4: bool,
    pub align16: bool,
    pub sse: bool,
    pub text_mask: u8,
    /// Confidence margin in 12-bit probability units.  Zero disables sparse
    /// count-update skipping; 64 and 128 are the two validated margins.
    pub conf_skip_margin: u16,
    /// PPMD-style high-order escape-cascade mixer input at slot 29.
    pub ppmd: bool,
    /// Crown2 extended feature bits.  Nonzero selects the version-3 extended header.
    pub crown2: u8,
    /// p33-diet2 table geometry.  In grand-v4 this is version-3 extended-feature
    /// bit 0x40, NOT the colliding experimental feature-word bit 14 used by p33.
    pub diet2: bool,
    /// Coarse memory-diet context profile used by the legacy numeric level ladder.
    pub diet_profile: DietProfile,
    /// Copy orders: bit 0=order4, bit1=order6, bit2=order8.
    pub match_orders: u8,
    pub match_backward_cap: usize,
    pub match_ways: usize,
    /// SSE variant: zero canonical three-lane, nonzero light speed-tier variants.
    pub sse_variant: u8,
}

impl FixedFeatureOptions {
    pub const fn legacy() -> Self {
        Self {
            match_model: false,
            align4: false,
            align16: false,
            sse: false,
            text_mask: 0,
            conf_skip_margin: 0,
            ppmd: false,
            crown2: 0,
            diet2: false,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
        }
    }

    pub const fn match_aligned() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: false,
            text_mask: 0,
            conf_skip_margin: 0,
            ppmd: false,
            crown2: 0,
            diet2: false,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
        }
    }

    /// Exact canonical grand-v2 composition (pre-PPMD).  Numeric levels 8/9
    /// inherit this for bitstream compatibility with p32-levels.
    pub const fn grand_v2() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: true,
            text_mask: TEXT_DEFAULT,
            conf_skip_margin: 64,
            ppmd: false,
            crown2: 0,
            diet2: false,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
        }
    }

    /// Exact canonical grand-v3 composition: grand-v2 plus PPMD.
    pub const fn grand() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: true,
            text_mask: TEXT_DEFAULT,
            conf_skip_margin: 64,
            ppmd: true,
            crown2: 0,
            diet2: false,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
        }
    }

    /// Intermediate integration composition: grand-v3 plus validated crown2.
    pub const fn crown2full() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: true,
            text_mask: TEXT_DEFAULT,
            conf_skip_margin: 64,
            ppmd: true,
            crown2: CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L | CROWN2_DBLIND3,
            diet2: false,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
        }
    }

    /// Canonical grand-v4 composition: grand-v3 plus validated crown2 families
    /// and p33-diet2 memory geometry.
    pub const fn grand_diet2() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: true,
            text_mask: TEXT_DEFAULT,
            conf_skip_margin: 64,
            ppmd: true,
            crown2: CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L | CROWN2_DBLIND3,
            diet2: true,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
        }
    }

    pub const fn any(self) -> bool {
        self.match_model
            || self.align4
            || self.align16
            || self.sse
            || self.text_mask != 0
            || self.conf_skip_margin != 0
            || self.ppmd
            || self.crown2 != 0
            || self.diet2
            || !matches!(self.diet_profile, DietProfile::Full)
            || self.match_orders != 7
            || self.match_backward_cap != MATCH_BACKWARD_CAP
            || self.match_ways != MATCH_WAYS
            || self.sse_variant != 0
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

/// Generic small paq8l-style integer logistic mixer with runtime input and
/// context counts.  The arithmetic is exactly the paq8l/pipr pairwise integer
/// recurrence: identical pair accumulation order, identical squash table, and
/// identical input-driven training delta.  `rate` is the integer error
/// multiplier replacing the base mixer's hardwired 7.  This type backs the
/// crown2 multi-layer mixer experiment; the base layer-0 mixer remains the
/// original `PaqLogitMixer` so the mixer2l-disabled path is untouched.
pub struct BitMixer {
    weights: Vec<i16>,
    n_inputs: usize,
    n_contexts: usize,
    rate: i32,
    tx: Vec<i16>,
    cxt: usize,
    pr: i32,
    active: bool,
}

impl BitMixer {
    pub fn new(n_inputs: usize, n_contexts: usize, initial_weight: i16, rate: i32) -> Self {
        assert!(n_inputs > 0 && n_contexts > 0);
        assert!(rate > 0 && rate < 64);
        Self {
            weights: vec![initial_weight; n_contexts * n_inputs],
            n_inputs,
            n_contexts,
            rate,
            tx: vec![0; n_inputs],
            cxt: 0,
            pr: 2048,
            active: false,
        }
    }

    /// Set one input's initial weight in every context.  Only meaningful
    /// before the first prediction, exactly like the base mixer's helper.
    pub fn set_initial_input_weight(&mut self, input: usize, weight: i16) {
        assert!(input < self.n_inputs);
        for cxt in 0..self.n_contexts {
            self.weights[cxt * self.n_inputs + input] = weight;
        }
    }

    pub fn predict(&mut self, inputs: &[i16], cxt: usize) -> i32 {
        assert_eq!(inputs.len(), self.n_inputs);
        assert!(cxt < self.n_contexts);
        self.tx.copy_from_slice(inputs);
        let base = cxt * self.n_inputs;
        let mut sum = 0i32;
        let mut i = 0usize;
        while i < self.n_inputs {
            let t0 = self.tx[i] as i32;
            let w0 = self.weights[base + i] as i32;
            let (t1, w1) = if i + 1 < self.n_inputs {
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
        let err = (((y as i32) << 12) - self.pr) * self.rate;
        let base = self.cxt * self.n_inputs;
        for i in 0..self.n_inputs {
            let wt = self.weights[base + i] as i32 + train_delta(self.tx[i] as i32, err);
            self.weights[base + i] = wt.clamp(-32768, 32767) as i16;
        }
        self.active = false;
    }

    #[inline]
    pub fn prob(&self) -> i32 {
        self.pr
    }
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

    /// Most recent raw mixer probability on the 12-bit scale.  This is the
    /// pre-SSE probability and is part of the replayed causal state.
    #[inline]
    pub fn prob(&self) -> i32 {
        self.pr
    }

    #[cfg(test)]
    pub fn weights(&self) -> &[i16] {
        &self.weights
    }
}

/// Count-dependent secondary bit-probability estimator in the style of the
/// paq8/cmix StateMap32 APM.  Each context row contains `nodes` interpolation
/// centers in integer stretched-probability space.  The high 22 bits of each
/// packed u32 are the probability state and the low 10 bits are a capped count;
/// the count automatically reduces the learning rate as evidence accumulates.
///
/// All arithmetic here is deterministic integer arithmetic.  The only causal
/// inputs are the pre-calibration mixer probability and the bit-tree node
/// (bit position plus prior MSB prefix); the revealed bit is applied after the
/// coding decision, so decoder replay is exact.
const fn make_apm_dt() -> [u32; 1024] {
    let mut out = [0u32; 1024];
    let mut i = 0usize;
    while i < 1024 {
        out[i] = 16384u32 / (i as u32 + i as u32 + 3);
        i += 1;
    }
    out
}

static APM_DT: [u32; 1024] = make_apm_dt();

struct BitApm {
    table: Vec<u32>,
    nodes: usize,
    limit: u32,
    last: usize,
    active: bool,
}

impl BitApm {
    fn new(contexts: usize, nodes: usize, limit: u32) -> Self {
        assert!(contexts > 0 && nodes >= 4 && nodes <= 128);
        assert!(limit > 0 && limit < 1024);
        let mut table = vec![0u32; contexts * nodes];
        for c in 0..contexts {
            for j in 0..nodes {
                // Nodes are the centers of equal stretched-probability bins:
                // x_j = -2048 + (j+1/2)*4096/nodes, computed with the same
                // integer order as the cmix/paq8 24-point construction.
                let x = (((j * 2 + 1) * 4096) / (2 * nodes)) as i32 - 2048;
                table[c * nodes + j] = ((squash(x) as u32) << 20) + 6;
            }
        }
        Self {
            table,
            nodes,
            limit,
            last: 0,
            active: false,
        }
    }

    /// Predict using an already stretched 12-bit probability.  `x` is in the
    /// same integer logit units as paq's stretch table (-2048..2047).
    #[inline]
    fn predict(&mut self, x: i32, cxt: usize) -> i32 {
        let scaled = (x + 2048) * (self.nodes as i32 - 1);
        let wt = (scaled & 4095) as u32;
        let slot = (scaled >> 12) as usize;
        debug_assert!(slot + 1 < self.nodes);
        let base = cxt * self.nodes + slot;
        let a = (self.table[base] >> 13) as u64;
        let b = (self.table[base + 1] >> 13) as u64;
        let out = ((a * (4096 - wt) as u64 + b * wt as u64) >> 19) as i32;
        // cmix updates only the nearest of the two interpolated centers.
        self.last = base + ((wt >> 11) as usize);
        self.active = true;
        out
    }

    #[inline]
    fn update(&mut self, y: u8) {
        if !self.active {
            return;
        }
        let idx = self.last;
        let mut p0 = self.table[idx];
        let n = p0 & 1023;
        let pr = p0 >> 10;
        if n < self.limit {
            p0 = p0.wrapping_add(1);
        } else {
            p0 = (p0 & 0xfffffc00) | self.limit;
        }
        let target = (y as u32) << 22;
        // dt[n] = 16384/(2n+3).  In this packed representation that makes the
        // effective probability update asymptotically proportional to
        // 1/(n+1.5), while retaining a small nonzero adaptation rate at the cap.
        let dt = APM_DT[n as usize];
        let diff = (target.wrapping_sub(pr) as i32) >> 3;
        let delta = (diff as u32).wrapping_mul(dt);
        p0 = p0.wrapping_add(delta & 0xfffffc00);
        self.table[idx] = p0;
        self.active = false;
    }
}

/// Multi-resolution bit-tree SSE/APM postprocessor.  Coarse and fine
/// confidence quantizations adapt independently and are averaged in linear
/// probability space.  Using several resolutions reduces stochastic adaptation
/// noise while retaining the long-memory count cap that is valuable at 10 MiB.
struct BitSse {
    apms: Vec<BitApm>,
    weights: Vec<i32>,
    weight_sum: i32,
    input_parts16: i32,
}

impl BitSse {
    /// Construct the canonical or a lighter speed-tier calibrator.
    ///
    /// Variant 0 is the canonical p21 configuration: 18/20/24 logit-bin APMs,
    /// count cap 1023, weights 1/2/1, and a 1/16 safety blend of the direct
    /// mixer probability.  Variants 1 and 2 retain the same count dynamics and
    /// safety blend but use fewer resolution lanes.  Variant 3 is the single
    /// 20-bin lane without the direct-input safety blend.
    fn with_variant(variant: u8) -> Self {
        let (config, input_parts16): (&[(usize, u32, i32)], i32) = match variant {
            0 => (&[(18, 1023, 1), (20, 1023, 2), (24, 1023, 1)], 1),
            1 => (&[(20, 1023, 1)], 1),
            2 => (&[(18, 1023, 1), (20, 1023, 1)], 1),
            3 => (&[(20, 1023, 1)], 0),
            _ => panic!("unsupported SSE variant"),
        };
        let apms: Vec<BitApm> = config
            .iter()
            .map(|&(nodes, limit, _)| BitApm::new(256, nodes, limit))
            .collect();
        let weights: Vec<i32> = config.iter().map(|&(_, _, weight)| weight).collect();
        let weight_sum = weights.iter().sum();
        Self {
            apms,
            weights,
            weight_sum,
            input_parts16,
        }
    }

    #[inline]
    fn predict(&mut self, pr: i32, node: usize, stretch: &[i16; 4096]) -> i32 {
        // The arithmetic coder ultimately uses 1..4094.  Clamping before the
        // APM makes the offline/probed and online bitstreams identical and
        // avoids spending adaptation budget on the two uncodable endpoints.
        let pin = pr.clamp(1, 4094);
        let x = stretch[pin as usize] as i32;
        let mut acc = 0i32;
        for (apm, &weight) in self.apms.iter_mut().zip(self.weights.iter()) {
            acc += apm.predict(x, node) * weight;
        }
        let pavg = (acc + (self.weight_sum >> 1)) / self.weight_sum;
        (pavg * (16 - self.input_parts16) + pin * self.input_parts16 + 8) / 16
    }

    #[inline]
    fn update(&mut self, y: u8) {
        for apm in self.apms.iter_mut() {
            apm.update(y);
        }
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

/// Continuation masses for the eight high-child intervals on the path to one
/// already-known plaintext byte.  The encoder may use the byte it is about to
/// reveal as a scheduling hint: these are exactly the same interval masses
/// that the causal bit loop asks for, gathered in one pass instead of eight.
#[derive(Clone, Copy)]
struct SparsePathCounts {
    full: u32,
    high: [u32; 8],
}

impl SparsePathCounts {
    const fn zero() -> Self {
        Self {
            full: 0,
            high: [0; 8],
        }
    }
}

#[derive(Clone, Copy)]
struct Sparse32QSPathCounts {
    full: f64,
    high: [f64; 8],
}

impl Sparse32QSPathCounts {
    const fn zero() -> Self {
        Self {
            full: 0.0,
            high: [0.0; 8],
        }
    }
}

#[inline]
fn path_update_u8(high: &mut [u32; 8], byte: u8, target: u8, count: u32) {
    // At depth j the query interval is the high child under the first j bits
    // of target.  A continuation byte shares those j prefix bits exactly when
    // j <= lcp(byte,target).  It contributes only when its own jth bit is one.
    let lcp = (byte ^ target).leading_zeros() as usize;
    let last = lcp.min(7);
    for j in 0..=last {
        if (byte >> (7 - j)) & 1 != 0 {
            high[j] = high[j].wrapping_add(count);
        }
    }
}

fn sparse_count_path(table: &SparseCountTable, slot: isize, target: u8) -> SparsePathCounts {
    if slot < 0 {
        return SparsePathCounts::zero();
    }
    let slot = slot as usize;
    let mut out = SparsePathCounts::zero();
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        let count = c as u32;
        out.full = out.full.wrapping_add(count);
        path_update_u8(&mut out.high, b, target, count);
    }
    table.for_each_overflow(slot, |b, count| {
        out.full = out.full.wrapping_add(count);
        path_update_u8(&mut out.high, b, target, count);
    });
    out
}

fn sparse32qs_count_path(
    table: &SparseCountTable,
    slot: isize,
    target: u8,
) -> Sparse32QSPathCounts {
    if slot < 0 {
        return Sparse32QSPathCounts::zero();
    }
    let slot = slot as usize;
    let mut out = Sparse32QSPathCounts::zero();
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        let weight = pow2_count_weight(c as u32);
        out.full += weight;
        // Quantized evidence weights are powers of two and there are at most
        // 256 distinct byte entries.  Their sum is exact in f64, so gathering
        // by path depth cannot change any rounded result.
        let lcp = (b ^ target).leading_zeros() as usize;
        let last = lcp.min(7);
        for j in 0..=last {
            if (b >> (7 - j)) & 1 != 0 {
                out.high[j] += weight;
            }
        }
    }
    table.for_each_overflow(slot, |b, count| {
        let weight = pow2_count_weight(count);
        out.full += weight;
        let lcp = (b ^ target).leading_zeros() as usize;
        let last = lcp.min(7);
        for j in 0..=last {
            if (b >> (7 - j)) & 1 != 0 {
                out.high[j] += weight;
            }
        }
    });
    out
}

#[derive(Clone, Copy)]
enum PathRange {
    Full,
    HighChild(usize),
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
///
/// The p33-diet2 variant saturates at 15 instead and packs the two counts as
/// nibbles of one byte.  Measured in the full composition the faster saturation
/// slightly *improves* the ratio — the same bounded-memory effect as p9 —
/// while the packing halves table memory.  Both arithmetic and layout are part
/// of the format, so the variants are distinct types selected by feature bit.
enum PosCountStore {
    // Legacy grand-v2: parallel u8 lanes, count saturation at 31.
    Lanes { n0: Vec<u8>, n1: Vec<u8> },
    // p33-diet2: one byte per bit context; low nibble n0, high nibble n1,
    // count saturation at 15 so each count exactly fits its nibble.
    Packed(Vec<u8>),
}

struct PositionBitExpert {
    shift: u32,
    use_prev: bool,
    prev_states: usize,
    counts: PosCountStore,
}

impl PositionBitExpert {
    const TREE_NODES: usize = 255;
    const COUNT_MAX: u8 = 31;
    const COUNT_MAX_DIET2: u8 = 15;

    fn with_prev(shift: u32, use_prev: bool) -> Self {
        Self::with_prev_diet(shift, use_prev, false)
    }

    fn diet2(shift: u32, use_prev: bool) -> Self {
        Self::with_prev_diet(shift, use_prev, true)
    }

    fn with_prev_diet(shift: u32, use_prev: bool, diet2: bool) -> Self {
        assert!(matches!(shift, 2 | 4));
        let phases = 1usize << shift;
        let prev_states = if use_prev { 257 } else { 1 };
        let len = phases * prev_states * Self::TREE_NODES;
        let counts = if diet2 {
            PosCountStore::Packed(vec![0; len])
        } else {
            PosCountStore::Lanes {
                n0: vec![0; len],
                n1: vec![0; len],
            }
        };
        Self {
            shift,
            use_prev,
            prev_states,
            counts,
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

    #[inline]
    fn counts_at(&self, idx: usize) -> (u32, u32) {
        match &self.counts {
            PosCountStore::Lanes { n0, n1 } => (n0[idx] as u32, n1[idx] as u32),
            PosCountStore::Packed(v) => {
                let x = v[idx] as u32;
                (x & 15, x >> 4)
            }
        }
    }

    /// Return the expert's conditional P(next bit=1), or None when this exact
    /// bit context has never been observed.  None means a sleeping exactly-zero
    /// mixer input; the mass bookkeeping still uses the neutral probability
    /// one half so later, more specific nodes can wake up coherently.
    #[inline]
    fn bit_p1(&self, pos: usize, prev_byte: u8, bitpos: usize, partial: u8) -> Option<f64> {
        let idx = self.index(pos, prev_byte, bitpos, partial);
        let (z, o) = self.counts_at(idx);
        if z + o == 0 {
            None
        } else {
            Some((o as f64 + 0.5) / (z as f64 + o as f64 + 1.0))
        }
    }

    #[inline]
    fn observe(&mut self, pos: usize, prev_byte: u8, bitpos: usize, partial: u8, bit: u8) {
        let idx = self.index(pos, prev_byte, bitpos, partial);
        match &mut self.counts {
            PosCountStore::Lanes { n0, n1 } => {
                if n0[idx] == Self::COUNT_MAX || n1[idx] == Self::COUNT_MAX {
                    n0[idx] >>= 1;
                    n1[idx] >>= 1;
                }
                if bit == 1 {
                    n1[idx] = n1[idx].wrapping_add(1);
                } else {
                    n0[idx] = n0[idx].wrapping_add(1);
                }
            }
            PosCountStore::Packed(v) => {
                let x = v[idx];
                let mut z = (x & 15) as u8;
                let mut o = (x >> 4) as u8;
                if z == Self::COUNT_MAX_DIET2 || o == Self::COUNT_MAX_DIET2 {
                    z >>= 1;
                    o >>= 1;
                }
                if bit == 1 {
                    o = o.wrapping_add(1);
                } else {
                    z = z.wrapping_add(1);
                }
                v[idx] = (o << 4) | z;
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        match &self.counts {
            PosCountStore::Lanes { n0, n1 } => n0.len() + n1.len(),
            PosCountStore::Packed(v) => v.len(),
        }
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
// Legacy grand-v2 substrate geometry.  p33-diet2 halves the associativity and
// the bucket count: in the full composition the measured cost on the Lean
// first MiB is a handful of bytes (see DIET2_RESULTS.md), because the mixer's
// other long-range experts cover most collision damage.
const MATCH_BUCKETS: usize = 1 << 16;
const MATCH_WAYS: usize = 4;
const DIET2_MATCH_BUCKETS_LOG2: usize = 15;
const DIET2_MATCH_WAYS: usize = 4;
const MATCH_CHAIN: usize = 4;
const MATCH_BACKWARD_CAP: usize = 64;

#[derive(Clone)]
struct MatchWay {
    key: u64,
    // Causal byte positions.  Thirty-two bits exactly represent every stream
    // position below 4 GiB — far beyond this codec's practical throughput —
    // and encoder/decoder replay the same width on both sides, so the width
    // reduction is invisible in the bitstream.
    positions: [u32; MATCH_CHAIN],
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
    backward_cap: usize,
    ways: Vec<MatchWay>,
    victims: Vec<u8>,
    nways: usize,
    bucket_mask: usize,
    len_victim: bool,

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
        Self::with_geometry(
            order,
            MATCH_BUCKETS.trailing_zeros() as usize,
            MATCH_WAYS,
            false,
            MATCH_BACKWARD_CAP,
        )
    }

    fn diet2(order: usize) -> Self {
        Self::with_geometry(
            order,
            DIET2_MATCH_BUCKETS_LOG2,
            DIET2_MATCH_WAYS,
            true,
            MATCH_BACKWARD_CAP,
        )
    }

    fn with_level_options(order: usize, backward_cap: usize, ways: usize) -> Self {
        Self::with_geometry(
            order,
            MATCH_BUCKETS.trailing_zeros() as usize,
            ways,
            false,
            backward_cap,
        )
    }

    fn with_geometry(
        order: usize,
        buckets_log2: usize,
        nways: usize,
        len_victim: bool,
        backward_cap: usize,
    ) -> Self {
        assert!(matches!(
            order,
            SHORT_MATCH_ORDER | MID_MATCH_ORDER | MATCH_ORDER
        ));
        assert!(matches!(nways, 1 | 2 | 4));
        assert!(backward_cap <= MATCH_BACKWARD_CAP);
        let buckets = 1usize << buckets_log2;
        Self {
            order,
            backward_cap,
            ways: vec![MatchWay::empty(); buckets * nways],
            victims: vec![0; buckets],
            nways,
            bucket_mask: buckets - 1,
            len_victim,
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
    fn bucket_index(&self, key: u64) -> usize {
        (mix64(key) as usize) & self.bucket_mask
    }

    fn find_way(&self, key: u64) -> Option<usize> {
        let base = self.bucket_index(key) * self.nways;
        for w in 0..self.nways {
            let idx = base + w;
            let way = &self.ways[idx];
            if way.occupied && way.key == key {
                return Some(idx);
            }
        }
        None
    }

    fn insert(&mut self, key: u64, pos: usize) {
        let bucket = self.bucket_index(key);
        let base = bucket * self.nways;
        let mut empty = None;
        for w in 0..self.nways {
            let idx = base + w;
            if self.ways[idx].occupied && self.ways[idx].key == key {
                let way = &mut self.ways[idx];
                let pos32 = pos as u32;
                if way.len == 0 || way.positions[(way.len - 1) as usize] != pos32 {
                    if (way.len as usize) < MATCH_CHAIN {
                        way.positions[way.len as usize] = pos32;
                        way.len += 1;
                    } else {
                        way.positions.copy_within(1..MATCH_CHAIN, 0);
                        way.positions[MATCH_CHAIN - 1] = pos32;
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
        } else if self.len_victim {
            // p33-diet2 eviction: keep the ways that have proven reuse.  The
            // primary key is the confirmation-chain length (a frequency
            // proxy); ties are broken by the oldest last-seen position (a
            // recency proxy).  Round-robin eviction discarded a four-deep
            // hot way as readily as a stale single-hit way, which is what
            // made the halved substrate regress on the ten-MiB validation
            // input; this policy recovered five thousand bytes there at zero
            // memory cost.  The scan order is fixed, so encoder and decoder
            // pick the same victim deterministically.
            let start = self.victims[bucket] as usize;
            let mut best = start;
            let w0 = &self.ways[base + start];
            let mut bestlen = w0.len;
            let mut bestpos = w0.positions[(w0.len - 1) as usize];
            for w in 1..self.nways {
                let cand = (start + w) & (self.nways - 1);
                let cw = &self.ways[base + cand];
                let cpos = cw.positions[(cw.len - 1) as usize];
                if cw.len < bestlen || (cw.len == bestlen && cpos < bestpos) {
                    best = cand;
                    bestlen = cw.len;
                    bestpos = cpos;
                }
            }
            self.victims[bucket] = ((best + 1) & (self.nways - 1)) as u8;
            base + best
        } else {
            let victim = self.victims[bucket] as usize;
            self.victims[bucket] = ((victim + 1) & (self.nways - 1)) as u8;
            base + victim
        };
        let way = &mut self.ways[idx];
        way.key = key;
        way.positions = [0; MATCH_CHAIN];
        way.positions[0] = pos as u32;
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
            let lim = self.backward_cap.min(cand).min(current_start);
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

/// Mirror the base mixer's initial weight pattern into a crown2 companion
/// mixer: paq's uniform 128 for the memory-diet inputs and exactly zero for
/// every optional expert input, so companion mixtures begin with the same
/// cold-start geometry as the base mixer.
fn init_crown2_companion_weights(m: &mut BitMixer) {
    for input in [
        MATCH_COPY, ALIGN4, ALIGN16, MATCH_REP, MATCH_ALIGN, MATCH_FAR, POS4, POS16,
        MATCH_SHORT, POS2_4, POS2_16, MATCH_MID, WORD_CUR, WORD_PREV, WORD_BIGRAM,
        WORD_CURPREV, TEXT_NEST, TEXT_TAG, TEXT_INDIRECT16, PPMD, WMATCH_CUR,
        WMATCH_CURPREV, WMATCH_BIGRAM, DBLIND_A, DBLIND_B, WORDIND_CUR, WORDIND_PREV,
        WORDIND_BIGRAM, DBLIND_C,
    ] {
        m.set_initial_input_weight(input, 0);
    }
}

#[inline]
fn match_substrate(order: usize, diet2: bool) -> MatchCopyExpert {
    if diet2 {
        MatchCopyExpert::diet2(order)
    } else {
        MatchCopyExpert::new(order)
    }
}

#[inline]
fn position_bit_expert(shift: u32, use_prev: bool, diet2: bool) -> PositionBitExpert {
    if diet2 {
        PositionBitExpert::diet2(shift, use_prev)
    } else {
        PositionBitExpert::with_prev(shift, use_prev)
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
    ppmd: Option<PpmdExpert>,
    match_model: Option<MatchCopyExpert>,
    short_match_model: Option<MatchCopyExpert>,
    mid_match_model: Option<MatchCopyExpert>,
    align4: Option<PositionBitExpert>,
    align16: Option<PositionBitExpert>,
    pos4: Option<PositionBitExpert>,
    pos16: Option<PositionBitExpert>,
    pos2_4: Option<Pos2BitExpert>,
    pos2_16: Option<Pos2BitExpert>,
    text: Option<TextByteExperts>,
    bit_sse: Option<BitSse>,
    crown2_lex: Option<Crown2Lexical>,
    wmatch_cur: Option<WordMatchExpert>,
    wmatch_curprev: Option<WordMatchExpert>,
    wmatch_bigram: Option<WordMatchExpert>,
    dblind_a: Option<DoubleIndirectExpert>,
    dblind_b: Option<DoubleIndirectExpert>,
    dblind_c: Option<DoubleIndirectExpert>,
    wordind_cur: Option<WordIndirectExpert>,
    wordind_prev: Option<WordIndirectExpert>,
    wordind_bigram: Option<WordIndirectExpert>,
    // crown2 item-4 multi-layer contextual mixer.  When enabled, the output
    // probability is produced by a second-layer mixer over the stretched
    // outputs of three layer-0 mixtures of the same expert inputs: the base
    // mixer (rate 7), a slow reference mixture (rate 2), and a
    // copy-regime-conditional mixture (rate 7, sixteen weight-vector
    // contexts).  This is the bounded integer analogue of cmix's multi-layer
    // contextual mixing stack.
    l0_slow: Option<BitMixer>,
    l0_copy: Option<BitMixer>,
    l1: Option<BitMixer>,
    conf_skip_margin: u16,
    byte_confident: bool,
    path_valid: bool,
    path3: SparsePathCounts,
    path4: SparsePathCounts,
    path8: SparsePathCounts,
    path16: SparsePathCounts,
    path32qs: Sparse32QSPathCounts,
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
        logit_mixer.set_initial_input_weight(WORD_CUR, 0);
        logit_mixer.set_initial_input_weight(WORD_PREV, 0);
        logit_mixer.set_initial_input_weight(WORD_BIGRAM, 0);
        logit_mixer.set_initial_input_weight(WORD_CURPREV, 0);
        logit_mixer.set_initial_input_weight(TEXT_NEST, 0);
        logit_mixer.set_initial_input_weight(TEXT_TAG, 0);
        logit_mixer.set_initial_input_weight(TEXT_INDIRECT16, 0);
        logit_mixer.set_initial_input_weight(PPMD, 0);
        logit_mixer.set_initial_input_weight(WMATCH_CUR, 0);
        logit_mixer.set_initial_input_weight(WMATCH_CURPREV, 0);
        logit_mixer.set_initial_input_weight(WMATCH_BIGRAM, 0);
        logit_mixer.set_initial_input_weight(DBLIND_A, 0);
        logit_mixer.set_initial_input_weight(DBLIND_B, 0);
        logit_mixer.set_initial_input_weight(WORDIND_CUR, 0);
        logit_mixer.set_initial_input_weight(WORDIND_PREV, 0);
        logit_mixer.set_initial_input_weight(WORDIND_BIGRAM, 0);
        logit_mixer.set_initial_input_weight(DBLIND_C, 0);
        let crown2 = features.crown2;
        let crown2_lex = (crown2 & (CROWN2_WORDMATCH | CROWN2_WORDIND) != 0)
            .then(Crown2Lexical::new);
        Self {
            byte_mixer: ByteMixer::with_profile_geometry(
                zoo32,
                features.diet_profile,
                features.diet2,
            ),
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
            ppmd: features.ppmd.then(PpmdExpert::new),
            match_model: (features.match_model && features.match_orders & 4 != 0).then(|| {
                if features.diet2 {
                    match_substrate(MATCH_ORDER, true)
                } else {
                    MatchCopyExpert::with_level_options(
                        MATCH_ORDER,
                        features.match_backward_cap,
                        features.match_ways,
                    )
                }
            }),
            short_match_model: (features.match_model && features.match_orders & 1 != 0).then(|| {
                if features.diet2 {
                    match_substrate(SHORT_MATCH_ORDER, true)
                } else {
                    MatchCopyExpert::with_level_options(
                        SHORT_MATCH_ORDER,
                        features.match_backward_cap,
                        features.match_ways,
                    )
                }
            }),
            mid_match_model: (features.match_model && features.match_orders & 2 != 0).then(|| {
                if features.diet2 {
                    match_substrate(MID_MATCH_ORDER, true)
                } else {
                    MatchCopyExpert::with_level_options(
                        MID_MATCH_ORDER,
                        features.match_backward_cap,
                        features.match_ways,
                    )
                }
            }),
            align4: features
                .align4
                .then(|| position_bit_expert(2, true, features.diet2)),
            align16: features
                .align16
                .then(|| position_bit_expert(4, true, features.diet2)),
            pos4: features
                .align4
                .then(|| position_bit_expert(2, false, features.diet2)),
            pos16: features
                .align16
                .then(|| position_bit_expert(4, false, features.diet2)),
            pos2_4: (features.align4 && !features.diet2).then(|| Pos2BitExpert::new(2)),
            pos2_16: (features.align16 && !features.diet2).then(|| Pos2BitExpert::new(4)),
            text: (features.text_mask != 0)
                .then(|| TextByteExperts::with_diet(features.text_mask, features.diet2)),
            bit_sse: if features.sse {
                Some(BitSse::with_variant(features.sse_variant))
            } else {
                None
            },
            wmatch_cur: (crown2 & CROWN2_WORDMATCH != 0).then(|| {
                if crown2 & CROWN2_WMATCHBIG != 0 {
                    WordMatchExpert::with_buckets(WordMatchKey::Cur, 1 << 18)
                } else {
                    WordMatchExpert::new(WordMatchKey::Cur)
                }
            }),
            wmatch_curprev: (crown2 & CROWN2_WORDMATCH != 0).then(|| {
                if crown2 & CROWN2_WMATCHBIG != 0 {
                    WordMatchExpert::with_buckets(WordMatchKey::CurPrev, 1 << 18)
                } else {
                    WordMatchExpert::new(WordMatchKey::CurPrev)
                }
            }),
            wmatch_bigram: (crown2 & CROWN2_WORDMATCH != 0).then(|| {
                if crown2 & CROWN2_WMATCHBIG != 0 {
                    WordMatchExpert::with_buckets(WordMatchKey::Bigram, 1 << 18)
                } else {
                    WordMatchExpert::new(WordMatchKey::Bigram)
                }
            }),
            // cmix double-indirect representatives beyond p26's {2,8,2,8}:
            // {1,8,1,8} is the shortest exact configuration and {1,8,3,8}
            // the deepest order-1 continuation fingerprint in cmix's list.
            dblind_a: (crown2 & CROWN2_DBLIND != 0)
                .then(|| DoubleIndirectExpert::new(1, 8, 1, 8, 1 << 16)),
            dblind_b: (crown2 & CROWN2_DBLIND != 0)
                .then(|| DoubleIndirectExpert::new(1, 8, 3, 8, 1 << 16)),
            dblind_c: (crown2 & CROWN2_DBLIND3 != 0)
                .then(|| DoubleIndirectExpert::new(2, 8, 1, 8, 1 << 16)),
            wordind_cur: (crown2 & CROWN2_WORDIND != 0)
                .then(|| WordIndirectExpert::new(WordIndirectKey::Cur, 1 << 16)),
            wordind_prev: (crown2 & CROWN2_WORDIND != 0)
                .then(|| WordIndirectExpert::new(WordIndirectKey::Prev, 1 << 16)),
            wordind_bigram: (crown2 & CROWN2_WORDIND != 0)
                .then(|| WordIndirectExpert::new(WordIndirectKey::PrevBigram, 1 << 16)),
            crown2_lex,
            l0_slow: (crown2 & CROWN2_MIXER2L != 0).then(|| {
                let mut m = BitMixer::new(MIXER_INPUTS, BIT_CONTEXTS, 128, 2);
                init_crown2_companion_weights(&mut m);
                m
            }),
            l0_copy: (crown2 & CROWN2_MIXER2L != 0).then(|| {
                let mut m = BitMixer::new(MIXER_INPUTS, 2 * BIT_CONTEXTS, 128, 7);
                init_crown2_companion_weights(&mut m);
                m
            }),
            l1: (crown2 & CROWN2_MIXER2L != 0).then(|| BitMixer::new(3, BIT_CONTEXTS, 128, 7)),
            conf_skip_margin: features.conf_skip_margin,
            byte_confident: true,
            path_valid: false,
            path3: SparsePathCounts::zero(),
            path4: SparsePathCounts::zero(),
            path8: SparsePathCounts::zero(),
            path16: SparsePathCounts::zero(),
            path32qs: Sparse32QSPathCounts::zero(),
            history: Vec::new(),
            prev_byte: 0,
            prev2_byte: 0,
        }
    }

    /// Compute the memory-diet byte experts' masses in byte-value interval [lo,hi).
    /// Unused optional mixer inputs remain exactly zero.  `path` is present
    /// only in the encoder, where the plaintext byte legally selects which
    /// aligned high-child interval will be needed next; it never selects a
    /// different numerical model.
    fn masses_in_range_impl(
        &self,
        lo: usize,
        hi: usize,
        path: Option<PathRange>,
    ) -> [f64; MIXER_INPUTS] {
        let bm = &self.byte_mixer;
        let bo = &bm.backoff;
        let diet = bm.diet_profile();
        let len = (hi - lo) as f64;
        // In ppmd streams the escape cascade already blends the shared
        // order-4/8/16 count evidence with zero-frequency escape estimation.
        // Their old fixed-alpha direct mixer inputs are therefore suppressed
        // as a format-level subordination rule; the tables themselves remain
        // live for backoff, exact-match, and cascade state.
        let ppmd_active = self.ppmd.is_some();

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
            let c3 = match path {
                Some(PathRange::Full) => self.path3.full,
                Some(PathRange::HighChild(depth)) => self.path3.high[depth],
                None => sparse_count_range(&bo.table3, bo.slot3, lo, hi),
            };
            backoff_mass += bo.mlecoef[3] * c3 as f64;
        }
        // Backoff order-4 and sparse order-4 probe exactly the same key in the
        // same table.  Evaluate the interval count once and reuse the identical
        // integer for both coefficients.
        let c4 = match path {
            Some(PathRange::Full) => self.path4.full,
            Some(PathRange::HighChild(depth)) => self.path4.high[depth],
            None => sparse_count_range(&bm.table4, bo.slot4, lo, hi),
        };
        if bo.mlecoef[4] != 0.0 {
            backoff_mass += bo.mlecoef[4] * c4 as f64;
        }

        let mut out = [0.0f64; MIXER_INPUTS];
        if diet.use_table4() {
            out[EXACT4] = exact_mass(&bm.exact4, backoff_mass, lo, hi);
        }
        if diet.use_table8() {
            out[EXACT8] = exact_mass(&bm.exact8, backoff_mass, lo, hi);
        }
        if diet.use_table16() {
            out[EXACT16] = exact_mass(&bm.exact16, backoff_mass, lo, hi);
        }

        out[SPARSE2] = bm.sparse2.base_coeff * backoff_mass;
        if bm.sparse2.slot >= 0 {
            out[SPARSE2] += c2 as f64 / bm.sparse2.den;
        }
        if !ppmd_active && diet.use_table4() {
            out[SPARSE4] = bm.sparse4.base_coeff * backoff_mass;
            if bm.sparse4.slot >= 0 {
                debug_assert_eq!(bm.sparse4.slot, bo.slot4);
                out[SPARSE4] += c4 as f64 / bm.sparse4.den;
            }
        }
        if !ppmd_active && diet.use_table8() {
            out[SPARSE8] = bm.sparse8.base_coeff * backoff_mass;
            if bm.sparse8.slot >= 0 {
                let c8 = match path {
                    Some(PathRange::Full) => self.path8.full,
                    Some(PathRange::HighChild(depth)) => self.path8.high[depth],
                    None => sparse_count_range(&bm.table8, bm.sparse8.slot, lo, hi),
                };
                out[SPARSE8] += c8 as f64 / bm.sparse8.den;
            }
        }
        if !ppmd_active && diet.use_table16() {
            out[SPARSE16] = bm.sparse16.base_coeff * backoff_mass;
            if bm.sparse16.slot >= 0 {
                let c16 = match path {
                    Some(PathRange::Full) => self.path16.full,
                    Some(PathRange::HighChild(depth)) => self.path16.high[depth],
                    None => sparse_count_range(&bm.table16, bm.sparse16.slot, lo, hi),
                };
                out[SPARSE16] += c16 as f64 / bm.sparse16.den;
            }
        }
        if bm.zoo32 && bm.sparse32qs.participating {
            if let Some(table32) = bm.table32.as_ref() {
                out[SPARSE32QS] = bm.sparse32qs.base_coeff * backoff_mass;
                let q32 = match path {
                    Some(PathRange::Full) => self.path32qs.full,
                    Some(PathRange::HighChild(depth)) => self.path32qs.high[depth],
                    None => sparse32qs_count_range(table32, bm.sparse32qs.slot, lo, hi),
                };
                out[SPARSE32QS] += q32 / bm.sparse32qs.den;
            }
        }
        out[BACKOFF] = backoff_mass;
        if let Some(ppmd) = self.ppmd.as_ref() {
            // The cascade distribution is strictly positive and normalized.
            // Interval mass is the ascending-order partial sum, identical on
            // the encoder-hinted and decoder paths.
            let dist = ppmd.dist();
            let mut s = 0.0f64;
            for &x in &dist[lo..hi] {
                s += x;
            }
            out[PPMD] = s;
        }
        if let Some(text) = self.text.as_ref() {
            out[WORD_CUR] = sleeping_byte_mass(&text.cur, &text.table_cur, backoff_mass, lo, hi);
            out[WORD_PREV] = sleeping_byte_mass(&text.prev, &text.table_prev, backoff_mass, lo, hi);
            out[WORD_BIGRAM] =
                sleeping_byte_mass(&text.bigram, &text.table_bigram, backoff_mass, lo, hi);
            out[WORD_CURPREV] =
                sleeping_byte_mass(&text.curprev, &text.table_curprev, backoff_mass, lo, hi);
            out[TEXT_NEST] = sleeping_byte_mass(&text.nest, &text.table_nest, backoff_mass, lo, hi);
            out[TEXT_TAG] = sleeping_byte_mass(&text.tag, &text.table_tag, backoff_mass, lo, hi);
        }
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
        // Crown2 word-match copy experts use the same coherent binary
        // parent-product representation as the byte-order copy experts.  The
        // double-indirect and sparse-word indirect experts are per-bit binary
        // experts and bypass the interval-mass path exactly like the p26
        // indirect expert.
        for (expert, slot) in [
            (self.wmatch_cur.as_ref(), WMATCH_CUR),
            (self.wmatch_curprev.as_ref(), WMATCH_CURPREV),
            (self.wmatch_bigram.as_ref(), WMATCH_BIGRAM),
        ] {
            if let Some(wm) = expert {
                if root {
                    out[slot] = 1.0;
                } else {
                    let p1 = wm.bit_p1(self.bitpos).unwrap_or(0.5);
                    out[slot] = self.parent[slot] * p1;
                }
            }
        }
        out
    }

    #[inline]
    fn masses_in_range(&self, lo: usize, hi: usize) -> [f64; MIXER_INPUTS] {
        self.masses_in_range_impl(lo, hi, None)
    }

    #[inline]
    fn masses_in_encode_path(&self, lo: usize, hi: usize, range: PathRange) -> [f64; MIXER_INPUTS] {
        debug_assert!(self.path_valid);
        self.masses_in_range_impl(lo, hi, Some(range))
    }

    /// Byte-boundary preparation for the crown2 context experts.  Keys are
    /// computed from the causal lexical state, which at this point describes
    /// only bytes before the current position.  The same sequence runs in
    /// encoder and decoder.
    fn prepare_crown2(&mut self) {
        if self.crown2_lex.is_none() && self.dblind_a.is_none() {
            return;
        }
        let pos = self.byte_mixer.position();
        if let Some(lex) = self.crown2_lex {
            let key_cur = WordMatchExpert::context_key(WordMatchKey::Cur, &lex);
            let key_curprev = WordMatchExpert::context_key(WordMatchKey::CurPrev, &lex);
            let key_bigram = WordMatchExpert::context_key(WordMatchKey::Bigram, &lex);
            if let Some(wm) = self.wmatch_cur.as_mut() {
                wm.prepare(key_cur, pos, &self.history);
            }
            if let Some(wm) = self.wmatch_curprev.as_mut() {
                wm.prepare(key_curprev, pos, &self.history);
            }
            if let Some(wm) = self.wmatch_bigram.as_mut() {
                wm.prepare(key_bigram, pos, &self.history);
            }
        }
    }

    /// Encoder-only preparation.  The plaintext byte is already in hand in an
    /// encoder, so all eight high-child continuation masses on its bit path
    /// can be collected in one table pass.  This is purely an evaluation-order
    /// cache: decode and the unhinted streaming path still ask for the same
    /// masses one bit at a time, and the parent/one recurrence is unchanged.
    fn prepare_byte_for_encode(&mut self, byte: u8) {
        if self.external_required && self.external.is_none() {
            panic!("external-expert mixer requires set_external before every byte");
        }
        self.byte_mixer.prepare_keys_only();
        if let Some(ppmd) = self.ppmd.as_mut() {
            ppmd.prepare_distribution(&mut self.byte_mixer);
        }
        {
            let bm = &self.byte_mixer;
            let bo = &bm.backoff;
            self.path3 = sparse_count_path(&bo.table3, bo.slot3, byte);
            self.path4 = sparse_count_path(&bm.table4, bo.slot4, byte);
            let ppmd_active = self.ppmd.is_some();
            self.path8 = if ppmd_active {
                SparsePathCounts::zero()
            } else {
                sparse_count_path(&bm.table8, bm.sparse8.slot, byte)
            };
            self.path16 = if ppmd_active {
                SparsePathCounts::zero()
            } else {
                sparse_count_path(&bm.table16, bm.sparse16.slot, byte)
            };
            self.path32qs = if bm.zoo32 && bm.sparse32qs.participating {
                bm.table32
                    .as_ref()
                    .map_or_else(Sparse32QSPathCounts::zero, |table32| {
                        sparse32qs_count_path(table32, bm.sparse32qs.slot, byte)
                    })
            } else {
                Sparse32QSPathCounts::zero()
            };
        }
        self.path_valid = true;
        if let Some(text) = self.text.as_mut() {
            text.prepare_byte();
        }
        if let Some(mm) = self.match_model.as_mut() {
            let key = self.byte_mixer.contexts().4;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if let Some(mm) = self.short_match_model.as_mut() {
            let key = self.byte_mixer.contexts().3;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if let Some(mm) = self.mid_match_model.as_mut() {
            let key = self.byte_mixer.contexts().2;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        self.prepare_crown2();
        self.parent = self.masses_in_encode_path(0, 256, PathRange::Full);
        self.lo = 0;
        self.size = 256;
        self.mid = 128;
        self.bitpos = 0;
        self.partial_byte = 0;
        self.byte_confident = true;
        self.byte_prepared = true;
    }

    fn prepare_byte(&mut self) {
        if self.external_required && self.external.is_none() {
            panic!("external-expert mixer requires set_external before every byte");
        }
        self.byte_mixer.prepare_keys_only();
        if let Some(ppmd) = self.ppmd.as_mut() {
            ppmd.prepare_distribution(&mut self.byte_mixer);
        }
        if let Some(text) = self.text.as_mut() {
            text.prepare_byte();
        }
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
        self.prepare_crown2();
        self.parent = self.masses_in_range(0, 256);
        self.lo = 0;
        self.size = 256;
        self.mid = 128;
        self.bitpos = 0;
        self.partial_byte = 0;
        self.byte_confident = true;
        self.byte_prepared = true;
    }

    /// Return P(next bit=1) as a 12-bit integer for the current bit position.
    /// When `encode_byte` is present the caller is the batch encoder and the
    /// byte is only a scheduling hint for the precomputed exact path scans.
    fn bit_prob_impl(&mut self, encode_byte: Option<u8>) -> i32 {
        if !self.byte_prepared {
            if let Some(byte) = encode_byte {
                self.prepare_byte_for_encode(byte);
            } else {
                self.prepare_byte();
            }
        }
        if let Some(byte) = encode_byte {
            debug_assert_eq!(
                self.partial_byte,
                ((byte as u16) >> (8 - self.bitpos)) as u8
            );
        }
        let half = self.size >> 1;
        self.mid = self.lo + half;
        let hi = self.lo + self.size;
        self.one = if encode_byte.is_some() {
            self.masses_in_encode_path(self.mid, hi, PathRange::HighChild(self.bitpos))
        } else {
            self.masses_in_range(self.mid, hi)
        };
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
        // Crown2 word-match copy experts sleep exactly like the byte-order
        // copy experts: no continuation source means an exactly zero input.
        for (expert, slot) in [
            (self.wmatch_cur.as_ref(), WMATCH_CUR),
            (self.wmatch_curprev.as_ref(), WMATCH_CURPREV),
            (self.wmatch_bigram.as_ref(), WMATCH_BIGRAM),
        ] {
            if let Some(wm) = expert {
                if wm.bit_p1(self.bitpos).is_none() {
                    inputs[slot] = 0;
                }
            }
        }
        // The indirect text context is a true per-bit binary expert rather
        // than a byte-mass expert.  Its table emits an already quantized
        // conditional P(bit=1); bypass the interval-ratio path exactly as in
        // the p26 design, but keep the unified grand slot assignment.
        if let Some(text) = self.text.as_mut() {
            let bitctx = ((1usize << self.bitpos) | self.partial_byte as usize) as u8;
            if let Some(q) = text.indirect_input(bitctx) {
                inputs[TEXT_INDIRECT16] = self.stretch[q as usize];
            }
        }
        // Crown2 double-indirect and sparse-word indirect contexts are the
        // same kind of per-bit binary experts as the p26 indirect input.
        let bitctx8 = ((1usize << self.bitpos) | self.partial_byte as usize) as u8;
        if let Some(di) = self.dblind_a.as_mut() {
            if let Some(q) = di.input(bitctx8, 0x1D1BEC71000u64) {
                inputs[DBLIND_A] = self.stretch[q as usize];
            }
        }
        if let Some(di) = self.dblind_b.as_mut() {
            if let Some(q) = di.input(bitctx8, 0x1D1BEC72000u64) {
                inputs[DBLIND_B] = self.stretch[q as usize];
            }
        }
        if let Some(di) = self.dblind_c.as_mut() {
            if let Some(q) = di.input(bitctx8, 0x1D1BEC73000u64) {
                inputs[DBLIND_C] = self.stretch[q as usize];
            }
        }
        if let Some(lex) = self.crown2_lex {
            if let Some(wi) = self.wordind_cur.as_mut() {
                if let Some(q) = wi.input(&lex, bitctx8) {
                    inputs[WORDIND_CUR] = self.stretch[q as usize];
                }
            }
            if let Some(wi) = self.wordind_prev.as_mut() {
                if let Some(q) = wi.input(&lex, bitctx8) {
                    inputs[WORDIND_PREV] = self.stretch[q as usize];
                }
            }
            if let Some(wi) = self.wordind_bigram.as_mut() {
                if let Some(q) = wi.input(&lex, bitctx8) {
                    inputs[WORDIND_BIGRAM] = self.stretch[q as usize];
                }
            }
        }
        let pr = if self.l1.is_some() {
            // crown2 multi-layer mixing.  The base mixer predicts exactly as
            // in the single-layer format; two companion layer-0 mixtures see
            // the same inputs, and a second-layer mixer combines their
            // stretched output probabilities.  Every mixer trains greedily on
            // the revealed bit against its own output, mirroring cmix's
            // per-mixer logistic updates.  The base mixer's state and output
            // are not altered by the presence of the extra layers.
            let pr0 = self.logit_mixer.predict(&inputs, self.bitpos);
            let pr1 = self
                .l0_slow
                .as_mut()
                .expect("mixer2l companion")
                .predict(&inputs, self.bitpos);
            let copy_active = inputs[MATCH_COPY] != 0
                || inputs[MATCH_SHORT] != 0
                || inputs[MATCH_MID] != 0
                || inputs[WMATCH_CUR] != 0
                || inputs[WMATCH_CURPREV] != 0
                || inputs[WMATCH_BIGRAM] != 0;
            let copy_cxt = self.bitpos | ((copy_active as usize) << 3);
            let pr2 = self
                .l0_copy
                .as_mut()
                .expect("mixer2l companion")
                .predict(&inputs, copy_cxt);
            let lin = [
                self.stretch[pr0 as usize],
                self.stretch[pr1 as usize],
                self.stretch[pr2 as usize],
            ];
            self.l1
                .as_mut()
                .expect("mixer2l second layer")
                .predict(&lin, self.bitpos)
        } else {
            self.logit_mixer.predict(&inputs, self.bitpos)
        };
        if let Some(sse) = self.bit_sse.as_mut() {
            // The sentinel partial-byte form is exactly paq's c0: bit position
            // is implicit in its highest set bit and the low bits are the prior
            // MSB-first prefix at this byte-tree node.
            let node = (1usize << self.bitpos) | self.partial_byte as usize;
            sse.predict(pr, node, &self.stretch)
        } else {
            pr
        }
    }

    /// Return P(next bit=1) as a 12-bit integer for the current bit position.
    pub fn bit_prob(&mut self) -> i32 {
        self.bit_prob_impl(None)
    }

    /// Encoder-hinted version of `bit_prob`.  It is private to this module so
    /// mismatched byte hints cannot be supplied through the streaming ABI.
    #[inline]
    fn bit_prob_for_encode(&mut self, byte: u8) -> i32 {
        self.bit_prob_impl(Some(byte))
    }

    /// Reveal one bit, train the integer mixer, and update byte state after
    /// the eighth bit.  This is exactly the streaming operation available to
    /// both encoder and decoder.
    pub fn update_bit(&mut self, bit: u8) {
        assert!(bit <= 1);
        // Confidence-skip tracking uses the raw integer-mixer probability for
        // the bit just coded, before any weight update.  This deliberately
        // preserves the causal rule measured in p19 even when SSE is enabled;
        // the interaction is explicitly part of the grand-v2 format rather
        // than a post-hoc use of the calibrated probability.
        if self.conf_skip_margin != 0 {
            // The mixer2l composition uses the final pre-SSE layer-1
            // probability as "the raw integer-mixer probability"; the
            // single-layer composition keeps the grand-v2 base-mixer rule.
            let pr = if let Some(l1) = self.l1.as_ref() {
                l1.prob()
            } else {
                self.logit_mixer.prob()
            };
            let m = self.conf_skip_margin as i32;
            let confident_correct = if bit == 1 { pr >= 4096 - m } else { pr <= m };
            self.byte_confident &= confident_correct;
        }
        self.logit_mixer.update(bit);
        if let Some(m) = self.l0_slow.as_mut() {
            m.update(bit);
        }
        if let Some(m) = self.l0_copy.as_mut() {
            m.update(bit);
        }
        if let Some(m) = self.l1.as_mut() {
            m.update(bit);
        }
        if let Some(sse) = self.bit_sse.as_mut() {
            sse.update(bit);
        }
        if let Some(text) = self.text.as_mut() {
            text.update_indirect_bit(bit);
        }
        if let Some(wm) = self.wmatch_cur.as_mut() {
            wm.update_bit(bit);
        }
        if let Some(wm) = self.wmatch_curprev.as_mut() {
            wm.update_bit(bit);
        }
        if let Some(wm) = self.wmatch_bigram.as_mut() {
            wm.update_bit(bit);
        }
        if let Some(di) = self.dblind_a.as_mut() {
            di.update_bit(bit);
        }
        if let Some(di) = self.dblind_b.as_mut() {
            di.update_bit(bit);
        }
        if let Some(di) = self.dblind_c.as_mut() {
            di.update_bit(bit);
        }
        if let Some(wi) = self.wordind_cur.as_mut() {
            wi.update_bit(bit);
        }
        if let Some(wi) = self.wordind_prev.as_mut() {
            wi.update_bit(bit);
        }
        if let Some(wi) = self.wordind_bigram.as_mut() {
            wi.update_bit(bit);
        }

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
            if let Some(text) = self.text.as_mut() {
                text.update_byte(byte);
            }
            if let Some(ppmd) = self.ppmd.as_mut() {
                // Owned order-5/6/7 and rolling order-10/12 tables are updated
                // for every revealed byte.  Shared tables still obey the
                // confidence-skip rule below; both choices are causal and are
                // part of the grand-v3 bitstream definition.
                ppmd.update(byte);
            }
            let skip_sparse = self.conf_skip_margin != 0
                && self.byte_confident
                && self.byte_mixer.position() >= 8;
            if skip_sparse {
                self.byte_mixer.update_statistics_skip_sparse(byte);
            } else {
                self.byte_mixer.update_statistics(byte);
            }
            if let Some(mm) = self.match_model.as_mut() {
                mm.update(byte, pos_before);
            }
            if let Some(mm) = self.short_match_model.as_mut() {
                mm.update(byte, pos_before);
            }
            if let Some(mm) = self.mid_match_model.as_mut() {
                mm.update(byte, pos_before);
            }
            // Crown2 byte-boundary state advances after the byte is fully
            // revealed, in the same order on encoder and decoder: first the
            // continuation-position inserts keyed on this byte's prepare-time
            // contexts, then the double-indirect fingerprint state, then the
            // lexical state that the next byte's keys will derive from.
            if let Some(wm) = self.wmatch_cur.as_mut() {
                wm.update_byte(pos_before);
            }
            if let Some(wm) = self.wmatch_curprev.as_mut() {
                wm.update_byte(pos_before);
            }
            if let Some(wm) = self.wmatch_bigram.as_mut() {
                wm.update_byte(pos_before);
            }
            if let Some(di) = self.dblind_a.as_mut() {
                di.update_byte(byte);
            }
            if let Some(di) = self.dblind_b.as_mut() {
                di.update_byte(byte);
            }
            if let Some(di) = self.dblind_c.as_mut() {
                di.update_byte(byte);
            }
            if let Some(lex) = self.crown2_lex.as_mut() {
                lex.update_byte(byte);
            }
            if self.match_model.is_some()
                || self.short_match_model.is_some()
                || self.mid_match_model.is_some()
                || self.wmatch_cur.is_some()
            {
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
            self.path_valid = false;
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

    /// Diagnostic access to the integer logit-mixer weights of one bit
    /// position context.  This is not part of the bitstream definition.
    pub fn logit_weights(&self, cxt: usize) -> [i16; MIXER_INPUTS] {
        assert!(cxt < BIT_CONTEXTS);
        let mut out = [0i16; MIXER_INPUTS];
        let base = cxt * MIXER_INPUTS;
        out.copy_from_slice(&self.logit_mixer.weights[base..base + MIXER_INPUTS]);
        out
    }

    /// Logical table-memory report forwarded from the memory-diet state, with
    /// diagnostic counters for the experimental binary-domain experts.  The
    /// report is stderr-side metadata only and is not represented in the stream.
    pub fn memory_report(&self) -> String {
        let mut out = self.byte_mixer.memory_report();
        if let Some(ppmd) = self.ppmd.as_ref() {
            out.push_str(" ");
            out.push_str(&ppmd.memory_report());
        }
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
        if let Some(text) = self.text.as_ref() {
            out.push_str(" ");
            out.push_str(&text.memory_report());
        }
        if self.bit_sse.is_some() {
            out.push_str(" bitsse=63488B");
        }
        for wm in [
            self.wmatch_cur.as_ref(),
            self.wmatch_curprev.as_ref(),
            self.wmatch_bigram.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            out.push_str(" ");
            out.push_str(&wm.report());
        }
        let dblind_mem: usize = [
            self.dblind_a.as_ref(),
            self.dblind_b.as_ref(),
            self.dblind_c.as_ref(),
        ]
            .into_iter()
            .flatten()
            .map(DoubleIndirectExpert::memory_bytes)
            .sum();
        if dblind_mem != 0 {
            out.push_str(&format!(" dblindmem={}B", dblind_mem));
        }
        let wordind_mem: usize = [
            self.wordind_cur.as_ref(),
            self.wordind_prev.as_ref(),
            self.wordind_bigram.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(WordIndirectExpert::memory_bytes)
        .sum();
        if wordind_mem != 0 {
            out.push_str(&format!(" wordindmem={}B", wordind_mem));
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
    // The arithmetic payload is byte-oriented but produced bit-by-bit.  A
    // moderate up-front reserve avoids early vector reallocations without
    // changing the bitstream.
    let mut encoder = ArithmeticEncoder::with_capacity(TOTAL, data.len() / 8 + 64);
    for &byte in data {
        for bitpos in 0..8 {
            let bit = (byte >> (7 - bitpos)) & 1;
            let p1 = coding_p12(model.bit_prob_for_encode(byte));
            encoder.write_binary::<TOTAL_SHIFT>(p1, bit);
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
            let bit = decoder.read_binary::<TOTAL_SHIFT>(p1);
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

    #[test]
    fn crown2_ppmd_small_roundtrips() {
        let default_crown =
            CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L | CROWN2_DBLIND3;
        let all_crown = CROWN2_ALL | CROWN2_DBLIND3 | CROWN2_WMATCHBIG;
        for data in [
            &b""[..],
            &b"\0"[..],
            &b"A"[..],
            &b"hello world hello world hello world"[..],
            &[0, 1, 2, 3, 250, 251, 252, 253, 254, 255][..],
            &[7u8; 300][..],
        ] {
            for crown2 in [
                0,
                CROWN2_MIXER2L,
                CROWN2_DBLIND,
                CROWN2_DBLIND3,
                CROWN2_WORDIND,
                default_crown,
                all_crown,
            ] {
                for ppmd in [false, true] {
                    let mut features = FixedFeatureOptions::crown2full();
                    features.crown2 = crown2;
                    features.ppmd = ppmd;
                    let enc = adaptive_encode_fixed_direct_with_report_feature_options(
                        data, true, features,
                    )
                    .0;
                    let dec = adaptive_decode_fixed_direct_with_feature_options(
                        &enc,
                        data.len(),
                        true,
                        features,
                    );
                    assert_eq!(dec, data, "crown2 roundtrip crown2={crown2} ppmd={ppmd}");
                    let enc2 = adaptive_encode_fixed_direct_with_report_feature_options(
                        data, true, features,
                    )
                    .0;
                    assert_eq!(enc, enc2, "crown2 determinism crown2={crown2} ppmd={ppmd}");
                }
            }
        }
    }

    #[test]
    fn grand_ppmd_small_roundtrips() {
        for data in [
            &b""[..],
            &b"\0"[..],
            &b"A"[..],
            &b"hello world hello world hello world"[..],
            &[0, 1, 2, 3, 250, 251, 252, 253, 254, 255][..],
            &[7u8; 300][..],
        ] {
            for zoo32 in [false, true] {
                let features = FixedFeatureOptions::grand();
                let enc =
                    adaptive_encode_fixed_direct_with_report_feature_options(data, zoo32, features)
                        .0;
                let dec = adaptive_decode_fixed_direct_with_feature_options(
                    &enc,
                    data.len(),
                    zoo32,
                    features,
                );
                assert_eq!(dec, data, "grand ppmd roundtrip zoo32={zoo32}");
                let enc2 =
                    adaptive_encode_fixed_direct_with_report_feature_options(data, zoo32, features)
                        .0;
                assert_eq!(enc, enc2, "grand ppmd encode determinism zoo32={zoo32}");
            }
        }
    }

    #[test]
    fn grand_ppmd_longer_pseudo_random_roundtrip() {
        // Deterministic pseudo-random-ish bytes exercise collision and
        // overflow paths in the owned order-5/6/7 tables and hi lanes while
        // the full grand feature composition is active.
        let mut data = Vec::new();
        let mut state = 0x12345678u32;
        for i in 0..40_000u32 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((state >> 24) as u8 ^ (i % 31) as u8);
        }
        let features = FixedFeatureOptions::grand();
        let (enc, _report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&enc, data.len(), true, features);
        assert_eq!(dec, data);
    }
}
