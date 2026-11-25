//! Adaptive linear mixture of the exact-match, sparse n-gram, and backoff
//! experts.  The sequencing of floating-point operations deliberately mirrors
//! matcher.py; those operations define the bitstream, not merely an approximate
//! model.

use crate::coder::{ArithmeticDecoder, ArithmeticEncoder};
use crate::diet_experts::{
    roll_hash, BackoffNGramExpert, DenseOrder2Counts, ExactMatchExpert, Sparse32QSExpert,
    SparseCountTable, SparseNGramExpert, ROLL_POW16, ROLL_POW32,
};
use crate::quant::{pairwise_sum, Quantizer};
use crate::simd::{mul_scalar_assign, mul_scalar_inplace, pairwise_sum256};

pub const FREQ_TOTAL: u32 = 8192;
const ETA: f64 = 0.7;
const WEIGHT_FLOOR: f64 = 0.02;
const ZERO_ALPHA: f64 = 0.25;
const NEXPERTS: usize = 8;

// Expert indices in matcher.py construction order.
const EXACT4: usize = 0;
const EXACT8: usize = 1;
const EXACT16: usize = 2;
const SPARSE2: usize = 3;
const SPARSE4: usize = 4;
const SPARSE8: usize = 5;
const SPARSE16: usize = 6;
const BACKOFF: usize = 7;

// Memory-diet configuration.  Exact order-32 matching remains omitted: in
// the byte-mixture investigation it cost more table memory than its small win.
// The final direct fixed-point format instead retains the cheaper sleeping,
// power-of-two-quantized sparse32qs expert as an optional (default-on) input;
// its measured win is material at both 1 MiB and 10 MiB.  The remaining
// capacities are sized from measured distinct-context counts and use five-bit
// saturating count semantics (count_max=31, stored in u8 lanes here).
const COUNT_MAX_DIET: u8 = 31;
const SLOTS4: usize = 1 << 16;
const SLOTS8: usize = 1 << 18;
const SLOTS16: usize = 1 << 19;
// Optional sleeping sparse32qs uses the same order-32 table budget that the
// memory-diet pareto study used when testing order32 retention.
const SLOTS32: usize = 1 << 18;
const SLOTS_BACKOFF3: usize = 1 << 15;
const CAP4: usize = 2;
const CAP_BACKOFF3: usize = 2;

/// Corpus-independent printable-text weights, in arbitrary integer units.
/// They are a deliberately simple ASCII/unigram prior: space and lowercase
/// English letters dominate, newlines/digits/markup punctuation receive small
/// mass, uppercase letters are rarity-discounted forms of their lowercase
/// counterparts, and control/non-ASCII bytes receive zero.  No benchmark corpus
/// statistics are embedded here; the table is fixed source code and therefore
/// costs zero transmitted bytes because decoder initialization is identical.
fn generic_text_weights() -> [u32; 256] {
    let mut w = [0u32; 256];
    w[b' ' as usize] = 180;
    let lower: &[(u8, u32)] = &[
        (b'e', 102),
        (b't', 75),
        (b'a', 68),
        (b'o', 65),
        (b'i', 62),
        (b'n', 60),
        (b's', 55),
        (b'r', 55),
        (b'h', 45),
        (b'l', 40),
        (b'd', 35),
        (b'c', 30),
        (b'u', 25),
        (b'm', 23),
        (b'w', 20),
        (b'f', 20),
        (b'g', 18),
        (b'y', 17),
        (b'p', 17),
        (b'b', 13),
        (b'v', 9),
        (b'k', 7),
        (b'j', 2),
        (b'x', 2),
        (b'q', 2),
        (b'z', 2),
    ];
    for &(b, weight) in lower {
        w[b as usize] = weight;
        let upper = (b - b'a' + b'A') as usize;
        w[upper] = weight / 5 + 1;
    }
    w[b'\n' as usize] = 30;
    w[b'\t' as usize] = 3;
    for b in b'0'..=b'9' {
        w[b as usize] = 4;
    }
    for (b, weight) in [
        (b'.', 12),
        (b',', 10),
        (b'\'', 8),
        (b'-', 8),
        (b'"', 6),
        (b'(', 6),
        (b')', 6),
        (b':', 5),
        (b';', 5),
        (b'_', 5),
        (b'/', 5),
        (b'<', 5),
        (b'>', 5),
        (b'=', 4),
        (b'[', 3),
        (b']', 3),
        (b'+', 3),
        (b'?', 3),
        (b'!', 3),
        (b'{', 2),
        (b'}', 2),
        (b'*', 2),
        (b'#', 2),
        (b'%', 2),
        (b'&', 2),
        (b'@', 1),
        (b'|', 1),
        (b'\\', 1),
        (b'$', 1),
        (b'^', 1),
        (b'`', 1),
        (b'~', 1),
    ] {
        w[b as usize] = weight;
    }
    for b in 32..=126usize {
        if w[b] == 0 {
            w[b] = 1;
        }
    }
    w
}

/// Scale the fixed generic-text weights to an integer pseudocount mass.
fn scaled_generic_text_prior(strength: u32) -> ([u32; 256], u32) {
    assert!(matches!(strength, 16 | 64 | 256 | 1024));
    let weights = generic_text_weights();
    let weight_sum: u32 = weights.iter().sum();
    let mut counts = [0u32; 256];
    let mut total = 0u32;
    for b in 0..256 {
        let c = (weights[b] * strength + weight_sum / 2) / weight_sum;
        counts[b] = c;
        total += c;
    }
    (counts, total)
}

// p33-diet2 capacities, measured in the full grand composition on the Lean
// first MiB and validated on the first ten MiB (see DIET2_RESULTS.md).
const DIET2_SLOTS16: usize = 1 << 19;
const DIET2_SLOTS32: usize = 1 << 17;
const DIET2_KEY16_BITS: u8 = 32;
const DIET2_KEY32_BITS: u8 = 32;
const DIET2_DENSE2_ROWS: usize = 2048;
const LEGACY_DENSE2_ROWS: usize = 4096;

/// Coarse memory-diet context profiles used by speed-tiered fixeddirect
/// streams.  The profile itself is an internal substrate choice; curated
/// compression levels carry the self-describing metadata in the container
/// feature word.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DietProfile {
    Full = 0,
    Max8 = 1,
    Max4 = 2,
    Low2 = 3,
}

impl DietProfile {
    pub const fn use_table4(self) -> bool {
        !matches!(self, Self::Low2)
    }
    pub const fn use_table8(self) -> bool {
        matches!(self, Self::Full | Self::Max8)
    }
    pub const fn use_table16(self) -> bool {
        matches!(self, Self::Full)
    }
    pub const fn use_order32(self) -> bool {
        matches!(self, Self::Full)
    }
    pub const fn backoff_order(self) -> usize {
        if matches!(self, Self::Low2) {
            2
        } else {
            4
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Max8 => "max8",
            Self::Max4 => "max4",
            Self::Low2 => "low2",
        }
    }
}

/// Streaming byte mixer using the production memory-diet configuration.
///
/// `matcher.Mixer()` remains the configurable Python reference; construct it
/// with the profile documented in `tools/generate_testvectors.py` for a
/// bit-exact cross-language model.
pub struct Mixer {
    history: [u8; 32],
    pos: usize,
    c8: u64,
    h16: u64,
    h32: u64,

    pub(crate) dense2: DenseOrder2Counts,
    pub(crate) table4: SparseCountTable,
    pub(crate) table8: SparseCountTable,
    pub(crate) table16: SparseCountTable,
    pub(crate) table32: Option<SparseCountTable>,

    pub(crate) exact4: ExactMatchExpert,
    pub(crate) exact8: ExactMatchExpert,
    pub(crate) exact16: ExactMatchExpert,
    pub(crate) sparse2: SparseNGramExpert,
    pub(crate) sparse4: SparseNGramExpert,
    pub(crate) sparse8: SparseNGramExpert,
    pub(crate) sparse16: SparseNGramExpert,
    pub(crate) sparse32qs: Sparse32QSExpert,
    pub(crate) backoff: BackoffNGramExpert,
    pub(crate) zoo32: bool,
    pub(crate) diet_profile: DietProfile,

    log_weights: [f64; NEXPERTS],
    weights: [f64; NEXPERTS],
    loss: [f64; NEXPERTS],

    out: [f64; 256],
    scratch: [f64; 256],
    prior: [f64; 256],
    cond_prior: [f64; 256],
    pub(crate) zero_counts: [u32; 256],
    // counts+alpha is exact in f64 for every representable byte count here
    // (both operands are small exact binary values), so maintaining that sum
    // is bit-invisible and removes a conversion/addition pass per byte.
    zero_terms: [f64; 256],
    pub(crate) zero_total: u32,
    // Exact number of nonzero order-zero continuation bins, maintained at
    // the same causal update points as the counts.
    pub(crate) zero_distinct: u32,

    contexts_current: (u64, u64, u64, u64, u64, u64, u64),
    prepared: bool,
}

impl Mixer {
    pub fn new() -> Self {
        Self::with_zoo32(false)
    }

    pub fn with_zoo32(zoo32: bool) -> Self {
        Self::with_profile_geometry(zoo32, DietProfile::Full, false)
    }

    pub fn with_zoo32_diet(zoo32: bool, diet2: bool) -> Self {
        Self::with_profile_geometry(zoo32, DietProfile::Full, diet2)
    }

    pub fn with_diet_profile(zoo32: bool, diet_profile: DietProfile) -> Self {
        Self::with_profile_geometry(zoo32, diet_profile, false)
    }

    /// Combined level substrate profile and orthogonal diet2 geometry.  The
    /// canonical level ladder always passes diet2=false, preserving p32's
    /// exact legacy level bitstreams; grand-v4's ratio-first streams pass
    /// DietProfile::Full plus diet2=true.
    pub fn with_profile_geometry(zoo32: bool, diet_profile: DietProfile, diet2: bool) -> Self {
        let initial_weight = 1.0 / NEXPERTS as f64;
        let zoo32 = zoo32 && diet_profile.use_order32();
        let (slots16, slots32, key16_bits, key32_bits, dense2_rows) = if diet2 {
            (
                DIET2_SLOTS16,
                DIET2_SLOTS32,
                DIET2_KEY16_BITS,
                DIET2_KEY32_BITS,
                DIET2_DENSE2_ROWS,
            )
        } else {
            (SLOTS16, SLOTS32, 64, 64, LEGACY_DENSE2_ROWS)
        };
        Self {
            history: [0u8; 32],
            pos: 0,
            c8: 0,
            h16: 0,
            h32: 0,
            dense2: DenseOrder2Counts::with_options(COUNT_MAX_DIET, dense2_rows),
            table4: SparseCountTable::with_key_bits(SLOTS4, CAP4, true, 32, COUNT_MAX_DIET),
            table8: SparseCountTable::with_key_bits(SLOTS8, 1, true, 64, COUNT_MAX_DIET),
            table16: SparseCountTable::with_key_bits(slots16, 1, true, key16_bits, COUNT_MAX_DIET),
            table32: zoo32.then(|| {
                let mut table =
                    SparseCountTable::with_key_bits(slots32, 1, false, key32_bits, COUNT_MAX_DIET);
                table.enable_probe_acceleration();
                table
            }),
            exact4: ExactMatchExpert::new(4),
            exact8: ExactMatchExpert::new(8),
            exact16: ExactMatchExpert::new(16),
            sparse2: SparseNGramExpert::new(2),
            sparse4: SparseNGramExpert::new(4),
            sparse8: SparseNGramExpert::new(8),
            sparse16: SparseNGramExpert::new(16),
            sparse32qs: Sparse32QSExpert::new(),
            backoff: BackoffNGramExpert::with_options_max_order(
                SLOTS_BACKOFF3,
                CAP_BACKOFF3,
                COUNT_MAX_DIET,
                diet_profile.backoff_order(),
            ),
            zoo32,
            diet_profile,
            log_weights: [0.0; NEXPERTS],
            weights: [initial_weight; NEXPERTS],
            loss: [0.0; NEXPERTS],
            out: [0.0; 256],
            scratch: [0.0; 256],
            prior: [0.0; 256],
            cond_prior: [0.0; 256],
            zero_counts: [0; 256],
            zero_terms: [ZERO_ALPHA; 256],
            zero_total: 0,
            zero_distinct: 0,
            contexts_current: (0, 0, 0, 0, 0, 0, 0),
            prepared: false,
        }
    }

    /// Install the measured p48 generic-text unigram prior in the shared
    /// order-zero statistics.  This is deterministic initialization, not
    /// transmitted data and not corpus-derived training.  Note: p48 contained
    /// a dormant seed-decay helper that was never called by its head commit;
    /// this exactly preserves the measured head behavior rather than inventing
    /// an unmeasured decayed stream.  GRAND_V5.md documents that integration
    /// finding explicitly.
    pub fn install_zero_text_prior(&mut self, strength: u32) {
        let (counts, total) = scaled_generic_text_prior(strength);
        let mut distinct = 0u32;
        for b in 0..256 {
            self.zero_counts[b] = counts[b];
            self.zero_terms[b] = counts[b] as f64 + ZERO_ALPHA;
            if counts[b] != 0 {
                distinct += 1;
            }
        }
        self.zero_total = total;
        self.zero_distinct = distinct;
    }

    #[inline]
    fn bump_zero_order(&mut self, byte: u8, mass: u8) {
        if mass == 0 {
            return;
        }
        let idx = byte as usize;
        let mass32 = mass as u32;
        let before = self.zero_counts[idx];
        let after = before.wrapping_add(mass32);
        self.zero_counts[idx] = after;
        self.zero_terms[idx] += mass32 as f64;
        self.zero_total = self.zero_total.wrapping_add(mass32);
        if before == 0 && after != 0 {
            self.zero_distinct += 1;
        } else if before != 0 && after == 0 {
            self.zero_distinct -= 1;
        }
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn diet_profile(&self) -> DietProfile {
        self.diet_profile
    }

    /// Exact/fingerprint context keys for the next byte, in matcher.py order.
    #[inline]
    pub fn contexts(&self) -> (u64, u64, u64, u64, u64, u64, u64) {
        (
            self.c8 & 0xFF,
            self.c8 & 0xFFFF,
            self.c8 & 0xFFFFFF,
            self.c8 & 0xFFFFFFFF,
            self.c8,
            self.h16,
            self.h32,
        )
    }

    #[inline]
    fn compute_zero_prior(&mut self) {
        let inv = 1.0 / (self.zero_total as f64 + 256.0 * ZERO_ALPHA);
        // matcher.py first forms counts+alpha in one ufunc and then applies
        // the already-computed reciprocal in a second ufunc.  `zero_terms` is
        // exactly that first array because integer+0.25 is exact in f64 at all
        // counts reachable before u32 wrapping.
        mul_scalar_assign(&mut self.prior, &self.zero_terms, inv);
    }

    /// Prepare only context keys, hash probes, and expert coefficients.
    ///
    /// The fixed-point bitwise compressor consumes interval masses directly and
    /// never forms the legacy fp64 byte mixture.  This preparation sequence is
    /// the causal front half of `prob()` with all dense distribution arithmetic
    /// omitted.  Table probing order is unchanged.
    pub fn prepare_keys_only(&mut self) {
        let pos = self.pos;
        let contexts = self.contexts();
        self.contexts_current = contexts;
        self.backoff.prepare(
            (contexts.0, contexts.1, contexts.2, contexts.3),
            pos,
            &self.dense2,
            &mut self.table4,
        );
        if self.diet_profile.use_table4() {
            self.exact4
                .prepare(contexts.3, pos, &self.history, &mut self.table4);
        }
        if self.diet_profile.use_table8() {
            self.exact8
                .prepare(contexts.4, pos, &self.history, &mut self.table8);
        }
        if self.diet_profile.use_table16() {
            self.exact16
                .prepare(contexts.5, pos, &self.history, &mut self.table16);
        }
        self.sparse2.prepare_dense2(contexts.1, pos, &self.dense2);
        if self.diet_profile.use_table4() {
            self.sparse4
                .prepare_sparse(contexts.3, pos, &mut self.table4);
        }
        if self.diet_profile.use_table8() {
            self.sparse8
                .prepare_sparse(contexts.4, pos, &mut self.table8);
        }
        if self.diet_profile.use_table16() {
            self.sparse16
                .prepare_sparse(contexts.5, pos, &mut self.table16);
        }
        if let Some(table32) = &mut self.table32 {
            self.sparse32qs.prepare(contexts.6, pos, table32);
        }
        self.prepared = true;
    }

    /// Compute the next-byte probability vector.  The returned slice is valid
    /// until the next `prob` call, matching the Python implementation's reusable
    /// output-buffer convention.
    pub fn prob(&mut self) -> &[f64; 256] {
        let pos = self.pos;
        let contexts = self.contexts();
        self.contexts_current = contexts;

        self.compute_zero_prior();

        // Backoff is materialized first and becomes the shared conditional
        // Dirichlet prior for all higher-order exact/sparse experts.
        self.backoff.prepare(
            (contexts.0, contexts.1, contexts.2, contexts.3),
            pos,
            &self.dense2,
            &mut self.table4,
        );
        mul_scalar_assign(&mut self.cond_prior, &self.prior, self.backoff.base_coeff);
        self.backoff.add_mix(
            &mut self.cond_prior,
            1.0,
            &mut self.scratch,
            &self.dense2,
            &self.table4,
        );

        // Prepare in exact expert construction order.  Preparation is causal
        // and non-mutating apart from the probe-position cache.
        self.exact4
            .prepare(contexts.3, pos, &self.history, &mut self.table4);
        self.exact8
            .prepare(contexts.4, pos, &self.history, &mut self.table8);
        self.exact16
            .prepare(contexts.5, pos, &self.history, &mut self.table16);

        self.sparse2.prepare_dense2(contexts.1, pos, &self.dense2);
        self.sparse4
            .prepare_sparse(contexts.3, pos, &mut self.table4);
        self.sparse8
            .prepare_sparse(contexts.4, pos, &mut self.table8);
        self.sparse16
            .prepare_sparse(contexts.5, pos, &mut self.table16);

        // The backoff expert is already present at full strength in cond_prior.
        // Other experts contribute only their excess mass above that shared prior.
        let mut smooth_coeff = self.weights[BACKOFF];
        smooth_coeff += self.weights[EXACT4] * self.exact4.base_coeff;
        smooth_coeff += self.weights[EXACT8] * self.exact8.base_coeff;
        smooth_coeff += self.weights[EXACT16] * self.exact16.base_coeff;
        smooth_coeff += self.weights[SPARSE2] * self.sparse2.base_coeff;
        smooth_coeff += self.weights[SPARSE4] * self.sparse4.base_coeff;
        smooth_coeff += self.weights[SPARSE8] * self.sparse8.base_coeff;
        smooth_coeff += self.weights[SPARSE16] * self.sparse16.base_coeff;

        if smooth_coeff != 0.0 {
            mul_scalar_assign(&mut self.out, &self.cond_prior, smooth_coeff);
        } else {
            self.out.fill(0.0);
        }

        self.exact4.add_mix(&mut self.out, self.weights[EXACT4]);
        self.exact8.add_mix(&mut self.out, self.weights[EXACT8]);
        self.exact16.add_mix(&mut self.out, self.weights[EXACT16]);
        self.sparse2.add_mix_dense2(
            &mut self.out,
            self.weights[SPARSE2],
            &mut self.scratch,
            &self.dense2,
        );
        self.sparse4
            .add_mix_sparse(&mut self.out, self.weights[SPARSE4], &self.table4);
        self.sparse8
            .add_mix_sparse(&mut self.out, self.weights[SPARSE8], &self.table8);
        self.sparse16
            .add_mix_sparse(&mut self.out, self.weights[SPARSE16], &self.table16);

        let total = pairwise_sum256(&self.out);
        if !total.is_finite() || total <= 0.0 {
            panic!("mixture produced a non-finite or zero distribution");
        }
        let inv_total = 1.0 / total;
        mul_scalar_inplace(&mut self.out, inv_total);

        self.prepared = true;
        &self.out
    }

    #[inline]
    fn loss_log(p: f64) -> f64 {
        // Python max(p, 1e-300), then math.log.
        if p > 1e-300 {
            p.ln()
        } else {
            1e-300_f64.ln()
        }
    }

    /// Reveal one byte, update counts and exponentiated mixture weights, and
    /// advance exactly as `Mixer.update` in the Python reference.
    pub fn update(&mut self, byte: u8) {
        if !self.prepared {
            panic!("prob() must be called before update(byte)");
        }
        let pos_before = self.pos;
        let contexts = self.contexts_current;

        // All probabilities are pre-update probabilities.  Built-in expert
        // update methods in matcher.py are centrally coordinated no-ops except
        // for backoff-private order-1/order-3 state, so evaluating all losses
        // before mutations is exactly equivalent.
        self.loss[EXACT4] = Self::loss_log(self.exact4.prob_byte(byte, &self.cond_prior));
        self.loss[EXACT8] = Self::loss_log(self.exact8.prob_byte(byte, &self.cond_prior));
        self.loss[EXACT16] = Self::loss_log(self.exact16.prob_byte(byte, &self.cond_prior));
        self.loss[SPARSE2] = Self::loss_log(self.sparse2.prob_byte_dense2(
            byte,
            &self.cond_prior,
            &self.dense2,
        ));
        self.loss[SPARSE4] = Self::loss_log(self.sparse4.prob_byte_sparse(
            byte,
            &self.cond_prior,
            &self.table4,
        ));
        self.loss[SPARSE8] = Self::loss_log(self.sparse8.prob_byte_sparse(
            byte,
            &self.cond_prior,
            &self.table8,
        ));
        self.loss[SPARSE16] = Self::loss_log(self.sparse16.prob_byte_sparse(
            byte,
            &self.cond_prior,
            &self.table16,
        ));
        self.loss[BACKOFF] =
            Self::loss_log(
                self.backoff
                    .prob_byte(byte, &self.prior, &self.dense2, &self.table4),
            );

        // Backoff-private dense order-1 and sparse order-3 statistics.
        self.backoff.update_local(byte, pos_before);

        // Shared sufficient statistics are incremented centrally exactly once,
        // in sorted table order: 4, 8, 16, 32.  Order 32 is exact-match-only.
        if pos_before >= 2 {
            self.dense2.increment(contexts.1 as usize, byte);
        }
        if pos_before >= 4 {
            central_table_update(
                &mut self.table4,
                contexts.3,
                4,
                pos_before,
                &self.history,
                byte,
                true,
                true,
            );
        }
        if pos_before >= 8 {
            central_table_update(
                &mut self.table8,
                contexts.4,
                8,
                pos_before,
                &self.history,
                byte,
                true,
                true,
            );
        }
        if pos_before >= 16 {
            central_table_update(
                &mut self.table16,
                contexts.5,
                16,
                pos_before,
                &self.history,
                byte,
                true,
                true,
            );
        }

        // Exponentiated weights: log w_j += eta * log p_j(x), subtract max for
        // overflow safety, exponentiate, floor, and renormalize.  Multiplication
        // is deliberately materialized before addition just as in NumPy.
        for i in 0..NEXPERTS {
            let inc = ETA * self.loss[i];
            self.log_weights[i] += inc;
        }
        let mut max_log = self.log_weights[0];
        for &x in &self.log_weights[1..] {
            if x > max_log {
                max_log = x;
            }
        }
        for i in 0..NEXPERTS {
            self.log_weights[i] -= max_log;
            self.weights[i] = self.log_weights[i].exp();
            if self.weights[i] < WEIGHT_FLOOR {
                self.weights[i] = WEIGHT_FLOOR;
            }
        }
        let weight_sum = pairwise_sum(&self.weights);
        for w in &mut self.weights {
            *w /= weight_sum;
        }

        // Reveal the byte to the shared order-zero prior only after all expert
        // probabilities and exponentiated-weight losses have been evaluated.
        self.bump_zero_order(byte, 1);

        // Append the byte and roll all context windows forward by one byte.
        let oldpos = self.pos;
        self.c8 = ((self.c8 << 8) | byte as u64) & u64::MAX;
        let out16 = if oldpos >= 16 {
            self.history[(oldpos - 16) & 31]
        } else {
            0
        };
        let out32 = if oldpos >= 32 {
            self.history[(oldpos - 32) & 31]
        } else {
            0
        };
        self.history[oldpos & 31] = byte;
        self.h16 = roll_hash(self.h16, out16, byte, ROLL_POW16);
        self.h32 = roll_hash(self.h32, out32, byte, ROLL_POW32);
        self.pos = oldpos + 1;
        self.prepared = false;
    }

    /// Update only causal context statistics and stream position.
    ///
    /// This is the state-update half of `update()` with fp64 expert losses and
    /// exponentiated-weight training removed.  Those weights belong to the
    /// legacy bytewise mixture; the fixed-point bitwise format trains its own
    /// integer logit weights instead.  Count/table/zero-order/history updates
    /// keep exactly the same order as the memory-diet reference.
    pub fn update_statistics(&mut self, byte: u8) {
        self.update_statistics_controlled(byte, false)
    }

    /// Count-update-skipping variant.  When `skip_sparse` is set, all sparse
    /// open-addressed table updates (backoff order-3 and the central order
    /// 4/8/16/32 tables, including exact-match metadata) are dropped for this
    /// byte.  Dense order-1/order-2 counts, zero-order statistics, the history
    /// ring, rolling hashes, and stream position still advance exactly as in
    /// the baseline.  The skipping rule is part of the compressed format and
    /// therefore must be replayed identically by encoder and decoder.
    pub fn update_statistics_skip_sparse(&mut self, byte: u8) {
        self.update_statistics_controlled(byte, true)
    }

    /// Canonical integer-multiplicity statistics update for information-mass
    /// preset 36.  `count_mass` is the number of repeated continuation
    /// observations in sparse tables and, in the measured all-tables mode,
    /// also the dense/zero-order multiplicity.  Exact-match metadata is
    /// weighted by the same mass: mass-zero bytes neither insert nor refresh
    /// structural exact-match state, while mass-two bytes add two confirmations
    /// when the prior following-byte prediction was correct.  History, rolling
    /// hashes, and stream position always advance exactly once.
    pub fn update_statistics_infomass(&mut self, byte: u8, count_mass: u8) {
        if !self.prepared {
            panic!(
                "prob()/prepare_keys_only() must be called before update_statistics_infomass(byte)"
            );
        }
        debug_assert!(count_mass <= 2);
        let pos_before = self.pos;
        let contexts = self.contexts_current;
        let mass = count_mass;

        self.backoff
            .update_local_weighted(byte, pos_before, mass, mass);
        if pos_before >= 2 {
            for _ in 0..mass {
                self.dense2.increment(contexts.1 as usize, byte);
            }
        }
        if pos_before >= 4 && self.diet_profile.use_table4() {
            central_table_update_infomass(&mut self.table4, contexts.3, 4, pos_before, byte, mass);
        }
        if pos_before >= 8 && self.diet_profile.use_table8() {
            central_table_update_infomass(&mut self.table8, contexts.4, 8, pos_before, byte, mass);
        }
        if pos_before >= 16 && self.diet_profile.use_table16() {
            central_table_update_infomass(
                &mut self.table16,
                contexts.5,
                16,
                pos_before,
                byte,
                mass,
            );
        }
        if self.zoo32 && pos_before >= 32 && mass != 0 {
            let table32 = self.table32.as_mut().expect("zoo32 table missing");
            let slot = table32.slot_for_update(contexts.6);
            for _ in 0..mass {
                table32.increment(slot, byte);
            }
        }

        self.bump_zero_order(byte, mass);

        let oldpos = self.pos;
        self.c8 = ((self.c8 << 8) | byte as u64) & u64::MAX;
        let out16 = if oldpos >= 16 {
            self.history[(oldpos - 16) & 31]
        } else {
            0
        };
        let out32 = if oldpos >= 32 {
            self.history[(oldpos - 32) & 31]
        } else {
            0
        };
        self.history[oldpos & 31] = byte;
        self.h16 = roll_hash(self.h16, out16, byte, ROLL_POW16);
        self.h32 = roll_hash(self.h32, out32, byte, ROLL_POW32);
        self.pos = oldpos + 1;
        self.prepared = false;
    }

    fn update_statistics_controlled(&mut self, byte: u8, skip_sparse: bool) {
        if !self.prepared {
            panic!("prob()/prepare_keys_only() must be called before update_statistics(byte)");
        }
        let pos_before = self.pos;
        let contexts = self.contexts_current;

        if skip_sparse {
            self.backoff.update_local_skip_sparse(byte, pos_before);
        } else {
            self.backoff.update_local(byte, pos_before);
        }

        if pos_before >= 2 {
            self.dense2.increment(contexts.1 as usize, byte);
        }
        if !skip_sparse {
            if pos_before >= 4 && self.diet_profile.use_table4() {
                central_table_update(
                    &mut self.table4,
                    contexts.3,
                    4,
                    pos_before,
                    &self.history,
                    byte,
                    true,
                    true,
                );
            }
            if pos_before >= 8 && self.diet_profile.use_table8() {
                central_table_update(
                    &mut self.table8,
                    contexts.4,
                    8,
                    pos_before,
                    &self.history,
                    byte,
                    true,
                    true,
                );
            }
            if pos_before >= 16 && self.diet_profile.use_table16() {
                central_table_update(
                    &mut self.table16,
                    contexts.5,
                    16,
                    pos_before,
                    &self.history,
                    byte,
                    true,
                    true,
                );
            }
            if self.zoo32 && pos_before >= 32 {
                let table32 = self.table32.as_mut().expect("zoo32 table missing");
                let slot = table32.slot_for_update(contexts.6);
                table32.increment(slot, byte);
            }
        }

        self.bump_zero_order(byte, 1);

        let oldpos = self.pos;
        self.c8 = ((self.c8 << 8) | byte as u64) & u64::MAX;
        let out16 = if oldpos >= 16 {
            self.history[(oldpos - 16) & 31]
        } else {
            0
        };
        let out32 = if oldpos >= 32 {
            self.history[(oldpos - 32) & 31]
        } else {
            0
        };
        self.history[oldpos & 31] = byte;
        self.h16 = roll_hash(self.h16, out16, byte, ROLL_POW16);
        self.h32 = roll_hash(self.h32, out32, byte, ROLL_POW32);
        self.pos = oldpos + 1;
        self.prepared = false;
    }

    /// Logical fixed and dynamic memory statistics used by the memory-diet
    /// investigation.  Values are byte counts for table storage only; input,
    /// output, executable and allocator overhead are deliberately excluded.
    pub fn memory_report(&self) -> String {
        let t32ov = self
            .table32
            .as_ref()
            .map_or(0, |t| t.overflow_memory_bytes());
        let t32fi = self
            .table32
            .as_ref()
            .map_or(0, |t| t.full_index_memory_bytes());
        let ovmem = self.table4.overflow_memory_bytes()
            + self.table8.overflow_memory_bytes()
            + self.table16.overflow_memory_bytes()
            + self.backoff.table3.overflow_memory_bytes()
            + t32ov;
        let fimem = self.table4.full_index_memory_bytes()
            + self.table8.full_index_memory_bytes()
            + self.table16.full_index_memory_bytes()
            + self.backoff.table3.full_index_memory_bytes()
            + t32fi;
        let (t32fixed, t32over, t32max) = self.table32.as_ref().map_or((0, 0, 0), |t| {
            (
                t.fixed_memory_bytes(),
                t.overflow_entry_count(),
                t.max_overflow_count(),
            )
        });
        format!(
            "dense2={}B rows={} overflow={}B fullindex={}B table4={}B/over{}/max{} table8={}B/over{}/max{} table16={}B/over{}/max{} backoff3={}B/over{}/max{} table32={}B/over{}/max{}",
            self.dense2.memory_bytes(),
            self.dense2.allocated_rows(),
            ovmem,
            fimem,
            self.table4.fixed_memory_bytes(),
            self.table4.overflow_entry_count(),
            self.table4.max_overflow_count(),
            self.table8.fixed_memory_bytes(),
            self.table8.overflow_entry_count(),
            self.table8.max_overflow_count(),
            self.table16.fixed_memory_bytes(),
            self.table16.overflow_entry_count(),
            self.table16.max_overflow_count(),
            self.backoff.table3.fixed_memory_bytes(),
            self.backoff.table3.overflow_entry_count(),
            self.backoff.table3.max_overflow_count(),
            t32fixed,
            t32over,
            t32max,
        )
    }
}

/// Central shared-table update ordering from matcher.py: obtain/insert the slot,
/// update exact-match metadata, then update continuation counts.
fn central_table_update(
    table: &mut SparseCountTable,
    key: u64,
    order: usize,
    pos_before: usize,
    _history: &[u8],
    byte: u8,
    update_match: bool,
    update_counts: bool,
) {
    let slot = table.slot_for_update(key);
    if update_match {
        let stored_position = table.position(slot);
        let mut good = false;
        if stored_position != 0 {
            let old_start = (stored_position - 1) as usize;
            let old_following = old_start + order;
            if old_following < pos_before {
                good = table.next_byte(slot) == byte;
            }
        }
        let confirmations = if good {
            table.confirmations(slot).saturating_add(1)
        } else {
            0
        };
        table.set_match_metadata(slot, (pos_before - order + 1) as u64, confirmations, byte);
    }
    if update_counts {
        table.increment(slot, byte);
    }
}

/// Information-mass central table update.  Continuation counts and exact-match
/// confirmation mass both use the byte's integer multiplicity.  A zero-mass
/// byte skips slot insertion entirely, so confident-redundant bytes neither
/// fabricate continuation evidence nor refresh exact-match metadata.
fn central_table_update_infomass(
    table: &mut SparseCountTable,
    key: u64,
    order: usize,
    pos_before: usize,
    byte: u8,
    count_mass: u8,
) {
    if count_mass == 0 {
        return;
    }
    let slot = table.slot_for_update(key);
    let stored_position = table.position(slot);
    let mut good = false;
    if stored_position != 0 {
        let old_start = (stored_position - 1) as usize;
        let old_following = old_start + order;
        if old_following < pos_before {
            good = table.next_byte(slot) == byte;
        }
    }
    let confirmations = if good {
        table.confirmations(slot).saturating_add(count_mass)
    } else {
        0
    };
    table.set_match_metadata(slot, (pos_before - order + 1) as u64, confirmations, byte);
    for _ in 0..count_mass {
        table.increment(slot, byte);
    }
}

/// Encode bytes as the raw mixer arithmetic stream (no length header), exactly
/// matching `matcher.adaptive_encode(data, total=8192)`.
pub fn adaptive_encode(data: &[u8]) -> Vec<u8> {
    adaptive_encode_with_total(data, FREQ_TOTAL)
}

pub fn adaptive_encode_with_total(data: &[u8], total: u32) -> Vec<u8> {
    adaptive_encode_with_report(data, total).0
}

/// Encode and retain the trained mixer long enough to expose logical memory
/// statistics.  Used by the CLI; omitted from hot library paths.
pub fn adaptive_encode_with_report(data: &[u8], total: u32) -> (Vec<u8>, String) {
    let mut mixer = Mixer::new();
    let mut quantizer = Quantizer::new();
    let mut encoder = ArithmeticEncoder::new(total);
    for &byte in data {
        let cumulative = {
            let prob = mixer.prob();
            quantizer.cumulative(prob, total)
        };
        encoder.write(cumulative, byte as usize);
        mixer.update(byte);
    }
    let report = mixer.memory_report();
    (encoder.finish(), report)
}

/// Decode a raw mixer arithmetic stream of exactly `num_symbols` bytes.
pub fn adaptive_decode(encoded: &[u8], num_symbols: usize) -> Vec<u8> {
    adaptive_decode_with_total(encoded, num_symbols, FREQ_TOTAL)
}

pub fn adaptive_decode_with_total(encoded: &[u8], num_symbols: usize, total: u32) -> Vec<u8> {
    let mut mixer = Mixer::new();
    let mut quantizer = Quantizer::new();
    let mut decoder = ArithmeticDecoder::new(encoded, total);
    let mut result = Vec::with_capacity(num_symbols);
    for _ in 0..num_symbols {
        let cumulative = {
            let prob = mixer.prob();
            quantizer.cumulative(prob, total)
        };
        let symbol = decoder.read(cumulative) as u8;
        result.push(symbol);
        mixer.update(symbol);
    }
    result
}
