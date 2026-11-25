//! Adaptive linear mixture of the exact-match, sparse n-gram, and backoff
//! experts.  The sequencing of floating-point operations deliberately mirrors
//! matcher.py; those operations define the bitstream, not merely an approximate
//! model.

use crate::coder::{ArithmeticDecoder, ArithmeticEncoder};
use crate::experts::{
    roll_hash, BackoffNGramExpert, DenseOrder2Counts, ExactMatchExpert, SparseCountTable,
    SparseNGramExpert, ROLL_POW16, ROLL_POW32,
};
use crate::quant::{pairwise_sum, Quantizer};
use crate::simd::{mul_scalar_assign, mul_scalar_inplace, pairwise_sum256};

pub const FREQ_TOTAL: u32 = 8192;
const ETA: f64 = 0.7;
const WEIGHT_FLOOR: f64 = 0.02;
const ZERO_ALPHA: f64 = 0.25;
const NEXPERTS: usize = 9;
const MAX_EXPERTS: usize = 10;

// Expert indices in matcher.py construction order.
const EXACT4: usize = 0;
const EXACT8: usize = 1;
const EXACT16: usize = 2;
const EXACT32: usize = 3;
const SPARSE2: usize = 4;
const SPARSE4: usize = 5;
const SPARSE8: usize = 6;
const SPARSE16: usize = 7;
const BACKOFF: usize = 8;
const EXTERNAL: usize = 9;

/// Streaming byte mixer equivalent to `matcher.Mixer()` with default arguments.
pub struct Mixer {
    history: Vec<u8>,
    pos: usize,
    c8: u64,
    h16: u64,
    h32: u64,

    dense2: DenseOrder2Counts,
    table4: SparseCountTable,
    table8: SparseCountTable,
    table16: SparseCountTable,
    table32: SparseCountTable,

    exact4: ExactMatchExpert,
    exact8: ExactMatchExpert,
    exact16: ExactMatchExpert,
    exact32: ExactMatchExpert,
    sparse2: SparseNGramExpert,
    sparse4: SparseNGramExpert,
    sparse8: SparseNGramExpert,
    sparse16: SparseNGramExpert,
    backoff: BackoffNGramExpert,

    log_weights: [f64; MAX_EXPERTS],
    weights: [f64; MAX_EXPERTS],
    loss: [f64; MAX_EXPERTS],
    n_experts: usize,
    external_enabled: bool,

    out: [f64; 256],
    scratch: [f64; 256],
    prior: [f64; 256],
    cond_prior: [f64; 256],
    external_dist: [f64; 256],
    external_supplied: bool,
    zero_counts: [u32; 256],
    // counts+alpha is exact in f64 for every representable byte count here
    // (both operands are small exact binary values), so maintaining that sum
    // is bit-invisible and removes a conversion/addition pass per byte.
    zero_terms: [f64; 256],
    zero_total: u32,

    contexts_current: (u64, u64, u64, u64, u64, u64, u64),
    prepared: bool,
}

impl Mixer {
    pub fn new() -> Self {
        Self::with_external(false)
    }

    /// Mixer with one additional externally supplied expert slot, matching
    /// `matcher.Mixer(external=True)` in the integrated Python codec.
    pub fn new_external() -> Self {
        Self::with_external(true)
    }

    fn with_external(external_enabled: bool) -> Self {
        let n_experts = if external_enabled {
            MAX_EXPERTS
        } else {
            NEXPERTS
        };
        let initial_weight = 1.0 / n_experts as f64;
        let mut weights = [0.0; MAX_EXPERTS];
        for w in &mut weights[..n_experts] {
            *w = initial_weight;
        }
        Self {
            history: Vec::new(),
            pos: 0,
            c8: 0,
            h16: 0,
            h32: 0,
            dense2: DenseOrder2Counts::new(),
            table4: SparseCountTable::new(1 << 20, 2, true),
            table8: SparseCountTable::new(1 << 20, 1, true),
            table16: SparseCountTable::new(1 << 21, 1, true),
            table32: SparseCountTable::new(1 << 20, 1, true),
            exact4: ExactMatchExpert::new(4),
            exact8: ExactMatchExpert::new(8),
            exact16: ExactMatchExpert::new(16),
            exact32: ExactMatchExpert::new(32),
            sparse2: SparseNGramExpert::new(2),
            sparse4: SparseNGramExpert::new(4),
            sparse8: SparseNGramExpert::new(8),
            sparse16: SparseNGramExpert::new(16),
            backoff: BackoffNGramExpert::new(1 << 19),
            log_weights: [0.0; MAX_EXPERTS],
            weights,
            loss: [0.0; MAX_EXPERTS],
            n_experts,
            external_enabled,
            out: [0.0; 256],
            scratch: [0.0; 256],
            prior: [0.0; 256],
            cond_prior: [0.0; 256],
            external_dist: [1.0 / 256.0; 256],
            external_supplied: false,
            zero_counts: [0; 256],
            zero_terms: [ZERO_ALPHA; 256],
            zero_total: 0,
            contexts_current: (0, 0, 0, 0, 0, 0, 0),
            prepared: false,
        }
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.pos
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

    /// Compute the next-byte probability vector.  The returned slice is valid
    /// until the next `prob` call, matching the Python implementation's reusable
    /// output-buffer convention.
    pub fn prob(&mut self) -> &[f64; 256] {
        self.prob_external(None)
    }

    /// Compute the next-byte probability vector with an optional external
    /// expert distribution.  The copy/normalization sequencing mirrors
    /// `Mixer.prob(external=...)` in matcher.py exactly.
    pub fn prob_external(&mut self, external: Option<&[f64; 256]>) -> &[f64; 256] {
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
        self.exact32
            .prepare(contexts.6, pos, &self.history, &mut self.table32);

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
        smooth_coeff += self.weights[EXACT32] * self.exact32.base_coeff;
        smooth_coeff += self.weights[SPARSE2] * self.sparse2.base_coeff;
        smooth_coeff += self.weights[SPARSE4] * self.sparse4.base_coeff;
        smooth_coeff += self.weights[SPARSE8] * self.sparse8.base_coeff;
        smooth_coeff += self.weights[SPARSE16] * self.sparse16.base_coeff;

        // Copy the externally supplied distribution before the byte is
        // revealed, exactly as matcher.py copies into `_external_dist`.  NumPy's
        // sum over 256 contiguous float64 values uses the pairwise ordering
        // reproduced by `pairwise_sum256`; the subsequent scalar division is
        // elementwise and therefore exactly reproducible here.
        let mut uniform_base = 0.0;
        self.external_supplied = false;
        if self.external_enabled {
            let ew = self.weights[EXTERNAL];
            match external {
                None => {
                    uniform_base += ew / 256.0;
                    if self.external_dist[0] != 1.0 / 256.0
                        || pairwise_sum256(&self.external_dist) != 1.0
                    {
                        self.external_dist.fill(1.0 / 256.0);
                    }
                }
                Some(ext) => {
                    if ext.iter().any(|&x| !x.is_finite() || x < 0.0) {
                        panic!("external distribution must be finite and nonnegative");
                    }
                    self.external_dist.copy_from_slice(ext);
                    let s = pairwise_sum256(&self.external_dist);
                    if s <= 0.0 {
                        panic!("external distribution must have positive mass");
                    }
                    if s != 1.0 {
                        for x in &mut self.external_dist {
                            *x /= s;
                        }
                    }
                    self.external_supplied = true;
                }
            }
        } else if external.is_some() {
            panic!("external distribution supplied but external=false");
        }

        if smooth_coeff != 0.0 {
            mul_scalar_assign(&mut self.out, &self.cond_prior, smooth_coeff);
            if uniform_base != 0.0 {
                for x in &mut self.out {
                    *x += uniform_base;
                }
            }
        } else {
            self.out.fill(uniform_base);
        }

        self.exact4.add_mix(&mut self.out, self.weights[EXACT4]);
        self.exact8.add_mix(&mut self.out, self.weights[EXACT8]);
        self.exact16.add_mix(&mut self.out, self.weights[EXACT16]);
        self.exact32.add_mix(&mut self.out, self.weights[EXACT32]);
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

        if self.external_enabled && self.external_supplied {
            let ew = self.weights[EXTERNAL];
            for i in 0..256 {
                self.scratch[i] = self.external_dist[i] * ew;
            }
            for i in 0..256 {
                self.out[i] += self.scratch[i];
            }
        }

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
        self.loss[EXACT32] = Self::loss_log(self.exact32.prob_byte(byte, &self.cond_prior));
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
        if pos_before >= 32 {
            central_table_update(
                &mut self.table32,
                contexts.6,
                32,
                pos_before,
                &self.history,
                byte,
                true,
                false,
            );
        }

        if self.external_enabled {
            let pe = if self.external_supplied {
                self.external_dist[byte as usize]
            } else {
                1.0 / 256.0
            };
            self.loss[EXTERNAL] = Self::loss_log(pe);
        }

        // Exponentiated weights: log w_j += eta * log p_j(x), subtract max for
        // overflow safety, exponentiate, floor, and renormalize.  Multiplication
        // is deliberately materialized before addition just as in NumPy.
        for i in 0..self.n_experts {
            let inc = ETA * self.loss[i];
            self.log_weights[i] += inc;
        }
        let mut max_log = self.log_weights[0];
        for &x in &self.log_weights[1..self.n_experts] {
            if x > max_log {
                max_log = x;
            }
        }
        for i in 0..self.n_experts {
            self.log_weights[i] -= max_log;
            self.weights[i] = self.log_weights[i].exp();
            if self.weights[i] < WEIGHT_FLOOR {
                self.weights[i] = WEIGHT_FLOOR;
            }
        }
        let weight_sum = pairwise_sum(&self.weights[..self.n_experts]);
        for w in &mut self.weights[..self.n_experts] {
            *w /= weight_sum;
        }

        // Reveal the byte to the shared order-zero prior only after all expert
        // probabilities and exponentiated-weight losses have been evaluated.
        self.zero_counts[byte as usize] = self.zero_counts[byte as usize].wrapping_add(1);
        self.zero_terms[byte as usize] += 1.0;
        self.zero_total = self.zero_total.wrapping_add(1);

        // Append the byte and roll all context windows forward by one byte.
        let oldpos = self.pos;
        self.history.push(byte);
        self.c8 = ((self.c8 << 8) | byte as u64) & u64::MAX;
        let out16 = if oldpos >= 16 {
            self.history[oldpos - 16]
        } else {
            0
        };
        let out32 = if oldpos >= 32 {
            self.history[oldpos - 32]
        } else {
            0
        };
        self.h16 = roll_hash(self.h16, out16, byte, ROLL_POW16);
        self.h32 = roll_hash(self.h32, out32, byte, ROLL_POW32);
        self.pos = oldpos + 1;
        self.prepared = false;
    }
}

/// Central shared-table update ordering from matcher.py: obtain/insert the slot,
/// update exact-match metadata, then update continuation counts.
fn central_table_update(
    table: &mut SparseCountTable,
    key: u64,
    order: usize,
    pos_before: usize,
    history: &[u8],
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
                good = history[old_following] == byte;
            }
        }
        let confirmations = if good {
            table.confirmations(slot).saturating_add(1)
        } else {
            0
        };
        table.set_match_metadata(slot, (pos_before - order + 1) as u64, confirmations);
    }
    if update_counts {
        table.increment(slot, byte);
    }
}

/// Encode bytes as the raw mixer arithmetic stream (no length header), exactly
/// matching `matcher.adaptive_encode(data, total=8192)`.
pub fn adaptive_encode(data: &[u8]) -> Vec<u8> {
    adaptive_encode_with_total(data, FREQ_TOTAL)
}

pub fn adaptive_encode_with_total(data: &[u8], total: u32) -> Vec<u8> {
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
    encoder.finish()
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
