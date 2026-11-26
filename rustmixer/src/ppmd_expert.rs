//! PPMD-flavored high-order context cascade expert.
//!
//! This module implements a memory-dieted variant of the PPM escape cascade
//! and feeds it to the fixed-point bit-tree mixer as one byte-distribution
//! expert.  It is not a standalone codec: the output is a normalized 256-way
//! predictive distribution consumed through interval-mass queries exactly like
//! the other mixer inputs.
//!
//! Mechanism (see PPMD_RESULTS.md for the full ablation evidence):
//!
//! * **Zero-frequency escape estimation.**  Each cascade level uses a
//!   Moffat-style method-C escape with a strengthened novel-type weight:
//!   in a context with total count `n` and `d` distinct continuation symbols,
//!   a symbol with count `c` is assigned mass `c/(n + w·d)` and the escape
//!   mass `w·d/(n + w·d)` flows down to the next lower order, with `w = 4`.
//!   Escape probability is therefore driven by the number of distinct
//!   continuations observed — the defining PPM zero-frequency mechanism —
//!   rather than by a fixed Dirichlet alpha.  The weight `w = 4` was selected
//!   by measurement on both benchmark corpora (flat optimum over w in 3..8);
//!   plain method C (`w = 1`) and Howard's method D both measured worse.
//! * **No exclusion.**  Classic PPM exclusion — zeroing lower-order counts of
//!   symbols already seen in higher-order contexts — was implemented and
//!   measured, and it consistently *hurt* compression in this mixture
//!   architecture (lean 1 MiB: 133,412 B with exclusion vs 130,953 B without,
//!   same otherwise).  Exclusion is exactly correct only for hard-selective
//!   PPM coding, where a symbol is coded at precisely one cascade level; the
//!   bit-tree mixer's trained per-bit-position weights already handle the
//!   overlapping-evidence problem that exclusion addresses.  The shipped
//!   cascade therefore distributes mass over all symbols at every level and
//!   the final remainder mass is uniform over the full 256-symbol alphabet.
//! * **Continuous coverage of orders 0..12** plus the shared hashed order-16
//!   and order-32 tables.  Orders 5, 6, 7 use owned exact-key tables (the
//!   memory-diet mixer otherwise skips these orders entirely); orders 10 and
//!   12 use owned rolling-hash lanes; orders 0..4, 8, 16, 32 reuse the shared
//!   memory-diet tables read-only.  Cascade levels 9, 11, 13, 14, 15 were
//!   measured and did not pay for their memory.
//!
//! All floating-point operations execute in a fixed written order on both
//! encoder and decoder, making the cascade part of the bitstream definition.

use crate::diet_experts::SparseCountTable;
use crate::diet_mixer::Mixer as ByteMixer;

const PPMD_COUNT_MAX: u8 = 31;
const PPMD_SLOTS: usize = 1 << 19;
const PPMD_CAP: usize = 2;

/// Novel-type escape weight: escape mass fraction at a level with total
/// count n and d distinct symbols is `ESCW·d/(n + ESCW·d)`.
const ESCW: f64 = 4.0;

/// Owned high-order rolling-hash lane orders.
const HI_ORDERS: [usize; 2] = [10, 12];

const MASK5: u64 = 0x0000_00FF_FFFF_FFFF;
const MASK6: u64 = 0x0000_FFFF_FFFF_FFFF;
const MASK7: u64 = 0x00FF_FFFF_FFFF_FFFF;

/// Apply one sparse-table cascade level.  `dist` accumulates symbol mass,
/// `mass` is the escape mass flowing down the cascade.  Entry iteration
/// order — inline insertion order then overflow insertion order — is part of
/// the arithmetic definition.
fn cascade_sparse_level(
    table: &mut SparseCountTable,
    key: u64,
    valid: bool,
    dist: &mut [f64; 256],
    mass: &mut f64,
) {
    if !valid {
        return;
    }
    let slot = table.probe(key);
    if slot < 0 {
        return;
    }
    let slot = slot as usize;

    // Pass 1: total count n and distinct count d.
    let mut n = 0u32;
    let mut d = 0u32;
    for r in 0..table.nentry(slot) {
        let (_b, c) = table.inline_entry(slot, r);
        n += c as u32;
        d += 1;
    }
    table.for_each_overflow(slot, |_b, c| {
        n += c;
        d += 1;
    });
    if n == 0 {
        return;
    }

    // Pass 2: distribute symbol mass c/(n + w·d), escape w·d/(n + w·d).
    let den = n as f64 + ESCW * d as f64;
    let m = *mass;
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        dist[b as usize] += m * (c as f64 / den);
    }
    table.for_each_overflow(slot, |b, c| {
        dist[b as usize] += m * (c as f64 / den);
    });
    *mass *= ESCW * d as f64 / den;
}

/// Apply one dense-row cascade level (orders 1 and 2, u8 counts).  `n` and
/// `d` are exact incrementally maintained row total/distinct metadata; passing
/// them in avoids a redundant 256-bin reduction scan.
fn cascade_dense_level_u8(
    row: &[u8],
    valid: bool,
    n: u32,
    d: u32,
    dist: &mut [f64; 256],
    mass: &mut f64,
) {
    if !valid || n == 0 {
        return;
    }
    let den = n as f64 + ESCW * d as f64;
    let m = *mass;
    crate::simd::add_u8_row_ratio_scaled(dist, row, m, den);
    *mass *= ESCW * d as f64 / den;
}

/// Apply the order-0 cascade level (u32 zero-order counts), using exact
/// order-zero total/distinct metadata already maintained with those counts.
fn cascade_dense_level_u32(
    row: &[u32; 256],
    n: u32,
    d: u32,
    dist: &mut [f64; 256],
    mass: &mut f64,
) {
    if n == 0 {
        return;
    }
    let den = n as f64 + ESCW * d as f64;
    let m = *mass;
    crate::simd::add_u32_row_ratio_scaled(dist, row, m, den);
    *mass *= ESCW * d as f64 / den;
}

/// One owned high-order rolling-hash context lane.  Keys are 64-bit rolling
/// polynomial hashes of the exact context, maintained with the same
/// zero-padded window semantics as the byte mixer's h16/h32.
pub struct HiOrderLane {
    pub order: usize,
    pub table: SparseCountTable,
    powbase: u64,
    pub hash: u64,
}

/// Memory-dieted PPMD cascade expert state.
pub struct PpmdExpert {
    pub table5: SparseCountTable,
    pub table6: SparseCountTable,
    pub table7: SparseCountTable,
    pub hi_lanes: Vec<HiOrderLane>,
    hist: [u8; 32],
    dist: [f64; 256],
    high_order_mass: f64,
    prep_c8: u64,
    prep_pos: usize,
}

fn roll_pow(order: usize) -> u64 {
    // Polynomial base power of the OLDEST byte in the window: B^(order-1),
    // matching ROLL_POW16 = B^15 and ROLL_POW32 = B^31 in diet_experts.
    let mut p = 1u64;
    for _ in 1..order {
        p = p.wrapping_mul(crate::diet_experts::ROLL_BASE);
    }
    p
}

impl PpmdExpert {
    pub fn new() -> Self {
        // Lanes are stored ascending; the cascade iterates them in reverse
        // (descending order) so higher orders escape into lower ones.
        let hi_lanes = HI_ORDERS
            .into_iter()
            .map(|order| HiOrderLane {
                order,
                table: SparseCountTable::with_key_bits(
                    PPMD_SLOTS,
                    PPMD_CAP,
                    false,
                    64,
                    PPMD_COUNT_MAX,
                ),
                powbase: roll_pow(order),
                hash: 0,
            })
            .collect();
        Self {
            table5: SparseCountTable::with_key_bits(
                PPMD_SLOTS,
                PPMD_CAP,
                false,
                64,
                PPMD_COUNT_MAX,
            ),
            table6: SparseCountTable::with_key_bits(
                PPMD_SLOTS,
                PPMD_CAP,
                false,
                64,
                PPMD_COUNT_MAX,
            ),
            table7: SparseCountTable::with_key_bits(
                PPMD_SLOTS,
                PPMD_CAP,
                false,
                64,
                PPMD_COUNT_MAX,
            ),
            hi_lanes,
            hist: [0u8; 32],
            dist: [0.0; 256],
            high_order_mass: 0.0,
            prep_c8: 0,
            prep_pos: 0,
        }
    }

    #[inline]
    pub fn dist(&self) -> &[f64; 256] {
        &self.dist
    }

    /// Fraction of unit cascade mass consumed by orders four and above before
    /// low-order backoff begins.  This is causal evidence-strength metadata
    /// used only by the CM2 confidence secondary input.
    #[inline]
    pub fn high_order_mass(&self) -> f64 {
        self.high_order_mass
    }

    /// Compute the cascade predictive distribution for the next byte.
    ///
    /// Must be called exactly once per byte after the byte mixer's causal
    /// context keys are prepared and before any statistics update.  The
    /// probing sequence is read-only with respect to visible table state.
    pub fn prepare_distribution(&mut self, bm: &mut ByteMixer) {
        let pos = bm.position();
        let contexts = bm.contexts();
        let c8 = contexts.4;
        self.prep_c8 = c8;
        self.prep_pos = pos;

        let mut dist = [0.0f64; 256];
        let mut mass = 1.0f64;

        // High orders first: 32, 16 use the shared sparse tables.
        if bm.zoo32 {
            if let Some(table32) = bm.table32.as_mut() {
                cascade_sparse_level(table32, contexts.6, pos >= 32, &mut dist, &mut mass);
            }
        }
        cascade_sparse_level(&mut bm.table16, contexts.5, pos >= 16, &mut dist, &mut mass);

        // Owned high-order lanes 12, 10 in descending cascade order.
        for lane in self.hi_lanes.iter_mut().rev() {
            let hash = lane.hash;
            let order = lane.order;
            cascade_sparse_level(&mut lane.table, hash, pos >= order, &mut dist, &mut mass);
        }

        // Order 8 shared, then owned exact-key intermediate orders 7, 6, 5.
        cascade_sparse_level(&mut bm.table8, c8, pos >= 8, &mut dist, &mut mass);
        cascade_sparse_level(&mut self.table7, c8 & MASK7, pos >= 7, &mut dist, &mut mass);
        cascade_sparse_level(&mut self.table6, c8 & MASK6, pos >= 6, &mut dist, &mut mass);
        cascade_sparse_level(&mut self.table5, c8 & MASK5, pos >= 5, &mut dist, &mut mass);

        // Order 4 is the last high-order cascade level.  Capture the consumed
        // unit mass before order-3/backoff smoothing begins; the CM2 confidence
        // input uses this as its maturity gate.
        cascade_sparse_level(&mut bm.table4, contexts.3, pos >= 4, &mut dist, &mut mass);
        self.high_order_mass = 1.0 - mass;
        // Shared low orders: 3 (backoff-owned sparse), 2 (dense lazy rows),
        // 1 (backoff-owned dense rows), 0 (shared order-zero).
        cascade_sparse_level(
            &mut bm.backoff.table3,
            contexts.2,
            pos >= 3,
            &mut dist,
            &mut mass,
        );
        {
            let row = bm.dense2.row_slice(contexts.1 as usize);
            cascade_dense_level_u8(
                row,
                pos >= 2,
                bm.dense2.total(contexts.1 as usize),
                bm.dense2.distinct(contexts.1 as usize),
                &mut dist,
                &mut mass,
            );
        }
        {
            let base = bm.backoff.k1 << 8;
            // backoff.k1 is prepared by prepare_keys_only before this call.
            let row = &bm.backoff.count1[base..base + 256];
            cascade_dense_level_u8(
                row,
                pos >= 1,
                bm.backoff.order1_total(bm.backoff.k1),
                bm.backoff.order1_distinct(bm.backoff.k1),
                &mut dist,
                &mut mass,
            );
        }
        cascade_dense_level_u32(
            &bm.zero_counts,
            bm.zero_total,
            bm.zero_distinct,
            &mut dist,
            &mut mass,
        );

        // Order minus one: remaining escape mass is uniform over the alphabet,
        // keeping the distribution strictly positive on every symbol.
        let per = mass / 256.0;
        for b in 0..256usize {
            dist[b] += per;
        }

        self.dist = dist;
    }

    /// Reveal the coded byte and update the owned order-5/6/7 tables and the
    /// high-order lanes.  The shared low/high-order tables are updated
    /// centrally by the byte mixer.  Uses the context keys captured at prepare
    /// time, exactly mirroring the byte mixer's own update ordering.
    pub fn update(&mut self, byte: u8) {
        let c8 = self.prep_c8;
        let pos = self.prep_pos;
        // Rolling hashes advance for every byte exactly like the byte mixer's
        // own h16/h32 windows, independent of table update validity.
        for lane in self.hi_lanes.iter_mut() {
            let order = lane.order;
            // The continuation byte is recorded under the pre-update context
            // hash — the window that predicted this byte — exactly like the
            // byte mixer's captured contexts_current.  The rolling hash
            // advances only after the table update.
            let pre_hash = lane.hash;
            if pos >= order {
                let slot = lane.table.slot_for_update(pre_hash);
                lane.table.increment(slot, byte);
            }
            let out = if pos >= order {
                self.hist[(pos - order) & 31]
            } else {
                0
            };
            lane.hash = crate::diet_experts::roll_hash(pre_hash, out, byte, lane.powbase);
        }
        self.hist[pos & 31] = byte;
        if pos >= 5 {
            let slot = self.table5.slot_for_update(c8 & MASK5);
            self.table5.increment(slot, byte);
        }
        if pos >= 6 {
            let slot = self.table6.slot_for_update(c8 & MASK6);
            self.table6.increment(slot, byte);
        }
        if pos >= 7 {
            let slot = self.table7.slot_for_update(c8 & MASK7);
            self.table7.increment(slot, byte);
        }
    }

    /// Logical fixed+dynamic memory of the owned tables, in bytes.
    pub fn memory_report(&self) -> String {
        let lanes: Vec<String> = self
            .hi_lanes
            .iter()
            .map(|lane| {
                format!(
                    "ppmd{}={}B/over{}",
                    lane.order,
                    lane.table.fixed_memory_bytes() + lane.table.full_index_memory_bytes(),
                    lane.table.overflow_entry_count()
                )
            })
            .collect();
        format!(
            "ppmd5={}B/over{} ppmd6={}B/over{} ppmd7={}B/over{} {}",
            self.table5.fixed_memory_bytes() + self.table5.full_index_memory_bytes(),
            self.table5.overflow_entry_count(),
            self.table6.fixed_memory_bytes() + self.table6.full_index_memory_bytes(),
            self.table6.overflow_entry_count(),
            self.table7.fixed_memory_bytes() + self.table7.full_index_memory_bytes(),
            self.table7.overflow_entry_count(),
            lanes.join(" "),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_distribution_is_uniform() {
        let mut bm = ByteMixer::with_zoo32(true);
        bm.prepare_keys_only();
        let mut expert = PpmdExpert::new();
        expert.prepare_distribution(&mut bm);
        let d = expert.dist();
        let mut total = 0.0f64;
        for &x in d.iter() {
            assert!(x > 0.0);
            total += x;
        }
        assert!((total - 1.0).abs() < 1e-9);
        assert!((d[0] - d[255]).abs() < 1e-15);
    }

    #[test]
    fn distribution_is_positive_and_normalized_after_updates() {
        let mut bm = ByteMixer::with_zoo32(true);
        let mut expert = PpmdExpert::new();
        let data = b"the quick brown fox jumps over the lazy dog the quick brown fox";
        for &byte in data {
            bm.prepare_keys_only();
            expert.prepare_distribution(&mut bm);
            let d = expert.dist();
            let mut total = 0.0f64;
            for &x in d.iter() {
                assert!(x > 0.0, "mass must be strictly positive");
                total += x;
            }
            assert!((total - 1.0).abs() < 1e-6, "total={total}");
            bm.update_statistics(byte);
            expert.update(byte);
        }
    }

    #[test]
    fn rolling_hash_powbase_matches_diet_constants() {
        // B^15 and B^31 must reproduce the baked-in mixer constants.
        assert_eq!(roll_pow(16), crate::diet_experts::ROLL_POW16);
        assert_eq!(roll_pow(32), crate::diet_experts::ROLL_POW32);
    }
}
