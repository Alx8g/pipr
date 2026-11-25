//! p144 NUMCOL numeric fixed-column cross-column experts.
//!
//! The target mechanism is causal intra-record structure that the byte-order
//! copy substrate cannot represent: a byte in one column can replicate an
//! already decoded byte elsewhere in the same row, while integer fields carry
//! vertically with small increments.  The family deliberately does not chase
//! high-entropy numeric source bytes.  It wakes only when fixed-record
//! structure, exact varied same-row replication, and a small positive vertical
//! progression are all causally present.  Before that latch every mixer input
//! is exactly zero; afterward every lane remains sleeping-first-use through
//! exact-key `BinaryContextTable` nodes.
//!
//! Detector strictness is part of the format, not a tuning detail.  A
//! replication pair must have at least twelve observations, *exactly* one
//! hundred percent agreement, and at least two source-value changes.  Three
//! independent matured pairs plus a 90%-consistent nonzero small vertical
//! delta are required.  The exactness requirement is intentional: the oracle
//! prize measured in NORACLE3 is exact replication, while relaxing it was
//! observed to admit nci's merely repetitive binary structure.  All state is
//! deterministic integer state replayed byte-for-byte by encoder and decoder.

use crate::record_experts::RecordDetector;
use crate::text_experts::BinaryContextTable;

pub const NUMCOL_OFF: u8 = 0;
pub const NUMCOL_REP_TABLE: u8 = 1;
pub const NUMCOL_REP_DIRECT: u8 = 2;
pub const NUMCOL_VPROG: u8 = 4;
pub const NUMCOL_CARRY: u8 = 8;
pub const NUMCOL_ALL: u8 = NUMCOL_REP_TABLE | NUMCOL_REP_DIRECT | NUMCOL_VPROG | NUMCOL_CARRY;

const MAX_COL: usize = 128;
const MAX_LAG: usize = 24;
const REP_MIN_TOTAL: u32 = 12;
const REP_MIN_CHANGES: u32 = 2;
const PROG_MIN_TOTAL: u32 = 12;
const PROG_MIN_BEST: u32 = 10;

#[inline]
fn bit_of(byte: u8, bitpos: usize) -> u8 {
    debug_assert!(bitpos < 8);
    (byte >> (7 - bitpos)) & 1
}

#[inline]
fn prefix_matches(prediction: u8, bitpos: usize, partial: u8) -> bool {
    debug_assert!(bitpos < 8);
    bitpos == 0 || partial == (prediction >> (8 - bitpos))
}

#[inline]
fn lane_key(namespace: u64, stride: usize, col: usize, x: u64, y: u64, z: u64) -> u64 {
    debug_assert!(stride <= 255 && col <= 255);
    (namespace << 60)
        | ((stride as u64) << 48)
        | ((col as u64) << 40)
        | ((x & 0xffff) << 20)
        | ((y & 0xfff) << 8)
        | (z & 0xff)
}

/// Sleeping numeric fixed-column expert family.  The three table lanes are
/// exact-key binary-context lanes.  The direct replication lane is a separate
/// causal confidence-shaped copy-evidence input; it is exactly zero unless the
/// same strict replication pair is mature and the current prefix still matches.
pub struct NumColExperts {
    det: RecordDetector,
    stride: usize,
    rep_total: [[u32; MAX_LAG + 1]; MAX_COL],
    rep_hits: [[u32; MAX_LAG + 1]; MAX_COL],
    rep_changes: [[u32; MAX_LAG + 1]; MAX_COL],
    rep_prev_source: [[u8; MAX_LAG + 1]; MAX_COL],
    exact_rep_pairs: u32,
    vert_total: [u32; MAX_COL],
    vert_delta_counts: [[u32; 16]; MAX_COL],
    awake: bool,
    wake_pos: usize,
    mask: u8,

    rep_table: BinaryContextTable,
    vprog_table: BinaryContextTable,
    carry_table: BinaryContextTable,

    col: usize,
    rep_lag: usize,
    rep_source: u8,
    rep_pair_hits: u32,
    rep_active: bool,
    vprog_prediction: u8,
    vprog_delta: u8,
    vprog_votes: u32,
    vprog_active: bool,
    carry_prediction: u8,
    carry_inc: u8,
    carry_width: u8,
    carry_active: bool,

    stat_bytes: u64,
    stat_awake_bytes: u64,
    stat_rep_active: u64,
    stat_vprog_active: u64,
    stat_carry_active: u64,
    // Encoder/decoder-shared post-reveal diagnostics.  These counts are
    // write-only model metadata: they are computed after the byte is known
    // to both sides and never gate prediction or adaptation.
    stat_rep_exact: u64,
    stat_vprog_exact: u64,
    stat_carry_exact: u64,
}

impl NumColExperts {
    pub fn new(mask: u8) -> Self {
        assert_eq!(mask & !NUMCOL_ALL, 0);
        Self {
            det: RecordDetector::new(),
            stride: 0,
            rep_total: [[0; MAX_LAG + 1]; MAX_COL],
            rep_hits: [[0; MAX_LAG + 1]; MAX_COL],
            rep_changes: [[0; MAX_LAG + 1]; MAX_COL],
            rep_prev_source: [[0; MAX_LAG + 1]; MAX_COL],
            exact_rep_pairs: 0,
            vert_total: [0; MAX_COL],
            vert_delta_counts: [[0; 16]; MAX_COL],
            awake: false,
            wake_pos: 0,
            mask,
            // These are low-cardinality exact-key tables.  The bounded sizes
            // are intentionally much smaller than the generic record tables:
            // replication/progression contexts are sparse and exact-keyed.
            rep_table: BinaryContextTable::new(1 << 14, 2),
            vprog_table: BinaryContextTable::new(1 << 14, 2),
            carry_table: BinaryContextTable::new(1 << 14, 2),
            col: 0,
            rep_lag: 0,
            rep_source: 0,
            rep_pair_hits: 0,
            rep_active: false,
            vprog_prediction: 0,
            vprog_delta: 0,
            vprog_votes: 0,
            vprog_active: false,
            carry_prediction: 0,
            carry_inc: 0,
            carry_width: 0,
            carry_active: false,
            stat_bytes: 0,
            stat_awake_bytes: 0,
            stat_rep_active: 0,
            stat_vprog_active: 0,
            stat_carry_active: 0,
            stat_rep_exact: 0,
            stat_vprog_exact: 0,
            stat_carry_exact: 0,
        }
    }

    fn reset_column_stats(&mut self) {
        self.rep_total = [[0; MAX_LAG + 1]; MAX_COL];
        self.rep_hits = [[0; MAX_LAG + 1]; MAX_COL];
        self.rep_changes = [[0; MAX_LAG + 1]; MAX_COL];
        self.rep_prev_source = [[0; MAX_LAG + 1]; MAX_COL];
        self.exact_rep_pairs = 0;
        self.vert_total = [0; MAX_COL];
        self.vert_delta_counts = [[0; 16]; MAX_COL];
    }

    #[inline]
    fn pair_mature(total: u32, hits: u32, changes: u32) -> bool {
        total >= REP_MIN_TOTAL && hits == total && changes >= REP_MIN_CHANGES
    }

    #[inline]
    fn pair_is_mature(&self, col: usize, lag: usize) -> bool {
        Self::pair_mature(
            self.rep_total[col][lag],
            self.rep_hits[col][lag],
            self.rep_changes[col][lag],
        )
    }

    /// Best nonzero small vertical increment for a column.  The return value
    /// is `(delta, best_count)`, or zero count when immature.  A column must
    /// have twelve vertical observations, at least ten votes for one delta in
    /// 1..=15, and a 90% majority.  This intentionally selects exact integer
    /// counters rather than merely monotone/noisy floating-point bytes.
    fn progression_best(&self, col: usize) -> Option<(u8, u32)> {
        let total = self.vert_total[col];
        if total < PROG_MIN_TOTAL {
            return None;
        }
        let mut best_delta = 0usize;
        let mut best_count = 0u32;
        for d in 1..16usize {
            let n = self.vert_delta_counts[col][d];
            if n > best_count {
                best_count = n;
                best_delta = d;
            }
        }
        if best_count >= PROG_MIN_BEST && best_count * 10 >= total * 9 {
            Some((best_delta as u8, best_count))
        } else {
            None
        }
    }

    fn has_progression(&self) -> bool {
        (0..MAX_COL).any(|c| self.progression_best(c).is_some())
    }

    /// Carry-compatible target columns have vertical deltas almost entirely
    /// in {0,+1}.  This is the carry signature of a multi-byte little-endian
    /// counter high byte and, importantly, excludes the oracle-identified
    /// high-entropy source columns: random bytes do not satisfy this shape.
    fn carry_compatible(&self, col: usize) -> bool {
        let total = self.vert_total[col];
        if total < PROG_MIN_TOTAL {
            return false;
        }
        let small = self.vert_delta_counts[col][0] + self.vert_delta_counts[col][1];
        small * 10 >= total * 9
    }

    /// Byte-boundary preparation using only detector state for bytes before
    /// `pos`.  Direct source bytes within the current row are causal because
    /// their columns precede the current column.
    pub fn prepare(&mut self, pos: usize) {
        self.rep_active = false;
        self.vprog_active = false;
        self.carry_active = false;
        self.rep_lag = 0;
        self.col = 0;
        if !self.awake || self.stride == 0 || self.stride > MAX_COL {
            return;
        }
        let r = self.stride;
        let col = pos % r;
        self.col = col;
        self.stat_awake_bytes += 1;

        // Select a matured same-row replication source.  Smaller lags are
        // preferred on exact ties because they are the shortest causal copy
        // chain; col16's crucial lag-10 source is still selected when it is
        // the only matured pair.
        if self.mask & (NUMCOL_REP_TABLE | NUMCOL_REP_DIRECT) != 0 {
            let maxlag = col.min(MAX_LAG);
            let mut best_lag = 0usize;
            let mut best_hits = 0u32;
            for lag in 1..=maxlag {
                if self.pair_is_mature(col, lag) {
                    let hits = self.rep_hits[col][lag];
                    if hits > best_hits {
                        best_hits = hits;
                        best_lag = lag;
                    }
                }
            }
            if best_lag != 0 {
                self.rep_active = true;
                self.rep_lag = best_lag;
                self.rep_source = self.det.byte_at(pos, best_lag);
                self.rep_pair_hits = best_hits;
                self.stat_rep_active += 1;
            }
        }

        // Vertical small-increment progression for counter low bytes.  Unlike
        // the incumbent numeric specialist's shared error integrator, this is
        // explicitly column-keyed, so noise columns cannot hide a stable
        // progression column or vice versa.
        if self.mask & NUMCOL_VPROG != 0 && pos >= r {
            if let Some((delta, votes)) = self.progression_best(col) {
                let n = self.det.byte_at(pos, r) as i32;
                self.vprog_prediction = ((n + delta as i32) & 255) as u8;
                self.vprog_delta = delta;
                self.vprog_votes = votes;
                self.vprog_active = true;
                self.stat_vprog_active += 1;
            }
        }

        // Carry-aware high-byte prediction.  A base column must itself be a
        // matured small-increment progression; the target must have the
        // vertical {0,+1} carry signature.  The exact lower-byte wrap chain is
        // reconstructed from prior-row bytes and validated against already
        // decoded current-row lower bytes.  Reset/anomalous rows sleep rather
        // than emitting wrong evidence.
        if self.mask & NUMCOL_CARRY != 0 && pos >= r && self.carry_compatible(col) {
            let max_width = col.min(3);
            let mut selected = None;
            for width in 1..=max_width {
                let base_col = col - width;
                if let Some((inc, _)) = self.progression_best(base_col) {
                    selected = Some((width, inc));
                }
            }
            if let Some((width, inc)) = selected {
                let mut lower_ok = true;
                // Base byte: old plus the column increment.  `back` offsets
                // are exact and causal; see the mission documentation in the
                // module header for the little-endian recurrence.
                let old0 = self.det.byte_at(pos, r + width) as u32;
                let cur0 = self.det.byte_at(pos, width) as u32;
                let sum0 = old0 + inc as u32;
                let mut carry = sum0 >= 256;
                lower_ok &= cur0 == (sum0 & 255);
                // Propagate the one-bit carry through intermediate higher
                // bytes, validating every already decoded current-row byte.
                for i in 1..width {
                    let back_cur = width - i;
                    let old = self.det.byte_at(pos, r + back_cur) as u32;
                    let cur = self.det.byte_at(pos, back_cur) as u32;
                    let sum = old + carry as u32;
                    carry = sum >= 256;
                    lower_ok &= cur == (sum & 255);
                }
                if lower_ok {
                    let old_target = self.det.byte_at(pos, r) as i32;
                    self.carry_prediction = ((old_target + carry as i32) & 255) as u8;
                    self.carry_inc = inc;
                    self.carry_width = width as u8;
                    self.carry_active = true;
                    self.stat_carry_active += 1;
                }
            }
        }
    }

    /// Exact-key replication table input.  The key contains the record frame,
    /// lag, causal source bit, and whether the target prefix still equals the
    /// source prefix.  First-use bit nodes train invisibly because the table
    /// emits None until the exact node has evidence.
    #[inline]
    pub fn rep_table_input(&mut self, bitpos: usize, partial: u8, bitctx: u8) -> Option<u16> {
        if self.mask & NUMCOL_REP_TABLE == 0 || !self.rep_active {
            self.rep_table.mark_inactive();
            return None;
        }
        let sb = bit_of(self.rep_source, bitpos) as u64;
        let pm = prefix_matches(self.rep_source, bitpos, partial) as u64;
        let x = ((self.rep_lag as u64) << 1) | sb;
        let key = lane_key(1, self.stride, self.col, x, 0, pm);
        self.rep_table.prepare(key, true, bitctx);
        self.rep_table.prediction_q12()
    }

    /// Adaptive direct replication evidence.  This is deliberately separate
    /// from the exact-key table: exact replication is a byte-valued identity
    /// mechanism, and the direct lane generalizes across all source byte
    /// values before every byte-specific bit-node has matured.  Its strength
    /// rises with the pair's exact causal agreement count.  It becomes zero as
    /// soon as the current target prefix contradicts the source.
    #[inline]
    pub fn rep_direct_input(&self, bitpos: usize, partial: u8, stretch: &[i16; 4096]) -> i16 {
        if self.mask & NUMCOL_REP_DIRECT == 0
            || !self.rep_active
            || !prefix_matches(self.rep_source, bitpos, partial)
        {
            return 0;
        }
        let h = self.rep_pair_hits.min(4096) as u64;
        let lift = (2047u64 * h) / (h + 8);
        let q = (2048 + lift).min(4095) as usize;
        let mag = stretch[q] as i32;
        if mag == 0 {
            0
        } else if bit_of(self.rep_source, bitpos) == 1 {
            mag as i16
        } else {
            (-mag) as i16
        }
    }

    /// Direct vertical-progression evidence.  The exact byte-valued modular
    /// predictor generalizes immediately across counter values; the causal
    /// delta-majority vote count shapes confidence.  A contradictory prefix
    /// kills the remaining bits exactly as in the replication lane.
    #[inline]
    pub fn vprog_direct_input(&self, bitpos: usize, partial: u8, stretch: &[i16; 4096]) -> i16 {
        if self.mask & NUMCOL_VPROG == 0
            || !self.vprog_active
            || !prefix_matches(self.vprog_prediction, bitpos, partial)
        {
            return 0;
        }
        let h = self.vprog_votes.min(4096) as u64;
        let lift = (2047u64 * h) / (h + 8);
        let q = (2048 + lift).min(4095) as usize;
        let mag = stretch[q] as i32;
        if mag == 0 {
            0
        } else if bit_of(self.vprog_prediction, bitpos) == 1 {
            mag as i16
        } else {
            (-mag) as i16
        }
    }

    /// Exact-key vertical-progression input.  The byte-valued prediction is
    /// `previous-row byte + stable small delta modulo 256`; the binary table
    /// learns its bit reliability conditioned on frame, column, delta,
    /// predicted bit, and prefix agreement.
    #[inline]
    pub fn vprog_input(&mut self, bitpos: usize, partial: u8, bitctx: u8) -> Option<u16> {
        if self.mask & NUMCOL_VPROG == 0 || !self.vprog_active {
            self.vprog_table.mark_inactive();
            return None;
        }
        let pb = bit_of(self.vprog_prediction, bitpos) as u64;
        let pm = prefix_matches(self.vprog_prediction, bitpos, partial) as u64;
        let x = ((self.vprog_delta as u64) << 1) | pb;
        let key = lane_key(2, self.stride, self.col, x, 0, pm);
        self.vprog_table.prepare(key, true, bitctx);
        self.vprog_table.prediction_q12()
    }

    /// Exact-key carry-aware input.  The prediction is the prior-row target
    /// byte plus the exact propagated carry from the validated lower-byte
    /// addition chain.  Width and increment are key fields so independent
    /// integer fields in one record do not share evidence.
    #[inline]
    pub fn carry_input(&mut self, bitpos: usize, partial: u8, bitctx: u8) -> Option<u16> {
        if self.mask & NUMCOL_CARRY == 0 || !self.carry_active {
            self.carry_table.mark_inactive();
            return None;
        }
        let pb = bit_of(self.carry_prediction, bitpos) as u64;
        let pm = prefix_matches(self.carry_prediction, bitpos, partial) as u64;
        let x = ((self.carry_inc as u64) << 4) | ((self.carry_width as u64) << 1) | pb;
        let key = lane_key(3, self.stride, self.col, x, 0, pm);
        self.carry_table.prepare(key, true, bitctx);
        self.carry_table.prediction_q12()
    }

    /// Direct carry-chain evidence.  Confidence is shaped by the target
    /// column's causal vertical {0,+1} carry-shape evidence (`vert_total` is
    /// already maturity-gated), while exact lower-byte wrap validation is a
    /// hard prerequisite in `prepare`.  Thus noise columns with random
    /// vertical deltas remain inactive rather than being chased.
    #[inline]
    pub fn carry_direct_input(&self, bitpos: usize, partial: u8, stretch: &[i16; 4096]) -> i16 {
        if self.mask & NUMCOL_CARRY == 0
            || !self.carry_active
            || !prefix_matches(self.carry_prediction, bitpos, partial)
        {
            return 0;
        }
        let h = self.vert_total[self.col].min(4096) as u64;
        let lift = (2047u64 * h) / (h + 8);
        let q = (2048 + lift).min(4095) as usize;
        let mag = stretch[q] as i32;
        if mag == 0 {
            0
        } else if bit_of(self.carry_prediction, bitpos) == 1 {
            mag as i16
        } else {
            (-mag) as i16
        }
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        self.rep_table.update(bit);
        self.vprog_table.update(bit);
        self.carry_table.update(bit);
    }

    /// Reveal one complete byte.  Replication/vertical observations are made
    /// before inserting this byte into the causal ring, preserving the exact
    /// byte-boundary contract on both encode and decode.
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        // Byte-exact diagnostic for the prepare state of the byte just coded.
        // The next byte's prepare overwrites these fields, so this is the only
        // causal observation point; it has no feedback into any predictor.
        if self.rep_active && byte == self.rep_source {
            self.stat_rep_exact += 1;
        }
        if self.vprog_active && byte == self.vprog_prediction {
            self.stat_vprog_exact += 1;
        }
        if self.carry_active && byte == self.carry_prediction {
            self.stat_carry_exact += 1;
        }
        let r = self.det.active_length() as usize;
        if r != self.stride {
            self.stride = r;
            self.reset_column_stats();
        }
        if r != 0 && r <= MAX_COL && pos >= r {
            let col = pos % r;
            // Same-row replication evidence.  The source byte is already
            // decoded because lag <= col; the ring read is causal.
            for lag in 1..=col.min(MAX_LAG) {
                let was = self.pair_is_mature(col, lag);
                let source = self.det.byte_at(pos, lag);
                let total = self.rep_total[col][lag] + 1;
                self.rep_total[col][lag] = total;
                if byte == source {
                    self.rep_hits[col][lag] += 1;
                }
                if total > 1 && source != self.rep_prev_source[col][lag] {
                    self.rep_changes[col][lag] += 1;
                }
                self.rep_prev_source[col][lag] = source;
                let now = self.pair_is_mature(col, lag);
                if !was && now {
                    self.exact_rep_pairs += 1;
                } else if was && !now {
                    self.exact_rep_pairs = self.exact_rep_pairs.saturating_sub(1);
                }
            }

            // Vertical delta histogram used by both the low-byte progression
            // detector and the high-byte carry-compatibility shape test.
            let prev = self.det.byte_at(pos, r);
            let delta = (byte as i32 - prev as i32) & 255;
            self.vert_total[col] += 1;
            if delta < 16 {
                self.vert_delta_counts[col][delta as usize] += 1;
            }

            if !self.awake && self.exact_rep_pairs >= 3 && self.has_progression() {
                self.awake = true;
                self.wake_pos = pos;
            }
        }
        self.det.update_byte(byte, pos);
        self.stat_bytes += 1;
    }

    pub fn awake(&self) -> bool {
        self.awake
    }

    pub fn memory_bytes(&self) -> usize {
        self.det.cpos_len() * 16
            + self.det.ring_len()
            + self.rep_table.memory_bytes()
            + self.vprog_table.memory_bytes()
            + self.carry_table.memory_bytes()
            + (MAX_COL * (MAX_LAG + 1) * 3 + MAX_COL + MAX_COL * 16) * 4
            + MAX_COL * (MAX_LAG + 1)
    }

    pub fn report(&self) -> String {
        format!(
            "numcolmem={}B awake={} wakepos={} rlen={} bytes={} active={} rep={} vprog={} carry={} exact={}/{}/{} pairs={} mask=0x{:02x}",
            self.memory_bytes(),
            self.awake,
            self.wake_pos,
            self.stride,
            self.stat_bytes,
            self.stat_awake_bytes,
            self.stat_rep_active,
            self.stat_vprog_active,
            self.stat_carry_active,
            self.stat_rep_exact,
            self.stat_vprog_exact,
            self.stat_carry_exact,
            self.exact_rep_pairs,
            self.mask,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numeric_like_rows(rows: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut noise = 0x39u8;
        for i in 0..rows {
            noise = noise.wrapping_mul(73).wrapping_add(41);
            let counter = i as u32;
            let mult = (i as u32).wrapping_mul(7);
            let plus3 = (i as u32).wrapping_mul(3);
            out.extend_from_slice(&counter.to_le_bytes());
            out.extend_from_slice(&(mult as u16).to_le_bytes());
            out.push(noise);
            out.push((noise >> 6) & 3);
            out.extend_from_slice(b"ABC!");
            out.extend_from_slice(&plus3.to_le_bytes());
            out.extend_from_slice(&[noise, noise, noise, noise]);
            out.extend_from_slice(b"    ");
        }
        out
    }

    #[test]
    fn prefix_and_bit_helpers_are_msb_first() {
        let b = 0b1010_0110;
        assert_eq!(bit_of(b, 0), 1);
        assert_eq!(bit_of(b, 1), 0);
        assert_eq!(bit_of(b, 7), 0);
        assert!(prefix_matches(b, 0, 0));
        assert!(prefix_matches(b, 1, 1));
        assert!(prefix_matches(b, 4, 0b1010));
        assert!(!prefix_matches(b, 4, 0b1011));
    }

    #[test]
    fn detector_wakes_on_numeric_like_exact_replication() {
        let data = numeric_like_rows(64);
        let mut x = NumColExperts::new(NUMCOL_ALL);
        for (pos, &byte) in data.iter().enumerate() {
            x.update_byte(byte, pos);
        }
        assert!(x.awake(), "numeric-like exact replication should wake");
        assert_eq!(x.stride, 24);
    }

    #[test]
    fn flat_and_noise_data_do_not_wake() {
        let mut x = NumColExperts::new(NUMCOL_ALL);
        for pos in 0..8192usize {
            x.update_byte(0, pos);
        }
        assert!(!x.awake());
        let mut y = NumColExperts::new(NUMCOL_ALL);
        let mut v = 1u8;
        for pos in 0..8192usize {
            v = v.wrapping_mul(151).wrapping_add(17);
            y.update_byte(v, pos);
        }
        assert!(!y.awake());
    }
}
