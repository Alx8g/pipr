//! Syntax-skeleton and quantized-context bit-history experts.
//!
//! These lanes are the integer, strictly causal form of the convergent
//! R-FUZZY/NORACLE hypothesis: when no exact order-4 continuation is available,
//! useful evidence may still exist in the *shape* of the recent syntax even
//! after identifiers, digits, or other substitution-prone bytes differ.  The
//! experts therefore key bit-history tables by deliberately lossy trailing
//! contexts instead of exact bytes.
//!
//! Every lane follows the sleeping indirect-expert discipline of the text and
//! wiki experts.  A bit-node context trains while asleep and contributes an
//! exactly zero mixer input until that same bit-node context already has
//! causal evidence.  Mixer weights are zero-initialized separately, so noisy
//! quantized evidence cannot tax cold start through a nonzero prior weight.
//!
//! The implementation keeps its own sixteen-byte causal ring.  This is small
//! and deliberately independent of the copy substrate: encoder and decoder
//! append the same revealed byte at the same byte boundary, and no future
//! plaintext is ever read.

use crate::diet_experts::mix64;
use crate::text_experts::BinaryContextTable;

pub const SYNSKEL_OFF: u8 = 0;
/// Byte-class skeletons at orders 4/6/8/12.  Classes are the deliberately
/// coarse alpha/digit/space/whitespace/XML-special/punctuation/high-bit/other
/// partition used by the existing text experts.
pub const SYNSKEL_CLASS: u8 = 1;
/// Run-collapsed byte-class skeletons.  Consecutive equal classes collapse to
/// one token with a four-class run length; lanes consume 4/5/6/8 such tokens.
pub const SYNSKEL_RUN: u8 = 2;
/// Landmark-only syntax frames.  Whitespace and ASCII punctuation are exact
/// landmarks; all other bytes matter only through quantized inter-landmark
/// distances.  Lanes use the last 1/2/3/4 landmarks in the 16-byte window.
pub const SYNSKEL_STRUCT: u8 = 3;
/// NORACLE-style semantic frame at orders 4/6/8/12: whitespace, punctuation,
/// operators, and delimiter identity are exact; alphanumeric bytes are reduced
/// to lowercase/uppercase/digit/UTF-8/other classes.
pub const SYNSKEL_FRAME: u8 = 4;
/// Masked exact-byte control variant at orders 4/6/8/12.  Most bytes remain
/// exact, while vowels, digits, UTF-8 high-bit bytes, and control bytes are
/// quantized.  This tests whether the useful substitution tolerance is really
/// the punctuation frame rather than generic exact-byte locality.
pub const SYNSKEL_MASKVD: u8 = 5;

pub const SYNSKEL_LANES: usize = 4;
pub const SYNSKEL_RAW_MAX_MODE: u8 = SYNSKEL_MASKVD;
/// Candidate self-describing recipe while the raw mode sweep is running.  The
/// container has only one feature bit, so noncanonical recipes remain raw
/// research streams rather than receiving branch-local namespace.
pub const SYNSKEL_CANONICAL: u8 = SYNSKEL_STRUCT;

const TRAIL_CAP: usize = 16;

#[inline]
fn byte_class(c: u8) -> u64 {
    // Same partition as text_experts/wikictx: alpha=1, digit=2, space=3,
    // other whitespace=4, XML-special punctuation=5, other punctuation=6,
    // high bit=7, other/control=0.
    if c.is_ascii_alphabetic() {
        1
    } else if c.is_ascii_digit() {
        2
    } else if c == b' ' {
        3
    } else if c == b'\n' || c == b'\r' || c == b'\t' {
        4
    } else if c == b'<' || c == b'>' || c == b'/' || c == b'=' || c == b'"' {
        5
    } else if c.is_ascii_punctuation() {
        6
    } else if c >= 0x80 {
        7
    } else {
        0
    }
}

/// NORACLE frame token: punctuation and whitespace survive exactly (offset by
/// eight), while substitution-prone alphanumeric input becomes one of five
/// small classes.  The exact-token range is deliberately disjoint from the
/// class ids.
#[inline]
fn frame_token(c: u8) -> u64 {
    if c.is_ascii_lowercase() {
        1
    } else if c.is_ascii_uppercase() {
        2
    } else if c.is_ascii_digit() {
        3
    } else if c >= 0x80 {
        4
    } else if c.is_ascii_whitespace() || c.is_ascii_punctuation() {
        8 + c as u64
    } else {
        5
    }
}

/// Vowel/digit-masked near-exact token.  This is intentionally closer to the
/// exact byte context than `frame_token`: consonants and all punctuation are
/// still exact, so a failure of this variant separates generic locality from
/// the punctuation-frame hypothesis.
#[inline]
fn maskvd_token(c: u8) -> u64 {
    let lc = c.to_ascii_lowercase();
    if matches!(lc, b'a' | b'e' | b'i' | b'o' | b'u') {
        if c.is_ascii_uppercase() {
            2
        } else {
            1
        }
    } else if c.is_ascii_digit() {
        3
    } else if c >= 0x80 {
        4
    } else if c < 0x20 || c == 0x7f {
        5
    } else {
        8 + c as u64
    }
}

#[inline]
fn sequence_key<F: Fn(u8) -> u64>(
    trail: &[u8; TRAIL_CAP],
    len: usize,
    order: usize,
    namespace: u64,
    token: F,
) -> u64 {
    debug_assert!(order <= len && order <= TRAIL_CAP);
    // Keep the recurrence simple and fixed-order.  The odd multiplier and the
    // lane namespace make leading-zero/length ambiguity impossible because a
    // lane is active only at its full order.
    let mut h = namespace;
    for &b in &trail[len - order..len] {
        h = h
            .wrapping_mul(0x100000001b3)
            .wrapping_add(token(b).wrapping_add(0x9e3779b97f4a7c15));
    }
    mix64(h ^ namespace.rotate_left(31))
}

#[inline]
fn class_sequence_key(trail: &[u8; TRAIL_CAP], len: usize, order: usize, namespace: u64) -> u64 {
    // 3-bit class tokens pack losslessly even at order 12.  The order is fixed
    // per lane and a leading class-zero ambiguity is removed by the marker bit.
    let mut packed = 1u64;
    for &b in &trail[len - order..len] {
        packed = (packed << 3) | byte_class(b);
    }
    mix64(packed ^ namespace)
}

#[inline]
fn distance_class(distance: u64) -> u64 {
    match distance {
        0 => 0,
        1..=4 => distance,
        5..=8 => 5,
        9..=16 => 6,
        _ => 7,
    }
}

#[inline]
fn run_length_class(runlen: u64) -> u64 {
    match runlen {
        0 | 1 => 0,
        2 => 1,
        3 => 2,
        _ => 3,
    }
}

#[inline]
fn is_landmark(c: u8) -> bool {
    c.is_ascii_whitespace() || c.is_ascii_punctuation()
}

#[inline]
fn is_delimiter_landmark(c: u8) -> bool {
    matches!(
        c,
        b'(' | b')'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'<'
            | b'>'
            | b'/'
            | b'\\'
            | b'|'
            | b'='
            | b':'
            | b';'
            | b','
            | b'.'
            | b'\n'
    )
}

/// Four sleeping indirect binary-context lanes keyed by quantized trailing
/// syntax.  `keys`/`active` are byte-invariant; BinaryContextTable folds the
/// bit-tree node into each exact key once per bit.
pub struct SynSkelExperts {
    mode: u8,
    trail: [u8; TRAIL_CAP],
    trail_len: usize,
    keys: [u64; SYNSKEL_LANES],
    active: [bool; SYNSKEL_LANES],
    tables: Vec<BinaryContextTable>,
    // Diagnostics only; never read by prediction or update logic.
    stat_bytes: u64,
    stat_active: [u64; SYNSKEL_LANES],
}

impl SynSkelExperts {
    pub fn new(mode: u8) -> Self {
        assert!((SYNSKEL_CLASS..=SYNSKEL_RAW_MAX_MODE).contains(&mode));
        // Long/high-order lanes receive the larger exact-key associative
        // tables because their fingerprints have the largest semantic entropy.
        // Logical memory is about 3.28 MiB total in compact-count form.
        let tables = vec![
            BinaryContextTable::new(1 << 15, 2),
            BinaryContextTable::new(1 << 15, 2),
            BinaryContextTable::new(1 << 16, 2),
            BinaryContextTable::new(1 << 15, 2),
        ];
        Self {
            mode,
            trail: [0; TRAIL_CAP],
            trail_len: 0,
            keys: [0; SYNSKEL_LANES],
            active: [false; SYNSKEL_LANES],
            tables,
            stat_bytes: 0,
            stat_active: [0; SYNSKEL_LANES],
        }
    }

    fn prepare_class(&mut self) {
        const ORDERS: [usize; SYNSKEL_LANES] = [4, 6, 8, 12];
        const NS: [u64; SYNSKEL_LANES] = [
            0x5159_0001_0000_0001,
            0x5159_0001_0000_0002,
            0x5159_0001_0000_0003,
            0x5159_0001_0000_0004,
        ];
        for lane in 0..SYNSKEL_LANES {
            let order = ORDERS[lane];
            self.active[lane] = self.trail_len >= order;
            self.keys[lane] = if self.active[lane] {
                class_sequence_key(&self.trail, self.trail_len, order, NS[lane])
            } else {
                0
            };
        }
    }

    fn prepare_token_frame(&mut self, masked_vowels: bool) {
        const ORDERS: [usize; SYNSKEL_LANES] = [4, 6, 8, 12];
        const NS_FRAME: [u64; SYNSKEL_LANES] = [
            0x5159_0004_0000_0001,
            0x5159_0004_0000_0002,
            0x5159_0004_0000_0003,
            0x5159_0004_0000_0004,
        ];
        const NS_MASKVD: [u64; SYNSKEL_LANES] = [
            0x5159_0005_0000_0001,
            0x5159_0005_0000_0002,
            0x5159_0005_0000_0003,
            0x5159_0005_0000_0004,
        ];
        for lane in 0..SYNSKEL_LANES {
            let order = ORDERS[lane];
            self.active[lane] = self.trail_len >= order;
            self.keys[lane] = if self.active[lane] {
                let ns = if masked_vowels {
                    NS_MASKVD[lane]
                } else {
                    NS_FRAME[lane]
                };
                sequence_key(
                    &self.trail,
                    self.trail_len,
                    order,
                    ns,
                    if masked_vowels {
                        maskvd_token
                    } else {
                        frame_token
                    },
                )
            } else {
                0
            };
        }
    }

    fn collapsed_class_tokens(&self) -> ([u64; TRAIL_CAP], usize) {
        let mut tokens = [0u64; TRAIL_CAP];
        let mut ntok = 0usize;
        let mut prev_class = u64::MAX;
        let mut runlen = 0u64;
        for &b in &self.trail[..self.trail_len] {
            let cl = byte_class(b);
            if cl == prev_class {
                runlen += 1;
            } else {
                if ntok != 0 {
                    let last = ntok - 1;
                    tokens[last] = (prev_class << 2) | run_length_class(runlen);
                }
                prev_class = cl;
                runlen = 1;
                ntok += 1;
            }
        }
        if ntok != 0 {
            let last = ntok - 1;
            tokens[last] = (prev_class << 2) | run_length_class(runlen);
        }
        (tokens, ntok)
    }

    fn prepare_run(&mut self) {
        const NEED: [usize; SYNSKEL_LANES] = [4, 5, 6, 8];
        const NS: [u64; SYNSKEL_LANES] = [
            0x5159_0002_0000_0001,
            0x5159_0002_0000_0002,
            0x5159_0002_0000_0003,
            0x5159_0002_0000_0004,
        ];
        let (tokens, ntok) = self.collapsed_class_tokens();
        for lane in 0..SYNSKEL_LANES {
            let need = NEED[lane];
            self.active[lane] = ntok >= need;
            if !self.active[lane] {
                self.keys[lane] = 0;
                continue;
            }
            // Token values fit in five bits, so even the order-8 lane packs
            // exactly in 41 bits including its marker.
            let mut packed = 1u64;
            for &tok in &tokens[ntok - need..ntok] {
                packed = (packed << 5) | tok;
            }
            self.keys[lane] = mix64(packed ^ NS[lane]);
        }
    }

    fn prepare_struct(&mut self) {
        const NEED: [usize; SYNSKEL_LANES] = [1, 2, 3, 4];
        const NS: [u64; SYNSKEL_LANES] = [
            0x5159_0003_0000_0001,
            0x5159_0003_0000_0002,
            0x5159_0003_0000_0003,
            0x5159_0003_0000_0004,
        ];
        // Collect landmark byte and backward distance from the next byte.  The
        // window cap makes distances bounded even before quantization.
        let mut lm_byte = [0u64; TRAIL_CAP];
        let mut lm_dist = [0u64; TRAIL_CAP];
        let mut lm_delim = [false; TRAIL_CAP];
        let mut nlm = 0usize;
        for (i, &b) in self.trail[..self.trail_len].iter().enumerate() {
            if is_landmark(b) {
                lm_byte[nlm] = b as u64;
                lm_dist[nlm] = (self.trail_len - i) as u64;
                lm_delim[nlm] = is_delimiter_landmark(b);
                nlm += 1;
            }
        }
        for lane in 0..SYNSKEL_LANES {
            let need = NEED[lane];
            self.active[lane] = nlm >= need;
            if !self.active[lane] {
                self.keys[lane] = 0;
                continue;
            }
            let start = nlm - need;
            let mut h = NS[lane];
            for j in start..nlm {
                // Exact landmark identity plus both absolute recency and
                // quantized spacing.  The delimiter bit separates bracket/XML
                // closure syntax from ordinary word-boundary whitespace while
                // retaining the latter as a landmark.
                let item =
                    lm_byte[j] | (distance_class(lm_dist[j]) << 8) | ((lm_delim[j] as u64) << 11);
                h = h
                    .wrapping_mul(0x100000001b3)
                    .wrapping_add(item.wrapping_add(0xC2B2AE3D27D4EB4F));
            }
            self.keys[lane] = mix64(h ^ NS[lane].rotate_left(27));
        }
    }

    /// Snapshot the four lane keys before the first bit of a byte.  The ring
    /// still contains only bytes before the current byte on both sides.
    pub fn prepare_byte(&mut self, pos: usize) {
        debug_assert_eq!(pos, self.stat_bytes as usize);
        match self.mode {
            SYNSKEL_CLASS => self.prepare_class(),
            SYNSKEL_RUN => self.prepare_run(),
            SYNSKEL_STRUCT => self.prepare_struct(),
            SYNSKEL_FRAME => self.prepare_token_frame(false),
            SYNSKEL_MASKVD => self.prepare_token_frame(true),
            _ => unreachable!(),
        }
        for lane in 0..SYNSKEL_LANES {
            self.stat_active[lane] += u64::from(self.active[lane]);
        }
    }

    /// Per-bit q12 prediction for one lane, or None for a sleeping/unseen
    /// bit-node context.
    #[inline]
    pub fn input(&mut self, lane: usize, bitctx: u8) -> Option<u16> {
        debug_assert!(lane < SYNSKEL_LANES);
        let key = self.keys[lane] | (0x5159_0000_0000_0000u64 + lane as u64);
        self.tables[lane].prepare(key, self.active[lane], bitctx);
        self.tables[lane].prediction_q12()
    }

    /// Train all four prepared bit-node histograms with the revealed bit.
    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        for table in &mut self.tables {
            table.update(bit);
        }
    }

    /// Append the fully revealed byte to the causal trailing-byte ring.
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        debug_assert_eq!(pos, self.stat_bytes as usize);
        if self.trail_len < TRAIL_CAP {
            self.trail[self.trail_len] = byte;
            self.trail_len += 1;
        } else {
            self.trail.copy_within(1..TRAIL_CAP, 0);
            self.trail[TRAIL_CAP - 1] = byte;
        }
        self.stat_bytes += 1;
    }

    pub fn memory_bytes(&self) -> usize {
        self.tables
            .iter()
            .map(BinaryContextTable::memory_bytes)
            .sum()
    }

    pub fn report(&self) -> String {
        format!(
            "synskelmem={}B mode={} active={}/{}/{}/{}",
            self.memory_bytes(),
            self.mode,
            self.stat_active[0],
            self.stat_active[1],
            self.stat_active[2],
            self.stat_active[3]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_skeleton_is_substitution_tolerant() {
        let mut a = SynSkelExperts::new(SYNSKEL_CLASS);
        let mut b = SynSkelExperts::new(SYNSKEL_CLASS);
        for &x in b"aaaa := ".iter() {
            a.update_byte(x, a.stat_bytes as usize);
        }
        for &x in b"bbbb := ".iter() {
            b.update_byte(x, b.stat_bytes as usize);
        }
        a.prepare_byte(a.stat_bytes as usize);
        b.prepare_byte(b.stat_bytes as usize);
        assert_ne!(a.trail, b.trail);
        assert_eq!(a.keys[3], b.keys[3]);
    }

    #[test]
    fn frame_preserves_punctuation_but_masks_identifier_identity() {
        let mut a = SynSkelExperts::new(SYNSKEL_FRAME);
        let mut b = SynSkelExperts::new(SYNSKEL_FRAME);
        for &x in b"foo := (x)".iter() {
            a.update_byte(x, a.stat_bytes as usize);
        }
        for &x in b"bar := (y)".iter() {
            b.update_byte(x, b.stat_bytes as usize);
        }
        a.prepare_byte(a.stat_bytes as usize);
        b.prepare_byte(b.stat_bytes as usize);
        assert_eq!(a.keys[2], b.keys[2]);
    }

    #[test]
    fn first_use_sleeps_and_trains() {
        let mut x = SynSkelExperts::new(SYNSKEL_CLASS);
        for &b in b"abcd".iter() {
            x.update_byte(b, x.stat_bytes as usize);
        }
        x.prepare_byte(4);
        assert!(x.input(0, 1).is_none());
        x.update_bit(1);
        x.prepare_byte(4);
        assert!(x.input(0, 1).is_some());
    }
}
