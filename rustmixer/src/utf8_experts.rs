//! Causal UTF-8/codepoint-structure experts.
//!
//! The codec's byte-order contexts often learn UTF-8 regularities implicitly,
//! but they must relearn them separately for every lead byte and surrounding
//! byte context.  This module makes the decoder state explicit instead: an
//! encoder/decoder-reproducible UTF-8 state machine tracks whether the current
//! byte is an expected continuation, which lead byte opened the sequence, the
//! strict first-continuation validity class, recent codepoint lengths, low
//! codepoint-bit recurrences, and broad Unicode-block transitions.
//!
//! The implementation is deliberately byte-fallback rather than lossy UTF-8
//! replacement.  Invalid or truncated sequences never panic and never consume
//! future bytes speculatively: when an expected continuation is contradicted,
//! the open sequence is abandoned and the just-revealed byte is reinterpreted
//! as a fresh byte token.  Strict RFC 3629 restrictions for overlong forms,
//! UTF-16 surrogates, and values above U+10FFFF are enforced through the first
//! continuation range.  No plaintext bytes are transformed; this is only a
//! causal context-state machine.
//!
//! Sleeping discipline is part of the mechanism definition.  No lane is active
//! before at least one valid multi-byte codepoint has completed, and any
//! invalid high-byte token permanently closes the family for the rest of the
//! stream.  This conservative mixed-encoding poison gate means pure-ASCII and
//! binary inputs replay the incumbent model bit-exactly (apart from the
//! transmitted feature bit), while malformed text degrades to ordinary byte
//! fallback rather than training structural noise.  The two rigid-sequence
//! lanes then activate only inside an open sequence.  The recency/script lanes activate only in a short causal
//! neighborhood of valid multi-byte codepoints.  All predictions use bounded
//! two-way associative BinaryContextTable instances keyed with the paq-style
//! bit-tree node, so untouched contexts contribute exact zero rather than a
//! smoothed opinion.

use crate::diet_experts::mix64;
use crate::text_experts::BinaryContextTable;

pub const UTF8_OFF: u8 = 0;
pub const UTF8_SEQPOS_LEADLEN: u8 = 1;
pub const UTF8_LEADCLASS_SEQPOS: u8 = 2;
pub const UTF8_CPLOW_RECENCY: u8 = 4;
pub const UTF8_SCRIPT_TRANSITION: u8 = 8;
pub const UTF8_ALL: u8 =
    UTF8_SEQPOS_LEADLEN | UTF8_LEADCLASS_SEQPOS | UTF8_CPLOW_RECENCY | UTF8_SCRIPT_TRANSITION;

const SEQ_NS: u64 = 0x7574_6638_5e71_0001;
const LEAD_NS: u64 = 0x7574_6638_1ead_0002;
const CPLOW_NS: u64 = 0x7574_6638_c910_0003;
const SCRIPT_NS: u64 = 0x7574_6638_5c21_0004;

#[inline]
fn combine2(a: u64, b: u64, namespace: u64) -> u64 {
    mix64(
        mix64(a ^ namespace)
            .wrapping_add(b)
            .wrapping_add(namespace.rotate_left(17)),
    )
}

#[inline]
fn sat_inc_u16(x: u16) -> u16 {
    x.saturating_add(1).min(255)
}

#[inline]
fn age_class(age: u32) -> u8 {
    match age {
        0 => 0,
        1..=2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        17..=32 => 5,
        33..=64 => 6,
        _ => 7,
    }
}

#[inline]
fn high64_class(high64: u8) -> u8 {
    match high64 {
        0..=1 => 0,
        2..=7 => 1,
        8..=31 => 2,
        _ => 3,
    }
}

#[inline]
fn ascii_run_class(run: u16) -> u8 {
    match run {
        0 => 0,
        1..=3 => 1,
        4..=15 => 2,
        _ => 3,
    }
}

/// Broad, deliberately small Unicode-block classes.  These are not intended
/// to be a complete script database; they are a cheap causal recency signal
/// for the dominant alphabetic/symbolic blocks appearing in benchmark text.
fn unicode_block_class(cp: u32) -> u8 {
    match cp {
        0x0000..=0x007F => 0,    // ASCII
        0x0080..=0x00FF => 1,    // Latin-1 supplement
        0x0100..=0x024F => 2,    // Latin extended-A/B (Polish and friends)
        0x0250..=0x02FF => 3,    // IPA/spacing modifier letters
        0x0300..=0x03FF => 4,    // combining marks + Greek/Coptic
        0x0400..=0x052F => 5,    // Cyrillic
        0x0530..=0x058F => 6,    // Armenian
        0x0590..=0x06FF => 7,    // Hebrew/Arabic
        0x0700..=0x0FFF => 8,    // Syriac/Indic/Southeast-Asian scripts
        0x1000..=0x1CFF => 9,    // Georgian/other alphabetic BMP blocks
        0x1D00..=0x1FFF => 10,   // phonetic/Latin/Greek extended
        0x2000..=0x206F => 11,   // general punctuation
        0x2070..=0x22FF => 12,   // super/subscripts, arrows, math operators
        0x2300..=0x2FFF => 13,   // technical/misc symbols, CJK punctuation
        0x3000..=0x9FFF => 14,   // CJK/kana/hangul-syllable core
        0xAC00..=0xD7AF => 14,   // Hangul syllables
        0x1F000..=0x1FAFF => 15, // emoji/pictographic supplementary planes
        _ => 9,
    }
}

/// A compact exact-enough lead-byte class.  Length-2 leads retain their exact
/// C2..DF index (30 classes), length-3 leads their exact E0..EF index, and
/// length-4 leads their exact F0..F4 value.  Invalid high-byte classes are
/// separated so binary/adversarial inputs cannot masquerade as valid text.
fn lead_class(byte: u8) -> u8 {
    match byte {
        0x80..=0xBF => 1, // isolated continuation byte
        0xC0..=0xC1 => 2, // always-overlong pseudo-lead
        0xC2..=0xDF => 8 + (byte - 0xC2),
        0xE0..=0xEF => 40 + (byte - 0xE0),
        0xF0..=0xF4 => 56 + (byte - 0xF0),
        0xF5..=0xFF => 3,
        _ => 0,
    }
}

#[inline]
fn lead_len(byte: u8) -> u8 {
    match byte {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    }
}

/// UTF-8 decoder state plus four sleeping bit-history lanes.
///
/// All `open_*` fields describe the sequence opened before the byte currently
/// being coded.  `open_consumed` is the number of bytes of that sequence already
/// revealed (one for the lead), so it is exactly the zero-based position of the
/// current byte in the sequence.  Zero means the current byte starts a new
/// byte token/codepoint.
pub struct Utf8Experts {
    mask: u8,

    seq_table: BinaryContextTable,
    lead_table: BinaryContextTable,
    cplow_table: BinaryContextTable,
    script_table: BinaryContextTable,

    open_len: u8,
    open_consumed: u8,
    open_cp: u32,
    open_lead_class: u8,
    cont_min: u8,
    cont_max: u8,
    constraint_class: u8,

    high_ring64: u64,
    high64: u8,
    high_recency: u16,
    cp_recency: u16,
    ascii_run: u16,
    high_seen: u64,
    valid_mb_seen: u64,
    invalid_events: u64,

    cp_events: u32,
    low6_last_cp: [u32; 64],
    last_cp_low6: u8,
    last_cp_low_age: u8,
    last_cp_len: u8,
    mb_run_len: u8,
    mb_run_count: u8,
    last_lead_len: u8,
    last_lead_class: u8,
    prev_block: u8,
    last_block: u8,

    seq_base: u64,
    seq_active: bool,
    lead_base: u64,
    lead_active: bool,
    cplow_base: u64,
    cplow_active: bool,
    script_base: u64,
    script_active: bool,

    stat_seq_bytes: u64,
    stat_lead_bytes: u64,
    stat_cplow_bytes: u64,
    stat_script_bytes: u64,
    stat_seq_inputs: u64,
    stat_lead_inputs: u64,
    stat_cplow_inputs: u64,
    stat_script_inputs: u64,
}

impl Utf8Experts {
    pub fn new(mask: u8) -> Self {
        Self {
            mask,
            // These contexts are low-cardinality by design.  2^12 exact-key
            // slots per family leave ample room for bit-node expansion while
            // keeping the whole family bounded at about 320 KiB of logical table memory.
            seq_table: BinaryContextTable::new(1 << 12, 2),
            lead_table: BinaryContextTable::new(1 << 12, 2),
            cplow_table: BinaryContextTable::new(1 << 12, 2),
            script_table: BinaryContextTable::new(1 << 12, 2),
            open_len: 0,
            open_consumed: 0,
            open_cp: 0,
            open_lead_class: 0,
            cont_min: 0x80,
            cont_max: 0xBF,
            constraint_class: 0,
            high_ring64: 0,
            high64: 0,
            high_recency: 255,
            cp_recency: 255,
            ascii_run: 0,
            high_seen: 0,
            valid_mb_seen: 0,
            invalid_events: 0,
            cp_events: 0,
            low6_last_cp: [0; 64],
            last_cp_low6: 0,
            last_cp_low_age: 0,
            last_cp_len: 0,
            mb_run_len: 0,
            mb_run_count: 0,
            last_lead_len: 0,
            last_lead_class: 0,
            prev_block: 0,
            last_block: 0,
            seq_base: 0,
            seq_active: false,
            lead_base: 0,
            lead_active: false,
            cplow_base: 0,
            cplow_active: false,
            script_base: 0,
            script_active: false,
            stat_seq_bytes: 0,
            stat_lead_bytes: 0,
            stat_cplow_bytes: 0,
            stat_script_bytes: 0,
            stat_seq_inputs: 0,
            stat_lead_inputs: 0,
            stat_cplow_inputs: 0,
            stat_script_inputs: 0,
        }
    }

    #[inline]
    fn awake(&self) -> bool {
        // One malformed high-byte token is strong evidence that the stream is
        // mixed-encoding/binary rather than clean UTF-8 text.  Falling back to
        // the incumbent byte model is deterministic, causal, and deliberately
        // conservative; correctness never depends on this predicate.
        self.valid_mb_seen != 0 && self.invalid_events == 0
    }

    /// Byte-boundary context derivation.  This reads only state describing
    /// bytes already coded; encoder and decoder execute it at the same point.
    pub fn prepare_byte(&mut self) {
        let awake = self.awake();
        let seqpos = self.open_consumed;
        let in_sequence = seqpos != 0;
        let dense = high64_class(self.high64);
        let cprecent = self.cp_recency;

        self.seq_active = awake && in_sequence && (self.mask & UTF8_SEQPOS_LEADLEN != 0);
        if self.seq_active {
            let packed = (seqpos as u64)
                | ((self.open_len as u64) << 2)
                | ((self.constraint_class as u64) << 5)
                | ((self.mb_run_count.min(7) as u64) << 8)
                | ((dense as u64) << 11);
            self.seq_base = combine2(packed, 0x5e90_0000_u64, SEQ_NS);
            self.stat_seq_bytes += 1;
        } else {
            self.seq_table.mark_inactive();
        }

        self.lead_active = awake && in_sequence && (self.mask & UTF8_LEADCLASS_SEQPOS != 0);
        if self.lead_active {
            let packed = (self.open_lead_class as u64)
                | ((seqpos as u64) << 6)
                | ((self.open_len as u64) << 8)
                | ((self.mb_run_count.min(7) as u64) << 11)
                | ((self.cp_recency.min(3) as u64) << 14)
                | ((dense as u64) << 16);
            self.lead_base = combine2(packed, 0x1ead_0000_u64, LEAD_NS);
            self.stat_lead_bytes += 1;
        } else {
            self.lead_table.mark_inactive();
        }

        self.cplow_active =
            awake && (in_sequence || cprecent <= 2) && (self.mask & UTF8_CPLOW_RECENCY != 0);
        if self.cplow_active {
            let packed = (self.last_cp_low6 as u64)
                | ((self.last_cp_low_age as u64) << 6)
                | ((self.last_cp_len as u64) << 9)
                | ((seqpos as u64) << 12)
                | ((cprecent.min(3) as u64) << 14)
                | ((dense as u64) << 16);
            self.cplow_base = combine2(packed, 0xc010_0000_u64, CPLOW_NS);
            self.stat_cplow_bytes += 1;
        } else {
            self.cplow_table.mark_inactive();
        }

        self.script_active =
            awake && (in_sequence || cprecent <= 4) && (self.mask & UTF8_SCRIPT_TRANSITION != 0);
        if self.script_active {
            let packed = (self.prev_block as u64)
                | ((self.last_block as u64) << 4)
                | ((self.mb_run_len as u64) << 8)
                | ((self.mb_run_count.min(7) as u64) << 11)
                | ((ascii_run_class(self.ascii_run) as u64) << 14)
                | ((seqpos as u64) << 16)
                | ((dense as u64) << 18);
            self.script_base = combine2(packed, 0x5c21_0000_u64, SCRIPT_NS);
            self.stat_script_bytes += 1;
        } else {
            self.script_table.mark_inactive();
        }
    }

    #[inline]
    pub fn seq_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.seq_active {
            return None;
        }
        self.seq_table.prepare(self.seq_base, true, bitctx);
        let out = self.seq_table.prediction_q12();
        if out.is_some() {
            self.stat_seq_inputs += 1;
        }
        out
    }

    #[inline]
    pub fn lead_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.lead_active {
            return None;
        }
        self.lead_table.prepare(self.lead_base, true, bitctx);
        let out = self.lead_table.prediction_q12();
        if out.is_some() {
            self.stat_lead_inputs += 1;
        }
        out
    }

    #[inline]
    pub fn cplow_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.cplow_active {
            return None;
        }
        self.cplow_table.prepare(self.cplow_base, true, bitctx);
        let out = self.cplow_table.prediction_q12();
        if out.is_some() {
            self.stat_cplow_inputs += 1;
        }
        out
    }

    #[inline]
    pub fn script_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.script_active {
            return None;
        }
        self.script_table.prepare(self.script_base, true, bitctx);
        let out = self.script_table.prediction_q12();
        if out.is_some() {
            self.stat_script_inputs += 1;
        }
        out
    }

    /// Train all per-bit tables on the just-revealed bit.  Inactive tables
    /// carry the externally visible dormant state and their update is a no-op.
    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        self.seq_table.update(bit);
        self.lead_table.update(bit);
        self.cplow_table.update(bit);
        self.script_table.update(bit);
    }

    #[inline]
    fn reset_open(&mut self) {
        self.open_len = 0;
        self.open_consumed = 0;
        self.open_cp = 0;
        self.open_lead_class = 0;
        self.cont_min = 0x80;
        self.cont_max = 0xBF;
        self.constraint_class = 0;
    }

    fn first_constraint(byte: u8) -> (u8, u8, u8) {
        match byte {
            0xE0 => (0xA0, 0xBF, 1),
            0xED => (0x80, 0x9F, 2),
            0xF0 => (0x90, 0xBF, 3),
            0xF4 => (0x80, 0x8F, 4),
            _ => (0x80, 0xBF, 0),
        }
    }

    fn complete_codepoint(&mut self, cp: u32, len: u8) {
        let low = (cp & 63) as u8;
        let slot = low as usize;
        // cp_events counts valid completed codepoints.  A zero age therefore
        // means no prior occurrence in the initialized state, exactly like the
        // other zero-initialized position tables in pipr.
        // Zero in low6_last_cp means "never seen".  Entries store the
        // one-based completed-codepoint index, so the age is measured in
        // valid-codepoint events without a phantom recurrence at stream start.
        let stored = self.low6_last_cp[slot];
        let age = if stored == 0 {
            0
        } else {
            self.cp_events.wrapping_sub(stored - 1)
        };
        self.last_cp_low6 = low;
        self.last_cp_low_age = age_class(age);
        self.low6_last_cp[slot] = self.cp_events.wrapping_add(1);
        self.cp_events = self.cp_events.wrapping_add(1);
        self.last_cp_len = len;

        let block = unicode_block_class(cp);
        self.prev_block = self.last_block;
        self.last_block = block;

        if len > 1 {
            self.valid_mb_seen += 1;
            if self.mb_run_len == len {
                self.mb_run_count = self.mb_run_count.saturating_add(1).min(7);
            } else {
                self.mb_run_len = len;
                self.mb_run_count = 1;
            }
        } else {
            self.mb_run_len = 0;
            self.mb_run_count = 0;
        }
    }

    fn invalid_token(&mut self) {
        self.invalid_events += 1;
        self.mb_run_len = 0;
        self.mb_run_count = 0;
        self.prev_block = self.last_block;
        self.last_block = 9;
        self.last_cp_len = 0;
    }

    /// Reinterpret a byte at a token boundary.  This function is also the
    /// byte-fallback restart used after an invalid continuation.
    fn start_byte(&mut self, byte: u8) -> bool {
        if byte < 0x80 {
            self.complete_codepoint(byte as u32, 1);
            return false;
        }
        let len = lead_len(byte);
        if len == 0 {
            self.invalid_token();
            return false;
        }
        self.open_len = len;
        self.open_consumed = 1;
        self.open_cp = match len {
            2 => (byte & 0x1F) as u32,
            3 => (byte & 0x0F) as u32,
            _ => (byte & 0x07) as u32,
        };
        self.open_lead_class = lead_class(byte);
        let (lo, hi, cc) = Self::first_constraint(byte);
        self.cont_min = lo;
        self.cont_max = hi;
        self.constraint_class = cc;
        self.last_lead_len = len;
        self.last_lead_class = self.open_lead_class;
        false
    }

    /// Reveal one completed byte at absolute stream position `pos`.  The ring
    /// position is the only use of `pos`; all decode state is otherwise derived
    /// solely from the byte sequence, so encoder/decoder replay is exact.
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        let mut completed_multibyte = false;
        if self.open_consumed != 0 {
            let valid_cont =
                (byte & 0xC0) == 0x80 && byte >= self.cont_min && byte <= self.cont_max;
            if valid_cont {
                self.open_cp = (self.open_cp << 6) | ((byte & 0x3F) as u32);
                self.open_consumed += 1;
                // Strict range restrictions apply only to the first continuation.
                self.cont_min = 0x80;
                self.cont_max = 0xBF;
                self.constraint_class = 0;
                if self.open_consumed == self.open_len {
                    let cp = self.open_cp;
                    let len = self.open_len;
                    self.reset_open();
                    self.complete_codepoint(cp, len);
                    completed_multibyte = true;
                }
            } else {
                // Byte fallback: the partial sequence is dead, then this same
                // revealed byte starts a fresh token.  ASCII bytes complete a
                // one-byte codepoint, valid leads open a new sequence, and
                // other invalid bytes become invalid single-byte tokens.
                self.invalid_token();
                self.reset_open();
                self.start_byte(byte);
            }
        } else {
            self.start_byte(byte);
        }

        let high = byte >= 0x80;
        if high {
            self.high_seen += 1;
            self.high_recency = 0;
        } else {
            self.high_recency = sat_inc_u16(self.high_recency);
        }
        if byte < 0x80 {
            self.ascii_run = self.ascii_run.saturating_add(1).min(255);
        } else {
            self.ascii_run = 0;
        }
        if completed_multibyte {
            self.cp_recency = 0;
        } else {
            self.cp_recency = sat_inc_u16(self.cp_recency);
        }

        let bit = 1u64 << (pos & 63);
        self.high_ring64 = (self.high_ring64 & !bit) | ((high as u64) << (pos & 63));
        self.high64 = self.high_ring64.count_ones() as u8;
    }

    pub fn memory_bytes(&self) -> usize {
        self.seq_table.memory_bytes()
            + self.lead_table.memory_bytes()
            + self.cplow_table.memory_bytes()
            + self.script_table.memory_bytes()
            + self.low6_last_cp.len() * 4
            + 8
    }

    pub fn report(&self) -> String {
        format!(
            "utf8mem={}B validcp={} invalid={} seqact={}/{} leadact={}/{} cplowact={}/{} scriptact={}/{}",
            self.memory_bytes(),
            self.valid_mb_seen,
            self.invalid_events,
            self.stat_seq_bytes,
            self.stat_seq_inputs,
            self.stat_lead_bytes,
            self.stat_lead_inputs,
            self.stat_cplow_bytes,
            self.stat_cplow_inputs,
            self.stat_script_bytes,
            self.stat_script_inputs,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(x: &mut Utf8Experts, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            x.prepare_byte();
            x.update_byte(b, i);
        }
    }

    #[test]
    fn pure_ascii_never_wakes() {
        let mut x = Utf8Experts::new(UTF8_ALL);
        feed(&mut x, b"hello plain ascii world\n");
        assert_eq!(x.valid_mb_seen, 0);
        assert!(!x.awake());
        x.prepare_byte();
        assert!(!x.seq_active && !x.lead_active && !x.cplow_active && !x.script_active);
    }

    #[test]
    fn valid_two_byte_sequence_opens_and_completes() {
        let mut x = Utf8Experts::new(UTF8_ALL);
        x.update_byte(0xC3, 0);
        assert_eq!(x.open_len, 2);
        assert_eq!(x.open_consumed, 1);
        x.prepare_byte();
        assert!(x.seq_active == false); // first sequence has not completed yet
        x.update_byte(0xA9, 1);
        assert_eq!(x.valid_mb_seen, 1);
        assert_eq!(x.open_consumed, 0);
        x.update_byte(0xC3, 2);
        x.prepare_byte();
        assert!(x.seq_active && x.lead_active && x.cplow_active && x.script_active);
    }

    #[test]
    fn strict_ranges_reject_overlong_surrogate_and_overflow() {
        for bad in [
            &[0xE0, 0x80, 0x80][..],       // overlong
            &[0xED, 0xA0, 0x80][..],       // surrogate
            &[0xF4, 0x90, 0x80, 0x80][..], // above U+10FFFF
            &[0xC0, 0x80][..],             // C0 is never a lead
        ] {
            let mut x = Utf8Experts::new(UTF8_ALL);
            feed(&mut x, bad);
            assert_eq!(x.valid_mb_seen, 0, "bad sequence accepted: {bad:02x?}");
            assert!(x.invalid_events != 0);
        }
        let mut good = Utf8Experts::new(UTF8_ALL);
        feed(&mut good, &[0xE0, 0xA0, 0x80]);
        assert_eq!(good.valid_mb_seen, 1);
    }

    #[test]
    fn invalid_token_poison_gate_falls_back_to_plain_byte_model() {
        let mut x = Utf8Experts::new(UTF8_ALL);
        // Complete one valid sequence, then corrupt the next one.  The state
        // remains causal and reproducible, but the expert family goes back to
        // exact-zero sleep instead of learning mixed-encoding noise.
        feed(&mut x, &[0xC3, 0xA9]);
        assert!(x.awake());
        feed(&mut x, &[0xC3, b'a', 0xC3]);
        assert!(!x.awake());
        x.prepare_byte();
        assert!(!x.seq_active && !x.lead_active && !x.cplow_active && !x.script_active);
    }

    #[test]
    fn invalid_sequence_byte_fallback_reprocesses_ascii_and_leads() {
        let mut x = Utf8Experts::new(UTF8_ALL);
        feed(&mut x, &[0xC3, b'a']);
        assert_eq!(x.valid_mb_seen, 0);
        assert_eq!(x.open_consumed, 0);

        let mut y = Utf8Experts::new(UTF8_ALL);
        feed(&mut y, &[0xC3, 0xC3, 0xA9]);
        assert_eq!(y.valid_mb_seen, 1);
        assert!(y.invalid_events >= 1);
    }
}
