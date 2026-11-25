//! Exact causal delimiter/closure-state experts.
//!
//! The incumbent text model contains a cmix-lineage additive nesting hash and
//! wikictx contains coarse wiki bracket depth/type bits.  Neither represents
//! the actual stack discipline needed at closure sites: which opener is
//! innermost, which byte sequence is expected to close it, how the opener
//! types are nested, whether a quote is open or escaped, and how long the
//! innermost span has been open.  This module exposes exactly that causal
//! state through four independent sleeping bit-history lanes:
//!
//! 1. `(expected closer, depth class, multi-byte closer progress)`;
//! 2. `(low bits of the exact bracket-type sequence hash, previous byte class)`;
//! 3. `(quote state/escape, nesting class, bar phase)`;
//! 4. `(expected closer, quantized distance since open, depth class)`.
//!
//! The state machine is deliberately exact rather than a markup parser.  ASCII
//! parentheses/square/braces form a bounded stack.  Consecutive `[[` and `{{`
//! are transformed in place into wiki-link/template entries and `{|` into a
//! wiki-table entry; their two-byte closers must complete before the entry is
//! removed.  Malformed input cannot trap or desynchronize the machine: closes
//! with no matching opener are ignored and mismatched nested closes use the
//! same deterministic top-down repair rule as the existing XML element stack.
//! Quote and bar state is likewise only causal state, not a claim about the
//! input language.  Every table is a sleeping `BinaryContextTable`: first-time
//! contexts contribute no mixer input, inactive lanes neither probe nor train,
//! and exact q12=2048 is forced to zero by the caller.

use crate::diet_experts::mix64;
use crate::text_experts::BinaryContextTable;

pub const BALANCE_OFF: u8 = 0;
pub const BALANCE_CLOSER_DEPTH: u8 = 1;
pub const BALANCE_SEQ_BYTECLASS: u8 = 2;
pub const BALANCE_QUOTE_NESTING: u8 = 4;
pub const BALANCE_OPEN_DISTANCE: u8 = 8;
pub const BALANCE_ALL: u8 =
    BALANCE_CLOSER_DEPTH | BALANCE_SEQ_BYTECLASS | BALANCE_QUOTE_NESTING | BALANCE_OPEN_DISTANCE;

const MAX_DEPTH: usize = 24;

const K_PAREN: u8 = 1;
const K_SQUARE: u8 = 2;
const K_BRACE: u8 = 3;
const K_WIKI_LINK: u8 = 4;
const K_WIKI_TEMPLATE: u8 = 5;
const K_WIKI_TABLE: u8 = 6;

const Q_NONE: u8 = 0;
const Q_SINGLE: u8 = 1;
const Q_DOUBLE: u8 = 2;

const CLOSER_NS: u64 = 0xBA1A_0000_C105_E001;
const SEQ_NS: u64 = 0xBA1A_0000_5E9B_E002;
const QUOTE_NS: u64 = 0xBA1A_0000_907E_E003;
const DIST_NS: u64 = 0xBA1A_0000_D157_E004;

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
            .wrapping_add(b.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(c.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
            .wrapping_add(namespace.rotate_left(23)),
    )
}

#[inline]
fn byte_class(c: u8) -> u64 {
    // Same partition as the text/wiki experts, so the byte-class bits have a
    // consistent meaning across structural lanes.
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

#[inline]
fn depth_class(depth: usize) -> u64 {
    match depth {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5..=7 => 5,
        8..=11 => 6,
        _ => 7,
    }
}

#[inline]
fn distance_class(distance: u64) -> u64 {
    match distance {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5..=7 => 5,
        8..=11 => 6,
        12..=15 => 7,
        16..=23 => 8,
        24..=31 => 9,
        32..=47 => 10,
        48..=63 => 11,
        64..=95 => 12,
        96..=127 => 13,
        128..=191 => 14,
        _ => 15,
    }
}

#[inline]
fn is_wiki_kind(kind: u8) -> bool {
    matches!(kind, K_WIKI_LINK | K_WIKI_TEMPLATE | K_WIKI_TABLE)
}

/// Causal delimiter/quote state and its four indirect bit-history tables.
///
/// `prepare_byte` snapshots keys while the state describes only bytes before
/// the current position.  The bit methods then fold in the paq bit-tree node.
/// `update_byte` is called only after the complete byte is known, so encoder
/// and decoder replay identical state without future knowledge.
pub struct BalanceExperts {
    mask: u8,

    // Bounded exact delimiter stack.  `seq_hashes[i]` is the hash chain after
    // entry `i`, so popping requires no recomputation or unrolling.
    kinds: [u8; MAX_DEPTH],
    open_pos: [u64; MAX_DEPTH],
    seq_hashes: [u64; MAX_DEPTH],
    depth: usize,

    // Quote state is independent of the delimiter stack.  `quote_escape` means
    // that the byte about to be coded is escaped by the preceding backslash.
    quote: u8,
    quote_escape: bool,
    // Lean norm/abs-bar phase.  This is suppressed inside wiki bracket spans
    // and inside quotes, where '|' is usually markup or literal text instead.
    bar_open: bool,

    position: u64,
    prev_byte: u8,
    prev2_byte: u8,
    last_byte: u8,
    have_last: bool,
    last_closer: u8,

    key_closer: u64,
    key_seq: u64,
    key_quote: u64,
    key_distance: u64,
    act_closer: bool,
    act_seq: bool,
    act_quote: bool,
    act_distance: bool,

    table_closer: BinaryContextTable,
    table_seq: BinaryContextTable,
    table_quote: BinaryContextTable,
    table_distance: BinaryContextTable,

    prepared_positions: u64,
    active_closer_positions: u64,
    active_seq_positions: u64,
    active_quote_positions: u64,
    active_distance_positions: u64,
    matched_closes: u64,
    wiki_opens: u64,
}

impl BalanceExperts {
    pub fn new(mask: u8) -> Self {
        Self {
            mask,
            kinds: [0; MAX_DEPTH],
            open_pos: [0; MAX_DEPTH],
            seq_hashes: [0; MAX_DEPTH],
            depth: 0,
            quote: Q_NONE,
            quote_escape: false,
            bar_open: false,
            position: 0,
            prev_byte: 0,
            prev2_byte: 0,
            last_byte: 0,
            have_last: false,
            last_closer: 0,
            key_closer: 0,
            key_seq: 0,
            key_quote: 0,
            key_distance: 0,
            act_closer: false,
            act_seq: false,
            act_quote: false,
            act_distance: false,
            // 2^14 two-way rows per lane: about 320 KiB each in the compact
            // count representation, small enough for a passenger experiment
            // while retaining enough exact-key capacity for repeated syntax.
            table_closer: BinaryContextTable::new(1 << 14, 2),
            table_seq: BinaryContextTable::new(1 << 14, 2),
            table_quote: BinaryContextTable::new(1 << 14, 2),
            table_distance: BinaryContextTable::new(1 << 14, 2),
            prepared_positions: 0,
            active_closer_positions: 0,
            active_seq_positions: 0,
            active_quote_positions: 0,
            active_distance_positions: 0,
            matched_closes: 0,
            wiki_opens: 0,
        }
    }

    #[inline]
    fn seq_hash(parent: u64, kind: u8, depth_one_based: usize) -> u64 {
        mix64(
            parent
                ^ (kind as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (depth_one_based as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
        )
    }

    #[inline]
    fn top_kind(&self) -> u8 {
        if self.depth == 0 {
            0
        } else {
            self.kinds[self.depth - 1]
        }
    }

    #[inline]
    fn has_kind(&self, kind: u8) -> bool {
        self.kinds[..self.depth].contains(&kind)
    }

    #[inline]
    fn has_wiki_open(&self) -> bool {
        self.kinds[..self.depth].iter().any(|&k| is_wiki_kind(k))
    }

    fn push(&mut self, kind: u8, open_position: u64) {
        if self.depth >= MAX_DEPTH {
            // Overflow is deterministic: the stack remains saturated and no
            // later close can resurrect bytes outside the bounded representation.
            return;
        }
        let parent = if self.depth == 0 {
            0
        } else {
            self.seq_hashes[self.depth - 1]
        };
        let depth1 = self.depth + 1;
        self.kinds[self.depth] = kind;
        self.open_pos[self.depth] = open_position;
        self.seq_hashes[self.depth] = Self::seq_hash(parent, kind, depth1);
        self.depth = depth1;
    }

    fn transform_top(&mut self, kind: u8, expected_open_pos: u64) -> bool {
        if self.depth == 0 {
            return false;
        }
        let idx = self.depth - 1;
        if self.open_pos[idx] != expected_open_pos {
            return false;
        }
        let parent = if idx == 0 {
            0
        } else {
            self.seq_hashes[idx - 1]
        };
        self.kinds[idx] = kind;
        self.seq_hashes[idx] = Self::seq_hash(parent, kind, self.depth);
        self.wiki_opens = self.wiki_opens.saturating_add(1);
        true
    }

    fn close_kind(&mut self, kind: u8) -> bool {
        let mut i = self.depth;
        while i > 0 {
            if self.kinds[i - 1] == kind {
                self.depth = i - 1;
                self.last_closer = kind;
                self.matched_closes = self.matched_closes.saturating_add(1);
                return true;
            }
            i -= 1;
        }
        false
    }

    /// Snapshot the per-byte lane keys.  Lanes are inactive outside their
    /// structural domain; this both reduces binary-input interference and
    /// avoids paying no-op table probes for bytes that carry no stack/quote
    /// state at all.
    pub fn prepare_byte(&mut self) {
        self.prepared_positions = self.prepared_positions.saturating_add(1);
        let top = self.top_kind();
        let dclass = depth_class(self.depth);

        let closer_progress = if self.depth == 0 || !self.have_last {
            0u64
        } else if top == K_WIKI_LINK && self.prev_byte == b']' {
            1
        } else if top == K_WIKI_TEMPLATE && self.prev_byte == b'}' {
            1
        } else if top == K_WIKI_TABLE && self.prev_byte == b'|' {
            1
        } else {
            0
        };

        // Lane 1: exactly the mission's (expected-closer, depth-class) key,
        // with one extra bit for whether the first byte of a two-byte wiki
        // closer has already been seen.
        self.act_closer = self.mask & BALANCE_CLOSER_DEPTH != 0 && self.depth != 0;
        let closer_state = (top as u64) | (dclass << 4) | (closer_progress << 8);
        self.key_closer = combine2(closer_state, 0, CLOSER_NS);
        if self.act_closer {
            self.active_closer_positions = self.active_closer_positions.saturating_add(1);
        }

        // Lane 2: low bits of the exact stack-type sequence hash plus the
        // class of the byte immediately before the byte being coded.  The
        // hash chain is order-sensitive and is restored exactly by pops.
        self.act_seq = self.mask & BALANCE_SEQ_BYTECLASS != 0 && self.depth != 0 && self.have_last;
        let seq_low = if self.depth == 0 {
            0
        } else {
            self.seq_hashes[self.depth - 1] & 0xFFFF
        };
        self.key_seq = combine2(seq_low, byte_class(self.last_byte), SEQ_NS);
        if self.act_seq {
            self.active_seq_positions = self.active_seq_positions.saturating_add(1);
        }

        // Lane 3: single/double quote state and escape bit against a compact
        // nesting class.  Bar phase is included as the Lean norm/abs-bar state;
        // wiki presence is separated so template/table pipes do not alias it.
        let qstate = match (self.quote, self.quote_escape) {
            (Q_NONE, _) => 0u64,
            (Q_SINGLE, false) => 1,
            (Q_DOUBLE, false) => 2,
            (Q_SINGLE, true) => 3,
            (Q_DOUBLE, true) => 4,
            _ => 0,
        };
        let nesting = dclass
            | ((top as u64) << 4)
            | ((self.bar_open as u64) << 8)
            | ((self.has_wiki_open() as u64) << 9)
            | ((self.last_closer as u64) << 10);
        self.act_quote = self.mask & BALANCE_QUOTE_NESTING != 0
            && (self.quote != Q_NONE || self.depth != 0 || self.bar_open);
        self.key_quote = combine2(qstate, nesting, QUOTE_NS);
        if self.act_quote {
            self.active_quote_positions = self.active_quote_positions.saturating_add(1);
        }

        // Lane 4: recency of the innermost opener.  Distance is measured in
        // already-coded bytes since that opener byte and capped into dense
        // small-span classes before exponential buckets.
        self.act_distance = self.mask & BALANCE_OPEN_DISTANCE != 0 && self.depth != 0;
        let distance = if self.depth == 0 {
            0
        } else {
            self.position.saturating_sub(self.open_pos[self.depth - 1])
        };
        let dist_state = distance_class(distance) | (closer_progress << 5);
        self.key_distance = combine3(top as u64, dist_state, dclass, DIST_NS);
        if self.act_distance {
            self.active_distance_positions = self.active_distance_positions.saturating_add(1);
        }

        // Activity is byte-invariant.  Mark dormant lanes once rather than
        // paying eight no-op associative probes and updates per byte.
        if !self.act_closer {
            self.table_closer.mark_inactive();
        }
        if !self.act_seq {
            self.table_seq.mark_inactive();
        }
        if !self.act_quote {
            self.table_quote.mark_inactive();
        }
        if !self.act_distance {
            self.table_distance.mark_inactive();
        }
    }

    pub fn closer_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_closer {
            return None;
        }
        self.table_closer
            .prepare(self.key_closer | 0xBA1A_C105_0000_0000, true, bitctx);
        self.table_closer.prediction_q12()
    }

    pub fn seq_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_seq {
            return None;
        }
        self.table_seq
            .prepare(self.key_seq | 0xBA1A_5E9B_0000_0000, true, bitctx);
        self.table_seq.prediction_q12()
    }

    pub fn quote_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_quote {
            return None;
        }
        self.table_quote
            .prepare(self.key_quote | 0xBA1A_907E_0000_0000, true, bitctx);
        self.table_quote.prediction_q12()
    }

    pub fn distance_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_distance {
            return None;
        }
        self.table_distance
            .prepare(self.key_distance | 0xBA1A_D157_0000_0000, true, bitctx);
        self.table_distance.prediction_q12()
    }

    /// Train every active lane at the bit-tree node prepared for the bit just
    /// revealed.  First-time contexts are inserted here but had no prediction.
    pub fn update_bit(&mut self, bit: u8) {
        if self.act_closer {
            self.table_closer.update(bit);
        }
        if self.act_seq {
            self.table_seq.update(bit);
        }
        if self.act_quote {
            self.table_quote.update(bit);
        }
        if self.act_distance {
            self.table_distance.update(bit);
        }
    }

    /// Reveal one complete byte and advance the causal stack/quote machines.
    pub fn update_byte(&mut self, byte: u8) {
        let pos = self.position;
        let p = self.prev_byte;
        let pp = self.prev2_byte;

        // Complete wiki two-byte closers before considering single-byte ASCII
        // closes.  A close searches top-down for its type; when nesting is
        // well formed that is simply the innermost entry, while malformed input
        // repairs deterministically instead of trapping the codec.
        let mut wiki_close_consumed = false;
        if byte == b']' && p == b']' && self.has_kind(K_WIKI_LINK) {
            wiki_close_consumed = self.close_kind(K_WIKI_LINK);
        } else if byte == b'}' && p == b'}' && self.has_kind(K_WIKI_TEMPLATE) {
            wiki_close_consumed = self.close_kind(K_WIKI_TEMPLATE);
        } else if byte == b'}' && p == b'|' && self.has_kind(K_WIKI_TABLE) {
            wiki_close_consumed = self.close_kind(K_WIKI_TABLE);
        }

        // Transform the opener pushed for the first byte of a wiki pair.  The
        // second byte itself is therefore not a second nested delimiter.  For
        // links, transformation is suppressed when an outer link is already
        // open: wiki links are non-nesting markup, and later bytes inside the
        // outer link should continue to identify that expected closer.
        let mut paired_open_consumed = false;
        if byte == b'[' && p == b'[' && pp != b'[' {
            let outer_link = self.depth >= 2 && self.kinds[..self.depth - 1].contains(&K_WIKI_LINK);
            if !outer_link
                && self.top_kind() == K_SQUARE
                && self.transform_top(K_WIKI_LINK, pos.saturating_sub(1))
            {
                paired_open_consumed = true;
            }
        } else if byte == b'{' && p == b'{' && pp != b'{' {
            if self.top_kind() == K_BRACE
                && self.transform_top(K_WIKI_TEMPLATE, pos.saturating_sub(1))
            {
                paired_open_consumed = true;
            }
        } else if byte == b'|' && p == b'{' {
            if self.top_kind() == K_BRACE && self.transform_top(K_WIKI_TABLE, pos.saturating_sub(1))
            {
                paired_open_consumed = true;
            }
        }

        match byte {
            b'(' => self.push(K_PAREN, pos),
            b'[' => {
                if !paired_open_consumed {
                    self.push(K_SQUARE, pos);
                }
            }
            b'{' => {
                if !paired_open_consumed {
                    self.push(K_BRACE, pos);
                }
            }
            b')' => {
                self.close_kind(K_PAREN);
            }
            b']' => {
                // Inside a wiki link the first ']' is only the potential first
                // byte of `]]`.  It must not close an outer ASCII bracket or
                // pop the transformed link entry prematurely.
                if !wiki_close_consumed && self.top_kind() != K_WIKI_LINK {
                    self.close_kind(K_SQUARE);
                }
            }
            b'}' => {
                // Template/table closers are sequence-valued.  A single '}' in
                // those states is content/malformation, not an ASCII-brace close.
                if !wiki_close_consumed
                    && self.top_kind() != K_WIKI_TEMPLATE
                    && self.top_kind() != K_WIKI_TABLE
                {
                    self.close_kind(K_BRACE);
                }
            }
            _ => {}
        }

        // Quote state.  A backslash inside an open quote escapes exactly the
        // next byte; outside quotes it has no special force.  Quotes do not
        // nest, and apostrophes are deliberately treated mechanically: whether
        // they are prose contractions or syntax is for the learned tables to
        // separate using the other context bits.
        if self.quote != Q_NONE {
            if self.quote_escape {
                self.quote_escape = false;
            } else if byte == b'\\' {
                self.quote_escape = true;
            } else if (self.quote == Q_SINGLE && byte == b'\'')
                || (self.quote == Q_DOUBLE && byte == b'"')
            {
                self.quote = Q_NONE;
            }
        } else if byte == b'\'' {
            self.quote = Q_SINGLE;
        } else if byte == b'"' {
            self.quote = Q_DOUBLE;
        }

        // Lean-style bar phase.  Wiki pipes (template separators, table close,
        // and the `{|` opener itself) and quoted pipes are excluded.  This is
        // intentionally a phase bit rather than a stack entry: abs/norm bars
        // pair without the nested type discipline of parentheses.
        let table_open_edge = byte == b'|' && p == b'{' && paired_open_consumed;
        if byte == b'|' && self.quote == Q_NONE && !self.has_wiki_open() && !table_open_edge {
            self.bar_open = !self.bar_open;
        }

        self.prev2_byte = p;
        self.prev_byte = byte;
        self.last_byte = byte;
        self.have_last = true;
        self.position = self.position.wrapping_add(1);
    }

    pub fn memory_bytes(&self) -> usize {
        self.table_closer.memory_bytes()
            + self.table_seq.memory_bytes()
            + self.table_quote.memory_bytes()
            + self.table_distance.memory_bytes()
    }

    pub fn report(&self) -> String {
        format!(
            "balancemem={}B balact={}/{}/{}/{} of{} closes={} wikiopens={}",
            self.memory_bytes(),
            self.active_closer_positions,
            self.active_seq_positions,
            self.active_quote_positions,
            self.active_distance_positions,
            self.prepared_positions,
            self.matched_closes,
            self.wiki_opens,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(b: &mut BalanceExperts, s: &[u8]) {
        for &x in s {
            b.prepare_byte();
            b.update_byte(x);
        }
    }

    #[test]
    fn ascii_stack_tracks_innermost_expected_closer_and_distance() {
        let mut b = BalanceExperts::new(BALANCE_ALL);
        feed(&mut b, b"a(x[yz");
        assert_eq!(b.depth, 2);
        assert_eq!(b.top_kind(), K_SQUARE);
        b.prepare_byte();
        assert!(b.act_closer);
        assert!(b.act_distance);
        feed(&mut b, b"])");
        assert_eq!(b.depth, 0);
        assert_eq!(b.matched_closes, 2);
        b.prepare_byte();
        assert!(!b.act_closer);
        assert!(!b.act_distance);
    }

    #[test]
    fn wiki_link_is_transformed_and_requires_double_close() {
        let mut b = BalanceExperts::new(BALANCE_ALL);
        feed(&mut b, b"x[[Main Page|label]");
        assert_eq!(b.depth, 1, "first close byte must not pop the link");
        assert_eq!(b.top_kind(), K_WIKI_LINK);
        b.prepare_byte();
        assert!(b.act_closer);
        feed(&mut b, b"]y");
        assert_eq!(b.depth, 0);
        assert_eq!(b.matched_closes, 1);
        assert_eq!(b.wiki_opens, 1);
    }

    #[test]
    fn wiki_template_and_table_have_distinct_types() {
        let mut b = BalanceExperts::new(BALANCE_ALL);
        feed(&mut b, b"{{cite|x}}");
        assert_eq!(b.depth, 0);
        assert_eq!(b.wiki_opens, 1);
        let mut b = BalanceExperts::new(BALANCE_ALL);
        feed(&mut b, b"{| class\n|}");
        assert_eq!(b.depth, 0);
        assert_eq!(b.wiki_opens, 1);
    }

    #[test]
    fn quote_escape_blocks_exactly_one_close() {
        let mut b = BalanceExperts::new(BALANCE_ALL);
        feed(&mut b, b"\"a\\");
        assert_eq!(b.quote, Q_DOUBLE);
        assert!(b.quote_escape);
        feed(&mut b, b"\"");
        assert_eq!(b.quote, Q_DOUBLE, "escaped quote must not close");
        assert!(!b.quote_escape);
        feed(&mut b, b"\"");
        assert_eq!(b.quote, Q_NONE);
    }

    #[test]
    fn first_use_of_active_context_is_sleeping() {
        let mut b = BalanceExperts::new(BALANCE_ALL);
        feed(&mut b, b"(");
        b.prepare_byte();
        assert!(b.act_closer);
        assert!(b.closer_input(1).is_none());
        b.update_bit(1);
        // The same key and bit node now has one observation and may participate.
        assert!(b.closer_input(1).is_some());
    }
}
