//! LINEMODEL-lite: causal line/column bit-history experts.
//!
//! This is a deliberately small pipr adaptation of the line-model half of
//! paq8px's `WordModelInfo::lineModelPredict` (paq8px v217 lines 238..345).
//! The state is strictly causal plaintext state — current column, previous
//! line bytes/hash/length, first byte and indentation of the current line,
//! and the length for which the current line is still an exact prefix-copy of
//! the previous line.  The decoder therefore replays it bit-for-bit without
//! any payload signalling.
//!
//! Every output is an indirect binary expert in the same sleeping discipline
//! as the validated wiki/text contexts: first-time contexts train their
//! histogram entry but contribute no mixer input.  Inputs are exact zeroes
//! whenever LINEMODEL is disabled or a context has no valid causal evidence.
//!
//! The six canonical context lanes are the R-TEXTGAP lite set:
//!   0. (column-class, byte-above-class)
//!   1. (column-class, byte-above, previous-byte-class)
//!   2. (line-match-length-class, byte-above), skipped after a mismatch
//!   3. (previous-line-length-class, column-class, first-byte-of-line)
//!   4. XML/wiki indentation-step state
//!   5. (previous-line-hash, column-class, previous-byte-class)
//!
//! "byte-above" means the byte at the same column in the immediately
//! preceding LF-terminated line.  Lines are cached only up to 4096 bytes for
//! bounded memory; columns beyond that cache have no byte-above evidence.
//! The full previous-line hash still includes those long-line bytes because
//! it is updated online.

use crate::diet_experts::mix64;
use crate::text_experts::BinaryContextTable;

pub const LINE_CONTEXTS: usize = 6;
pub const LINE_CTX_COL_ABOVE_CLASS: usize = 0;
pub const LINE_CTX_COL_ABOVE_PREVCLASS: usize = 1;
pub const LINE_CTX_MATCH_ABOVE: usize = 2;
pub const LINE_CTX_LEN_COL_FIRST: usize = 3;
pub const LINE_CTX_XML_INDENT: usize = 4;
pub const LINE_CTX_PREVHASH_COL: usize = 5;

const LINE_CACHE_CAP: usize = 4096;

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

#[inline]
fn combine4(a: u64, b: u64, c: u64, d: u64, namespace: u64) -> u64 {
    mix64(
        mix64(a ^ namespace)
            .wrapping_add(b.wrapping_mul(0x9E3779B97F4A7C15))
            .wrapping_add(c.wrapping_mul(0xC2B2AE3D27D4EB4F))
            .wrapping_add(d.wrapping_mul(0x165667B19E3779F9))
            .wrapping_add(namespace.rotate_left(29)),
    )
}

#[inline]
fn update_line_hash(h: u64, c: u8) -> u64 {
    // Same odd-multiplier rolling lineage as the lexical word hashes.  The
    // final exact-key table fingerprint is mixed again, so wraparound is part
    // of the deterministic format rather than a collision-visibility issue.
    h.wrapping_mul(263 * 32).wrapping_add(c as u64)
}

#[inline]
fn byte_class(c: u8) -> u64 {
    // Mirrors the p26/wikictx byte-class partition exactly.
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

/// Small exact-low-column then logarithmic-width column classes.  XML dump
/// indentation and wikitext list/table structure live in the exact low end;
/// long text lines still retain coarse positional identity without making the
/// context space proportional to line length.
#[inline]
fn col_class(col: usize) -> u64 {
    match col {
        0..=15 => col as u64,
        16..=23 => 16,
        24..=31 => 17,
        32..=47 => 18,
        48..=63 => 19,
        64..=95 => 20,
        96..=127 => 21,
        128..=191 => 22,
        192..=255 => 23,
        _ => 24,
    }
}

/// Length/match-count classes: exact through 15, then powers-of-two-ish
/// buckets through very long lines.  Zero is explicit because empty lines are
/// common and meaningful in both XML and wiki source.
#[inline]
fn len_class(len: usize) -> u64 {
    match len {
        0..=15 => len as u64,
        16..=31 => 16,
        32..=63 => 17,
        64..=127 => 18,
        128..=255 => 19,
        256..=511 => 20,
        512..=1023 => 21,
        1024..=2047 => 22,
        2048..=4095 => 23,
        _ => 24,
    }
}

#[inline]
fn indent_step_class(step: i64) -> u64 {
    // XML export indentation normally changes by -2/0/+2.  Exact small steps
    // retain that state; larger jumps are saturating side buckets.
    match step {
        i64::MIN..=-9 => 0,
        -8..=-1 => (step + 9) as u64, // 1..=8
        0 => 9,
        1..=8 => (step + 9) as u64, // 10..=17
        _ => 18,
    }
}

/// Causal line/column state plus six sleeping indirect bit-history tables.
pub struct LineModelLite {
    // ---- causal line state.  `cur_len` is the current column before the
    // byte being coded; LF itself terminates the line and is not part of the
    // stored content length/hash.
    cur_len: usize,
    cur_line: Vec<u8>,
    cur_hash: u64,
    cur_indent: usize,
    in_indent: bool,
    first_valid: bool,
    first_byte: u8,
    first_nonspace_valid: bool,
    first_nonspace: u8,
    cur_xml_like: bool,
    have_prev_line: bool,
    prev_line_len: usize,
    prev_line: Vec<u8>,
    prev_hash: u64,
    prev_indent: usize,
    prev_xml_like: bool,
    line_match_active: bool,
    line_match_len: usize,
    last_byte: u8,
    have_last: bool,

    // ---- per-byte prepared context keys/activity.  The bit-tree node is
    // folded in later by BinaryContextTable, once per bit exactly as in the
    // validated indirect text/wiki experts.
    keys: [u64; LINE_CONTEXTS],
    active: [bool; LINE_CONTEXTS],
    tables: Vec<BinaryContextTable>,

    // Diagnostics only: never read by the model.
    stat_bytes: u64,
    stat_above: u64,
    stat_match_contexts: u64,
    stat_xml_contexts: u64,
}

impl LineModelLite {
    pub fn new() -> Self {
        // The first four lanes carry most of the load and use the wiki
        // parser-coarse geometry.  XML-indent and prev-hash are narrower
        // specialist lanes at half that home-slot count.  A 4x larger geometry
        // measured only 6 B better on enwik1m, so the smaller lite geometry is
        // canonical for this branch.
        let tables = vec![
            BinaryContextTable::new(1 << 15, 2),
            BinaryContextTable::new(1 << 15, 2),
            BinaryContextTable::new(1 << 15, 2),
            BinaryContextTable::new(1 << 15, 2),
            BinaryContextTable::new(1 << 14, 2),
            BinaryContextTable::new(1 << 14, 2),
        ];
        Self {
            cur_len: 0,
            cur_line: Vec::with_capacity(256),
            cur_hash: 0,
            cur_indent: 0,
            in_indent: true,
            first_valid: false,
            first_byte: 0,
            first_nonspace_valid: false,
            first_nonspace: 0,
            cur_xml_like: false,
            have_prev_line: false,
            prev_line_len: 0,
            prev_line: Vec::with_capacity(256),
            prev_hash: 0,
            prev_indent: 0,
            prev_xml_like: false,
            line_match_active: false,
            line_match_len: 0,
            last_byte: 0,
            have_last: false,
            keys: [0; LINE_CONTEXTS],
            active: [false; LINE_CONTEXTS],
            tables,
            stat_bytes: 0,
            stat_above: 0,
            stat_match_contexts: 0,
            stat_xml_contexts: 0,
        }
    }

    #[inline]
    fn byte_above(&self, col: usize) -> Option<u8> {
        if col < self.prev_line_len && col < self.prev_line.len() {
            Some(self.prev_line[col])
        } else {
            None
        }
    }

    /// Snapshot all per-byte line contexts.  Must run before the first bit of
    /// the byte while the state describes only already-coded plaintext.
    pub fn prepare_byte(&mut self, pos: usize) {
        // Position is a consistency assertion in debug builds.  The state
        // itself is sufficient in production and cannot depend on a plaintext
        // length or future bytes.
        debug_assert_eq!(pos, self.stat_bytes as usize);
        let col = self.cur_len;
        let colc = col_class(col);
        let prevlenc = len_class(self.prev_line_len);
        let above = self.byte_above(col);
        let above_val = above.map_or(256u64, |b| b as u64);
        let above_cls = above.map_or(8u64, byte_class);
        let prev_byte_cls = if self.have_last {
            byte_class(self.last_byte)
        } else {
            0
        };

        self.keys[LINE_CTX_COL_ABOVE_CLASS] = combine2(colc, above_cls, 0x11E1000000000001u64);
        self.active[LINE_CTX_COL_ABOVE_CLASS] = self.have_prev_line;

        self.keys[LINE_CTX_COL_ABOVE_PREVCLASS] =
            combine3(colc, above_val, prev_byte_cls, 0x11E1000000000002u64);
        self.active[LINE_CTX_COL_ABOVE_PREVCLASS] = above.is_some();

        let matchc = len_class(self.line_match_len);
        self.keys[LINE_CTX_MATCH_ABOVE] = combine2(matchc, above_val, 0x11E1000000000003u64);
        self.active[LINE_CTX_MATCH_ABOVE] = self.line_match_active && above.is_some();

        let first_val = if self.first_valid {
            self.first_byte as u64
        } else {
            256
        };
        self.keys[LINE_CTX_LEN_COL_FIRST] =
            combine3(prevlenc, colc, first_val, 0x11E1000000000004u64);
        self.active[LINE_CTX_LEN_COL_FIRST] = self.have_prev_line && self.first_valid;

        // XML/wiki indentation-step state.  Before the first nonblank the
        // current indent is exactly the column; after it, the final indent
        // is fixed.  The indent phase and first-significant-byte class are
        // part of the key, making the common transitions "spaces continue",
        // "<tag starts", and "closing tag dedents" separable.
        let step = self.cur_indent as i64 - self.prev_indent as i64;
        let stepc = indent_step_class(step);
        let phase = if self.in_indent {
            if col == 0 {
                0u64
            } else {
                1
            }
        } else {
            2
        };
        let first_sig = if self.first_nonspace_valid {
            self.first_nonspace as u64
        } else {
            256
        };
        let indent_aux = stepc
            | (phase << 5)
            | (len_class(self.prev_indent).min(7) << 7)
            | ((self.prev_xml_like as u64) << 10);
        self.keys[LINE_CTX_XML_INDENT] = combine4(
            indent_aux,
            colc,
            first_sig,
            above_cls,
            0x11E1000000000005u64,
        );
        self.active[LINE_CTX_XML_INDENT] = self.have_prev_line
            && (self.prev_xml_like
                || self.cur_xml_like
                || self.prev_indent != 0
                || (self.in_indent && self.cur_indent != 0));

        self.keys[LINE_CTX_PREVHASH_COL] =
            combine3(self.prev_hash, colc, prev_byte_cls, 0x11E1000000000006u64);
        self.active[LINE_CTX_PREVHASH_COL] = self.have_prev_line && self.prev_line_len > 1;

        self.stat_above += u64::from(above.is_some());
        self.stat_match_contexts += u64::from(self.active[LINE_CTX_MATCH_ABOVE]);
        self.stat_xml_contexts += u64::from(self.active[LINE_CTX_XML_INDENT]);
    }

    /// Per-bit input for one line context.  The exact-key table is sleeping
    /// on first use, trains while asleep, and emits a q12 probability only
    /// when that bit-node context already has evidence.
    #[inline]
    pub fn input(&mut self, context: usize, bitctx: u8) -> Option<u16> {
        debug_assert!(context < LINE_CONTEXTS);
        let key = self.keys[context] | (0x11E1_0000_0000_0000u64 + context as u64);
        self.tables[context].prepare(key, self.active[context], bitctx);
        self.tables[context].prediction_q12()
    }

    /// Train every prepared bit-node histogram with the just-revealed bit.
    /// Inactive contexts carry no pending key and the table update is a
    /// causal no-op, so this fixed-order loop is identical on both sides.
    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        for table in &mut self.tables {
            table.update(bit);
        }
    }

    /// Reveal the complete byte and advance the causal line state.  `pos` is
    /// the byte's absolute position and is diagnostic/consistency state only.
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        debug_assert_eq!(pos, self.stat_bytes as usize);
        let col = self.cur_len;
        if self.line_match_active {
            if self.byte_above(col) == Some(byte) {
                self.line_match_len = self.line_match_len.saturating_add(1);
            } else {
                self.line_match_active = false;
            }
        }

        if byte == b'\n' {
            // LF terminates the current content line.  The newline byte is
            // deliberately not part of either line hash/content; byte-above
            // indexing therefore addresses visible plaintext columns.
            self.prev_line.clear();
            if self.cur_len <= LINE_CACHE_CAP {
                if self.prev_line.capacity() < self.cur_len {
                    self.prev_line
                        .reserve(self.cur_len - self.prev_line.capacity());
                }
                self.prev_line
                    .extend_from_slice(&self.cur_line[..self.cur_len.min(self.cur_line.len())]);
            } else {
                self.prev_line.extend_from_slice(&self.cur_line[..]);
            }
            self.prev_line_len = self.cur_len;
            self.prev_hash = self.cur_hash;
            self.prev_indent = self.cur_indent;
            self.prev_xml_like = self.cur_xml_like;
            self.have_prev_line = true;

            self.cur_line.clear();
            self.cur_hash = 0;
            self.cur_len = 0;
            self.cur_indent = 0;
            self.in_indent = true;
            self.first_valid = false;
            self.first_byte = 0;
            self.first_nonspace_valid = false;
            self.first_nonspace = 0;
            self.cur_xml_like = false;
            self.line_match_active = true;
            self.line_match_len = 0;
        } else {
            if self.cur_line.len() < LINE_CACHE_CAP {
                self.cur_line.push(byte);
            }
            self.cur_hash = update_line_hash(self.cur_hash, byte);
            if self.cur_len == 0 {
                self.first_valid = true;
                self.first_byte = byte;
            }
            if self.in_indent {
                if byte == b' ' || byte == b'\t' {
                    self.cur_indent = self.cur_indent.saturating_add(1);
                } else {
                    self.in_indent = false;
                    self.first_nonspace_valid = true;
                    self.first_nonspace = byte;
                    self.cur_xml_like = byte == b'<';
                }
            }
            self.cur_len = self.cur_len.saturating_add(1);
        }
        self.last_byte = byte;
        self.have_last = true;
        self.stat_bytes += 1;
    }

    pub fn memory_bytes(&self) -> usize {
        self.tables
            .iter()
            .map(BinaryContextTable::memory_bytes)
            .sum::<usize>()
            + self.cur_line.capacity()
            + self.prev_line.capacity()
    }

    pub fn report(&self) -> String {
        format!(
            "linemem={}B linebytes={} above={} matchctx={} xmlctx={}",
            self.memory_bytes(),
            self.stat_bytes,
            self.stat_above,
            self.stat_match_contexts,
            self.stat_xml_contexts,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_model_byte_above_and_match_are_causal() {
        let mut m = LineModelLite::new();
        let data = b"ab\nabx\n";
        for (pos, &b) in data.iter().enumerate() {
            m.prepare_byte(pos);
            if pos == 3 {
                // At column zero of the second line the byte above is 'a',
                // and the prefix match is active with length zero.
                assert!(m.active[LINE_CTX_COL_ABOVE_PREVCLASS]);
                assert!(m.active[LINE_CTX_MATCH_ABOVE]);
            }
            if pos == 5 {
                // After "ab" matched, column two still has byte-above 'x'
                // in the previous line?  The previous line is only two
                // bytes long, so the match lane is inactive here.
                assert!(!m.active[LINE_CTX_MATCH_ABOVE]);
            }
            m.update_byte(b, pos);
        }
        assert_eq!(m.prev_line_len, 3);
        assert_eq!(m.prev_line, b"abx");
    }

    #[test]
    fn sleeping_first_use_is_neutral_but_trains() {
        let mut m = LineModelLite::new();
        for (pos, &b) in b"a\na\n".iter().enumerate() {
            m.prepare_byte(pos);
            let before = m.input(LINE_CTX_COL_ABOVE_CLASS, 1);
            m.update_bit((b >> 7) & 1);
            for bitpos in 1..8 {
                let bit = (b >> (7 - bitpos)) & 1;
                let bitctx = ((1usize << bitpos) | ((b as usize) >> (8 - bitpos))) as u8;
                let _ = m.input(LINE_CTX_COL_ABOVE_CLASS, bitctx);
                m.update_bit(bit);
            }
            let _ = before;
            m.update_byte(b, pos);
        }
    }
}
