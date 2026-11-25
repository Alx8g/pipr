//! GAPJOINT-lite and XWORD lexical-capture experts (R-TEXTGAP T3/T4).
//!
//! Both families are state-only causal text experts.  They share one small
//! tokenizer because the raid contexts use the same `curhash`/`prevhash`
//! lexical state, but their continuation tables and mixer lanes are
//! independent: either family can be disabled without changing the other.
//!
//! GAPJOINT-lite is a bounded pipr half-port of the paq8px word/gap joints
//! (`WordModelInfo.cpp`, the `word0`/`word1`/`gapToken` contexts).  Separator
//! tokens are rolling hashes of non-word bytes.  CR/LF are normalized to a
//! space in the hash and a run of consecutive whitespace contributes only its
//! first normalized byte, mirroring the raid's whitespace suppression rule.
//! The three canonical byte-continuation contexts are:
//!
//!   0. `(curhash,lastbyte,gapToken1)`
//!   1. `(gapToken0,prevhash,lastbyte)`
//!   2. `(curhash,prevhash,gapToken1,lenclass)`, where `lenclass`
//!      is the current partial-word length class
//!
//! XWORD is the small wiki lexical-capture mechanism.  It remembers the last
//! completed word hash when a wiki construct closes: `[[...]]` links, heading
//! `==` delimiters, and emphasis `''` delimiters.  The memories are overwritten
//! by the next corresponding close and are otherwise persistent causal topic
//! state.  The emitted contexts are:
//!
//!   3. `(curhash,linkword)`
//!   4. `(curhash,headingword,firstlinechar)`
//!   5. `(curhash,emphasisword)`
//!
//! All six experts use the same sleeping exact-key byte-continuation discipline
//! as the validated p26 text experts: first-time contexts train after the byte
//! is revealed but contribute exactly zero input while asleep.  Consequently a
//! family whose evidence never matures is bit-neutral rather than a smoothed
//! cold-start tax.

use crate::diet_experts::{mix64, SparseCountTable};
use crate::text_experts::{sleeping_byte_mass, SleepingByteExpert};

pub const GAPX_CONTEXTS: usize = 6;
pub const GAPX_GAP_CUR_LAST: usize = 0;
pub const GAPX_GAP_GAP_PREV_LAST: usize = 1;
pub const GAPX_GAP_JOINT_LEN: usize = 2;
pub const GAPX_XWORD_LINK: usize = 3;
pub const GAPX_XWORD_HEADING: usize = 4;
pub const GAPX_XWORD_EMPH: usize = 5;

const TABLE_SLOTS: usize = 1 << 16;
const TABLE_CAP: usize = 1;
const COUNT_MAX: u8 = 31;

#[inline]
fn is_word_byte(c: u8) -> bool {
    // Same lexical alphabet as the validated p26/p51 word state: ASCII
    // alphanumerics plus high bytes, case-folded for ASCII letters.
    c.is_ascii_alphanumeric() || c >= 0x80
}

#[inline]
fn word_byte(c: u8) -> u8 {
    c.to_ascii_lowercase()
}

#[inline]
fn update_word_hash(h: u64, c: u8) -> u64 {
    h.wrapping_mul(263 * 32).wrapping_add(c as u64)
}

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

/// Coarse current-word length class, shared in spirit with the sibling
/// CAPSTATE lexical microstate.  Exact low lengths retain the prefix-open
/// distinction; wider logarithmic buckets avoid fragmenting the already
/// high-dimensional word x word x gap joint.
#[inline]
fn lenclass(len: u32) -> u64 {
    match len {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4..=5 => 4,
        6..=9 => 5,
        10..=17 => 6,
        _ => 7,
    }
}

#[inline]
fn normalized_gap_byte(c: u8) -> u8 {
    // paq8px normalizes a newline inside a gap token to SPACE.  Treat CR the
    // same so CRLF text cannot create a separate newline dialect.
    if c == b'\n' || c == b'\r' {
        b' '
    } else {
        c
    }
}

#[inline]
fn is_gap_whitespace(c: u8) -> bool {
    // After newline normalization, spaces cover LF/CR.  Tabs are whitespace
    // for suppression but retain their distinct identity when they open a run.
    c == b' ' || c == b'\t'
}

fn table() -> SparseCountTable {
    SparseCountTable::with_key_bits(TABLE_SLOTS, TABLE_CAP, false, 64, COUNT_MAX)
}

fn inert_table() -> SparseCountTable {
    SparseCountTable::with_key_bits(16, 1, false, 64, COUNT_MAX)
}

/// Shared causal lexical/wiki state and the independent GAPJOINT/XWORD
/// continuation-table families.
pub struct GapXWordExperts {
    // ---- shared word/gap state
    cur_hash: u64,
    prev_hash: u64,
    cur_len: u32,
    gap0: u64,
    gap1: u64,
    gap_len: u32,
    gap_prev_ws: bool,
    last_byte: u8,
    have_last: bool,

    // ---- XWORD line/heading state.  This is only the first-significant-byte
    // state required by the raid context, not the sibling LINEMODEL column or
    // byte-above machinery.
    firstlinechar: u8,
    line_sig_seen: bool,
    line_initial_eq_run: u8,
    in_heading: bool,
    heading_last: u64,
    headingword: u64,

    // ---- XWORD link/emphasis state
    in_link: bool,
    link_last: u64,
    linkword: u64,
    in_emph: bool,
    emph_last: u64,
    emphword: u64,
    apostrophe_run: u8,

    // ---- sleeping byte continuation tables/experts
    pub table_gap_cur_last: SparseCountTable,
    pub table_gap_gap_prev_last: SparseCountTable,
    pub table_gap_joint_len: SparseCountTable,
    pub table_x_link: SparseCountTable,
    pub table_x_heading: SparseCountTable,
    pub table_x_emph: SparseCountTable,

    pub gap_cur_last: SleepingByteExpert,
    pub gap_gap_prev_last: SleepingByteExpert,
    pub gap_joint_len: SleepingByteExpert,
    pub x_link: SleepingByteExpert,
    pub x_heading: SleepingByteExpert,
    pub x_emph: SleepingByteExpert,

    use_gapjoint: bool,
    use_xword: bool,
}

impl GapXWordExperts {
    pub fn new(use_gapjoint: bool, use_xword: bool) -> Self {
        Self {
            cur_hash: 0,
            prev_hash: 0,
            cur_len: 0,
            gap0: 0,
            gap1: 0,
            gap_len: 0,
            gap_prev_ws: false,
            last_byte: 0,
            have_last: false,
            firstlinechar: 0,
            line_sig_seen: false,
            line_initial_eq_run: 0,
            in_heading: false,
            heading_last: 0,
            headingword: 0,
            in_link: false,
            link_last: 0,
            linkword: 0,
            in_emph: false,
            emph_last: 0,
            emphword: 0,
            apostrophe_run: 0,
            table_gap_cur_last: if use_gapjoint { table() } else { inert_table() },
            table_gap_gap_prev_last: if use_gapjoint { table() } else { inert_table() },
            table_gap_joint_len: if use_gapjoint { table() } else { inert_table() },
            table_x_link: if use_xword { table() } else { inert_table() },
            table_x_heading: if use_xword { table() } else { inert_table() },
            table_x_emph: if use_xword { table() } else { inert_table() },
            gap_cur_last: SleepingByteExpert::new(),
            gap_gap_prev_last: SleepingByteExpert::new(),
            gap_joint_len: SleepingByteExpert::new(),
            x_link: SleepingByteExpert::new(),
            x_heading: SleepingByteExpert::new(),
            x_emph: SleepingByteExpert::new(),
            use_gapjoint,
            use_xword,
        }
    }

    /// Snapshot all byte-boundary context keys while the state describes only
    /// the already-coded prefix.  This function probes but never mutates the
    /// continuation tables.
    pub fn prepare_byte(&mut self) {
        let last = if self.have_last { self.last_byte } else { 0 };

        // GAPJOINT 0: exact current partial word x exact last byte x the gap
        // that introduced this word.  While inside a word gap1 is that
        // introducing separator token because gap0 is reset at word start.
        let act0 = self.use_gapjoint && self.cur_len != 0;
        let key0 = combine3(self.cur_hash, last as u64, self.gap1, 0x6A019A60A0000001u64);
        self.gap_cur_last
            .prepare(key0, act0, &mut self.table_gap_cur_last);

        // GAPJOINT 1: exact current partial separator token x last completed
        // word x exact last byte.  This lane is active only inside a gap; it
        // predicts separator continuation and the first byte of the next word.
        let in_gap = self.cur_len == 0 && self.gap_len != 0;
        let act1 = self.use_gapjoint && in_gap && self.prev_hash != 0;
        let key1 = combine3(
            self.gap0,
            self.prev_hash,
            last as u64,
            0x6A029A60A0000002u64,
        );
        self.gap_gap_prev_last
            .prepare(key1, act1, &mut self.table_gap_gap_prev_last);

        // GAPJOINT 2: current word x previous word x introducing gap x coarse
        // current-word length class.  This is the same lenclass terminology as
        // the sibling CAPSTATE lexical microstate: exact low prefix positions,
        // then widening logarithmic classes.
        let act2 = self.use_gapjoint && self.cur_len != 0 && self.prev_hash != 0;
        let key2 = combine4(
            self.cur_hash,
            self.prev_hash,
            self.gap1,
            lenclass(self.cur_len),
            0x6A039A60A0000003u64,
        );
        self.gap_joint_len
            .prepare(key2, act2, &mut self.table_gap_joint_len);

        // XWORD lexical memories.  Curhash is sufficient to identify the
        // prefix position in almost every case; the raid contexts therefore
        // deliberately do not add lenclass to the link/emphasis lanes.
        let in_word = self.cur_len != 0;
        let act_link = self.use_xword && in_word && self.linkword != 0;
        let key_link = combine2(self.cur_hash, self.linkword, 0x9A60100000000001u64);
        self.x_link
            .prepare(key_link, act_link, &mut self.table_x_link);

        let act_heading =
            self.use_xword && in_word && self.headingword != 0 && self.firstlinechar != 0;
        let key_heading = combine3(
            self.cur_hash,
            self.headingword,
            self.firstlinechar as u64,
            0x9A60200000000002u64,
        );
        self.x_heading
            .prepare(key_heading, act_heading, &mut self.table_x_heading);

        let act_emph = self.use_xword && in_word && self.emphword != 0;
        let key_emph = combine2(self.cur_hash, self.emphword, 0x9A60300000000003u64);
        self.x_emph
            .prepare(key_emph, act_emph, &mut self.table_x_emph);
    }

    /// Evaluate one prepared expert as byte-interval mass.  This wrapper keeps
    /// the fixed.rs integration compact and exactly mirrors the p26 sleeping
    /// byte-expert distribution shape.
    #[inline]
    pub fn mass(
        expert: &SleepingByteExpert,
        table: &SparseCountTable,
        backoff_mass: f64,
        lo: usize,
        hi: usize,
    ) -> f64 {
        sleeping_byte_mass(expert, table, backoff_mass, lo, hi)
    }

    /// Train every prepared context on the fully revealed byte, including
    /// first-time sleeping contexts, then advance the causal lexical/wiki
    /// state.  Encoder and decoder call this in exactly the same bit position.
    pub fn update_byte(&mut self, byte: u8) {
        self.gap_cur_last.update(&mut self.table_gap_cur_last, byte);
        self.gap_gap_prev_last
            .update(&mut self.table_gap_gap_prev_last, byte);
        self.gap_joint_len
            .update(&mut self.table_gap_joint_len, byte);
        self.x_link.update(&mut self.table_x_link, byte);
        self.x_heading.update(&mut self.table_x_heading, byte);
        self.x_emph.update(&mut self.table_x_emph, byte);

        // ---- shared word/gap tokenizer.  A completed word is reported to
        // open wiki constructs before the delimiter can close them, so a
        // construct ending immediately after a word still captures that word.
        if is_word_byte(byte) {
            if self.cur_len == 0 {
                // Beginning of a word: the just-finished separator token
                // becomes gapToken1 and gapToken0 restarts at zero.  While in
                // the word, gap1 is therefore exactly the introducing gap.
                self.gap1 = self.gap0;
                self.gap0 = 0;
                self.gap_len = 0;
                self.gap_prev_ws = false;
            }
            self.cur_hash = update_word_hash(self.cur_hash, word_byte(byte));
            self.cur_len = (self.cur_len + 1).min(255);
        } else {
            if self.cur_len != 0 {
                let completed = self.cur_hash;
                self.prev_hash = completed;
                self.cur_hash = 0;
                self.cur_len = 0;
                if self.in_link {
                    self.link_last = completed;
                }
                if self.in_heading {
                    self.heading_last = completed;
                }
                if self.in_emph {
                    self.emph_last = completed;
                }
            }

            let norm = normalized_gap_byte(byte);
            let ws = is_gap_whitespace(norm);
            if !(ws && self.gap_prev_ws) {
                // Whitespace-run suppression: a consecutive whitespace run is
                // one token element regardless of its physical length.  Other
                // punctuation bytes, including repeated punctuation, remain
                // exact elements of the rolling separator token.
                self.gap0 = update_word_hash(self.gap0, norm);
            }
            self.gap_prev_ws = ws;
            self.gap_len = (self.gap_len + 1).min(255);
        }

        // ---- first-significant-character and heading-delimiter state.
        // LF/CR both terminate the line.  This deliberately tracks only the
        // first significant byte, not columns or byte-above state.
        if byte == b'\n' || byte == b'\r' {
            self.firstlinechar = 0;
            self.line_sig_seen = false;
            self.line_initial_eq_run = 0;
            self.in_heading = false;
        } else {
            let significant = byte != b' ' && byte != b'\t';
            if !self.line_sig_seen && significant {
                self.firstlinechar = byte;
                self.line_sig_seen = true;
                self.line_initial_eq_run = if byte == b'=' { 1 } else { 0 };
            } else if self.line_sig_seen
                && self.firstlinechar == b'='
                && self.line_initial_eq_run != 0
                && !self.in_heading
            {
                if byte == b'=' {
                    self.line_initial_eq_run = self.line_initial_eq_run.saturating_add(1);
                } else {
                    // Opening ==...== run ended.  At least two equals signs
                    // arm the heading lexical capture; a single '=' is plain
                    // text and never enters this state.
                    if self.line_initial_eq_run >= 2 {
                        self.in_heading = true;
                        self.heading_last = 0;
                    }
                    self.line_initial_eq_run = 0;
                }
            }
        }

        // ---- wiki construct close detection.  Bracket pairs are edge
        // detected from the already revealed byte stream.  The first close
        // byte may have completed a word above; the second one performs the
        // actual capture here.
        if byte == b'[' && self.have_last && self.last_byte == b'[' {
            self.in_link = true;
            self.link_last = 0;
        } else if self.in_link && byte == b']' && self.have_last && self.last_byte == b']' {
            self.linkword = self.link_last;
            self.in_link = false;
        }

        // Emphasis uses run-edge detection: the second apostrophe in a run
        // toggles the state, while a third apostrophe (bold) does not toggle
        // it back.  Thus both ''italic'' and '''bold''' capture their final
        // completed word without treating intra-word apostrophes as markup.
        if byte == b'\'' {
            self.apostrophe_run = self.apostrophe_run.saturating_add(1);
            if self.apostrophe_run == 2 {
                if self.in_emph {
                    self.emphword = self.emph_last;
                    self.in_emph = false;
                } else {
                    self.in_emph = true;
                    self.emph_last = 0;
                }
            }
        } else {
            self.apostrophe_run = 0;
        }

        // Heading close is the second '=' of a delimiter run after heading
        // text has started.  The first '=' may have completed the last heading
        // word above, so capture is exact at this point.
        if self.in_heading && byte == b'=' && self.have_last && self.last_byte == b'=' {
            self.headingword = self.heading_last;
            self.in_heading = false;
        }

        self.last_byte = byte;
        self.have_last = true;
    }

    pub fn memory_report(&self) -> String {
        format!(
            "gapxword gapcur={}B gapgap={}B gapjoint={}B xlink={}B xhead={}B xemph={}B",
            self.table_gap_cur_last.fixed_memory_bytes(),
            self.table_gap_gap_prev_last.fixed_memory_bytes(),
            self.table_gap_joint_len.fixed_memory_bytes(),
            self.table_x_link.fixed_memory_bytes(),
            self.table_x_heading.fixed_memory_bytes(),
            self.table_x_emph.fixed_memory_bytes(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_token_newline_and_whitespace_are_normalized() {
        let mut x = GapXWordExperts::new(true, false);
        for &b in b"alpha \n\r beta".iter() {
            x.prepare_byte();
            x.update_byte(b);
        }
        // At the start of beta the introducing gap is a single normalized
        // whitespace element, not four distinct physical bytes.
        assert_ne!(x.gap1, 0);
        assert_eq!(x.gap0, 0);
        let mut y = GapXWordExperts::new(true, false);
        for &b in b"alpha beta".iter() {
            y.prepare_byte();
            y.update_byte(b);
        }
        assert_eq!(x.gap1, y.gap1);
    }

    #[test]
    fn xword_link_captures_last_completed_word_at_close() {
        let mut x = GapXWordExperts::new(false, true);
        for &b in b"before [[Alpha Beta]] after".iter() {
            x.prepare_byte();
            x.update_byte(b);
        }
        assert_ne!(x.linkword, 0);
        assert!(!x.in_link);
    }

    #[test]
    fn xword_heading_captures_last_completed_word_at_close() {
        let mut x = GapXWordExperts::new(false, true);
        for &b in b"lead\n== Heading Topic ==\ntail".iter() {
            x.prepare_byte();
            x.update_byte(b);
        }
        assert_ne!(x.headingword, 0);
        assert!(!x.in_heading);
    }

    #[test]
    fn xword_emphasis_edge_detection_accepts_bold_runs() {
        let mut x = GapXWordExperts::new(false, true);
        for &b in b"a '''Important''' b".iter() {
            x.prepare_byte();
            x.update_byte(b);
        }
        assert_ne!(x.emphword, 0);
        assert!(!x.in_emph);
    }
}
