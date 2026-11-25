//! enwik structural-context experts (p51-wikictx).
//!
//! State-only bit-history mixer inputs mined from the R-WIKI intelligence
//! summary: they cost zero payload bytes because every context is a pure
//! function of the already-coded prefix, reproduced exactly by the decoder.
//! Three independently gated families live here:
//!
//! 1. `WIKI_PARSER`: an XML/wiki parser-state machine.  Position classes are
//!    the XML element zone (title/text/comment/numeric-metadata/other),
//!    inside-tag-markup, inside XML comment, wiki bracket-stack type/depth
//!    (`[[`/`{{`/`{|` nesting), first-significant-character line type
//!    (heading/list/table/plain), and line phase.  Two indirect bit-history
//!    tables are fed: a coarse exact small-state key and a fine key that adds
//!    the innermost element hash, column class, and exact bracket depth.
//!
//! 2. `WIKI_ENTITY`: entity-aware contexts.  Positions inside `&quot;`,
//!    `&lt;`, `&gt;`, `&amp;` (and generic `&xyz;`/`&#123;` sequences) are
//!    highly predictable; the key is (position after `&`, partial entity
//!    hash).
//!
//! 3. `WIKI_STEM`: stemmed word-type streams lite.  A lowercase word
//!    tokenizer with crude suffix stripping (s/es/ed/ing/ly/tion) and
//!    closed-class flags (the/a/an/in/of/to/and/or/with/for/on/at/by/from)
//!    feeds a current-stem-hash bit context and a previous-stem-hash bit
//!    context, analogous to the p26 word experts but stemmed and in the
//!    indirect bit-history domain rather than byte distributions.
//!
//! All tables reuse the cmix-lineage `BinaryContextTable` indirect machinery:
//! a sleeping exact-key two-way associative bit-count table consulted once
//! per bit-tree node with the paq-style leading-one partial byte in the key.
//! First-time contexts contribute exactly zero mixer input, so a useless
//! context family cannot hide behind smoothing.

use crate::diet_experts::mix64;
use crate::text_experts::BinaryContextTable;

/// Feature-mask bit for the parser-state family (coarse + fine tables).
pub const WIKI_PARSER: u8 = 1;
/// Feature-mask bit for the entity-position family.
pub const WIKI_ENTITY: u8 = 2;
/// Feature-mask bit for the stemmed word-type family.
pub const WIKI_STEM: u8 = 4;
/// Full composition mask; the only nonzero mask representable in the
/// self-describing grand-v6 extension byte (0x10).
pub const WIKI_ALL: u8 = WIKI_PARSER | WIKI_ENTITY | WIKI_STEM;

#[inline]
fn update_word_hash(h: u64, c: u8) -> u64 {
    // Same recurrence as the p26 lexical state (cmix words_[1] lineage).
    h.wrapping_mul(263 * 32).wrapping_add(c as u64)
}

/// Const-evaluable copy of the tag-name hash so element identity tests are
/// exact matches against the same recurrence the runtime parser accumulates.
const fn whash(s: &[u8]) -> u64 {
    let mut h = 0u64;
    let mut i = 0usize;
    while i < s.len() {
        h = h.wrapping_mul(263 * 32).wrapping_add(s[i] as u64);
        i += 1;
    }
    h
}

const T_TITLE: u64 = whash(b"title");
const T_TEXT: u64 = whash(b"text");
const T_COMMENT: u64 = whash(b"comment");
const T_ID: u64 = whash(b"id");
const T_TIMESTAMP: u64 = whash(b"timestamp");
const T_USERNAME: u64 = whash(b"username");
const T_IP: u64 = whash(b"ip");
const T_SITENAME: u64 = whash(b"sitename");
const T_BASE: u64 = whash(b"base");
const T_GENERATOR: u64 = whash(b"generator");
const T_NAMESPACE: u64 = whash(b"namespace");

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
fn byte_class(c: u8) -> u64 {
    // Mirrors the p26 text-expert class partition exactly.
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

// Wiki bracket stack entry types.
const BR_LINK: u8 = 1; // [[
const BR_TEMPLATE: u8 = 2; // {{
const BR_TABLE: u8 = 3; // {|

// XML element zones (coarse position class).
const ZONE_OUTSIDE: u64 = 0;
const ZONE_TITLE: u64 = 1;
const ZONE_TEXT: u64 = 2;
const ZONE_COMMENT: u64 = 3;
const ZONE_NUMMETA: u64 = 4; // id/timestamp: digit-and-punct dense content
const ZONE_NAMEMETA: u64 = 5; // username/ip: name-like metadata
const ZONE_SITEMETA: u64 = 6; // sitename/base/generator/namespace content
const ZONE_OTHERMETA: u64 = 7; // inter-element whitespace and misc structure
const ZONE_MARKUP: u64 = 8; // inside <...> tag markup itself
const ZONE_XMLCOMMENT: u64 = 9; // inside <!-- ... -->

// Line types assigned from the first significant character of the line.
const LT_NONE: u8 = 0;
const LT_HEADING: u8 = 1; // '='
const LT_TABLEISH: u8 = 2; // '{' or '|'
const LT_LISTISH: u8 = 3; // '*' '#' ':' ';'
const LT_PLAIN: u8 = 4;

// Line phases.
const LP_COL0: u8 = 0; // no bytes yet this line
const LP_LEADBLANK: u8 = 1; // only spaces/tabs so far this line
const LP_MID: u8 = 2; // first significant byte already consumed

/// Suffix list for the crude stemmer, longest first.  Exactly the mission
/// set; one strip maximum, and a stem of at least three characters must
/// survive (otherwise the word counts as unstemmed).
const SUFFIXES: &[&[u8]] = &[b"tion", b"ing", b"es", b"ed", b"ly", b"s"];

const CLOSED_CLASS: &[&[u8]] = &[
    b"the", b"a", b"an", b"in", b"of", b"to", b"and", b"or", b"with", b"for", b"on", b"at", b"by",
    b"from",
];

/// Strip at most one crude suffix from `word[..len]`; returns
/// (stem_len, suffix_id) where suffix_id is 1-based index into the mission
/// ordering (s=1, es=2, ed=3, ing=4, ly=5, tion=6) or zero when unstemmed.
fn crude_stem(word: &[u8], len: usize) -> (usize, u8) {
    debug_assert!(len <= word.len());
    for (i, suf) in SUFFIXES.iter().enumerate() {
        let sl = suf.len();
        if len > sl && len - sl >= 3 && word[len - sl..len] == **suf {
            // Map SUFFIXES order back onto the mission numbering.
            let id = match *suf {
                b"s" => 1,
                b"es" => 2,
                b"ed" => 3,
                b"ing" => 4,
                b"ly" => 5,
                b"tion" => 6,
                _ => unreachable!(),
            };
            let _ = i;
            return (len - sl, id);
        }
    }
    (len, 0)
}

fn stem_hash(word: &[u8], len: usize) -> u64 {
    let mut h = 0u64;
    for &c in &word[..len] {
        h = update_word_hash(h, c);
    }
    h
}

fn is_closed_class(word: &[u8], len: usize) -> bool {
    CLOSED_CLASS
        .iter()
        .any(|w| w.len() == len && **w == word[..len])
}

/// Causal wiki/XML structural state and its indirect bit-history tables.
///
/// Every field is updated only from revealed bytes, so the decoder replays
/// the identical sequence.  `prepare_byte` snapshots context keys once per
/// byte while the state describes only the already-coded prefix; the per-bit
/// `*_input` methods fold in the bit-tree node exactly like the p26 indirect
/// text expert.
pub struct WikiCtxExperts {
    // ---- XML element state
    in_xml_tag: bool,
    tag_reading_name: bool,
    tag_closing: bool,
    tag_hash: u64,
    tag_len: u32,
    stack: [u64; 8],
    depth: usize,
    in_xml_comment: bool,
    last4: u32,
    prev_byte: u8,
    prev2_byte: u8,

    // ---- line state
    line_phase: u8,
    line_type: u8,
    eq_run: u8,      // leading '=' run length since first significant byte, saturated at 3
    eq_prefix: bool, // still inside the uninterrupted leading '=' run
    col: u32,

    // ---- wiki bracket stack
    br_stack: [u8; 6],
    br_depth: usize,

    // ---- entity state
    ent_pos: u8,
    ent_hash: u64,

    // ---- stem/word state
    cur_buf: [u8; 32],
    cur_len: usize, // total current-word length, saturating at 63
    cur_firstcap: bool,
    cur_digit: bool,
    prev1_stem: u64,
    prev1_type: u8,
    prev1_suffix: u8,
    prev2_stem: u64,
    prev2_type: u8,
    have_prev_word: bool,
    last_byte: u8,
    have_last: bool,

    // ---- prepared per-byte keys
    key_coarse: u64,
    key_fine: u64,
    key_entity: u64,
    key_stem_cur: u64,
    key_stem_prev: u64,
    act_coarse: bool,
    act_fine: bool,
    act_entity: bool,
    act_stem_cur: bool,
    act_stem_prev: bool,

    // ---- indirect bit-history tables
    table_coarse: BinaryContextTable,
    table_fine: BinaryContextTable,
    table_entity: BinaryContextTable,
    table_stem_cur: BinaryContextTable,
    table_stem_prev: BinaryContextTable,

    use_parser: bool,
    use_entity: bool,
    use_stem: bool,
}

impl WikiCtxExperts {
    pub fn new(mask: u8) -> Self {
        Self {
            in_xml_tag: false,
            tag_reading_name: false,
            tag_closing: false,
            tag_hash: 0,
            tag_len: 0,
            stack: [0; 8],
            depth: 0,
            in_xml_comment: false,
            last4: 0,
            prev_byte: 0,
            prev2_byte: 0,
            line_phase: LP_COL0,
            line_type: LT_NONE,
            eq_run: 0,
            eq_prefix: false,
            col: 0,
            br_stack: [0; 6],
            br_depth: 0,
            ent_pos: 0,
            ent_hash: 0,
            cur_buf: [0; 32],
            cur_len: 0,
            cur_firstcap: false,
            cur_digit: false,
            prev1_stem: 0,
            prev1_type: 0,
            prev1_suffix: 0,
            prev2_stem: 0,
            prev2_type: 0,
            have_prev_word: false,
            last_byte: 0,
            have_last: false,
            key_coarse: 0,
            key_fine: 0,
            key_entity: 0,
            key_stem_cur: 0,
            key_stem_prev: 0,
            act_coarse: false,
            act_fine: false,
            act_entity: false,
            act_stem_cur: false,
            act_stem_prev: false,
            table_coarse: BinaryContextTable::new(1 << 15, 2),
            table_fine: BinaryContextTable::new(1 << 17, 2),
            table_entity: BinaryContextTable::new(1 << 14, 2),
            table_stem_cur: BinaryContextTable::new(1 << 17, 2),
            table_stem_prev: BinaryContextTable::new(1 << 16, 2),
            use_parser: mask & WIKI_PARSER != 0,
            use_entity: mask & WIKI_ENTITY != 0,
            use_stem: mask & WIKI_STEM != 0,
        }
    }

    #[inline]
    fn zone(&self) -> u64 {
        if self.in_xml_comment {
            return ZONE_XMLCOMMENT;
        }
        if self.in_xml_tag {
            return ZONE_MARKUP;
        }
        if self.depth == 0 {
            return ZONE_OUTSIDE;
        }
        match self.stack[self.depth - 1] {
            T_TITLE => ZONE_TITLE,
            T_TEXT => ZONE_TEXT,
            T_COMMENT => ZONE_COMMENT,
            T_ID | T_TIMESTAMP => ZONE_NUMMETA,
            T_USERNAME | T_IP => ZONE_NAMEMETA,
            T_SITENAME | T_BASE | T_GENERATOR | T_NAMESPACE => ZONE_SITEMETA,
            _ => ZONE_OTHERMETA,
        }
    }

    /// Snapshot all per-byte context keys.  Must run before the first bit of
    /// the byte while the state describes only the already-coded prefix.
    pub fn prepare_byte(&mut self) {
        // ---- parser coarse key: exact small-state bitfield, namespaced.
        let zone = self.zone();
        let wtop = if self.br_depth == 0 {
            0u64
        } else {
            self.br_stack[self.br_depth - 1] as u64
        };
        let wdep_class = match self.br_depth {
            0 => 0u64,
            1 => 1,
            _ => 2,
        };
        let coarse_bits = zone
            | (wtop << 4)
            | (wdep_class << 6)
            | ((self.line_type as u64) << 8)
            | ((self.line_phase as u64) << 11);
        self.key_coarse = combine2(coarse_bits, 0, 0x51C0A75E51C0A75);
        self.act_coarse = self.use_parser;

        // ---- parser fine key: coarse state plus innermost element identity,
        // column class, exact bracket depth, and heading-equals-run class.
        let top_hash = if self.depth == 0 {
            0
        } else {
            self.stack[self.depth - 1]
        };
        let col_class = (self.col.min(31) as u64) | ((self.eq_run.min(3) as u64) << 5);
        let fine_aux = ((self.br_depth.min(7) as u64) << 7) | (self.tag_len.min(15) as u64) << 11;
        self.key_fine = combine3(
            coarse_bits,
            mix64(top_hash.wrapping_add(col_class)),
            fine_aux,
            0xF11E000000000001u64,
        );
        self.act_fine = self.use_parser;

        // ---- entity key: position after '&' plus partial entity hash.
        self.act_entity = self.use_entity && self.ent_pos != 0;
        self.key_entity = combine2(self.ent_hash, self.ent_pos as u64, 0xE1717E0000E1717E);

        // ---- stem current-word key: crude-stemmed partial word.
        let stem_active = self.use_stem && self.cur_len >= 2 && self.cur_len <= 32;
        if stem_active {
            let blen = self.cur_len.min(32);
            let (slen, suf) = crude_stem(&self.cur_buf, blen);
            let shash = stem_hash(&self.cur_buf, slen);
            let typebits =
                (suf as u64) | ((self.cur_firstcap as u64) << 4) | ((self.cur_digit as u64) << 5);
            self.key_stem_cur = combine3(
                shash,
                (self.cur_len.min(63)) as u64,
                typebits,
                0x57E111C0DE57E111,
            );
        }
        self.act_stem_cur = stem_active;

        // ---- stem previous-word key: stemmed last completed word plus its
        // type, the boundary character class, and progress into the current
        // word.  The closed-class bits of the two previous words form a tiny
        // lastWT-style rolling word-type sequence.
        let prev_active = self.use_stem && self.have_prev_word;
        if prev_active {
            let boundary = if self.cur_len == 0 && self.have_last {
                byte_class(self.last_byte) + 1
            } else {
                0
            };
            let type_seq = (self.prev1_type as u64)
                | (((self.prev2_type & 1) as u64) << 4)
                | ((self.prev1_suffix as u64) << 5);
            let feats = boundary | (type_seq << 4) | ((self.cur_len.min(7) as u64) << 12);
            self.key_stem_prev =
                combine3(self.prev1_stem, feats, self.prev2_stem, 0x57E111BEAF57E111);
        }
        self.act_stem_prev = prev_active;

        // Activity is byte-invariant.  Deactivate dormant tables once here
        // rather than performing eight no-op associative-table prepares and
        // updates per byte.  This is exactly the same visible state because
        // an inactive prepare never mutates keys or counts.
        if !self.act_coarse {
            self.table_coarse.mark_inactive();
        }
        if !self.act_fine {
            self.table_fine.mark_inactive();
        }
        if !self.act_entity {
            self.table_entity.mark_inactive();
        }
        if !self.act_stem_cur {
            self.table_stem_cur.mark_inactive();
        }
        if !self.act_stem_prev {
            self.table_stem_prev.mark_inactive();
        }
    }

    /// Per-bit input for the coarse parser-state table.
    pub fn coarse_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_coarse {
            return None;
        }
        let context = self.key_coarse | 0xC0A75E00000000u64;
        self.table_coarse.prepare(context, true, bitctx);
        self.table_coarse.prediction_q12()
    }

    /// Per-bit input for the fine parser-state table.
    pub fn fine_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_fine {
            return None;
        }
        let context = self.key_fine | 0xF11E5000000000u64;
        self.table_fine.prepare(context, true, bitctx);
        self.table_fine.prediction_q12()
    }

    /// Per-bit input for the entity-position table.
    pub fn entity_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_entity {
            return None;
        }
        let context = self.key_entity | 0xE1717E00000000u64;
        self.table_entity.prepare(context, true, bitctx);
        self.table_entity.prediction_q12()
    }

    /// Per-bit input for the current-stem table.
    pub fn stem_cur_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_stem_cur {
            return None;
        }
        let context = self.key_stem_cur | 0x57EC01200000000u64;
        self.table_stem_cur.prepare(context, true, bitctx);
        self.table_stem_cur.prediction_q12()
    }

    /// Per-bit input for the previous-stem table.
    pub fn stem_prev_input(&mut self, bitctx: u8) -> Option<u16> {
        if !self.act_stem_prev {
            return None;
        }
        let context = self.key_stem_prev | 0x57E9E9000000000u64;
        self.table_stem_prev.prepare(context, true, bitctx);
        self.table_stem_prev.prediction_q12()
    }

    /// Train every table with the revealed bit.  Each table's pending context
    /// was established by its per-bit input call earlier in the same bit
    /// cycle, exactly like the p26 indirect expert.
    pub fn update_bit(&mut self, bit: u8) {
        if self.act_coarse {
            self.table_coarse.update(bit);
        }
        if self.act_fine {
            self.table_fine.update(bit);
        }
        if self.act_entity {
            self.table_entity.update(bit);
        }
        if self.act_stem_cur {
            self.table_stem_cur.update(bit);
        }
        if self.act_stem_prev {
            self.table_stem_prev.update(bit);
        }
    }

    /// Reveal the coded byte and advance every causal state machine.
    pub fn update_byte(&mut self, byte: u8) {
        let lc = byte.to_ascii_lowercase();
        let p = self.prev_byte;
        let pp = self.prev2_byte;

        // Rolling 4-byte window, most recent byte in the low position.
        self.last4 = (self.last4 << 8) | byte as u32;

        // ---- XML comment detection.  `<!--` completion cancels the tag
        // state its '<' opened, so comment bytes never pollute the element
        // stack.  In enwik text bodies literal '<' is entity-escaped, so this
        // state tracks XML-level comments only (rare); wiki-source comments
        // appear as &lt;!-- and are covered by the entity expert instead.
        if !self.in_xml_comment && self.last4 == u32::from_be_bytes(*b"<!--") {
            self.in_xml_comment = true;
            self.in_xml_tag = false;
            self.tag_reading_name = false;
        }
        if self.in_xml_comment && byte == b'>' && (self.last4 & 0x00FF_FFFF) == 0x002D_2D3E {
            self.in_xml_comment = false;
        }

        // ---- XML tag/element machine.  Suppressed inside comments.
        if !self.in_xml_comment {
            if byte == b'<' && !self.in_xml_tag {
                self.in_xml_tag = true;
                self.tag_reading_name = true;
                self.tag_closing = false;
                self.tag_hash = 0;
                self.tag_len = 0;
            } else if self.in_xml_tag {
                if self.tag_reading_name {
                    if byte.is_ascii_alphanumeric() {
                        self.tag_hash = update_word_hash(self.tag_hash, lc);
                        self.tag_len = (self.tag_len + 1).min(255);
                    } else if byte == b'/' && self.tag_len == 0 {
                        self.tag_closing = true;
                    } else if byte != b'<' {
                        self.tag_reading_name = false;
                    }
                }
                if byte == b'>' {
                    let selfclose = p == b'/';
                    if self.tag_closing {
                        // Crude nesting repair: search the stack top-down for
                        // the matching open element and truncate there.  A
                        // close with no match is ignored; both rules are
                        // deterministic and causal.
                        let mut i = self.depth;
                        while i > 0 {
                            if self.stack[i - 1] == self.tag_hash {
                                self.depth = i - 1;
                                break;
                            }
                            i -= 1;
                        }
                    } else if !selfclose && self.depth < self.stack.len() {
                        self.stack[self.depth] = self.tag_hash;
                        self.depth += 1;
                    }
                    self.in_xml_tag = false;
                }
            }
        }

        // ---- line state.  `\n` resets; the first significant byte assigns
        // the line type used by all remaining positions on the line.
        if byte == b'\n' {
            self.line_phase = LP_COL0;
            self.line_type = LT_NONE;
            self.eq_run = 0;
            self.eq_prefix = false;
            self.col = 0;
        } else {
            self.col = self.col.saturating_add(1);
            match self.line_phase {
                LP_COL0 | LP_LEADBLANK => {
                    if byte == b' ' || byte == b'\t' {
                        self.line_phase = LP_LEADBLANK;
                    } else {
                        self.line_type = match byte {
                            b'=' => LT_HEADING,
                            b'{' | b'|' => LT_TABLEISH,
                            b'*' | b'#' | b':' | b';' => LT_LISTISH,
                            _ => LT_PLAIN,
                        };
                        self.eq_run = if byte == b'=' { 1 } else { 0 };
                        self.eq_prefix = byte == b'=';
                        self.line_phase = LP_MID;
                    }
                }
                _ => {
                    if self.eq_prefix {
                        if byte == b'=' {
                            if self.eq_run < 3 {
                                self.eq_run += 1;
                            }
                        } else {
                            self.eq_prefix = false;
                        }
                    }
                }
            }
        }

        // ---- wiki bracket stack.  Detection fires on the second byte of a
        // bracket pair; edges are therefore shifted one byte late, which is
        // irrelevant for a context feature.  Pops are restricted to matching
        // types so mismatched markup degrades gracefully but deterministically.
        if byte == b']' && p == b']' {
            if self.br_depth > 0 && self.br_stack[self.br_depth - 1] == BR_LINK {
                self.br_depth -= 1;
            }
        } else if byte == b'}' && p == b'}' {
            if self.br_depth > 0 && self.br_stack[self.br_depth - 1] == BR_TEMPLATE {
                self.br_depth -= 1;
            }
        } else if byte == b'}' && p == b'|' {
            if self.br_depth > 0 && self.br_stack[self.br_depth - 1] == BR_TABLE {
                self.br_depth -= 1;
            }
        }
        if byte == b'[' && p == b'[' && pp != b'[' {
            if self.br_depth < self.br_stack.len() {
                self.br_stack[self.br_depth] = BR_LINK;
                self.br_depth += 1;
            }
        } else if byte == b'{' && p == b'{' && pp != b'{' {
            if self.br_depth < self.br_stack.len() {
                self.br_stack[self.br_depth] = BR_TEMPLATE;
                self.br_depth += 1;
            }
        } else if byte == b'|' && p == b'{' {
            if self.br_depth < self.br_stack.len() {
                self.br_stack[self.br_depth] = BR_TABLE;
                self.br_depth += 1;
            }
        }

        // ---- entity state.  Position 1 is the byte right after '&';
        // alphanumerics/'#' extend, ';' completes (the ';' itself is coded
        // while ent_pos is still nonzero), anything else breaks the sequence.
        if self.ent_pos == 0 {
            if byte == b'&' {
                self.ent_pos = 1;
                self.ent_hash = 0;
            }
        } else if byte == b';' {
            self.ent_pos = 0;
            self.ent_hash = 0;
        } else if (byte.is_ascii_alphanumeric() || byte == b'#') && self.ent_pos < 10 {
            self.ent_hash = update_word_hash(self.ent_hash, lc);
            self.ent_pos += 1;
        } else {
            self.ent_pos = 0;
            self.ent_hash = 0;
        }

        // ---- stem/word state.  Same token definition as the p26 lexical
        // experts: case-folded alphanumeric/UTF-8-byte runs.
        let is_word = byte.is_ascii_alphanumeric() || byte >= 0x80;
        if is_word {
            if self.cur_len < 32 {
                self.cur_buf[self.cur_len] = lc;
            }
            if self.cur_len == 0 {
                self.cur_firstcap = byte.is_ascii_uppercase();
                self.cur_digit = false;
            }
            if byte.is_ascii_digit() {
                self.cur_digit = true;
            }
            self.cur_len = (self.cur_len + 1).min(63);
        } else {
            if self.cur_len != 0 {
                // Finalize the completed word: stem it once, classify it,
                // shift the small completed-word history.
                let blen = self.cur_len.min(32);
                let (slen, suf) = crude_stem(&self.cur_buf, blen);
                let shash = stem_hash(&self.cur_buf, slen);
                let mut ty = 0u8;
                if is_closed_class(&self.cur_buf, blen) {
                    ty |= 1;
                }
                if self.cur_firstcap {
                    ty |= 2;
                }
                if self.cur_digit {
                    ty |= 4;
                }
                if self.cur_len >= 8 {
                    ty |= 8;
                }
                self.prev2_stem = self.prev1_stem;
                self.prev2_type = self.prev1_type;
                self.prev1_stem = shash;
                self.prev1_type = ty;
                self.prev1_suffix = suf;
                self.have_prev_word = true;
                self.cur_len = 0;
                self.cur_firstcap = false;
                self.cur_digit = false;
            }
        }

        self.prev2_byte = p;
        self.prev_byte = byte;
        self.last_byte = byte;
        self.have_last = true;
    }

    pub fn memory_bytes(&self) -> usize {
        self.table_coarse.memory_bytes()
            + self.table_fine.memory_bytes()
            + self.table_entity.memory_bytes()
            + self.table_stem_cur.memory_bytes()
            + self.table_stem_prev.memory_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crude_stemmer_strips_mission_suffixes() {
        assert_eq!(crude_stem(b"walks", 5), (4, 1));
        assert_eq!(crude_stem(b"boxes", 5), (3, 2));
        assert_eq!(crude_stem(b"walked", 6), (4, 3));
        assert_eq!(crude_stem(b"walking", 7), (4, 4));
        assert_eq!(crude_stem(b"quickly", 7), (5, 5));
        assert_eq!(crude_stem(b"creation", 8), (4, 6));
        // "nation" does not strip: the surviving stem "na" is under 3 chars.
        assert_eq!(crude_stem(b"nation", 6), (6, 0));
        // Stem must survive with at least 3 chars.
        assert_eq!(crude_stem(b"as", 2).1, 0);
        assert_eq!(crude_stem(b"eds", 3).1, 0);
        assert_eq!(crude_stem(b"cat", 3), (3, 0));
    }

    #[test]
    fn closed_class_membership() {
        assert!(is_closed_class(b"the", 3));
        assert!(is_closed_class(b"from", 4));
        assert!(!is_closed_class(b"then", 4));
        assert!(!is_closed_class(b"thex", 4));
    }

    #[test]
    fn parser_state_machine_reaches_text_zone() {
        let mut w = WikiCtxExperts::new(WIKI_ALL);
        let input = b"<page>\n<title>AaA</title>\n<id>1</id>\n<text xml:space=\"preserve\">#REDIRECT [[AAA]]</text>";
        let mut zones = Vec::new();
        for &b in input.iter() {
            w.prepare_byte();
            zones.push(w.zone());
            w.update_byte(b);
        }
        // The 'A' of the title content is coded in ZONE_TITLE.
        let title_pos = input.windows(7).position(|w| w == b"<title>").unwrap() + 7;
        assert_eq!(zones[title_pos], ZONE_TITLE);
        // '#' of #REDIRECT is inside <text>.
        let hash_pos = input.iter().position(|&b| b == b'#').unwrap();
        assert_eq!(zones[hash_pos], ZONE_TEXT);
        // The '<' of <title> itself is coded with the markup zone ahead off:
        // zone is only MARKUP for positions strictly inside the tag.
        let lt = input.iter().position(|&b| b == b'<').unwrap();
        assert_ne!(zones[lt], ZONE_MARKUP);
        assert_eq!(zones[lt + 1], ZONE_MARKUP);
    }

    #[test]
    fn entity_state_tracks_positions() {
        let mut w = WikiCtxExperts::new(WIKI_ALL);
        // Coding positions after '&' must be entity-active.
        w.prepare_byte();
        w.update_byte(b'&');
        w.prepare_byte();
        assert!(w.act_entity);
        assert_eq!(w.ent_pos, 1);
        w.update_byte(b'l');
        w.prepare_byte();
        assert_eq!(w.ent_pos, 2);
        w.update_byte(b't');
        w.prepare_byte();
        assert_eq!(w.ent_pos, 3);
        w.update_byte(b';');
        w.prepare_byte();
        assert!(!w.act_entity);
    }
}
