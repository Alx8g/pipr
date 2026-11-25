//! Domain keyword/frame-state bit-history experts (p117 DOMAINKEY).
//!
//! The neural-oracle audit found a large no-exact-order4 residual around
//! domain frames: Lean declaration/tactic keywords and wiki template,
//! category/infobox, and markup keys.  This module exposes that state without
//! a corpus-specific word list.  Instead, a purely structural scanner commits
//! lowercase line-initial or delimiter-following identifier-like tokens only
//! when they follow causal delimiter structure:
//!
//! * the first identifier-like token on a line, keyed by quantized indentation
//!   and a hash of the punctuation/high-byte prefix (`#REDIRECT`, bullets,
//!   list markers, or plain indentation are all represented structurally);
//! * an identifier-like token after `[`, `{`, `<`, or `|`, including the
//!   delimiter byte, run length (`[[`/`{{` versus single openers), a whitespace
//!   bit, and an XML-style `/`/`!` modifier after `<`.
//!
//! Token identity is a lowercase-folded rolling hash of at most the first 24
//! alphabetic/alphanumeric/`_`/`'` bytes.  No token bytes are compared with a
//! hardcoded domain wordlist.  Committed frames expire after bounded causal
//! distances so a template or keyword cannot become permanent topic state.
//! Four sleeping `BinaryContextTable` lanes then expose:
//!
//! 1. current keyword-frame hash x structural trigger x terminal/case/length;
//! 2. current keyword-frame hash x quantized bytes since keyword;
//! 3. keyword-transition bigram hash x broad trigger/terminal classes;
//! 4. lower-case top-level line or doubled-opener root frame x quantized root age.
//!
//! Token/trigger pairs must recur before becoming frames, so one-off binary
//! noise cannot create a persistent context.  First-use bit-node contexts then
//! train invisibly and contribute exact zero, the same sleeping indirect
//! discipline as the validated text/wiki passengers.

use crate::diet_experts::mix64;
use crate::text_experts::BinaryContextTable;

pub const DOMAINKEY_FRAME: u8 = 1;
pub const DOMAINKEY_DIST: u8 = 2;
pub const DOMAINKEY_BIGRAM: u8 = 4;
pub const DOMAINKEY_SCOPE: u8 = 8;
pub const DOMAINKEY_ALL: u8 = DOMAINKEY_FRAME | DOMAINKEY_DIST | DOMAINKEY_BIGRAM | DOMAINKEY_SCOPE;
pub const DOMAINKEY_OFF: u8 = 0;
pub const DOMAINKEY_LANES: usize = 4;

pub const DOMAINKEY_CTX_FRAME: usize = 0;
pub const DOMAINKEY_CTX_DIST: usize = 1;
pub const DOMAINKEY_CTX_BIGRAM: usize = 2;
pub const DOMAINKEY_CTX_SCOPE: usize = 3;

const TOKEN_HASH_CAP: u8 = 24;
const TOKEN_MAX_LEN: u8 = 32;
const FRAME_AGE_CAP: u64 = 2048;
const DIST_AGE_CAP: u64 = 512;
const ROOT_AGE_CAP: u64 = 4096;
const RECURRENCE_SLOTS: usize = 1024;
const RECURRENCE_WAYS: usize = 4;

const TRIGGER_LINE: u64 = 0x1000_0000_0000_0000;
const TRIGGER_STRONG: u64 = 0x2000_0000_0000_0000;

const NS_FRAME: u64 = 0xD0EA_0000_0000_0001;
const NS_DIST: u64 = 0xD0EA_0000_0000_0002;
const NS_BIGRAM: u64 = 0xD0EA_0000_0000_0003;
const NS_SCOPE: u64 = 0xD0EA_0000_0000_0004;

#[inline]
fn combine4(a: u64, b: u64, c: u64, d: u64, namespace: u64) -> u64 {
    mix64(
        mix64(a ^ namespace)
            .wrapping_add(b.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(c.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
            .wrapping_add(d.wrapping_mul(0x1656_67B1_9E37_79F9))
            .wrapping_add(namespace.rotate_left(29)),
    )
}

#[inline]
fn update_word_hash(h: u64, c: u8) -> u64 {
    // Same cmix-lineage recurrence used by the existing lexical experts.
    h.wrapping_mul(263 * 32).wrapping_add(c as u64)
}

#[inline]
fn is_token_start(c: u8) -> bool {
    c.is_ascii_alphabetic()
}

#[inline]
fn is_token_continue(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'\''
}

#[inline]
fn is_horizontal_ws(c: u8) -> bool {
    c == b' ' || c == b'\t'
}

#[inline]
fn is_newline(c: u8) -> bool {
    c == b'\n' || c == b'\r'
}

#[inline]
fn is_strong_delimiter(c: u8) -> bool {
    matches!(c, b'[' | b'{' | b'<' | b'|')
}

#[inline]
fn len_class(len: u8) -> u64 {
    match len {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5..=8 => 5,
        9..=16 => 6,
        _ => 7,
    }
}

#[inline]
fn indent_class(indent: u32) -> u64 {
    match indent {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4..=7 => 4,
        8..=15 => 5,
        _ => 6,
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
        5..=8 => 5,
        9..=16 => 6,
        17..=32 => 7,
        33..=64 => 8,
        65..=128 => 9,
        129..=256 => 10,
        257..=512 => 11,
        _ => 12,
    }
}

/// Broader distance classes for a root frame.  A declaration/template frame
/// spans much longer than a local keyword, so the 513..4096 tail is not
/// collapsed into one undifferentiated overflow class.
#[inline]
fn root_distance_class(distance: u64) -> u64 {
    if distance <= DIST_AGE_CAP {
        distance_class(distance)
    } else if distance <= 1024 {
        12
    } else if distance <= 2048 {
        13
    } else {
        14
    }
}

/// Input-agnostic root-frame test.  Top-level unadorned line keywords form
/// one family (Lean declarations and proof-block terminators have this shape),
/// while selected doubled square/curly openers form delimiter roots.  Single
/// binder brackets, pipe-local keys, and single-angle markup/comparison use are
/// deliberately local rather than root frames.
#[inline]
fn is_frame_root(trigger: u64, case: u64, terminal: u64) -> bool {
    if trigger & TRIGGER_LINE != 0 {
        let indent = (trigger >> 52) & 7;
        let punct = (trigger >> 48) & 3;
        // Unindented lowercase line tokens are keyword-shaped in a
        // case-sensitive structural sense.  Requiring lowercase here is not
        // a wordlist: it prevents sentence-initial capitalized prose words
        // from becoming long-lived root frames, while declaration/tactic
        // syntax naturally uses lowercase keywords.
        indent == 0 && punct == 0 && case == 1
    } else if trigger & TRIGGER_STRONG != 0 {
        let byte = ((trigger >> 48) & 0xff) as u8;
        let run = (trigger >> 45) & 3;
        if byte == b'{' && run >= 2 {
            // Doubled curly openers are frame-like template/body delimiters.
            true
        } else {
            // Ordinary doubled square links are leaf references, not scopes.
            // A first token terminated by ':' is structural namespace/media
            // syntax (again a delimiter class, not a wordlist).  Single-angle
            // comparison/math use is intentionally not a root; XML lexer state
            // is already represented by the separate XMLTYPE passenger.
            byte == b'[' && run >= 2 && terminal == 4
        }
    } else {
        false
    }
}

/// Coarse class of the byte that terminated a keyword token.  This is syntax,
/// not a lexical list: parameter/category-like keys usually terminate at `=`
/// or `:`, template/tactic names at whitespace, and link-like tokens at a
/// closer or pipe.
#[inline]
fn terminal_class(c: u8) -> u64 {
    if is_horizontal_ws(c) {
        1
    } else if is_newline(c) {
        2
    } else if c == b'=' {
        3
    } else if c == b':' {
        4
    } else if matches!(c, b'(' | b'[' | b'{' | b'<') {
        5
    } else if matches!(c, b')' | b']' | b'}' | b'>') {
        6
    } else if c == b'|' {
        7
    } else if c >= 0x80 || c < 0x20 || c == 0x7f {
        8
    } else {
        9
    }
}

/// Reduce the full structural trigger to a small class used in distance and
/// transition lanes.  Exact prefix hashes remain available to the frame lane;
/// broad classes keep the more specific lanes from fragmenting hopelessly at
/// 1 MiB.
#[inline]
fn broad_trigger(trigger: u64) -> u64 {
    if trigger & TRIGGER_LINE != 0 {
        let indent = (trigger >> 52) & 7;
        let punct = (trigger >> 48) & 3;
        if punct == 0 {
            1 + indent
        } else {
            // Punctuation/list/bullet prefix, still split by indentation.
            8 + indent
        }
    } else if trigger & TRIGGER_STRONG != 0 {
        let byte = ((trigger >> 48) & 0xff) as u8;
        let run = (trigger >> 45) & 3;
        let ws = (trigger >> 44) & 1;
        let modifier = (trigger >> 36) & 0xff;
        let base = match byte {
            b'[' => 16,
            b'{' => 24,
            b'<' => {
                if modifier != 0 {
                    40
                } else {
                    32
                }
            }
            b'|' => 48,
            _ => 56,
        };
        base + run * 2 + ws
    } else {
        0
    }
}

#[derive(Clone, Copy, Default)]
struct KeywordFrame {
    valid: bool,
    hash: u64,
    trigger: u64,
    broad: u64,
    terminal: u64,
    case: u64,
    lenclass: u64,
    commit_pos: u64,
}

/// Causal delimiter-triggered keyword scanner and its four sleeping indirect
/// tables.  The scanner state is advanced only from fully revealed bytes, in
/// the same order on encode and decode.
pub struct DomainKeyExperts {
    mask: u8,
    position: u64,

    // Line-prefix state.  The prefix is deliberately compressed: indentation
    // is quantized, whitespace inside punctuation becomes one symbol, and
    // punctuation/high bytes enter a small rolling hash.  This captures list
    // markers, wiki `#` directives, and Lean bullets without naming them.
    line_active: bool,
    line_indent: u32,
    line_punct_hash: u64,
    line_punct_count: u8,

    // Pending strong delimiter (`[`, `{`, `<`, `|`).  It survives horizontal
    // whitespace so constructs like `| key` and `{{ template` share the same
    // structural family as their unspaced forms while retaining the ws bit.
    pending_active: bool,
    pending_byte: u8,
    pending_run: u8,
    pending_ws: bool,
    pending_modifier: u8,

    // Identifier-like token currently being read.  Tokens start at ASCII
    // alphabetic bytes and continue through ASCII alphanumerics, `_` and `'`.
    token_active: bool,
    token_trigger: u64,
    token_hash: u64,
    token_len: u8,
    token_upper: u8,
    token_alpha: u8,
    token_first_upper: bool,

    current: KeywordFrame,
    previous: KeywordFrame,
    root: KeywordFrame,

    // Direct-mapped causal recurrence filter.  The first sighting of a
    // token/broad-trigger pair is only remembered; a later sighting commits
    // the frame.  Keyword experts are repetition models, so losing the first
    // sighting is inexpensive, while one-off binary noise never becomes a
    // persistent mixer context.
    seen_frames: [u64; RECURRENCE_SLOTS * RECURRENCE_WAYS],

    keys: [u64; DOMAINKEY_LANES],
    active: [bool; DOMAINKEY_LANES],
    tables: Vec<BinaryContextTable>,

    // Diagnostics only; no prediction or update decision reads these counts.
    stat_bytes: u64,
    stat_commits: u64,
    stat_active: [u64; DOMAINKEY_LANES],
}

impl DomainKeyExperts {
    pub fn new(mask: u8) -> Self {
        assert!(mask != DOMAINKEY_OFF && mask <= DOMAINKEY_ALL);
        Self {
            mask,
            position: 0,
            line_active: true,
            line_indent: 0,
            line_punct_hash: 0,
            line_punct_count: 0,
            pending_active: false,
            pending_byte: 0,
            pending_run: 0,
            pending_ws: false,
            pending_modifier: 0,
            token_active: false,
            token_trigger: 0,
            token_hash: 0,
            token_len: 0,
            token_upper: 0,
            token_alpha: 0,
            token_first_upper: false,
            current: KeywordFrame::default(),
            previous: KeywordFrame::default(),
            root: KeywordFrame::default(),
            seen_frames: [0; RECURRENCE_SLOTS * RECURRENCE_WAYS],
            keys: [0; DOMAINKEY_LANES],
            active: [false; DOMAINKEY_LANES],
            // Frame and transition identities are high-cardinality lexical
            // keys; 2^16 homes keep frequent keyword bit nodes from being
            // churned out by one-off structural tokens at 1 MiB.  Distance is
            // deliberately narrower because it adds the age dimension, while
            // root identity is much lower-cardinality.  Logical table memory is
            // about 3.60 MiB in the compact count representation, plus 32 KiB
            // for the four-way recurrence filter.
            tables: vec![
                BinaryContextTable::new(1 << 16, 2),
                BinaryContextTable::new(1 << 15, 2),
                BinaryContextTable::new(1 << 16, 2),
                BinaryContextTable::new(1 << 14, 2),
            ],
            stat_bytes: 0,
            stat_commits: 0,
            stat_active: [0; DOMAINKEY_LANES],
        }
    }

    #[inline]
    fn line_trigger(&self) -> u64 {
        if !self.line_active {
            return 0;
        }
        let indent = indent_class(self.line_indent);
        let punct_count = self.line_punct_count.min(3) as u64;
        TRIGGER_LINE | (indent << 52) | (punct_count << 48) | (self.line_punct_hash & 0xffff)
    }

    #[inline]
    fn strong_trigger(&self) -> u64 {
        if !self.pending_active {
            return 0;
        }
        TRIGGER_STRONG
            | ((self.pending_byte as u64) << 48)
            | ((self.pending_run.min(3) as u64) << 45)
            | ((self.pending_ws as u64) << 44)
            | ((self.pending_modifier as u64) << 36)
    }

    fn observe_line_prefix(&mut self, byte: u8) {
        if !self.line_active {
            return;
        }
        if byte == b' ' {
            if self.line_punct_count == 0 {
                self.line_indent = self.line_indent.saturating_add(1);
            } else {
                self.line_punct_hash = self.line_punct_hash.wrapping_mul(131).wrapping_add(1);
            }
        } else if byte == b'\t' {
            if self.line_punct_count == 0 {
                self.line_indent = self.line_indent.saturating_add(4);
            } else {
                self.line_punct_hash = self.line_punct_hash.wrapping_mul(131).wrapping_add(2);
            }
        } else if byte.is_ascii_digit() || byte < 0x20 || byte == 0x7f {
            // A digit/control as the first significant byte means the line is
            // not a keyword-introducing line.  High bytes are UTF-8 bullets or
            // other punctuation-like structure and remain delimiter prefix.
            self.line_active = false;
        } else if byte.is_ascii_punctuation() || byte >= 0x80 {
            self.line_punct_hash = self
                .line_punct_hash
                .wrapping_mul(131)
                .wrapping_add(byte as u64);
            self.line_punct_count = self.line_punct_count.saturating_add(1).min(15);
        } else {
            self.line_active = false;
        }
    }

    fn observe_delimiter(&mut self, byte: u8) {
        if is_strong_delimiter(byte) {
            if self.pending_active
                && self.pending_byte == byte
                && !self.pending_ws
                && self.pending_modifier == 0
            {
                self.pending_run = self.pending_run.saturating_add(1).min(3);
            } else {
                self.pending_active = true;
                self.pending_byte = byte;
                self.pending_run = 1;
                self.pending_ws = false;
                self.pending_modifier = 0;
            }
        } else if self.pending_active {
            if self.pending_byte == b'<'
                && self.pending_run == 1
                && !self.pending_ws
                && self.pending_modifier == 0
                && matches!(byte, b'/' | b'!')
            {
                self.pending_modifier = byte;
            } else if is_horizontal_ws(byte) {
                self.pending_ws = true;
            } else {
                self.pending_active = false;
            }
        }
    }

    fn process_non_token_byte(&mut self, byte: u8) {
        if is_newline(byte) {
            self.line_active = true;
            self.line_indent = 0;
            self.line_punct_hash = 0;
            self.line_punct_count = 0;
            self.pending_active = false;
            return;
        }
        self.observe_line_prefix(byte);
        self.observe_delimiter(byte);
    }

    fn note_frame_recurrence(&mut self, token_hash: u64, broad: u64) -> bool {
        let mixed = mix64(token_hash ^ broad.rotate_left(19) ^ 0x9e37_79b9_7f4a_7c15);
        let key = if mixed == 0 { 1 } else { mixed };
        let base = ((key as usize) & (RECURRENCE_SLOTS - 1)) * RECURRENCE_WAYS;
        for way in 0..RECURRENCE_WAYS {
            let slot = base + way;
            if self.seen_frames[slot] == key {
                return true;
            }
            if self.seen_frames[slot] == 0 {
                self.seen_frames[slot] = key;
                return false;
            }
        }
        // Extremely rare four-way collision: deterministic replacement keeps
        // the structure bounded.  A repeatedly colliding token may need one
        // extra sighting, but no unbounded scanner state is required.
        let way = ((key >> 10) as usize) & (RECURRENCE_WAYS - 1);
        self.seen_frames[base + way] = key;
        false
    }

    fn commit_token(&mut self, terminator: u8) {
        let trigger = self.token_trigger;
        let len = self.token_len;
        let preliminary_case = if self.token_upper == 0 {
            1
        } else if self.token_upper == self.token_alpha {
            3
        } else if self.token_upper == 1 && self.token_first_upper {
            2
        } else {
            4
        };
        // Line-initial keyword state is lowercase-keyword-shaped.  This is a
        // case/structure test, not a lexical list: it keeps declaration and
        // tactic syntax while preventing accidental mixed-case binary strings
        // and capitalized sentence initials from becoming persistent frames.
        // Strong delimiter triggers retain their own casing because template,
        // category, and markup names are legitimately mixed-case.
        let line_keyword_shape = (trigger & TRIGGER_LINE) == 0 || preliminary_case == 1;
        if trigger != 0 && (2..=TOKEN_MAX_LEN).contains(&len) && line_keyword_shape {
            let broad = broad_trigger(trigger);
            if !self.note_frame_recurrence(self.token_hash, broad) {
                return;
            }
            let case = preliminary_case;
            let frame = KeywordFrame {
                valid: true,
                hash: self.token_hash,
                trigger,
                broad,
                terminal: terminal_class(terminator),
                case,
                lenclass: len_class(len),
                commit_pos: self.position,
            };
            self.previous = self.current;
            self.current = frame;
            if is_frame_root(trigger, case, terminal_class(terminator)) {
                self.root = frame;
            }
            self.stat_commits = self.stat_commits.saturating_add(1);
        }
    }

    /// Snapshot all four lane keys before the first bit of the next byte.
    /// The state includes only fully revealed preceding bytes.
    pub fn prepare_byte(&mut self) {
        let age = if self.current.valid {
            self.position.saturating_sub(self.current.commit_pos)
        } else {
            u64::MAX
        };
        let have_frame = self.current.valid && age <= FRAME_AGE_CAP;
        let frame = self.current;
        let meta = frame.terminal | (frame.case << 4) | (frame.lenclass << 8) | (frame.broad << 12);

        self.active[DOMAINKEY_CTX_FRAME] = self.mask & DOMAINKEY_FRAME != 0 && have_frame;
        self.keys[DOMAINKEY_CTX_FRAME] = if self.active[DOMAINKEY_CTX_FRAME] {
            combine4(frame.hash, frame.trigger, meta, 0, NS_FRAME)
        } else {
            0
        };

        self.active[DOMAINKEY_CTX_DIST] =
            self.mask & DOMAINKEY_DIST != 0 && have_frame && age <= DIST_AGE_CAP;
        let dmeta = meta | (distance_class(age) << 20);
        self.keys[DOMAINKEY_CTX_DIST] = if self.active[DOMAINKEY_CTX_DIST] {
            combine4(frame.hash, frame.broad, dmeta, 0, NS_DIST)
        } else {
            0
        };

        self.active[DOMAINKEY_CTX_BIGRAM] =
            self.mask & DOMAINKEY_BIGRAM != 0 && have_frame && self.previous.valid;
        self.keys[DOMAINKEY_CTX_BIGRAM] = if self.active[DOMAINKEY_CTX_BIGRAM] {
            let prev = self.previous;
            let trans_meta = frame.broad
                | (prev.broad << 6)
                | (frame.terminal << 12)
                | (prev.terminal << 16)
                | (frame.case << 20)
                | (frame.lenclass << 24);
            combine4(
                frame.hash,
                prev.hash,
                frame.trigger ^ prev.trigger.rotate_left(19),
                trans_meta,
                NS_BIGRAM,
            )
        } else {
            0
        };

        let root_age = if self.root.valid {
            self.position.saturating_sub(self.root.commit_pos)
        } else {
            u64::MAX
        };
        self.active[DOMAINKEY_CTX_SCOPE] =
            self.mask & DOMAINKEY_SCOPE != 0 && self.root.valid && root_age <= ROOT_AGE_CAP;
        self.keys[DOMAINKEY_CTX_SCOPE] = if self.active[DOMAINKEY_CTX_SCOPE] {
            let root = self.root;
            let rmeta = root.terminal
                | (root.case << 4)
                | (root.lenclass << 8)
                | (root.broad << 12)
                | (root_distance_class(root_age) << 20);
            combine4(root.hash, root.trigger, rmeta, 0, NS_SCOPE)
        } else {
            0
        };

        for lane in 0..DOMAINKEY_LANES {
            self.stat_active[lane] += u64::from(self.active[lane]);
        }
    }

    /// Per-bit q12 prediction for one lane, or None for a sleeping/unseen
    /// bit-node context.  The bit-tree node is folded into the exact key by
    /// BinaryContextTable.
    #[inline]
    pub fn input(&mut self, lane: usize, bitctx: u8) -> Option<u16> {
        debug_assert!(lane < DOMAINKEY_LANES);
        let key = self.keys[lane] | (0xD0EA_0000_0000_0000u64 + lane as u64);
        self.tables[lane].prepare(key, self.active[lane], bitctx);
        self.tables[lane].prediction_q12()
    }

    /// Train every prepared bit-node histogram with the just-revealed bit.
    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        for table in &mut self.tables {
            table.update(bit);
        }
    }

    /// Reveal one complete byte and advance the causal structural-token scanner.
    pub fn update_byte(&mut self, byte: u8) {
        if self.token_active {
            if is_token_continue(byte) {
                if self.token_len < TOKEN_HASH_CAP {
                    self.token_hash = update_word_hash(self.token_hash, byte.to_ascii_lowercase());
                }
                self.token_len = self.token_len.saturating_add(1).min(255);
                self.token_upper = self
                    .token_upper
                    .saturating_add(u8::from(byte.is_ascii_uppercase()))
                    .min(255);
                self.token_alpha = self
                    .token_alpha
                    .saturating_add(u8::from(byte.is_ascii_alphabetic()))
                    .min(255);
            } else {
                self.commit_token(byte);
                self.token_active = false;
                self.process_non_token_byte(byte);
            }
        } else if is_token_start(byte) {
            let strong = self.strong_trigger();
            let trigger = if strong != 0 {
                strong
            } else {
                self.line_trigger()
            };
            self.token_active = true;
            self.token_trigger = trigger;
            self.token_hash = update_word_hash(0, byte.to_ascii_lowercase());
            self.token_len = 1;
            self.token_upper = u8::from(byte.is_ascii_uppercase());
            self.token_alpha = 1;
            self.token_first_upper = byte.is_ascii_uppercase();
            self.line_active = false;
            self.pending_active = false;
        } else {
            self.process_non_token_byte(byte);
        }
        self.position = self.position.wrapping_add(1);
        self.stat_bytes = self.stat_bytes.saturating_add(1);
    }

    pub fn memory_bytes(&self) -> usize {
        self.tables
            .iter()
            .map(BinaryContextTable::memory_bytes)
            .sum::<usize>()
            + self.seen_frames.len() * std::mem::size_of::<u64>()
    }

    pub fn report(&self) -> String {
        format!(
            "domainkeymem={}B dkcommits={} dkact={}/{}/{}/{} of{}",
            self.memory_bytes(),
            self.stat_commits,
            self.stat_active[DOMAINKEY_CTX_FRAME],
            self.stat_active[DOMAINKEY_CTX_DIST],
            self.stat_active[DOMAINKEY_CTX_BIGRAM],
            self.stat_active[DOMAINKEY_CTX_SCOPE],
            self.stat_bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(d: &mut DomainKeyExperts, s: &[u8]) {
        for &b in s {
            d.prepare_byte();
            d.update_byte(b);
        }
    }

    fn feed_twice(d: &mut DomainKeyExperts, s: &[u8]) {
        feed(d, s);
        feed(d, b"\n");
        feed(d, s);
    }

    fn hash_word(s: &[u8]) -> u64 {
        let mut h = 0;
        for &b in s {
            h = update_word_hash(h, b.to_ascii_lowercase());
        }
        h
    }

    #[test]
    fn line_initial_keyword_commits_only_after_structural_recurrence() {
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed(&mut d, b"  zzzzz ");
        assert!(
            !d.current.valid,
            "a one-off token is remembered but not yet a frame"
        );
        feed(&mut d, b"\n  zzzzz ");
        assert!(d.current.valid);
        assert_eq!(d.current.hash, hash_word(b"zzzzz"));
        assert_ne!(d.current.trigger & TRIGGER_LINE, 0);
        assert_eq!(d.current.terminal, 1);
    }

    #[test]
    fn delimiter_run_and_pipe_key_are_structural() {
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed_twice(&mut d, b"{{zz| aa =");
        assert!(d.current.valid);
        assert_eq!(d.current.hash, hash_word(b"aa"));
        assert_eq!(d.current.terminal, 1, "token commits at its first space");
        assert!(d.previous.valid);
        assert_eq!(d.previous.hash, hash_word(b"zz"));
        assert_ne!(d.previous.trigger & TRIGGER_STRONG, 0);
    }

    #[test]
    fn ordinary_midline_word_does_not_replace_the_line_frame() {
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed_twice(&mut d, b"abc zzz ");
        // Only the first token on the line is structurally triggered.  The
        // later midline word is scanned but never committed as a new frame.
        assert_eq!(d.current.hash, hash_word(b"abc"));
        assert_ne!(d.current.hash, hash_word(b"zzz"));
    }

    #[test]
    fn first_use_sleeps_and_trains() {
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed(&mut d, b"zz \nzz ");
        d.prepare_byte();
        assert!(d.active[DOMAINKEY_CTX_FRAME]);
        assert!(d.input(DOMAINKEY_CTX_FRAME, 1).is_none());
        d.update_bit(1);
        assert!(d.input(DOMAINKEY_CTX_FRAME, 1).is_some());
    }

    #[test]
    fn lowercase_top_level_root_survives_indented_local_keyword() {
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed(&mut d, b"theorem abc\n  have h\ntheorem abc\n  have h\n");
        assert!(d.current.valid);
        assert_eq!(d.current.hash, hash_word(b"have"));
        assert!(d.root.valid);
        assert_eq!(d.root.hash, hash_word(b"theorem"));
    }

    #[test]
    fn capitalized_prose_and_single_openers_are_not_root_frames() {
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed_twice(&mut d, b"The cat\n");
        assert!(
            !d.current.valid,
            "capitalized sentence-initial prose is not keyword-shaped"
        );
        assert!(!d.root.valid);
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed_twice(&mut d, b"{ab ");
        assert!(d.current.valid);
        assert!(!d.root.valid);
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed_twice(&mut d, b"{{cite x");
        assert!(d.root.valid);
        assert_eq!(d.root.hash, hash_word(b"cite"));
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed_twice(&mut d, b"[[zz aa");
        assert!(!d.root.valid, "ordinary link text is a leaf, not a root");
        let mut d = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed_twice(&mut d, b"[[zz:aa");
        assert!(d.root.valid);
        assert_eq!(d.root.hash, hash_word(b"zz"));
    }

    #[test]
    fn repeated_structurally_equal_tokens_share_trigger() {
        let mut a = DomainKeyExperts::new(DOMAINKEY_ALL);
        let mut b = DomainKeyExperts::new(DOMAINKEY_ALL);
        feed_twice(&mut a, b"[[zz");
        feed_twice(&mut b, b"[[zz");
        assert_eq!(a.current.trigger, b.current.trigger);
        assert_eq!(a.current.broad, b.current.broad);
    }
}
