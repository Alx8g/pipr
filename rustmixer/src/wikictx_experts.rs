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

// ---------------------------------------------------------------------------
// p97 XMLATTR2 / TYPESTREAM2-lite lane masks
// ---------------------------------------------------------------------------
//
// These masks are deliberately separate from the grand-v6 wiki mask.  The
// self-describing p97 chained container represents only the two all-bits
// families; narrower nonzero values are raw-research ablations used to measure
// one context stream at a time.  Every lane is an indirect sleeping bit-history
// expert, so an inactive first occurrence is exactly neutral.
pub const XMLATTR2_STATE: u8 = 1;
pub const XMLATTR2_ATTR: u8 = 2;
pub const XMLATTR2_PARENT: u8 = 4;
pub const XMLATTR2_CONTENT: u8 = 8;
pub const XMLATTR2_ALL: u8 = XMLATTR2_STATE | XMLATTR2_ATTR | XMLATTR2_PARENT | XMLATTR2_CONTENT;

pub const TYPESTREAM2_STEM: u8 = 1;
pub const TYPESTREAM2_TYPESEQ: u8 = 2;
pub const TYPESTREAM2_SENTENCE: u8 = 4;
pub const TYPESTREAM2_PARAGRAPH: u8 = 8;
pub const TYPESTREAM2_ALL: u8 =
    TYPESTREAM2_STEM | TYPESTREAM2_TYPESEQ | TYPESTREAM2_SENTENCE | TYPESTREAM2_PARAGRAPH;

// Exact XML parser states for XMLATTR2.  They are parallel diagnostic state:
// the grand-v6 zone/tag-stack machine above remains byte-for-byte unchanged,
// while this state exposes the attribute and transition detail that machine
// deliberately collapsed.
const XT_NONE: u8 = 0;
const XT_READ_TAG_NAME: u8 = 1;
const XT_READ_TAG: u8 = 2;
const XT_READ_ATTR_NAME: u8 = 3;
const XT_READ_ATTR_VALUE: u8 = 4;
const XT_READ_CONTENT: u8 = 5;
const XT_READ_CDATA: u8 = 6;
const XT_READ_COMMENT: u8 = 7;

const CTEXT_NUMBER: u16 = 1;
const CTEXT_DATE: u16 = 2;
const CTEXT_TIME: u16 = 4;
const CTEXT_URL: u16 = 8;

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

// ---------------------------------------------------------------------------
// TYPESTREAM2-lite English affix machinery
// ---------------------------------------------------------------------------
//
// This is intentionally not Porter2.  It copies the *useful surface inventory*
// of paq8px's EnglishStemmer — common suffix classes and the conservative
// over/under/negation prefix strips — while omitting region calculation,
// language detection, exception dictionaries, and the multi-step rewrite
// cascade.  Suffix replacement strings are only the high-frequency Porter
// reductions (for example -ation -> -ate and -ies/-ied -> -y); everything else
// is a single conservative strip.  The exact affix class remains in the key,
// so over-merged roots cannot hide their morphology from the mixer.
const TS_WTYPE_CLOSED: u8 = 1;
const TS_WTYPE_CAP: u8 = 2;
const TS_WTYPE_DIGIT: u8 = 4;
const TS_WTYPE_LONG: u8 = 8;
const TS_WTYPE_PLURAL: u8 = 16;
const TS_WTYPE_VERB: u8 = 32;
const TS_WTYPE_ADVERB: u8 = 64;
const TS_WTYPE_DERIVED: u8 = 128;

#[derive(Clone, Copy)]
struct LiteStem {
    buf: [u8; 32],
    len: usize,
    suffix_class: u8,
    prefix_class: u8,
    type_flags: u8,
}

struct SuffixRule {
    suffix: &'static [u8],
    replacement: &'static [u8],
    class: u8,
    type_flags: u8,
}

const SFX_ION: u8 = 1;
const SFX_NESS: u8 = 2;
const SFX_ITY: u8 = 3;
const SFX_NCE: u8 = 4;
const SFX_CAPABLE: u8 = 5;
const SFX_ADVERB: u8 = 6;
const SFX_PLURAL: u8 = 7;
const SFX_PAST: u8 = 8;
const SFX_PARTICIPLE: u8 = 9;
const SFX_MENT: u8 = 10;
const SFX_ER: u8 = 11;
const SFX_EST: u8 = 12;
const SFX_ISM: u8 = 13;
const SFX_IVE: u8 = 14;
const SFX_OUS: u8 = 15;
const SFX_AL: u8 = 16;
const SFX_IC: u8 = 17;

const SUFFIX_RULES: &[SuffixRule] = &[
    SuffixRule {
        suffix: b"ization",
        replacement: b"ize",
        class: SFX_ION,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ational",
        replacement: b"ate",
        class: SFX_ION,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ousness",
        replacement: b"ous",
        class: SFX_NESS,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"iveness",
        replacement: b"ive",
        class: SFX_NESS,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"fulness",
        replacement: b"ful",
        class: SFX_NESS,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"tional",
        replacement: b"tion",
        class: SFX_ION,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"lessly",
        replacement: b"less",
        class: SFX_ADVERB,
        type_flags: TS_WTYPE_ADVERB,
    },
    SuffixRule {
        suffix: b"ingly",
        replacement: b"ing",
        class: SFX_ADVERB,
        type_flags: TS_WTYPE_ADVERB | TS_WTYPE_VERB,
    },
    SuffixRule {
        suffix: b"ation",
        replacement: b"ate",
        class: SFX_ION,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"alism",
        replacement: b"al",
        class: SFX_ISM,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"aliti",
        replacement: b"al",
        class: SFX_ITY,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"iviti",
        replacement: b"ive",
        class: SFX_ITY,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ously",
        replacement: b"ous",
        class: SFX_ADVERB,
        type_flags: TS_WTYPE_ADVERB,
    },
    SuffixRule {
        suffix: b"ally",
        replacement: b"al",
        class: SFX_ADVERB,
        type_flags: TS_WTYPE_ADVERB,
    },
    SuffixRule {
        suffix: b"enci",
        replacement: b"ence",
        class: SFX_NCE,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"anci",
        replacement: b"ance",
        class: SFX_NCE,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"abli",
        replacement: b"able",
        class: SFX_CAPABLE,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"izer",
        replacement: b"ize",
        class: SFX_ER,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ator",
        replacement: b"ate",
        class: SFX_ER,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ment",
        replacement: b"",
        class: SFX_MENT,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ness",
        replacement: b"",
        class: SFX_NESS,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ance",
        replacement: b"",
        class: SFX_NCE,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ence",
        replacement: b"",
        class: SFX_NCE,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"able",
        replacement: b"",
        class: SFX_CAPABLE,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ible",
        replacement: b"",
        class: SFX_CAPABLE,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"tion",
        replacement: b"",
        class: SFX_ION,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"sion",
        replacement: b"",
        class: SFX_ION,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ity",
        replacement: b"",
        class: SFX_ITY,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ism",
        replacement: b"",
        class: SFX_ISM,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ive",
        replacement: b"",
        class: SFX_IVE,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ous",
        replacement: b"",
        class: SFX_OUS,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ies",
        replacement: b"y",
        class: SFX_PLURAL,
        type_flags: TS_WTYPE_PLURAL,
    },
    SuffixRule {
        suffix: b"ied",
        replacement: b"y",
        class: SFX_PAST,
        type_flags: TS_WTYPE_VERB,
    },
    SuffixRule {
        suffix: b"est",
        replacement: b"",
        class: SFX_EST,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ing",
        replacement: b"",
        class: SFX_PARTICIPLE,
        type_flags: TS_WTYPE_VERB,
    },
    SuffixRule {
        suffix: b"ed",
        replacement: b"",
        class: SFX_PAST,
        type_flags: TS_WTYPE_VERB,
    },
    SuffixRule {
        suffix: b"ly",
        replacement: b"",
        class: SFX_ADVERB,
        type_flags: TS_WTYPE_ADVERB,
    },
    SuffixRule {
        suffix: b"er",
        replacement: b"",
        class: SFX_ER,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"al",
        replacement: b"",
        class: SFX_AL,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"ic",
        replacement: b"",
        class: SFX_IC,
        type_flags: TS_WTYPE_DERIVED,
    },
    SuffixRule {
        suffix: b"es",
        replacement: b"",
        class: SFX_PLURAL,
        type_flags: TS_WTYPE_PLURAL,
    },
    SuffixRule {
        suffix: b"s",
        replacement: b"",
        class: SFX_PLURAL,
        type_flags: TS_WTYPE_PLURAL,
    },
];

#[inline]
fn ascii_vowel_y(c: u8) -> bool {
    matches!(c, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn lite_prefix(word: &[u8], len: usize) -> (usize, u8) {
    debug_assert!(len <= word.len());
    let w = &word[..len];
    // paq8px EnglishStemmer's conservative strips.  irr/unn/non remove the
    // first two letters exactly as paq does (irr->r..., unn->n..., non->n...),
    // because the purpose is a stable root feature rather than linguistic perfection.
    if len > 5 && w.starts_with(b"irr") && matches!(w[3], b'a' | b'e') {
        (2, 1)
    } else if len > 5 && w.starts_with(b"unn") {
        (2, 1)
    } else if len > 5 && w.starts_with(b"non") {
        (2 + usize::from(len > 3 && w[3] == b'-'), 1)
    } else if len > 5 && w.starts_with(b"over") {
        (4, 2)
    } else if len > 6 && w.starts_with(b"under") {
        (5, 3)
    // High-frequency enwik prefix classes.  These are classified but not
    // stripped: re/pre/inter/trans/sub are too polysemous for a Porter-less
    // rewrite, yet their presence is useful rolling word-type evidence.
    } else if len > 4 && w.starts_with(b"re") {
        (0, 4)
    } else if len > 5 && w.starts_with(b"pre") {
        (0, 5)
    } else if len > 7 && w.starts_with(b"inter") {
        (0, 6)
    } else if len > 7 && w.starts_with(b"trans") {
        (0, 7)
    } else if len > 5 && w.starts_with(b"sub") {
        (0, 8)
    } else if len > 6 && w.starts_with(b"semi") {
        (0, 9)
    } else if len > 6 && w.starts_with(b"anti") {
        (0, 10)
    } else if len > 7 && w.starts_with(b"multi") {
        (0, 11)
    } else {
        (0, 0)
    }
}

fn plural_s_allowed(word: &[u8], len: usize) -> bool {
    // Porter2's practical guard: delete final s only when the preceding word
    // part has a vowel before the immediately preceding consonant/vowel slot.
    // This keeps "this"/"gas" intact while reducing "cats"/"characters".
    if len < 4 {
        return false;
    }
    word[..len.saturating_sub(2)]
        .iter()
        .any(|&c| ascii_vowel_y(c))
}

fn lite_stem(word: &[u8], len: usize) -> LiteStem {
    debug_assert!(len <= word.len());
    debug_assert!(len <= 32);
    let (prefix_strip, prefix_class) = lite_prefix(word, len);
    let mut selected: Option<&SuffixRule> = None;
    for rule in SUFFIX_RULES {
        let sl = rule.suffix.len();
        if len <= sl + 2 || word[len - sl..len] != *rule.suffix {
            continue;
        }
        let root_len = len - sl;
        // Short roots are deliberately not reduced.  Two-letter suffixes get
        // a stricter root guard because -al/-ic/-er/-ly are otherwise much too
        // aggressive without Porter's R1/R2 machinery.
        if root_len < 3 || (sl <= 2 && root_len < 4) {
            continue;
        }
        if !word[..root_len].iter().any(|&c| ascii_vowel_y(c)) {
            continue;
        }
        if rule.suffix == b"s" && !plural_s_allowed(word, len) {
            continue;
        }
        selected = Some(rule);
        break;
    }

    let mut out = LiteStem {
        buf: [0; 32],
        len: 0,
        suffix_class: selected.map_or(0, |r| r.class),
        prefix_class,
        type_flags: selected.map_or(0, |r| r.type_flags),
    };
    let (suffix_len, replacement) =
        selected.map_or((0, &b""[..]), |r| (r.suffix.len(), r.replacement));
    let root_end = len - suffix_len;
    let stem_start = if prefix_strip < root_end && root_end - prefix_strip >= 3 {
        prefix_strip
    } else {
        0
    };
    let root_len = root_end - stem_start;
    let copy_len = root_len.min(32);
    out.buf[..copy_len].copy_from_slice(&word[stem_start..stem_start + copy_len]);
    out.len = copy_len;
    for &c in replacement {
        if out.len < 32 {
            out.buf[out.len] = c;
            out.len += 1;
        }
    }
    // If the conservative guards still produced a degenerate stem, retain the
    // full surface form.  The affix classes remain as type evidence; only the
    // identity hash is left unmerged.
    if out.len < 3 {
        out.buf = [0; 32];
        out.buf[..len].copy_from_slice(&word[..len]);
        out.len = len;
    }
    out
}

fn lite_stem_hash(stem: &LiteStem) -> u64 {
    let mut h = 0u64;
    for &c in &stem.buf[..stem.len] {
        h = update_word_hash(h, c);
    }
    h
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

    // ---- XMLATTR2 exact parser/attribute/content state.  This is additive
    // causal state only; none of it feeds the grand-v6 wiki keys above.
    xt_state: u8,
    xt_prev_state: u8,
    xt_seen: bool,
    xt_end_tag: bool,
    xt_empty: bool,
    xt_attr_name: u64,
    xt_attr_len: u32,
    xt_attr_index: u32,
    xt_attr_eq: bool,
    xt_attr_quote: u8,
    xt_attr_value_len: u32,
    xt_content_type: u16,
    xt_content_len: u32,
    xt_tail: u128,

    // ---- TYPESTREAM2-lite completed-word and prose-stream state.
    ts_prev1_stem: u64,
    ts_prev1_type: u8,
    ts_prev1_suffix: u8,
    ts_prev1_prefix: u8,
    ts_prev2_stem: u64,
    ts_prev2_type: u8,
    ts_prev2_suffix: u8,
    ts_prev2_prefix: u8,
    ts_prev3_type: u8,
    ts_have_word: bool,
    ts_sent_hash: u64,
    ts_sent_words: u32,
    ts_last_sent_hash: u64,
    ts_last_sent_words: u32,
    ts_sentences_in_para: u32,
    ts_para_hash: u64,
    ts_para_words: u32,
    ts_last_para_hash: u64,
    ts_last_para_words: u32,

    // ---- prepared per-byte keys
    key_coarse: u64,
    key_fine: u64,
    key_entity: u64,
    key_stem_cur: u64,
    key_stem_prev: u64,
    key_xml_state: u64,
    key_xml_attr: u64,
    key_xml_parent: u64,
    key_xml_content: u64,
    key_ts_stem: u64,
    key_ts_typeseq: u64,
    key_ts_sentence: u64,
    key_ts_paragraph: u64,
    act_coarse: bool,
    act_fine: bool,
    act_entity: bool,
    act_stem_cur: bool,
    act_stem_prev: bool,
    act_xml_state: bool,
    act_xml_attr: bool,
    act_xml_parent: bool,
    act_xml_content: bool,
    act_ts_stem: bool,
    act_ts_typeseq: bool,
    act_ts_sentence: bool,
    act_ts_paragraph: bool,

    // ---- indirect bit-history tables
    table_coarse: BinaryContextTable,
    table_fine: BinaryContextTable,
    table_entity: BinaryContextTable,
    table_stem_cur: BinaryContextTable,
    table_stem_prev: BinaryContextTable,
    table_xml_state: BinaryContextTable,
    table_xml_attr: BinaryContextTable,
    table_xml_parent: BinaryContextTable,
    table_xml_content: BinaryContextTable,
    table_ts_stem: BinaryContextTable,
    table_ts_typeseq: BinaryContextTable,
    table_ts_sentence: BinaryContextTable,
    table_ts_paragraph: BinaryContextTable,

    use_parser: bool,
    use_entity: bool,
    use_stem: bool,
    xmlattr_mask: u8,
    typestream_mask: u8,
}

impl WikiCtxExperts {
    pub fn new(mask: u8) -> Self {
        Self::new_with_extensions(mask, 0, 0)
    }

    pub fn new_with_extensions(mask: u8, xmlattr_mask: u8, typestream_mask: u8) -> Self {
        fn xt_table(enabled: bool, slots: usize) -> BinaryContextTable {
            BinaryContextTable::new(if enabled { slots } else { 16 }, 2)
        }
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
            xt_state: XT_NONE,
            xt_prev_state: XT_NONE,
            xt_seen: false,
            xt_end_tag: false,
            xt_empty: false,
            xt_attr_name: 0,
            xt_attr_len: 0,
            xt_attr_index: 0,
            xt_attr_eq: false,
            xt_attr_quote: 0,
            xt_attr_value_len: 0,
            xt_content_type: 0,
            xt_content_len: 0,
            xt_tail: 0,
            ts_prev1_stem: 0,
            ts_prev1_type: 0,
            ts_prev1_suffix: 0,
            ts_prev1_prefix: 0,
            ts_prev2_stem: 0,
            ts_prev2_type: 0,
            ts_prev2_suffix: 0,
            ts_prev2_prefix: 0,
            ts_prev3_type: 0,
            ts_have_word: false,
            ts_sent_hash: 0,
            ts_sent_words: 0,
            ts_last_sent_hash: 0,
            ts_last_sent_words: 0,
            ts_sentences_in_para: 0,
            ts_para_hash: 0,
            ts_para_words: 0,
            ts_last_para_hash: 0,
            ts_last_para_words: 0,
            key_coarse: 0,
            key_fine: 0,
            key_entity: 0,
            key_stem_cur: 0,
            key_stem_prev: 0,
            key_xml_state: 0,
            key_xml_attr: 0,
            key_xml_parent: 0,
            key_xml_content: 0,
            key_ts_stem: 0,
            key_ts_typeseq: 0,
            key_ts_sentence: 0,
            key_ts_paragraph: 0,
            act_coarse: false,
            act_fine: false,
            act_entity: false,
            act_stem_cur: false,
            act_stem_prev: false,
            act_xml_state: false,
            act_xml_attr: false,
            act_xml_parent: false,
            act_xml_content: false,
            act_ts_stem: false,
            act_ts_typeseq: false,
            act_ts_sentence: false,
            act_ts_paragraph: false,
            table_coarse: BinaryContextTable::new(1 << 15, 2),
            table_fine: BinaryContextTable::new(1 << 17, 2),
            table_entity: BinaryContextTable::new(1 << 14, 2),
            table_stem_cur: BinaryContextTable::new(1 << 17, 2),
            table_stem_prev: BinaryContextTable::new(1 << 16, 2),
            table_xml_state: xt_table(xmlattr_mask & XMLATTR2_STATE != 0, 1 << 15),
            table_xml_attr: xt_table(xmlattr_mask & XMLATTR2_ATTR != 0, 1 << 16),
            table_xml_parent: xt_table(xmlattr_mask & XMLATTR2_PARENT != 0, 1 << 15),
            table_xml_content: xt_table(xmlattr_mask & XMLATTR2_CONTENT != 0, 1 << 15),
            table_ts_stem: xt_table(typestream_mask & TYPESTREAM2_STEM != 0, 1 << 16),
            table_ts_typeseq: xt_table(typestream_mask & TYPESTREAM2_TYPESEQ != 0, 1 << 15),
            table_ts_sentence: xt_table(typestream_mask & TYPESTREAM2_SENTENCE != 0, 1 << 16),
            table_ts_paragraph: xt_table(typestream_mask & TYPESTREAM2_PARAGRAPH != 0, 1 << 15),
            use_parser: mask & WIKI_PARSER != 0,
            use_entity: mask & WIKI_ENTITY != 0,
            use_stem: mask & WIKI_STEM != 0,
            xmlattr_mask,
            typestream_mask,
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

        // ---- XMLATTR2 exact parser-state transition key.  This is the paq8px
        // XMLModel pState/state/level/end-tag relation in a small indirect
        // table.  It sleeps until at least one plausible XML tag has been seen,
        // so plain non-XML text does not pay a spurious always-on context.
        let xml_on = self.xmlattr_mask != 0 && self.xt_seen;
        if xml_on && self.xmlattr_mask & XMLATTR2_STATE != 0 {
            let transition = (self.xt_prev_state as u64)
                | ((self.xt_state as u64) << 3)
                | ((self.xt_end_tag as u64) << 6)
                | ((self.xt_empty as u64) << 7)
                | ((self.depth.min(15) as u64) << 8);
            let lastcls = if self.have_last {
                byte_class(self.last_byte)
            } else {
                8
            };
            self.key_xml_state = combine4(
                transition,
                self.tag_hash,
                lastcls,
                zone,
                0xA0157A7E00000001u64,
            );
            self.act_xml_state = true;
        } else {
            self.act_xml_state = false;
        }

        // ---- XMLATTR2 attribute-name x attribute-index x owning-tag key.
        if xml_on && self.xmlattr_mask & XMLATTR2_ATTR != 0 {
            self.act_xml_attr = matches!(
                self.xt_state,
                XT_READ_TAG | XT_READ_ATTR_NAME | XT_READ_ATTR_VALUE
            ) && (self.xt_attr_len != 0 || self.xt_attr_index != 0);
            if self.act_xml_attr {
                let aux = (self.xt_attr_index.min(15) as u64)
                    | ((self.xt_state as u64) << 4)
                    | ((self.xt_attr_len.min(31) as u64) << 7)
                    | ((self.xt_attr_value_len.min(31) as u64) << 12);
                self.key_xml_attr = combine4(
                    self.xt_attr_name,
                    aux,
                    self.tag_hash,
                    self.depth.min(15) as u64,
                    0xA77E1B0000000001u64,
                );
            }
        } else {
            self.act_xml_attr = false;
        }

        // ---- XMLATTR2 parent-tag x current-tag relation.  Inside an opening
        // tag the new element is tag_hash and its parent is the top of the
        // existing wiki stack; in content the current element is that top and
        // the parent is one below it.  This deliberately reuses the existing
        // stack/depth rather than maintaining a second element stack.
        if xml_on && self.xmlattr_mask & XMLATTR2_PARENT != 0 {
            let (cur, par, mode) = if self.in_xml_tag && self.tag_len != 0 {
                let par = if self.depth == 0 {
                    0
                } else {
                    self.stack[self.depth - 1]
                };
                (self.tag_hash, par, 1u64 + self.tag_closing as u64)
            } else if self.depth != 0 {
                let cur = self.stack[self.depth - 1];
                let par = if self.depth >= 2 {
                    self.stack[self.depth - 2]
                } else {
                    0
                };
                (cur, par, 3u64)
            } else {
                (0, 0, 0)
            };
            self.act_xml_parent = cur != 0 && mode != 0;
            if self.act_xml_parent {
                let aux = mode
                    | ((self.depth.min(15) as u64) << 2)
                    | ((self.xt_state as u64) << 6)
                    | ((self.xt_end_tag as u64) << 9);
                self.key_xml_parent = combine4(cur, par, aux, zone, 0xA9E17E0000000001u64);
            }
        } else {
            self.act_xml_parent = false;
        }

        // ---- XMLATTR2 coarse content-type flags.  Number/date/time/url are
        // cumulative for the current element content and deliberately coarse:
        // they are flags in a context, not a validating XML parser rewrite.
        if xml_on && self.xmlattr_mask & XMLATTR2_CONTENT != 0 {
            self.act_xml_content = self.xt_state == XT_READ_CONTENT && self.depth != 0;
            if self.act_xml_content {
                let lenclass = match self.xt_content_len {
                    0..=3 => 0u64,
                    4..=11 => 1,
                    12..=39 => 2,
                    40..=127 => 3,
                    _ => 4,
                };
                let cur = self.stack[self.depth - 1];
                let aux = (self.xt_content_type as u64)
                    | (lenclass << 4)
                    | ((self.xt_content_len.min(15) as u64) << 7);
                self.key_xml_content = combine4(
                    cur,
                    aux,
                    zone,
                    self.depth.min(15) as u64,
                    0xC07E070000000001u64,
                );
            }
        } else {
            self.act_xml_content = false;
        }

        // ---- TYPESTREAM2 enriched current-stem stream.
        let ts_stem_active =
            self.typestream_mask & TYPESTREAM2_STEM != 0 && self.cur_len >= 3 && self.cur_len <= 32;
        if ts_stem_active {
            let blen = self.cur_len.min(32);
            let ls = lite_stem(&self.cur_buf, blen);
            let sh = lite_stem_hash(&ls);
            let typebits = (ls.suffix_class as u64)
                | ((ls.prefix_class as u64) << 5)
                | ((ls.type_flags as u64) << 10)
                | ((self.cur_firstcap as u64) << 18)
                | ((self.cur_digit as u64) << 19);
            self.key_ts_stem = combine4(
                sh,
                self.cur_len.min(63) as u64,
                typebits,
                zone,
                0x799E57EA00000001u64,
            );
        }
        self.act_ts_stem = ts_stem_active;

        // ---- TYPESTREAM2 rolling word-type sequence.  This lane deliberately
        // contains no stem identity: it tests whether affix/closed-class type
        // order itself earns information beyond the existing lexical lanes.
        let ts_type_active = self.typestream_mask & TYPESTREAM2_TYPESEQ != 0 && self.ts_have_word;
        if ts_type_active {
            let boundary = if self.cur_len == 0 && self.have_last {
                byte_class(self.last_byte) + 1
            } else {
                0
            };
            let seq = (self.ts_prev1_type as u64)
                | ((self.ts_prev2_type as u64) << 8)
                | ((self.ts_prev3_type as u64) << 16)
                | ((self.ts_prev1_suffix as u64) << 24)
                | ((self.ts_prev1_prefix as u64) << 29);
            let feats = boundary
                | ((self.cur_len.min(15) as u64) << 4)
                | ((self.ts_sent_words.min(15) as u64) << 8);
            self.key_ts_typeseq = combine4(
                seq,
                feats,
                zone,
                ((self.ts_prev2_suffix as u64) << 8) | ((self.ts_prev2_prefix as u64) << 16),
                0x799E5E9000000001u64,
            );
        }
        self.act_ts_typeseq = ts_type_active;

        // ---- TYPESTREAM2 sentence stem stream: order-sensitive rolling hash
        // of lite-stemmed prose words in the current sentence plus the just-
        // completed sentence hash.  Counts are coarsely capped to avoid a
        // sparse exact-position explosion.
        let ts_sent_active = self.typestream_mask & TYPESTREAM2_SENTENCE != 0
            && (self.ts_sent_words != 0 || self.ts_last_sent_words != 0);
        if ts_sent_active {
            let counts = (self.ts_sent_words.min(15) as u64)
                | ((self.ts_last_sent_words.min(15) as u64) << 4)
                | ((self.cur_len.min(7) as u64) << 8)
                | ((self.ts_sentences_in_para.min(7) as u64) << 11);
            self.key_ts_sentence = combine4(
                self.ts_sent_hash,
                self.ts_last_sent_hash,
                counts,
                zone,
                0x5E7ECE0000000001u64,
            );
        }
        self.act_ts_sentence = ts_sent_active;

        // ---- TYPESTREAM2 paragraph stem stream, analogous but wider-scope.
        let ts_para_active = self.typestream_mask & TYPESTREAM2_PARAGRAPH != 0
            && (self.ts_para_words != 0 || self.ts_last_para_words != 0);
        if ts_para_active {
            let counts = (self.ts_para_words.min(31) as u64)
                | ((self.ts_last_para_words.min(31) as u64) << 5)
                | ((self.ts_sentences_in_para.min(7) as u64) << 10)
                | ((self.cur_len.min(7) as u64) << 13);
            self.key_ts_paragraph = combine4(
                self.ts_para_hash,
                self.ts_last_para_hash,
                counts,
                zone,
                0xA9A9A9A000000001u64,
            );
        }
        self.act_ts_paragraph = ts_para_active;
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

    pub fn xml_state_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.key_xml_state | 0xA0157A7E00000000u64;
        self.table_xml_state
            .prepare(context, self.act_xml_state, bitctx);
        self.table_xml_state.prediction_q12()
    }

    pub fn xml_attr_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.key_xml_attr | 0xA77E1B0000000000u64;
        self.table_xml_attr
            .prepare(context, self.act_xml_attr, bitctx);
        self.table_xml_attr.prediction_q12()
    }

    pub fn xml_parent_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.key_xml_parent | 0xA9E17E0000000000u64;
        self.table_xml_parent
            .prepare(context, self.act_xml_parent, bitctx);
        self.table_xml_parent.prediction_q12()
    }

    pub fn xml_content_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.key_xml_content | 0xC07E070000000000u64;
        self.table_xml_content
            .prepare(context, self.act_xml_content, bitctx);
        self.table_xml_content.prediction_q12()
    }

    pub fn ts_stem_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.key_ts_stem | 0x799E57EA00000000u64;
        self.table_ts_stem
            .prepare(context, self.act_ts_stem, bitctx);
        self.table_ts_stem.prediction_q12()
    }

    pub fn ts_typeseq_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.key_ts_typeseq | 0x799E5E9000000000u64;
        self.table_ts_typeseq
            .prepare(context, self.act_ts_typeseq, bitctx);
        self.table_ts_typeseq.prediction_q12()
    }

    pub fn ts_sentence_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.key_ts_sentence | 0x5E7ECE0000000000u64;
        self.table_ts_sentence
            .prepare(context, self.act_ts_sentence, bitctx);
        self.table_ts_sentence.prediction_q12()
    }

    pub fn ts_paragraph_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.key_ts_paragraph | 0xA9A9A9A000000000u64;
        self.table_ts_paragraph
            .prepare(context, self.act_ts_paragraph, bitctx);
        self.table_ts_paragraph.prediction_q12()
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
        if self.xmlattr_mask & XMLATTR2_STATE != 0 {
            self.table_xml_state.update(bit);
        }
        if self.xmlattr_mask & XMLATTR2_ATTR != 0 {
            self.table_xml_attr.update(bit);
        }
        if self.xmlattr_mask & XMLATTR2_PARENT != 0 {
            self.table_xml_parent.update(bit);
        }
        if self.xmlattr_mask & XMLATTR2_CONTENT != 0 {
            self.table_xml_content.update(bit);
        }
        if self.typestream_mask & TYPESTREAM2_STEM != 0 {
            self.table_ts_stem.update(bit);
        }
        if self.typestream_mask & TYPESTREAM2_TYPESEQ != 0 {
            self.table_ts_typeseq.update(bit);
        }
        if self.typestream_mask & TYPESTREAM2_SENTENCE != 0 {
            self.table_ts_sentence.update(bit);
        }
        if self.typestream_mask & TYPESTREAM2_PARAGRAPH != 0 {
            self.table_ts_paragraph.update(bit);
        }
    }

    #[inline]
    fn xt_tail_at(&self, pos: usize) -> u8 {
        if pos >= 16 {
            0
        } else {
            ((self.xt_tail >> (pos * 8)) & 0xff) as u8
        }
    }

    fn xt_ends_pat(&self, pat: &[u8]) -> bool {
        if pat.len() > 16 {
            return false;
        }
        for (j, &want) in pat.iter().enumerate() {
            let pos = pat.len() - 1 - j;
            if self.xt_tail_at(pos).to_ascii_lowercase() != want {
                return false;
            }
        }
        true
    }

    fn xt_detect_content(&mut self, byte: u8) {
        if byte.is_ascii_digit() {
            self.xt_content_type |= CTEXT_NUMBER;
        }
        // ISO-like YYYY-MM-DD and the symmetric DD-MM-YYYY/DD.MM.YYYY shape.
        // Detection fires only when the final digit arrives; flags then persist
        // for this element content exactly like paq8px's coarse content flags.
        let tail = self.xt_tail;
        let tail_at = |pos: usize| -> u8 {
            if pos >= 16 {
                0
            } else {
                ((tail >> (pos * 8)) & 0xff) as u8
            }
        };
        let digit_at = |pos: usize| tail_at(pos).is_ascii_digit();
        let sep_at = |pos: usize| matches!(tail_at(pos), b'-' | b'.');
        let iso_date = digit_at(9)
            && digit_at(8)
            && digit_at(7)
            && digit_at(6)
            && sep_at(5)
            && digit_at(4)
            && digit_at(3)
            && sep_at(2)
            && digit_at(1)
            && digit_at(0);
        let day_first = digit_at(9)
            && digit_at(8)
            && sep_at(7)
            && digit_at(6)
            && digit_at(5)
            && sep_at(4)
            && digit_at(3)
            && digit_at(2)
            && digit_at(1)
            && digit_at(0);
        if iso_date || day_first {
            self.xt_content_type |= CTEXT_DATE;
        }
        let time8 = digit_at(7)
            && digit_at(6)
            && self.xt_tail_at(5) == b':'
            && digit_at(4)
            && digit_at(3)
            && self.xt_tail_at(2) == b':'
            && digit_at(1)
            && digit_at(0);
        let time5 = digit_at(4)
            && digit_at(3)
            && self.xt_tail_at(2) == b':'
            && digit_at(1)
            && digit_at(0)
            && !digit_at(5);
        if time8 || time5 {
            self.xt_content_type |= CTEXT_TIME;
        }
        if self.xt_ends_pat(b"http://") || self.xt_ends_pat(b"https://") {
            self.xt_content_type |= CTEXT_URL;
        }
    }

    #[inline]
    fn xt_content_or_none(&self) -> u8 {
        if self.depth != 0 {
            XT_READ_CONTENT
        } else {
            XT_NONE
        }
    }

    /// Advance the additive XMLATTR2 parser state after the legacy wiki XML
    /// machine has consumed the same byte.  This ordering makes the existing
    /// depth/stack causally available for parent/content keys without changing
    /// their grand-v6 semantics.
    fn update_xmlattr_state(&mut self, byte: u8) {
        if self.xmlattr_mask == 0 {
            return;
        }
        let prior = self.xt_state;
        match self.xt_state {
            XT_NONE | XT_READ_CONTENT => {
                if byte == b'<' {
                    self.xt_state = XT_READ_TAG_NAME;
                    self.xt_end_tag = false;
                    self.xt_empty = false;
                    self.xt_attr_name = 0;
                    self.xt_attr_len = 0;
                    self.xt_attr_index = 0;
                    self.xt_attr_eq = false;
                    self.xt_attr_quote = 0;
                    self.xt_attr_value_len = 0;
                    self.xt_content_type = 0;
                    self.xt_content_len = 0;
                } else {
                    self.xt_state = self.xt_content_or_none();
                    if self.xt_state == XT_READ_CONTENT {
                        self.xt_content_len = self.xt_content_len.saturating_add(1);
                        self.xt_detect_content(byte);
                    }
                }
            }
            XT_READ_TAG_NAME => {
                if self.last4 == u32::from_be_bytes(*b"<!--") {
                    self.xt_state = XT_READ_COMMENT;
                } else if self.xt_ends_pat(b"<![cdata[") {
                    self.xt_state = XT_READ_CDATA;
                } else if byte.is_ascii_alphanumeric()
                    || (self.tag_len != 0 && matches!(byte, b':' | b'-' | b'.' | b'_'))
                {
                    self.xt_seen = true;
                } else if byte == b'/' && self.tag_len == 0 {
                    self.xt_end_tag = true;
                } else if matches!(byte, b' ' | b'\t' | b'\r' | b'\n') && self.tag_len != 0 {
                    self.xt_state = XT_READ_TAG;
                } else if byte == b'>' {
                    self.xt_state = if self.xt_end_tag || self.xt_empty {
                        self.xt_content_or_none()
                    } else {
                        XT_READ_CONTENT
                    };
                } else if !matches!(byte, b'!' | b'-' | b'[') {
                    self.xt_state = XT_NONE;
                }
            }
            XT_READ_TAG => {
                if byte == b'/' {
                    self.xt_empty = true;
                } else if byte == b'>' {
                    self.xt_state = if self.xt_empty {
                        self.xt_content_or_none()
                    } else {
                        XT_READ_CONTENT
                    };
                } else if !matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
                    self.xt_state = XT_READ_ATTR_NAME;
                    self.xt_attr_name = update_word_hash(0, byte.to_ascii_lowercase());
                    self.xt_attr_len = 1;
                    self.xt_attr_eq = false;
                    self.xt_attr_quote = 0;
                    self.xt_attr_value_len = 0;
                }
            }
            XT_READ_ATTR_NAME => {
                if byte == b'=' {
                    self.xt_attr_eq = true;
                } else if self.xt_attr_eq && matches!(byte, b'"' | b'\'') {
                    self.xt_state = XT_READ_ATTR_VALUE;
                    self.xt_attr_quote = byte;
                    self.xt_attr_value_len = 0;
                } else if byte == b'>' {
                    self.xt_state = if self.xt_empty || self.xt_end_tag {
                        self.xt_content_or_none()
                    } else {
                        XT_READ_CONTENT
                    };
                } else if byte.is_ascii_alphanumeric() || matches!(byte, b':' | b'-' | b'.' | b'_')
                {
                    self.xt_attr_name =
                        update_word_hash(self.xt_attr_name, byte.to_ascii_lowercase());
                    self.xt_attr_len = (self.xt_attr_len + 1).min(255);
                }
            }
            XT_READ_ATTR_VALUE => {
                if byte == self.xt_attr_quote {
                    self.xt_attr_index = (self.xt_attr_index + 1).min(255);
                    self.xt_state = XT_READ_TAG;
                    self.xt_attr_eq = false;
                    self.xt_attr_quote = 0;
                } else {
                    self.xt_attr_value_len = (self.xt_attr_value_len + 1).min(255);
                    self.xt_detect_content(byte);
                }
            }
            XT_READ_CDATA => {
                if self.xt_ends_pat(b"]]>") {
                    self.xt_state = self.xt_content_or_none();
                }
            }
            XT_READ_COMMENT => {
                if self.xt_ends_pat(b"-->") {
                    self.xt_state = self.xt_content_or_none();
                }
            }
            _ => {
                self.xt_state = XT_NONE;
            }
        }
        self.xt_prev_state = prior;
    }

    /// Reveal the coded byte and advance every causal state machine.
    pub fn update_byte(&mut self, byte: u8) {
        let lc = byte.to_ascii_lowercase();
        let p = self.prev_byte;
        let pp = self.prev2_byte;
        let zone_before = self.zone();

        // Rolling 4-byte window, most recent byte in the low position.
        self.last4 = (self.last4 << 8) | byte as u32;
        self.xt_tail = (self.xt_tail << 8) | byte as u128;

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

        self.update_xmlattr_state(byte);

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
        let mut completed_lite: Option<LiteStem> = None;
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

                if self.typestream_mask != 0 {
                    let mut ls = lite_stem(&self.cur_buf, blen);
                    if is_closed_class(&self.cur_buf, blen) {
                        ls.type_flags |= TS_WTYPE_CLOSED;
                    }
                    if self.cur_firstcap {
                        ls.type_flags |= TS_WTYPE_CAP;
                    }
                    if self.cur_digit {
                        ls.type_flags |= TS_WTYPE_DIGIT;
                    }
                    if self.cur_len >= 8 {
                        ls.type_flags |= TS_WTYPE_LONG;
                    }
                    completed_lite = Some(ls);
                }
                self.cur_len = 0;
                self.cur_firstcap = false;
                self.cur_digit = false;
            }
        }

        if let Some(ls) = completed_lite {
            let sh = lite_stem_hash(&ls);
            self.ts_prev3_type = self.ts_prev2_type;
            self.ts_prev2_stem = self.ts_prev1_stem;
            self.ts_prev2_type = self.ts_prev1_type;
            self.ts_prev2_suffix = self.ts_prev1_suffix;
            self.ts_prev2_prefix = self.ts_prev1_prefix;
            self.ts_prev1_stem = sh;
            self.ts_prev1_type = ls.type_flags;
            self.ts_prev1_suffix = ls.suffix_class;
            self.ts_prev1_prefix = ls.prefix_class;
            self.ts_have_word = true;

            // Sentence/paragraph streams count prose zones only.  Outside XML
            // (ordinary plain text) is prose; inside dumps only title/comment/
            // text element bodies are.  XML metadata therefore cannot reset or
            // enter these streams, while markup interruptions leave them open.
            let prose = matches!(
                zone_before,
                ZONE_OUTSIDE | ZONE_TITLE | ZONE_TEXT | ZONE_COMMENT
            );
            if prose {
                let word_mix =
                    mix64(sh ^ ((ls.type_flags as u64) << 56) ^ ((ls.suffix_class as u64) << 48));
                self.ts_sent_hash = mix64(self.ts_sent_hash.rotate_left(7) ^ word_mix);
                self.ts_sent_words = (self.ts_sent_words + 1).min(1023);
                self.ts_para_hash = mix64(self.ts_para_hash.rotate_left(11) ^ word_mix);
                self.ts_para_words = (self.ts_para_words + 1).min(4095);
            }
        }

        let prose_punct = matches!(
            zone_before,
            ZONE_OUTSIDE | ZONE_TITLE | ZONE_TEXT | ZONE_COMMENT
        );
        if prose_punct && matches!(byte, b'.' | b'?' | b'!') {
            self.ts_last_sent_hash = self.ts_sent_hash;
            self.ts_last_sent_words = self.ts_sent_words;
            self.ts_sent_hash = 0;
            self.ts_sent_words = 0;
            self.ts_sentences_in_para = (self.ts_sentences_in_para + 1).min(255);
        }
        if byte == b'\n' && p == b'\n' {
            self.ts_last_para_hash = self.ts_para_hash;
            self.ts_last_para_words = self.ts_para_words;
            self.ts_para_hash = 0;
            self.ts_para_words = 0;
            self.ts_sentences_in_para = 0;
            self.ts_last_sent_hash = self.ts_sent_hash;
            self.ts_last_sent_words = self.ts_sent_words;
            self.ts_sent_hash = 0;
            self.ts_sent_words = 0;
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
            + self.table_xml_state.memory_bytes()
            + self.table_xml_attr.memory_bytes()
            + self.table_xml_parent.memory_bytes()
            + self.table_xml_content.memory_bytes()
            + self.table_ts_stem.memory_bytes()
            + self.table_ts_typeseq.memory_bytes()
            + self.table_ts_sentence.memory_bytes()
            + self.table_ts_paragraph.memory_bytes()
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
    fn lite_stemmer_uses_common_affix_classes_conservatively() {
        let creation = lite_stem(b"creation", 8);
        assert_eq!(&creation.buf[..creation.len], b"create");
        assert_eq!(creation.suffix_class, SFX_ION);
        let characters = lite_stem(b"characters", 10);
        assert_eq!(&characters.buf[..characters.len], b"character");
        assert_eq!(characters.suffix_class, SFX_PLURAL);
        let quickly = lite_stem(b"quickly", 7);
        assert_eq!(&quickly.buf[..quickly.len], b"quick");
        assert_eq!(quickly.suffix_class, SFX_ADVERB);
        let this = lite_stem(b"this", 4);
        assert_eq!(&this.buf[..this.len], b"this");
        assert_eq!(this.suffix_class, 0);
        let overuse = lite_stem(b"overuse", 7);
        assert_eq!(overuse.prefix_class, 2);
        let revision = lite_stem(b"revision", 8);
        assert_eq!(&revision.buf[..revision.len], b"revi");
        assert_eq!(revision.suffix_class, SFX_ION);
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
