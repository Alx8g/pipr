//! Text-oriented context experts mined from the cmix/PAQ lineage.
//!
//! These are deliberately small, bounded-memory adaptations rather than a
//! source port.  cmix keeps whitespace-delimited rolling word hashes and uses
//! sparse combinations of recent words as contexts for indirect bit-history
//! models (see cmix v21 `ContextManager::UpdateWords` and `Predictor::AddWord`).
//! The experts in this file use the same causal lexical state, but store byte
//! continuation counts so they can be evaluated as coherent byte distributions
//! in pipr's MSB-first bit tree.
//!
//! Every expert is sleeping: a first-time context trains its table after the
//! byte is revealed but contributes exactly zero mixer input on that first
//! occurrence.  Thus a useless context family cannot hide behind the smoothed
//! backoff distribution; it must earn nonzero mixture weight on repeated
//! evidence.

use crate::diet_experts::{mix64, SparseCountTable, SPARSE_ALPHA};

/// One sleeping sparse byte-continuation expert.
///
/// The distribution is the same Dirichlet decomposition used by the existing
/// sparse n-gram experts:
///
/// ```text
/// P(x | context) = base_coeff * backoff(x) + count_context(x) / den
/// ```
///
/// but only when the context already exists.  First-time contexts are neutral.
pub struct SleepingByteExpert {
    alpha: f64,
    pub active_context: bool,
    pub participating: bool,
    pub key: u64,
    pub slot: isize,
    pub n: u32,
    pub base_coeff: f64,
    pub den: f64,
}

impl SleepingByteExpert {
    pub fn new() -> Self {
        Self {
            alpha: SPARSE_ALPHA,
            active_context: false,
            participating: false,
            key: 0,
            slot: -1,
            n: 0,
            base_coeff: 1.0,
            den: 256.0 * SPARSE_ALPHA,
        }
    }

    pub fn prepare(&mut self, key: u64, active_context: bool, table: &mut SparseCountTable) {
        self.active_context = active_context;
        self.participating = false;
        self.key = key;
        self.slot = -1;
        self.n = 0;
        self.base_coeff = 1.0;
        self.den = 256.0 * self.alpha;
        if !active_context {
            return;
        }
        let slot = table.probe(key);
        if slot < 0 {
            return;
        }
        self.slot = slot;
        let slotu = slot as usize;
        self.n = table.total(slotu);
        let pseudototal = 256.0 * self.alpha;
        self.den = self.n as f64 + pseudototal;
        self.base_coeff = pseudototal / self.den;
        self.participating = true;
    }

    pub fn update(&mut self, table: &mut SparseCountTable, byte: u8) {
        if !self.active_context {
            return;
        }
        let slot = table.slot_for_update(self.key);
        table.increment(slot, byte);
    }
}

fn sparse_count_range(table: &SparseCountTable, slot: isize, lo: usize, hi: usize) -> u32 {
    if slot < 0 {
        return 0;
    }
    let slot = slot as usize;
    let mut sum = 0u32;
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        let b = b as usize;
        if b >= lo && b < hi {
            sum += c as u32;
        }
    }
    table.for_each_overflow(slot, |b, c| {
        let bu = b as usize;
        if bu >= lo && bu < hi {
            sum += c;
        }
    });
    sum
}

/// Linear sleeping-expert mass when the integer continuation count has
/// already been materialized.  The fp64 operation sequence is deliberately
/// identical to `sleeping_byte_mass`: coefficient multiplication first,
/// count/denominator division second, then one addition.
pub fn sleeping_byte_mass_from_count(
    expert: &SleepingByteExpert,
    backoff_mass: f64,
    count: u32,
) -> f64 {
    if !expert.participating || expert.slot < 0 {
        return 0.0;
    }
    expert.base_coeff * backoff_mass + count as f64 / expert.den
}

pub fn sleeping_byte_mass(
    expert: &SleepingByteExpert,
    table: &SparseCountTable,
    backoff_mass: f64,
    lo: usize,
    hi: usize,
) -> f64 {
    if !expert.participating || expert.slot < 0 {
        return 0.0;
    }
    let count = sparse_count_range(table, expert.slot, lo, hi);
    sleeping_byte_mass_from_count(expert, backoff_mass, count)
}

#[inline]
fn is_word_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c >= 0x80
}

#[inline]
fn word_byte(c: u8) -> u8 {
    c.to_ascii_lowercase()
}

#[inline]
fn update_word_hash(h: u64, c: u8) -> u64 {
    // cmix's words_[1] recurrence is h = h * (263*32) + c.  The multiplier is
    // odd and the u64 wrap is deterministic; final context construction uses
    // mix64, so exact word-prefix identity is preserved up to hash width.
    h.wrapping_mul(263 * 32).wrapping_add(c as u64)
}

#[inline]
fn byte_class(c: u8) -> u64 {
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

/// Causal lexical state and bounded continuation tables for text.
///
/// `cur_hash` is the case-folded alphanumeric/UTF-8-byte token currently being
/// read.  At the first non-word byte it is shifted into `prev1`, so `prev1`
/// and `prev2` are exact hashes of the last two completed tokens.  The state
/// is updated only after a byte has been coded, making it available bitwise
/// identically to encoder and decoder.
pub struct TextByteExperts {
    cur_hash: u64,
    prev1: u64,
    prev2: u64,
    cur_len: u32,
    gap_len: u32,
    last_byte: u8,
    have_last: bool,

    // CAPSTATE-lite lexical microstate.  `last_upper` is a saturated count of
    // positions since the last ASCII uppercase byte, with zero meaning that
    // the immediately preceding complete byte was uppercase.  The per-word
    // uppercase mask is the capitalization bitplane of the current token.
    // The per-word accumulators classify the partially read current
    // word as lower/capitalized/all-caps/mixed; `prev_cap_state` snapshots the
    // same class when the last word completed.  This state is causal and is
    // feature-gated: with CAPSTATE off none of it enters any context key.
    cap_enabled: bool,
    last_upper: u8,
    prev_upper: bool,
    prev2_upper: bool,
    cur_upper_mask: u32,
    cur_upper_count: u8,
    cur_alpha_count: u8,
    cur_first_upper: bool,
    prev_cap_state: u8,
    cap_key: u64,
    cap_active: bool,
    pub cap_indirect_bits: BinaryContextTable,

    // cmix nestModel-style expression state.  ic is an additive bracket hash,
    // pc/qc are punctuation/markup hashes, vc is a 3-bit character-class
    // history, and bc is a runaway guard for long punctuation-free stretches.
    nest_ic: i64,
    nest_pc: i64,
    nest_qc: i64,
    nest_vc: u64,
    nest_wc: u64,
    nest_last_vc: u64,
    nest_bc: u32,

    // Minimal XML/wiki tag state: the tag name hash currently being read (or
    // zero outside a tag) and the most recently closed tag name hash.
    in_tag: bool,
    tag_reading_name: bool,
    tag_closing: bool,
    tag_hash: u64,
    tag_len: u32,
    tag_pos: u32,
    last_tag_hash: u64,
    last_tag_closing: bool,

    // cmix IndirectHash state for order1=2, hashsize1=8, order2=2,
    // hashsize2=8 (one of the AddDoubleIndirect configurations).  The map is
    // tiny (64 Ki x u16), while the bit-history table below is bounded
    // associatively rather than cmix's multi-GiB shared map.
    indirect_map: Vec<u16>,
    indirect_ctx1: u32,
    indirect_context: u32,
    byte_pos: u64,
    pub indirect_bits: BinaryContextTable,

    pub table_cur: SparseCountTable,
    pub table_prev: SparseCountTable,
    pub table_bigram: SparseCountTable,
    pub table_curprev: SparseCountTable,
    pub table_nest: SparseCountTable,
    pub table_tag: SparseCountTable,

    pub cur: SleepingByteExpert,
    pub prev: SleepingByteExpert,
    pub bigram: SleepingByteExpert,
    pub curprev: SleepingByteExpert,
    pub nest: SleepingByteExpert,
    pub tag: SleepingByteExpert,

    use_cur: bool,
    use_prev: bool,
    use_bigram: bool,
    use_curprev: bool,
    use_nest: bool,
    use_tag: bool,
    use_indirect: bool,
}

pub const TEXT_WORD_CUR: u8 = 1;
pub const TEXT_WORD_PREV: u8 = 2;
pub const TEXT_WORD_BIGRAM: u8 = 4;
pub const TEXT_WORD_CURPREV: u8 = 8;
pub const TEXT_NEST: u8 = 16;
pub const TEXT_TAG: u8 = 32;
pub const TEXT_INDIRECT: u8 = 64;
pub const TEXT_ALL_WORD: u8 = TEXT_WORD_CUR | TEXT_WORD_PREV | TEXT_WORD_BIGRAM | TEXT_WORD_CURPREV;
pub const TEXT_ALL: u8 = TEXT_ALL_WORD | TEXT_NEST | TEXT_TAG | TEXT_INDIRECT;
/// Codelength-selected default on enwik6: every implemented family except the
/// word-bigram continuation table, which is redundant once current-word,
/// structural, and indirect contexts are present (see CROWN_GAP.md).
pub const TEXT_DEFAULT: u8 =
    TEXT_WORD_CUR | TEXT_WORD_PREV | TEXT_WORD_CURPREV | TEXT_NEST | TEXT_TAG | TEXT_INDIRECT;

impl TextByteExperts {
    /// Real continuation table for an enabled expert, minimum-size inert table
    /// for a mask-disabled one.  Disabled experts never activate, so their
    /// tables are never read: the small allocation is purely a type filler.
    fn table_for(enabled: bool, slots: usize, cap: usize) -> SparseCountTable {
        const COUNT_MAX_DIET: u8 = 31;
        if enabled {
            SparseCountTable::with_key_bits(slots, cap, false, 64, COUNT_MAX_DIET)
        } else {
            SparseCountTable::with_key_bits(16, 1, false, 64, COUNT_MAX_DIET)
        }
    }

    pub fn new(mask: u8) -> Self {
        Self::with_diet(mask, false)
    }

    /// `diet2` halves every continuation table's slot count.  The measured
    /// cost in the full composition on the Lean first MiB is small because
    /// repeated text contexts concentrate in a working set much smaller than
    /// the table; see DIET2_RESULTS.md.  The choice is part of the format.
    pub fn with_diet(mask: u8, diet2: bool) -> Self {
        Self::with_diet_decay(mask, diet2, false)
    }

    /// diet2 geometry plus optional deterministic 0.95 decay for the indirect
    /// bit-history table only.  Continuation-table byte experts keep their
    /// canonical count31 behavior in the measured v6 passenger.
    pub fn with_diet_decay(mask: u8, diet2: bool, decay95: bool) -> Self {
        Self::with_diet_decay_cap(mask, diet2, decay95, false)
    }

    /// CAPSTATE-enabled form.  The lexical byte experts and their masks are
    /// unchanged when `capstate` is false; when true, causal cap microstate
    /// keys one sleeping indirect bit table.  Folding that state into the
    /// legacy byte-continuation keys was implemented and measured, but is
    /// intentionally not part of the production bit format because it erased
    /// the benefit (see LINECAP_RESULTS.md).
    pub fn with_diet_decay_cap(mask: u8, diet2: bool, decay95: bool, capstate: bool) -> Self {
        let shift = if diet2 { 1 } else { 0 };
        let slots = move |full: usize| full >> shift;
        Self {
            cur_hash: 0,
            prev1: 0,
            prev2: 0,
            cur_len: 0,
            gap_len: 0,
            last_byte: 0,
            have_last: false,
            cap_enabled: capstate,
            last_upper: 63,
            prev_upper: false,
            prev2_upper: false,
            cur_upper_mask: 0,
            cur_upper_count: 0,
            cur_alpha_count: 0,
            cur_first_upper: false,
            prev_cap_state: 0,
            cap_key: 0,
            cap_active: false,
            cap_indirect_bits: BinaryContextTable::new(1 << 17, 2),
            nest_ic: 0,
            nest_pc: 0,
            nest_qc: 0,
            nest_vc: 0,
            nest_wc: 0,
            nest_last_vc: 0,
            nest_bc: 0,
            in_tag: false,
            tag_reading_name: false,
            tag_closing: false,
            tag_hash: 0,
            tag_len: 0,
            tag_pos: 0,
            last_tag_hash: 0,
            last_tag_closing: false,
            indirect_map: vec![0; 1 << 16],
            indirect_ctx1: 0,
            indirect_context: 0,
            byte_pos: 0,
            indirect_bits: BinaryContextTable::new_with_decay(1 << 17, 2, decay95),
            // The capacities mirror the memory-diet design: exact keys,
            // saturating count31 continuations, small inline rows, deterministic
            // overflow order and replacement.  Memory is bounded even for
            // adversarial input.  A mask-disabled expert is never active, so
            // its table is never probed, updated, or read; constructing that
            // table at the minimum size is exactly invisible in the bitstream.
            table_cur: Self::table_for(mask & TEXT_WORD_CUR != 0, slots(1 << 17), 2),
            table_prev: Self::table_for(mask & TEXT_WORD_PREV != 0, slots(1 << 16), 2),
            table_bigram: Self::table_for(mask & TEXT_WORD_BIGRAM != 0, slots(1 << 16), 1),
            table_curprev: Self::table_for(mask & TEXT_WORD_CURPREV != 0, slots(1 << 17), 1),
            table_nest: Self::table_for(mask & TEXT_NEST != 0, slots(1 << 17), 2),
            table_tag: Self::table_for(mask & TEXT_TAG != 0, slots(1 << 16), 2),
            cur: SleepingByteExpert::new(),
            prev: SleepingByteExpert::new(),
            bigram: SleepingByteExpert::new(),
            curprev: SleepingByteExpert::new(),
            nest: SleepingByteExpert::new(),
            tag: SleepingByteExpert::new(),
            use_cur: mask & TEXT_WORD_CUR != 0,
            use_prev: mask & TEXT_WORD_PREV != 0,
            use_bigram: mask & TEXT_WORD_BIGRAM != 0,
            use_curprev: mask & TEXT_WORD_CURPREV != 0,
            use_nest: mask & TEXT_NEST != 0,
            use_tag: mask & TEXT_TAG != 0,
            use_indirect: mask & TEXT_INDIRECT != 0,
        }
    }

    /// Packed CAPSTATE microstate used as extra key bits.  Classes are tiny
    /// and saturating by design: lastUpper 0/1/2-3/4-7/8-15/16-31/32+, the
    /// low eight bits of the current-token uppercase mask, paq's mayBeCaps
    /// (two immediately preceding uppercase bytes), and previous/current word
    /// capitalization classes.  The value is causal at byte boundaries.
    #[inline]
    fn cap_bits(&self) -> u64 {
        let lu_class = match self.last_upper {
            0 => 0u64,
            1 => 1,
            2..=3 => 2,
            4..=7 => 3,
            8..=15 => 4,
            16..=31 => 5,
            _ => 6,
        };
        let cur_state = self.cap_class(
            self.cur_len,
            self.cur_alpha_count,
            self.cur_upper_count,
            self.cur_first_upper,
        );
        // The lite uppercase mask is the capitalization bitplane of the
        // current token (bit position = token position for the first 32
        // bytes), not cmix's much broader last-32-bytes mask.  This keeps the
        // indirect key small and avoids fragmenting contexts on unrelated
        // uppercase bytes before the current word.
        lu_class
            | (((self.cur_upper_mask & 0xff) as u64) << 3)
            | (((self.prev_upper && self.prev2_upper) as u64) << 11)
            | ((self.prev_cap_state as u64) << 12)
            | ((cur_state as u64) << 15)
    }

    /// Word capitalization class: 0 none/outside, 1 lower, 2 Capitalized,
    /// 3 ALLCAPS, 4 mixed.  Digits/nonletters inside a token do not count as
    /// uppercase evidence but also do not invalidate an all-caps alphabetic
    /// core.
    #[inline]
    fn cap_class(&self, len: u32, alpha_count: u8, upper_count: u8, first_upper: bool) -> u8 {
        if len == 0 {
            0
        } else if upper_count == 0 {
            1
        } else if first_upper && upper_count == 1 {
            2
        } else if alpha_count != 0 && upper_count == alpha_count {
            3
        } else {
            4
        }
    }

    /// Per-bit input for the CAPSTATE indirect context
    /// (current-word hash, length class, cap microstate).  The table uses the
    /// same sleeping exact-key bit histograms as the other indirect text
    /// experts; first-use contexts train without emitting input.  Its 2^18-slot
    /// two-way geometry is intentionally smaller than the canonical text
    /// indirect table but large enough for high-cardinality lexical keys.
    pub fn cap_input(&mut self, bitctx: u8) -> Option<u16> {
        let context = self.cap_key | 0xCA957A7E00000000u64;
        self.cap_indirect_bits
            .prepare(context, self.cap_active, bitctx);
        self.cap_indirect_bits.prediction_q12()
    }

    /// Compute all next-byte lexical contexts.  Must be called before the
    /// first bit of the byte, while the lexical state still describes only the
    /// already-coded prefix.
    pub fn prepare_byte(&mut self) {
        let cur_active = self.use_cur && self.cur_len >= 2;
        let capbits = if self.cap_enabled { self.cap_bits() } else { 0 };
        // CAPSTATE deliberately does not fork the legacy byte-continuation
        // keys.  Full and four-bit gated folds were implemented and measured;
        // both cost far more than they returned because capitalization is
        // already implicit in the revealed prefix bits.  The causal cap state
        // is therefore carried only by the separate sleeping indirect lane.
        let cur_len_feature = self.cur_len.min(63) as u64;
        let cur_key = combine2(self.cur_hash, cur_len_feature, 0xA57E11D00A57E11);
        self.cur.prepare(cur_key, cur_active, &mut self.table_cur);

        let boundary = self.cur_len == 0 && self.have_last;
        let prev_active = self.use_prev && boundary && self.prev1 != 0;
        let boundary_features = (self.last_byte as u64)
            | ((self.gap_len.min(15) as u64) << 8)
            | (byte_class(self.last_byte) << 12);
        let prev_key = combine2(self.prev1, boundary_features, 0xB16A00B16A00B1);
        self.prev
            .prepare(prev_key, prev_active, &mut self.table_prev);

        let bigram_active = self.use_bigram && boundary && self.prev1 != 0 && self.prev2 != 0;
        let bigram_key = combine3(self.prev1, self.prev2, boundary_features, 0xC12600C12600C1);
        self.bigram
            .prepare(bigram_key, bigram_active, &mut self.table_bigram);

        let curprev_active = self.use_curprev && self.cur_len >= 2 && self.prev1 != 0;
        let curprev_key = combine3(self.cur_hash, self.prev1, cur_len_feature, 0xD00DF00D00D00D);
        self.curprev
            .prepare(curprev_key, curprev_active, &mut self.table_curprev);

        // CAPSTATE indirect key: the lowercase-folded current token supplies
        // identity, while length and capitalization state restore the erased
        // lexical microstate.  It activates as soon as a partial token exists;
        // the table itself remains sleeping until a bit node has evidence.
        let len_class = match self.cur_len {
            0 => 0u64,
            1 => 1,
            2 => 2,
            3 => 3,
            4..=5 => 4,
            6..=9 => 5,
            10..=17 => 6,
            _ => 7,
        };
        self.cap_key = combine3(self.cur_hash, len_class, capbits, 0xCA957A7E0CA957A7u64);
        // Active inside partial words.  Boundary-only positions intentionally
        // stay asleep: without cmix's sentence/segment machine they are too
        // heterogeneous, and the measured lite family is aimed at the strong
        // lowercase-vs-Capitalized-vs-ALLCAPS continuation evidence instead.
        self.cap_active = self.cap_enabled && self.cur_len != 0 && self.cur_hash != 0;

        // Expression/nesting context: PAQ's additive bracket/punctuation state
        // quantized with the recent character-class run.  This is deliberately
        // active even when the additive hashes are zero; the class history and
        // zero/nonzero nesting state are themselves useful structure.
        let nest_active = self.use_nest && self.have_last;
        let nest_features = (self.nest_vc & 0x3_FFFF)
            | (byte_class(self.last_byte) << 18)
            | ((self.nest_bc.min(63) as u64) << 21);
        let nest_key = combine4(
            self.nest_ic as u64,
            self.nest_pc as u64,
            self.nest_qc as u64,
            nest_features,
            0xE5E1E5E1E5E1E5,
        );
        self.nest
            .prepare(nest_key, nest_active, &mut self.table_nest);

        // XML/wiki tag context.  Inside a tag this uses the partial tag name;
        // in content it uses the most recently closed/opened tag name.  The
        // feature word distinguishes inside/outside, opening/closing, coarse
        // byte position, and local nesting state.
        let tag_active = self.use_tag && (self.in_tag || self.last_tag_hash != 0);
        let effective_tag = if self.in_tag {
            self.tag_hash
        } else {
            self.last_tag_hash
        };
        let closing = if self.in_tag {
            self.tag_closing
        } else {
            self.last_tag_closing
        };
        let tag_features = (self.in_tag as u64)
            | ((closing as u64) << 1)
            | ((self.tag_pos.min(255) as u64) << 2)
            | (byte_class(self.last_byte) << 10)
            | (((self.nest_ic as u64) & 0x3FF) << 13)
            | ((self.nest_vc & 0x1FF) << 23);
        let tag_key = combine3(effective_tag, tag_features, self.prev1, 0xF17E5F17E5F17E);
        self.tag.prepare(tag_key, tag_active, &mut self.table_tag);
    }

    /// Predict the current bit from the indirect continuation-fingerprint
    /// context.  Unlike the byte experts this is evaluated once per bit-tree
    /// node because `bitctx` (leading-one partial byte) is part of the key.
    pub fn indirect_input(&mut self, bitctx: u8) -> Option<u16> {
        let active = self.use_indirect && self.byte_pos >= 4 && self.indirect_context != 0;
        if !active {
            // Inactivity is constant for the whole byte.  A direct dormant
            // mark is exactly the no-op prepare/update state, without paying
            // an associative-table call for every bit of the byte.
            self.indirect_bits.mark_inactive();
            return None;
        }
        let context = (self.indirect_context as u64) | 0x1D1BEC70000u64;
        self.indirect_bits.prepare(context, true, bitctx);
        self.indirect_bits.prediction_q12()
    }

    pub fn update_indirect_bit(&mut self, bit: u8) {
        if self.indirect_bits.is_active() {
            self.indirect_bits.update(bit);
        }
        if self.cap_enabled {
            self.cap_indirect_bits.update(bit);
        }
    }

    /// Reveal the coded byte, train all active context tables (including
    /// first-time sleeping contexts), and advance the causal lexical state.
    pub fn update_byte(&mut self, byte: u8) {
        self.cur.update(&mut self.table_cur, byte);
        self.prev.update(&mut self.table_prev, byte);
        self.bigram.update(&mut self.table_bigram, byte);
        self.curprev.update(&mut self.table_curprev, byte);
        self.nest.update(&mut self.table_nest, byte);
        self.tag.update(&mut self.table_tag, byte);

        // Advance cmix nestModel-style expression state.  The additive weights
        // are copied from paq8's nestModel; signed wrapping is deterministic
        // and the keys use the exact two's-complement bits.
        let lc = byte.to_ascii_lowercase();
        let vv = if matches!(lc, b'a' | b'e' | b'i' | b'o' | b'u') {
            1u64
        } else if lc.is_ascii_alphabetic() {
            2
        } else if matches!(lc, b' ' | b'.' | b',' | b'!' | b'?' | b'\n') {
            3
        } else if lc.is_ascii_digit() {
            4
        } else if lc == b'\'' {
            6
        } else if byte & 32 != 0 {
            7
        } else {
            0
        };
        self.nest_vc = ((self.nest_vc << 3) | vv) & ((1u64 << 48) - 1);
        if vv != self.nest_last_vc {
            self.nest_wc = ((self.nest_wc << 3) | vv) & ((1u64 << 48) - 1);
            self.nest_last_vc = vv;
        }
        let was_after_lt = self.last_byte == b'<';
        let mut matched = true;
        match byte {
            b' ' => self.nest_qc = 0,
            b'(' => self.nest_ic = self.nest_ic.wrapping_add(31),
            b')' => self.nest_ic = self.nest_ic.wrapping_sub(31),
            b'[' => self.nest_ic = self.nest_ic.wrapping_add(11),
            b']' => self.nest_ic = self.nest_ic.wrapping_sub(11),
            b'<' => {
                self.nest_ic = self.nest_ic.wrapping_add(23);
                self.nest_qc = self.nest_qc.wrapping_add(34);
            }
            b'>' => {
                self.nest_ic = self.nest_ic.wrapping_sub(23);
                self.nest_qc /= 5;
            }
            b':' => self.nest_pc = 20,
            b'{' => self.nest_ic = self.nest_ic.wrapping_add(17),
            b'}' => self.nest_ic = self.nest_ic.wrapping_sub(17),
            b'|' => self.nest_pc = self.nest_pc.wrapping_add(223),
            b'"' => self.nest_pc = self.nest_pc.wrapping_add(0x40),
            b'\'' => self.nest_pc = self.nest_pc.wrapping_add(0x42),
            b'\n' => {
                self.nest_pc = 0;
                self.nest_qc = 0;
            }
            b'.' | b'!' | b'?' => self.nest_pc = 0,
            b'#' => self.nest_pc = self.nest_pc.wrapping_add(0x08),
            b'%' => self.nest_pc = self.nest_pc.wrapping_add(0x76),
            b'$' => self.nest_pc = self.nest_pc.wrapping_add(0x45),
            b'*' => self.nest_pc = self.nest_pc.wrapping_add(0x35),
            b'-' => self.nest_pc = self.nest_pc.wrapping_add(0x3),
            b'@' => self.nest_pc = self.nest_pc.wrapping_add(0x72),
            b'&' => self.nest_qc = self.nest_qc.wrapping_add(0x12),
            b';' => self.nest_qc /= 3,
            b'\\' => self.nest_pc = self.nest_pc.wrapping_add(0x29),
            b'/' => {
                self.nest_pc = self.nest_pc.wrapping_add(0x11);
                if was_after_lt {
                    self.nest_qc = self.nest_qc.wrapping_add(74);
                }
            }
            b'=' => self.nest_pc = self.nest_pc.wrapping_add(87),
            _ => matched = false,
        }
        if matched {
            self.nest_bc = 0;
        } else {
            self.nest_bc = self.nest_bc.saturating_add(1);
        }
        if self.nest_bc > 300 {
            self.nest_ic = 0;
            self.nest_pc = 0;
            self.nest_qc = 0;
        }

        // Advance the small XML/wiki tag-name recognizer.  Only the first
        // alphanumeric run after '<' (optionally preceded by '/') forms the
        // name; attributes therefore do not pollute the tag identity.
        if byte == b'<' {
            self.in_tag = true;
            self.tag_reading_name = true;
            self.tag_closing = false;
            self.tag_hash = 0;
            self.tag_len = 0;
            self.tag_pos = 0;
        } else if self.in_tag {
            self.tag_pos = self.tag_pos.saturating_add(1);
            if self.tag_reading_name {
                if byte.is_ascii_alphanumeric() {
                    self.tag_hash = update_word_hash(self.tag_hash, lc);
                    self.tag_len = (self.tag_len + 1).min(255);
                } else if byte == b'/' && self.tag_len == 0 {
                    self.tag_closing = true;
                } else {
                    self.tag_reading_name = false;
                }
            }
            if byte == b'>' {
                self.in_tag = false;
                self.last_tag_hash = self.tag_hash;
                self.last_tag_closing = self.tag_closing;
            }
        }

        // Advance the indirect continuation-fingerprint state exactly in the
        // style of cmix's IndirectHash: update the trailing byte hash stored
        // for the outgoing order-1 context, shift the current order-1 context,
        // then read the continuation fingerprint associated with the new one.
        let old_ctx1 = self.indirect_ctx1 as usize;
        let continued = (((self.indirect_context as u32) << 8) | byte as u32) & 0xFFFF;
        self.indirect_map[old_ctx1] = continued as u16;
        self.indirect_ctx1 = ((self.indirect_ctx1 << 8) | byte as u32) & 0xFFFF;
        self.indirect_context = self.indirect_map[self.indirect_ctx1 as usize] as u32;
        self.byte_pos = self.byte_pos.wrapping_add(1);

        // CAPSTATE updates are part of the causal lexical transition.  The
        // global uppercase distance/mask observes every byte; the per-word
        // accumulators classify a token while it is being read and are
        // snapshotted into previous-word state at the same boundary that
        // shifts cur_hash into prev1 above.  This ordering is identical in
        // encoder and decoder and is invisible whenever cap_enabled is false.
        let is_upper = byte.is_ascii_uppercase();
        if self.cap_enabled {
            if is_upper {
                self.last_upper = 0;
            } else {
                self.last_upper = self.last_upper.saturating_add(1).min(63);
            }
            self.prev2_upper = self.prev_upper;
            self.prev_upper = is_upper;
        }

        if is_word_byte(byte) {
            if self.cap_enabled {
                if self.cur_len == 0 {
                    self.cur_upper_mask = 0;
                    self.cur_upper_count = 0;
                    self.cur_alpha_count = 0;
                    self.cur_first_upper = false;
                }
                if self.cur_len < 32 {
                    self.cur_upper_mask = (self.cur_upper_mask << 1) | u32::from(is_upper);
                }
                if is_upper {
                    self.cur_upper_count = self.cur_upper_count.saturating_add(1);
                    if self.cur_len == 0 {
                        self.cur_first_upper = true;
                    }
                }
                if byte.is_ascii_alphabetic() {
                    self.cur_alpha_count = self.cur_alpha_count.saturating_add(1);
                }
            }
            self.cur_hash = update_word_hash(self.cur_hash, word_byte(byte));
            self.cur_len = (self.cur_len + 1).min(255);
        } else {
            if self.cur_len != 0 {
                if self.cap_enabled {
                    self.prev_cap_state = self.cap_class(
                        self.cur_len,
                        self.cur_alpha_count,
                        self.cur_upper_count,
                        self.cur_first_upper,
                    );
                    self.cur_upper_mask = 0;
                    self.cur_upper_count = 0;
                    self.cur_alpha_count = 0;
                    self.cur_first_upper = false;
                }
                self.prev2 = self.prev1;
                self.prev1 = self.cur_hash;
                self.cur_hash = 0;
                self.cur_len = 0;
                self.gap_len = 0;
            }
            self.gap_len = (self.gap_len + 1).min(255);
        }
        self.last_byte = byte;
        self.have_last = true;
    }

    pub fn memory_report(&self) -> String {
        format!(
            "wordcur={}B/over{}/max{} wordprev={}B/over{}/max{} wordbigram={}B/over{}/max{} wordcurprev={}B/over{}/max{} nest={}B/over{}/max{} tag={}B/over{}/max{} indirect={}B",
            self.table_cur.fixed_memory_bytes(),
            self.table_cur.overflow_entry_count(),
            self.table_cur.max_overflow_count(),
            self.table_prev.fixed_memory_bytes(),
            self.table_prev.overflow_entry_count(),
            self.table_prev.max_overflow_count(),
            self.table_bigram.fixed_memory_bytes(),
            self.table_bigram.overflow_entry_count(),
            self.table_bigram.max_overflow_count(),
            self.table_curprev.fixed_memory_bytes(),
            self.table_curprev.overflow_entry_count(),
            self.table_curprev.max_overflow_count(),
            self.table_nest.fixed_memory_bytes(),
            self.table_nest.overflow_entry_count(),
            self.table_nest.max_overflow_count(),
            self.table_tag.fixed_memory_bytes(),
            self.table_tag.overflow_entry_count(),
            self.table_tag.max_overflow_count(),
            self.indirect_bits.memory_bytes() + self.indirect_map.len() * 2
                + if self.cap_enabled { self.cap_indirect_bits.memory_bytes() } else { 0 },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_state_shifts_completed_words() {
        let mut t = TextByteExperts::new(TEXT_ALL_WORD);
        for &b in b"the cat ".iter() {
            t.prepare_byte();
            t.update_byte(b);
        }
        assert_eq!(t.cur_len, 0);
        assert_ne!(t.prev1, 0);
        assert_ne!(t.prev2, 0);
    }

    #[test]
    fn sleeping_expert_first_occurrence_is_neutral() {
        let mut table = SparseCountTable::with_key_bits(16, 1, false, 64, 31);
        let mut x = SleepingByteExpert::new();
        x.prepare(123, true, &mut table);
        assert!(!x.participating);
        x.update(&mut table, b'a');
        x.prepare(123, true, &mut table);
        assert!(x.participating);
        assert_eq!(x.n, 1);
    }
}

// ---------------------------------------------------------------------------
// Indirect bit-history context (cmix AddDoubleIndirect lineage)
// ---------------------------------------------------------------------------

/// Small exact-key two-way associative binary-count table.  Each entry stores
/// a 64-bit context fingerprint and two nonstationary saturating bit counts.
/// Unlike the byte-continuation experts above, this table is consulted once
/// per bit-tree node; the bit position and partial byte are part of the key.
///
/// p113 memory-layout experiment: keys and counts are packed together in one
/// unpadded byte arena rather than split across parallel key/n0/n1 arrays.
/// Entry order and all integer arithmetic are unchanged; this is purely an
/// internal layout change.  A compact entry is key64+n0u8+n1u8 (10 bytes) and
/// a scaled entry is key64+n0u16+n1u16 (12 bytes), so the two-way set usually
/// resides in one 128-byte Apple Silicon cache line instead of three distant
/// lines.  Unaligned scalar accesses are deliberate and exact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BinaryCountKind {
    Compact,
    Scaled,
}

pub struct BinaryContextTable {
    ways: usize,
    mask: usize,
    kind: BinaryCountKind,
    entry_stride: usize,
    cell_len: usize,
    cells: Vec<u64>,
    active_context: bool,
    participating: bool,
    update_index: usize,
    q12: u16,
    pending_key: u64,
}

// Compact saturating counts never exceed 31 per side.  The exact integer
// q12 posterior can therefore come from a 2KiB constant table instead of a
// variable integer division on every active probe.  Table entries are the
// identical floor((ones+1)*4095/(total+2)) values.
const fn build_compact_q12() -> [[u16; 32]; 32] {
    let mut out = [[0u16; 32]; 32];
    let mut z = 0usize;
    while z < 32 {
        let mut o = 0usize;
        while o < 32 {
            out[z][o] = ((((o + 1) as u32) * 4095) / ((z + o) as u32 + 2)) as u16;
            o += 1;
        }
        z += 1;
    }
    out
}
static COMPACT_Q12: [[u16; 32]; 32] = build_compact_q12();

#[cfg(feature = "match-diagnostics")]
mod binary_probe_stats {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub static TOTAL: AtomicU64 = AtomicU64::new(0);
    pub static INACTIVE: AtomicU64 = AtomicU64::new(0);
    pub static ACTIVE: AtomicU64 = AtomicU64::new(0);
    pub static FOUND: AtomicU64 = AtomicU64::new(0);
    pub static PARTICIPATING: AtomicU64 = AtomicU64::new(0);
    pub static ABSENT: AtomicU64 = AtomicU64::new(0);
    pub static ABSENT_BOTH_EMPTY: AtomicU64 = AtomicU64::new(0);
    pub static ABSENT_ONE_EMPTY: AtomicU64 = AtomicU64::new(0);
    pub static ABSENT_FULL: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn report() -> String {
        let load = |c: &AtomicU64| c.load(Ordering::Relaxed);
        format!(
            " binprep_total={} inactive={} active={} found={} part={} absent={} absent2empty={} absent1empty={} absentfull={}",
            load(&TOTAL),
            load(&INACTIVE),
            load(&ACTIVE),
            load(&FOUND),
            load(&PARTICIPATING),
            load(&ABSENT),
            load(&ABSENT_BOTH_EMPTY),
            load(&ABSENT_ONE_EMPTY),
            load(&ABSENT_FULL),
        )
    }
}

#[cfg(feature = "match-diagnostics")]
pub use binary_probe_stats::report as binary_probe_stats_report;

impl BinaryContextTable {
    /// Mark this table dormant for the current bit/byte without probing.
    /// This is exactly the externally visible state left by `prepare` with
    /// `active=false`: no prediction is participating and the next `update`
    /// is a no-op.  Byte-level callers can therefore deactivate an inactive
    /// context once instead of performing a no-op probe at every bit.
    #[inline]
    pub fn mark_inactive(&mut self) {
        self.active_context = false;
        self.participating = false;
        self.q12 = 0;
        self.update_index = 0;
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active_context
    }

    pub fn new(slots: usize, ways: usize) -> Self {
        Self::new_with_decay(slots, ways, false)
    }

    pub fn new_with_decay(slots: usize, ways: usize, decay95: bool) -> Self {
        assert!(slots.is_power_of_two() && slots >= 16);
        assert!(ways == 2);
        let entries = slots * ways;
        let kind = if decay95 {
            BinaryCountKind::Scaled
        } else {
            BinaryCountKind::Compact
        };
        let count_bytes = if kind == BinaryCountKind::Scaled {
            2
        } else {
            1
        };
        let entry_stride = 8 + 2 * count_bytes;
        let cell_len = entries * entry_stride;
        Self {
            ways,
            mask: slots - 1,
            kind,
            entry_stride,
            cell_len,
            cells: vec![0u64; cell_len.div_ceil(8)],
            active_context: false,
            participating: false,
            update_index: 0,
            q12: 0,
            pending_key: 0,
        }
    }

    #[inline]
    fn mem_scaled(&self) -> bool {
        self.kind == BinaryCountKind::Scaled
    }

    #[inline]
    fn entry_ptr(&self, index: usize) -> *const u8 {
        let byte_index = index * self.entry_stride;
        debug_assert!(byte_index + self.entry_stride <= self.cell_len);
        unsafe { (self.cells.as_ptr() as *const u8).add(byte_index) }
    }

    #[inline]
    fn entry_ptr_mut(&mut self, index: usize) -> *mut u8 {
        let byte_index = index * self.entry_stride;
        debug_assert!(byte_index + self.entry_stride <= self.cell_len);
        unsafe { (self.cells.as_mut_ptr() as *mut u8).add(byte_index) }
    }

    #[inline]
    fn key_at(&self, index: usize) -> u64 {
        unsafe { (self.entry_ptr(index) as *const u64).read_unaligned() }
    }

    #[inline]
    fn set_key_at(&mut self, index: usize, key: u64) {
        unsafe { (self.entry_ptr_mut(index) as *mut u64).write_unaligned(key) };
    }

    #[inline]
    fn count0(&self, index: usize) -> u32 {
        unsafe {
            let p = self.entry_ptr(index).add(8);
            if self.mem_scaled() {
                (p as *const u16).read_unaligned() as u32
            } else {
                *p as u32
            }
        }
    }

    #[inline]
    fn count1(&self, index: usize) -> u32 {
        unsafe {
            let p = if self.mem_scaled() {
                self.entry_ptr(index).add(10)
            } else {
                self.entry_ptr(index).add(9)
            };
            if self.mem_scaled() {
                (p as *const u16).read_unaligned() as u32
            } else {
                *p as u32
            }
        }
    }

    #[inline]
    fn set_count0(&mut self, index: usize, value: u32) {
        unsafe {
            let p = self.entry_ptr_mut(index).add(8);
            if self.mem_scaled() {
                (p as *mut u16).write_unaligned(value as u16);
            } else {
                *p = value as u8;
            }
        }
    }

    #[inline]
    fn set_count1(&mut self, index: usize, value: u32) {
        unsafe {
            let p = if self.mem_scaled() {
                self.entry_ptr_mut(index).add(10)
            } else {
                self.entry_ptr_mut(index).add(9)
            };
            if self.mem_scaled() {
                (p as *mut u16).write_unaligned(value as u16);
            } else {
                *p = value as u8;
            }
        }
    }

    pub fn prepare(&mut self, context: u64, active: bool, bitctx: u8) {
        #[cfg(feature = "match-diagnostics")]
        {
            binary_probe_stats::bump(&binary_probe_stats::TOTAL);
            if active {
                binary_probe_stats::bump(&binary_probe_stats::ACTIVE);
            } else {
                binary_probe_stats::bump(&binary_probe_stats::INACTIVE);
            }
        }
        self.active_context = active;
        self.participating = false;
        self.q12 = 0;
        self.update_index = 0;
        if !active {
            return;
        }
        // bitctx is the paq-style partial byte with leading one: 1 at bitpos
        // zero, then 2..255 at later bit positions.  Force the final fingerprint
        // nonzero so zero can represent an empty exact-key entry.
        let key = mix64(context ^ (bitctx as u64).wrapping_mul(0xD1342543DE82EF95)) | 1;
        let home = (mix64(key) as usize) & self.mask;
        let mut first_empty = usize::MAX;
        let mut found = usize::MAX;
        #[cfg(feature = "match-diagnostics")]
        let mut empty_ways = 0usize;
        for w in 0..self.ways {
            let idx = home * self.ways + w;
            let resident = self.key_at(idx);
            if resident == key {
                found = idx;
                break;
            }
            if resident == 0 {
                #[cfg(feature = "match-diagnostics")]
                {
                    empty_ways += 1;
                }
                if first_empty == usize::MAX {
                    first_empty = idx;
                }
            }
        }
        if found != usize::MAX {
            #[cfg(feature = "match-diagnostics")]
            binary_probe_stats::bump(&binary_probe_stats::FOUND);
            let z = self.count0(found) as usize;
            let o = self.count1(found) as usize;
            let total = z + o;
            if total != 0 {
                if self.mem_scaled() {
                    let z = z as u32;
                    let o = o as u32;
                    self.q12 = (((o + 256) * 4095) / (z + o + 512)) as u16;
                } else {
                    debug_assert!(z < 32 && o < 32);
                    self.q12 = COMPACT_Q12[z][o];
                }
                self.participating = true;
            }
            #[cfg(feature = "match-diagnostics")]
            if self.participating {
                binary_probe_stats::bump(&binary_probe_stats::PARTICIPATING);
            }
            self.update_index = found;
        } else if first_empty != usize::MAX {
            #[cfg(feature = "match-diagnostics")]
            {
                binary_probe_stats::bump(&binary_probe_stats::ABSENT);
                if empty_ways == self.ways {
                    binary_probe_stats::bump(&binary_probe_stats::ABSENT_BOTH_EMPTY);
                } else {
                    binary_probe_stats::bump(&binary_probe_stats::ABSENT_ONE_EMPTY);
                }
            }
            self.update_index = first_empty;
        } else {
            #[cfg(feature = "match-diagnostics")]
            {
                binary_probe_stats::bump(&binary_probe_stats::ABSENT);
                binary_probe_stats::bump(&binary_probe_stats::ABSENT_FULL);
            }
            // Deterministic collision replacement: way selected by a high key
            // bit.  This is part of the bounded-memory format.  Counts are
            // cleared because the resident key changes identity.
            let victim_way = ((key >> 63) as usize) & 1;
            self.update_index = home * self.ways + victim_way;
        }
        self.pending_key = key;
    }

    pub fn update(&mut self, bit: u8) {
        if !self.active_context {
            return;
        }
        let idx = self.update_index;
        if self.key_at(idx) != self.pending_key {
            self.set_key_at(idx, self.pending_key);
            self.set_count0(idx, 0);
            self.set_count1(idx, 0);
        }
        if self.mem_scaled() {
            let mut n0 = self.count0(idx);
            let mut n1 = self.count1(idx);
            if bit == 0 {
                n0 = (n0 + 256).min(u16::MAX as u32);
            } else {
                n1 = (n1 + 256).min(u16::MAX as u32);
            }
            // Exact deterministic 0.95 post-update decay in Q8 counts.
            n0 = (n0 * 19 + 10) / 20;
            n1 = (n1 * 19 + 10) / 20;
            self.set_count0(idx, n0);
            self.set_count1(idx, n1);
        } else {
            let mut n0 = self.count0(idx);
            let mut n1 = self.count1(idx);
            if n0 + n1 >= 31 {
                n0 >>= 1;
                n1 >>= 1;
            }
            if bit == 0 {
                n0 = (n0 + 1).min(u8::MAX as u32);
            } else {
                n1 = (n1 + 1).min(u8::MAX as u32);
            }
            self.set_count0(idx, n0);
            self.set_count1(idx, n1);
        }
    }

    pub fn prediction_q12(&self) -> Option<u16> {
        self.participating.then_some(self.q12)
    }

    pub fn memory_bytes(&self) -> usize {
        self.cell_len
    }
}
