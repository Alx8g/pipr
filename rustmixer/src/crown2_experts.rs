//! CROWN RAID 2 experts: cmix word-match, double-indirect, and sparse-word
//! indirect context families mined from cmix v21 `src/predictor.cpp`.
//!
//! These are bounded-memory, sleeping-adapted implementations in the pipr
//! bit-tree architecture, not source ports.  Three cmix inventory gaps are
//! addressed:
//!
//! * **Word match copy continuation** (`predictor.cpp:117-130`): cmix keys
//!   match-copy state on sparse combinations of its rolling word hashes, so
//!   copy continuation generalizes across byte-alignment, capitalization, and
//!   punctuation variation that exact byte-order match keys cannot capture.
//!   pipr already had byte-level order-4/6/8 copy experts; this is the
//!   word-level analogue.
//!
//! * **Double-indirect contexts** (`predictor.cpp:166-177`): cmix configures
//!   eleven order/hash-size combinations.  pipr/p26 implemented one
//!   representative ({2,8,2,8}); this file adds the generic machinery and
//!   additional configurations.
//!
//! * **Sparse-word indirect bit-history** (`predictor.cpp:104-115`): cmix
//!   feeds eighteen sparse word-hash combinations into indirect bit-history
//!   models.  pipr/p26 has byte-continuation word experts but no word-keyed
//!   bit-history experts; this file adds them using the same bounded
//!   associative binary-count table as the p26 indirect expert.
//!
//! Everything here is deterministic integer or deterministic fp64 arithmetic
//! replayed in the same order by encoder and decoder.  Every expert is
//! sleeping: a context with no evidence contributes exactly zero mixer input.

use crate::diet_experts::mix64;
use crate::history::ByteHistoryStorage;
use crate::text_experts::BinaryContextTable;

// ---------------------------------------------------------------------------
// Shared causal lexical state
// ---------------------------------------------------------------------------

#[inline]
fn is_word_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c >= 0x80
}

#[inline]
fn update_word_hash(h: u64, c: u8) -> u64 {
    // Same recurrence as the p26 lexical state: cmix's words_[1] multiplier.
    h.wrapping_mul(263 * 32).wrapping_add(c as u64)
}

/// Minimal replica of the p26 causal lexical state.  The crown2 families are
/// independent of the p26 text-mask so the word-match and word-indirect
/// experts can run (and be ablated) without the byte-continuation experts.
/// Tracking the same bytes twice costs a few integer operations per byte and
/// no table memory.
#[derive(Clone, Copy)]
pub struct Crown2Lexical {
    pub cur_hash: u64,
    pub prev1: u64,
    pub prev2: u64,
    pub cur_len: u32,
    pub last_byte: u8,
    pub have_last: bool,
}

impl Crown2Lexical {
    pub fn new() -> Self {
        Self {
            cur_hash: 0,
            prev1: 0,
            prev2: 0,
            cur_len: 0,
            last_byte: 0,
            have_last: false,
        }
    }

    pub fn update_byte(&mut self, byte: u8) {
        if is_word_byte(byte) {
            self.cur_hash = update_word_hash(self.cur_hash, byte.to_ascii_lowercase());
            self.cur_len = (self.cur_len + 1).min(255);
        } else if self.cur_len != 0 {
            self.prev2 = self.prev1;
            self.prev1 = self.cur_hash;
            self.cur_hash = 0;
            self.cur_len = 0;
        }
        self.last_byte = byte;
        self.have_last = true;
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

// ---------------------------------------------------------------------------
// Word-context match copy continuation (cmix AddWord Match lineage)
// ---------------------------------------------------------------------------

pub const WMATCH_BUCKETS: usize = 1 << 16;
const WMATCH_LIMIT: u32 = 200;
const WMATCH_DELTA: f64 = 0.5;
const WMATCH_MAXLEN: u32 = 255;

/// Which lexical combination keys this copy expert.  The key evolves as the
/// current word grows, so re-lookup at byte boundaries finds increasingly
/// specific continuation sources, exactly like cmix's sparse word matches.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WordMatchKey {
    /// Current partial word hash and capped length (cmix sparse combo {1}).
    Cur,
    /// Last completed word combined with the evolving current partial word.
    /// At a word boundary this degenerates to the pure previous-word context
    /// (cmix combos {1,2}/{2} lineage).
    CurPrev,
    /// Previous two completed words combined with the evolving current
    /// partial word (cmix combo {1,2,3} lineage).
    Bigram,
}

/// cmix-style context-keyed copy continuation.  Unlike pipr's byte-order
/// `MatchCopyExpert` (activate once, follow until contradiction), this expert
/// follows cmix's Match model semantics exactly in structure:
///
/// * at every byte boundary, if fewer than 8 consecutive bits have matched,
///   the source is re-resolved from the context table; otherwise the running
///   source is simply advanced by one position;
/// * confidence is a per-match-length online-adapted probability, trained
///   bit-by-bit with cmix's exact count-capped divisor schedule;
/// * a missing table entry means no source and the expert sleeps (a pipr
///   sleeping-expert adaptation: cmix never sleeps, but its cold confidence
///   ramp starts within 0.001 of one half, so a missing-source expert in cmix
///   is effectively neutral noise; pipr instead exact-zeroes the input so it
///   neither affects nor trains the mixture).
pub struct WordMatchExpert {
    mode: WordMatchKey,
    mask: usize,
    map: Vec<u32>,
    key: u64,
    key_active: bool,
    src: isize,
    cur_byte: u8,
    bitpos: usize,
    match_len: u32,
    preds: [f64; 256],
    counts: [u16; 256],
    pub stat_predictions: u64,
    pub stat_correct: u64,
    pub stat_active_bytes: u64,
}

impl WordMatchExpert {
    pub fn new(mode: WordMatchKey) -> Self {
        Self::with_buckets(mode, WMATCH_BUCKETS)
    }

    pub fn with_buckets(mode: WordMatchKey, buckets: usize) -> Self {
        assert!(buckets.is_power_of_two() && buckets >= 256);
        let mut preds = [0.0f64; 256];
        for (i, p) in preds.iter_mut().enumerate() {
            // cmix Match constructor cold ramp: 0.5 + (i + 0.5)/512.
            *p = 0.5 + (i as f64 + 0.5) / 512.0;
        }
        Self {
            mode,
            mask: buckets - 1,
            map: vec![0u32; buckets],
            key: 0,
            key_active: false,
            src: -1,
            cur_byte: 0,
            bitpos: 0,
            match_len: 0,
            preds,
            counts: [0u16; 256],
            stat_predictions: 0,
            stat_correct: 0,
            stat_active_bytes: 0,
        }
    }

    #[inline]
    fn bucket(&self, key: u64) -> usize {
        (mix64(key) as usize) & self.mask
    }

    /// The byte-boundary context key for this expert, or None when the
    /// lexical situation is inactive.  `pos` is the position of the byte
    /// about to be coded; only bytes before `pos` may influence the key.
    pub fn context_key(mode: WordMatchKey, lex: &Crown2Lexical) -> Option<u64> {
        match mode {
            WordMatchKey::Cur => {
                if lex.cur_len >= 2 {
                    Some(combine2(
                        lex.cur_hash,
                        lex.cur_len.min(63) as u64,
                        0xC0A2C0A2C0A2C0A2,
                    ))
                } else {
                    None
                }
            }
            WordMatchKey::CurPrev => {
                if lex.prev1 != 0 && lex.have_last {
                    Some(combine3(
                        lex.prev1,
                        lex.cur_hash,
                        lex.cur_len.min(63) as u64,
                        0xC1B3C1B3C1B3C1B3,
                    ))
                } else {
                    None
                }
            }
            WordMatchKey::Bigram => {
                if lex.prev1 != 0 && lex.prev2 != 0 {
                    Some(combine3(
                        lex.prev1.wrapping_add(lex.prev2.rotate_left(31)),
                        lex.cur_hash,
                        lex.cur_len.min(63) as u64,
                        0xC2A1C2A1C2A1C2A1,
                    ))
                } else {
                    None
                }
            }
        }
    }

    /// Byte-boundary preparation.  `history` contains exactly the bytes at
    /// positions `< pos`; no future byte is visible here.
    pub fn prepare<H: ByteHistoryStorage>(&mut self, key: Option<u64>, pos: usize, history: &H) {
        self.key = key.unwrap_or(0);
        self.key_active = key.is_some();
        self.bitpos = 0;
        if self.src >= 0 && self.match_len >= 8 {
            // Continuation of a committed copy run: cmix's `++cur_match_`.
            let next = self.src as usize + 1;
            if next < pos && next < history.len() {
                if let Some(byte) = history.get(next) {
                    self.src = next as isize;
                    self.cur_byte = byte;
                    self.stat_active_bytes += 1;
                    return;
                }
            }
            self.src = -1;
        }
        if self.match_len < 8 || self.src < 0 {
            self.src = -1;
            if let Some(key) = key {
                let entry = self.map[self.bucket(key)];
                if entry != 0 {
                    let src = (entry - 1) as usize;
                    if src < pos && src < history.len() {
                        if let Some(byte) = history.get(src) {
                            self.src = src as isize;
                            self.cur_byte = byte;
                            self.stat_active_bytes += 1;
                        }
                    }
                }
            }
        }
    }

    /// Conditional P(next bit = 1) under the word-copy hypothesis, or None
    /// when no continuation source exists.  Unlike pipr's byte-copy expert
    /// this does not sleep on prefix mismatch: cmix's match model keeps
    /// emitting the source byte's remaining bits, and the bit-level match
    /// length reset is what prices the failure.
    #[inline]
    pub fn bit_p1(&self, bitpos: usize) -> Option<f64> {
        if self.src < 0 || bitpos >= 8 {
            return None;
        }
        let pred_bit = (self.cur_byte >> (7 - bitpos)) & 1;
        let pm = self.preds[self.match_len as usize];
        Some(if pred_bit == 1 { pm } else { 1.0 - pm })
    }

    /// Reveal one bit.  Trains the per-length adaptive probability with
    /// cmix's exact divisor schedule: delta 0.5, count cap 200.
    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        if self.src < 0 || self.bitpos >= 8 {
            self.bitpos += 1;
            return;
        }
        let pred_bit = (self.cur_byte >> (7 - self.bitpos)) & 1;
        let matched = bit == pred_bit;
        let len = self.match_len as usize;
        let divisor = if (self.counts[len] as u32) < WMATCH_LIMIT {
            self.counts[len] += 1;
            1.0 / (self.counts[len] as f64 + WMATCH_DELTA)
        } else {
            1.0 / (WMATCH_LIMIT as f64 + WMATCH_DELTA)
        };
        let target = if matched { 1.0 } else { 0.0 };
        self.preds[len] += (target - self.preds[len]) * divisor;
        if matched {
            self.stat_correct += 1;
            self.match_len = (self.match_len + 1).min(WMATCH_MAXLEN);
        } else {
            self.match_len = 0;
        }
        self.stat_predictions += 1;
        self.bitpos += 1;
    }

    /// Reveal the completed byte.  Inserts this byte's position as the
    /// continuation of its byte-boundary context, exactly as cmix stores
    /// `map[context] = history_pos` during the byte's final bit.
    pub fn update_byte(&mut self, pos: usize) {
        if self.key_active {
            let bucket = self.bucket(self.key);
            self.map[bucket] = pos as u32 + 1;
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.map.len() * 4
    }

    pub fn report(&self) -> String {
        format!(
            "wmatchmem={}B activebytes={} correctbits={}/{}",
            self.memory_bytes(),
            self.stat_active_bytes,
            self.stat_correct,
            self.stat_predictions,
        )
    }
}

// ---------------------------------------------------------------------------
// Generic double-indirect bit-history context (cmix AddDoubleIndirect lineage)
// ---------------------------------------------------------------------------

/// Generalized continuation-fingerprint indirect expert.  This is exactly the
/// mechanism of pipr's p26 indirect expert parameterized by cmix's
/// (order1, hashsize1, order2, hashsize2) quadruple: a trailing order-1 byte
/// context indexes a table of order-2 continuation fingerprints, and the
/// fingerprint for the current order-1 context keys a per-bit binary-count
/// table.  cmix's own map sizes are exact powers of two; the configurations
/// chosen here keep that property with order-1 exactness.
pub struct DoubleIndirectExpert {
    hs1: u32,
    mask1: u32,
    hs2: u32,
    mask2: u32,
    warmup: u64,
    map: Vec<u32>,
    ctx1: u32,
    fingerprint: u32,
    byte_pos: u64,
    pub bits: BinaryContextTable,
}

impl DoubleIndirectExpert {
    /// `order1`/`order2` are context lengths in bytes, `hs1`/`hs2` are bits
    /// retained per byte.  The map is exact: `1 << (hs1*order1)` entries.
    pub fn new(order1: u32, hs1: u32, order2: u32, hs2: u32, bit_slots: usize) -> Self {
        assert!(hs1 <= 8 && hs2 <= 8 && order1 >= 1 && order2 >= 1);
        assert!(hs1 * order1 <= 20, "exact order-1 map must stay bounded");
        assert!(hs2 * order2 <= 32);
        let size1 = 1usize << (hs1 * order1);
        Self {
            hs1,
            mask1: (size1 - 1) as u32,
            hs2,
            mask2: ((1u64 << (hs2 * order2)) - 1) as u32,
            warmup: order1 as u64 + order2 as u64 + 2,
            map: vec![0u32; size1],
            ctx1: 0,
            fingerprint: 0,
            byte_pos: 0,
            bits: BinaryContextTable::new(bit_slots, 2),
        }
    }

    /// Per-bit prediction exactly like the p26 indirect expert: the bit-tree
    /// node (leading-one partial byte) is part of the binary table key.  The
    /// namespace salt is XORed rather than ORed so no fingerprint bit is ever
    /// clamped by the salt; distinct fingerprints can never alias through it.
    #[inline]
    pub fn input(&mut self, bitctx: u8, namespace: u64) -> Option<u16> {
        let active = self.byte_pos >= self.warmup && self.fingerprint != 0;
        if !active {
            self.bits.mark_inactive();
            return None;
        }
        let context = (self.fingerprint as u64) ^ namespace;
        self.bits.prepare(context, true, bitctx);
        self.bits.prediction_q12()
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        if self.bits.is_active() {
            self.bits.update(bit);
        }
    }

    /// cmix IndirectHash::Update order: store the shifted continuation
    /// fingerprint for the outgoing order-1 context, shift the order-1
    /// context, then read the fingerprint associated with the new context.
    pub fn update_byte(&mut self, byte: u8) {
        let old = self.ctx1 as usize;
        let continued = ((self.fingerprint << self.hs2) | byte as u32) & self.mask2;
        self.map[old] = continued;
        self.ctx1 = ((self.ctx1 << self.hs1) | byte as u32) & self.mask1;
        self.fingerprint = self.map[self.ctx1 as usize];
        self.byte_pos = self.byte_pos.wrapping_add(1);
    }

    pub fn memory_bytes(&self) -> usize {
        self.map.len() * 4 + self.bits.memory_bytes()
    }
}

// ---------------------------------------------------------------------------
// Sparse-word indirect bit-history contexts (cmix AddWord Indirect lineage)
// ---------------------------------------------------------------------------

/// Which sparse word combination keys this bit-history expert.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WordIndirectKey {
    /// Current partial word hash and length (cmix sparse word combo {1}).
    Cur,
    /// Last completed word (cmix combo {2}).
    Prev,
    /// Last two completed words (cmix combo {2,3}).
    PrevBigram,
}

/// Word-keyed indirect bit-history expert.  Structurally identical to the
/// p26 byte-order indirect expert but keyed on the causal lexical state:
/// per-bit binary counts conditioned on `bitctx x word-context`.  First-time
/// contexts are exactly neutral through the BinaryContextTable discipline.
pub struct WordIndirectExpert {
    mode: WordIndirectKey,
    pub bits: BinaryContextTable,
    // Lexical state is constant while the eight bits of one byte are coded.
    // The byte-invariant context is therefore prepared once at the byte
    // boundary rather than recomputing its multiplicative mixes per bit.
    prepared_context: Option<u64>,
}

impl WordIndirectExpert {
    pub fn new(mode: WordIndirectKey, bit_slots: usize) -> Self {
        Self {
            mode,
            bits: BinaryContextTable::new(bit_slots, 2),
            prepared_context: None,
        }
    }

    fn context(mode: WordIndirectKey, lex: &Crown2Lexical) -> Option<u64> {
        match mode {
            WordIndirectKey::Cur => {
                if lex.cur_len >= 2 {
                    Some(combine2(
                        lex.cur_hash,
                        lex.cur_len.min(63) as u64,
                        0xD1AA11D1AA11D1AA,
                    ))
                } else {
                    None
                }
            }
            WordIndirectKey::Prev => {
                if lex.prev1 != 0 {
                    Some(combine2(
                        lex.prev1,
                        lex.cur_len.min(7) as u64,
                        0xD2BB22D2BB22D2BB,
                    ))
                } else {
                    None
                }
            }
            WordIndirectKey::PrevBigram => {
                if lex.prev1 != 0 && lex.prev2 != 0 {
                    Some(combine3(
                        lex.prev1,
                        lex.prev2,
                        lex.cur_len.min(7) as u64,
                        0xD3CC33D3CC33D3CC,
                    ))
                } else {
                    None
                }
            }
        }
    }

    /// Snapshot this expert's byte-invariant lexical context.  `lex` is not
    /// mutated again until after the full byte is revealed, so per-bit use of
    /// the snapshot is exactly the repeated recomputation it replaces.
    #[inline]
    pub fn prepare_context(&mut self, lex: &Crown2Lexical) {
        self.prepared_context = Self::context(self.mode, lex);
        if self.prepared_context.is_none() {
            self.bits.mark_inactive();
        }
    }

    #[inline]
    pub fn input(&mut self, bitctx: u8) -> Option<u16> {
        let Some(context) = self.prepared_context else {
            return None;
        };
        self.bits.prepare(context, true, bitctx);
        self.bits.prediction_q12()
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        if self.prepared_context.is_some() {
            self.bits.update(bit);
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.bits.memory_bytes()
    }
}
