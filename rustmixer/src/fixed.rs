//! Fixed-point log-odds bitwise mixer over the memory-dieted context state.
//!
//! This module is the capstone codec core.  It combines:
//!
//! * the p9 bounded-memory/count31 exact+sparse+backoff context state;
//! * the p10 MSB-first bit-tree representation and paq8l integer logistic
//!   mixer;
//! * a direct interval-mass evaluator which avoids materializing nine dense
//!   256-way expert distributions per byte.
//!
//! The bitstream is a new format.  It is not byte-compatible with either the
//! legacy fp64 byte mixer or the p10 memory-heavy fixed-point prototype.
//! Coefficient arithmetic for the context experts is deterministic fp64 in the
//! same operation order on encode and decode; the mixing, weight adaptation,
//! bit-probability quantization, and arithmetic coding are integer.

use crate::balance_experts::{BalanceExperts, BALANCE_OFF};
use crate::coder::{ArithmeticDecoder, ArithmeticEncoder};
use crate::crown2_experts::{
    Crown2Lexical, DoubleIndirectExpert, WordIndirectExpert, WordIndirectKey, WordMatchExpert,
    WordMatchKey,
};
use crate::diet_experts::{mix64, pow2_count_weight, ExactMatchExpert, SparseCountTable};
use crate::diet_mixer::{DietProfile, Mixer as ByteMixer};
use crate::dmc_experts::DmcForestLite;
use crate::domainkey_experts::{
    DomainKeyExperts, DOMAINKEY_CTX_BIGRAM, DOMAINKEY_CTX_DIST, DOMAINKEY_CTX_FRAME,
    DOMAINKEY_CTX_SCOPE, DOMAINKEY_OFF,
};
use crate::gapxword_experts::GapXWordExperts;
use crate::history::{ByteHistoryStorage, FullByteHistory, WindowByteHistory};
use crate::linecap_experts::LineModelLite;
use crate::numcol_experts::{NumColExperts, NUMCOL_OFF};
use crate::numeric_experts::{NumericModel, NUMERIC_CONTEXTS};
use crate::osdbrow_experts::{OsdbRowExperts, OSDBROW_CANONICAL_MASK, OSDBROW_LANES};
use crate::ppmd_expert::PpmdExpert;
#[cfg(not(target_arch = "aarch64"))]
use crate::precond::preconditioned_effective_input;
#[allow(unused_imports)]
use crate::precond::{
    inverse_denominator_for_params, normalized_input_with_inv, preconditioned_effective_input,
    update_power_state, zero_input_power_is_fixed, DenominatorMode, PrecondParams, PrecondRule,
    BETA_0_999_Q15,
};
use crate::record_experts::{RecordModelLite, SparseMatchExpert, SAOSPEC_OFF};
use crate::synskel_experts::{SynSkelExperts, SYNSKEL_LANES, SYNSKEL_OFF};
use crate::text_experts::{
    sleeping_byte_mass_from_count, SleepingByteExpert, TextByteExperts, TEXT_DEFAULT,
};
use crate::u16res_experts::{U16ResExperts, XRAY2D_OFF};
use crate::utf8_experts::{Utf8Experts, UTF8_OFF};
use crate::wikictx_experts::WikiCtxExperts;
use crate::zipstruct_experts::{ZipStructExperts, ZIPSTRUCT_OFF};
use std::cell::Cell;
use std::io::{self, BufReader, Read, Write};
use std::sync::OnceLock;

/// Fixed slots in the unified paq input vector.  A zero input is neutral in
/// the logit dot product and does not train (paq's training delta for t=0 is
/// zero), so optional sleeping experts are represented exactly by leaving
/// their input zero.  Slots 0..=21 retain the p25 assignments exactly; the
/// text experts are appended at 22..=28 rather than overlaid on the p25
/// slots.  Slot 29 is the grand-v3 PPMD escape-cascade input.  Crown2's
/// default indirect additions occupy slots 32..=37, its optional word-match
/// inputs use slots 30, 31, and 38 (slot 29 collided with PPMD in the
/// experimental branch and is remapped here), slot 39 is the grand-v6 wiki
/// current-stem lane, and slots 40..=42 are the CM2 confidence secondary
/// inputs.  Slot 43 remains reserved/zero as a compatibility firebreak.
///
/// CM2 input registry (never reuse these positions in another experiment):
/// 40 = uncertainty-gated sparse8 evidence, 41 = uncertainty-gated PPMD
/// evidence, 42 = uncertainty-gated order-8 copy evidence, 43 = reserved.
///
/// grand-v8 widens the vector from 44 to 48 inputs for the paq8px binary
/// structure passengers.  The p56 experiment originally used slots 39..=42,
/// but grand-v7 had already allocated 39 to wiki stems and 40..=42 to CM2.
/// The canonical v8 remapping is therefore 44/45 = record columnar/vertical
/// and 46/47 = sparse-match 0xDF/0x0F.  This keeps the two record inputs in
/// one pairwise accumulation pair and the two sparse inputs in the next pair,
/// while leaving v7's slot-43 firebreak exactly zero.
///
/// p74 experimentally widens the vector from 48 to 52 inputs for the reduced
/// deterministic DMC forest: slots 48/49/50 are the threshold-32/128/512
/// state-graph inputs and slot 51 is a zero pairing firebreak.  Widening is
/// bit-invisible whenever the new feature is off: existing pair boundaries
/// are unchanged, zero inputs contribute exactly zero to the integer pairwise
/// sum, and paq's input-driven training delta is exactly zero for zero input.
///
/// p82 appends four experiment slots for substitution-shadow copy evidence:
/// order-8/order-4/order-6 shadows plus a zero pairing firebreak.  These are
/// exact zeros unless the chained-container substitution-shadow feature is
/// enabled, so every pre-p82 stream remains bit-invisible.
///
/// grand-v12 appends the three text passengers in pair-preserving blocks:
/// LINECAP at 72..=79, GAPXWORD at 80..=87, and XMLTYPE at 88..=95.  The
/// branch-local experimental allocations began at 68/76/76 respectively;
/// the canonical integration remaps them densely after subshadow while
/// preserving each block's internal even/odd pairing exactly.
///
/// grand-v13 appends SYNSKEL/BALANCE/UTF8 as three further four-lane blocks
/// at 96..=107.  Their branch-local allocations all began at 72 on a v11
/// base; the canonical whole-block remap preserves pair parity and leaves
/// every pre-v13 lane index unchanged.
///
/// p134 appends the sleeping u16 sample-domain residual family as one further
/// eight-lane block at 108..=115: LIN low/high evidence pairs followed by REP
/// low/high evidence pairs.  The block starts on an even index and contributes
/// exact zeros whenever byte17 bit 0x20 is clear or the stride-2 domain
/// detector is asleep.
///
/// p145 appends XRAY2D as an eight-lane raster residual block at 116..=123.
/// p144's NUMCOL block is centrally remapped behind it at 124..=129 because
/// both sibling branches independently claimed 116..=121.  p117 DOMAINKEY is
/// forward-ported behind those at 130..=133.  grand-v15 appends the three
/// structured-domain passenger families after DOMAINKEY: ten OSDBROW lanes at
/// 134..=143, eight SAOSPEC lanes at 144..=151, and eight ZIPSTRUCT lanes at
/// 152..=159.  All blocks preserve pair parity and contribute exact zeros
/// while their feature or detector sleeps.
pub const MIXER_INPUTS: usize = 160;
const MIXER_MASK_WORDS: usize = MIXER_INPUTS.div_ceil(64);
const BIT_CONTEXTS: usize = 8;
/// Four causal PPMD-confidence classes for each bit-position row in the
/// final mixer.  Rows 0..7 retain the legacy layout and are the only rows
/// used whenever the grand-v8 confidence-row feature is off; rows 8..31 are
/// dormant in every pre-v8 stream.  The same row expansion is used by the
/// base mixer in single-layer configurations and by the crown2 layer-1 mixer
/// in the canonical two-layer composition.
const CONFIDENCE_BINS: usize = 4;
const MIXER_ROW_CONTEXTS: usize = BIT_CONTEXTS * CONFIDENCE_BINS;
const TOTAL_SHIFT: u32 = 12;
const TOTAL: u32 = 1 << TOTAL_SHIFT;

// Canonical expert slots.  The first eight are the memory-diet expert set in
// construction order.  SPARSE32QS is optional/sleeping; EXTERNAL is the neural
// hybrid hook.  Keeping these at fixed positions prevents optional experts
// from changing the pairwise rounding positions of the base experts.  When
// FLAG_PPMD is active, slots SPARSE4/SPARSE8/SPARSE16 are intentionally zero:
// the escape cascade subsumes those fixed-alpha count inputs while reusing the
// same shared tables.  They remain live in legacy/no-ppmd streams.
pub const EXACT4: usize = 0;
pub const EXACT8: usize = 1;
pub const EXACT16: usize = 2;
pub const SPARSE2: usize = 3;
pub const SPARSE4: usize = 4;
pub const SPARSE8: usize = 5;
pub const SPARSE16: usize = 6;
pub const BACKOFF: usize = 7;
pub const SPARSE32QS: usize = 8;
/// Causal long-range copy-continuation expert (dynamic bit-tree input).
pub const MATCH_COPY: usize = 9;
/// Position-aware bit-context experts.  Their contexts include the absolute
/// byte offset modulo 4/16, the previous byte, the bit-tree node, and the
/// already revealed bits of the current byte.
pub const ALIGN4: usize = 10;
pub const ALIGN16: usize = 11;
/// Feature expansions of the same causal copy hypothesis.  They are separate
/// logistic inputs so the mixer can learn that distances repeated from earlier
/// successful copies, phase-preserving distances, and very long-range distances
/// have different reliability.  They share the copy bit probability but are
/// gated by independent causal evidence bits.
pub const MATCH_REP: usize = 12;
pub const MATCH_ALIGN: usize = 13;
pub const MATCH_FAR: usize = 14;
pub const EXTERNAL: usize = 15;
/// Phase-only positional bit inputs (no previous-byte state).  Inputs 16 and
/// 17 occupy the extended input vector; legacy disabled inputs remain exact
/// zeroes and therefore do not perturb codec-id-1 bitstreams.
pub const POS4: usize = 16;
pub const POS16: usize = 17;
/// Lower-order causal copy input.  Order 8 captures long unique anchors; order
/// 4 is noisier but can enter short executable/database copies several bytes
/// earlier.  It is a separate substrate and logistic input, letting the mixer
/// learn its lower reliability.
pub const MATCH_SHORT: usize = 18;
/// Hashed two-byte positional contexts, again split by mod-4 and mod-16 phase.
pub const POS2_4: usize = 19;
pub const POS2_16: usize = 20;
/// Intermediate-order copy input; less sparse than order 8 and much more
/// reliable than order 4 on executable/database data.
pub const MATCH_MID: usize = 21;

// Unified text/structure slots.  p26 originally placed these at 9..=14 and
// 16, colliding with the independently developed p25 match/alignment slots.
// The grand format appends them in this compact block instead.  This is a
// deliberate format-design break from the experimental p26 layout, while the
// expert state machines and count arithmetic are unchanged.
pub const WORD_CUR: usize = 22;
pub const WORD_PREV: usize = 23;
pub const WORD_BIGRAM: usize = 24;
pub const WORD_CURPREV: usize = 25;
pub const TEXT_NEST: usize = 26;
pub const TEXT_TAG: usize = 27;
pub const TEXT_INDIRECT16: usize = 28;
/// PPMD-style high-order escape-cascade byte-distribution expert.  This slot
/// was reserved-zero in grand-v2, so placing the cascade here avoids every
/// p25/p26/live external-slot collision while preserving the 32-input mixer.
pub const PPMD: usize = 29;

/// Canonical p44 information-mass preset 36: conservative mass-2
/// multiplicity for bytes costing at least 8 bits when the causal order-4
/// exact-match context recurs within 64 positions, weighted exact-match
/// metadata, and all-table count multiplicity.  Zero disables the mechanism.
pub const INFOMASS_OFF: u8 = 0;
pub const INFOMASS_PRESET36: u8 = 36;

// Crown2 slots: cmix word-match copy continuation, additional double-indirect
// configurations, and sparse-word indirect bit-history experts.  Each family
// is exactly zero unless its extended feature bit is enabled.  The indirect
// slots retain the experimental crown2 positions.  Word-match current-word is
// remapped from the experimental slot 29 (now PPMD) to slot 38; the other two
// word-match inputs remain in formerly reserved slots 30/31.
pub const WMATCH_CUR: usize = 38;
pub const WMATCH_CURPREV: usize = 30;
pub const WMATCH_BIGRAM: usize = 31;
pub const DBLIND_A: usize = 32;
pub const DBLIND_B: usize = 33;
pub const WORDIND_CUR: usize = 34;
pub const WORDIND_PREV: usize = 35;
pub const WORDIND_BIGRAM: usize = 36;
pub const DBLIND_C: usize = 37;

// grand-v6 wiki structural-context remapping.  The p51 experiment used
// slots 30..=34 on a 32+5 input grand-v3 mixer, but grand-v4/v5 assigns those
// lanes to crown2.  The canonical v4/v5 composition leaves the optional
// word-match lanes dormant, so the five wiki inputs are reconciled as follows:
// coarse parser -> 30 (shared with disabled WMATCH_CURPREV), fine parser ->
// 31 (disabled WMATCH_BIGRAM), entity -> 38 (disabled WMATCH_CUR), current
// stem -> 39 (formerly reserved), previous stem -> 15 (EXTERNAL research hook).
// Wiki containers are mutually exclusive with crown2 word-match; the external
// neural ABI never enables wiki, preserving exact legacy/hybrid behavior.
pub const WIKI_PARSE_COARSE: usize = 30;
pub const WIKI_PARSE_FINE: usize = 31;
pub const WIKI_ENTITY: usize = 38;
pub const WIKI_STEM_CUR: usize = 39;
pub const WIKI_STEM_PREV: usize = 15;

/// Default-off CM2 confidence-shaped secondary inputs.  They are exactly zero
/// unless byte9 bit 0x80 is enabled.  The sparse8 input deliberately does not
/// reactivate the subordinated primary SPARSE8 slot in PPMD streams; it is a
/// separate measured probe of the underlying order-8 count evidence.
pub const CM2_SPARSE8_CONF: usize = 40;
pub const CM2_PPMD_CONF: usize = 41;
pub const CM2_COPY_CONF: usize = 42;

// grand-v8 binary-structure slots, remapped from p56's experimental 39..=42
// map because grand-v7 had already allocated those positions.  Slot 43 is
// deliberately left reserved/zero.  RECORD_COL is the (quantized column,
// vertical-byte high bits) bit-history expert and RECORD_VERT the
// (record-length class, vertical byte pair) bit-history expert, both reduced
// from paq8px's RecordModel.  SPARSE_DF and SPARSE_0F are the two
// SparseMatchModel-lite mask configurations (0xDF case-insensitive and 0x0F
// low-nibble, stride 1, minLen 5).  The ordering keeps related inputs inside
// the pairwise accumulator as (44,45) and (46,47).
pub const RECORD_COL: usize = 44;
pub const RECORD_VERT: usize = 45;
pub const SPARSE_DF: usize = 46;
pub const SPARSE_0F: usize = 47;

/// Number of physically represented byte-interval-mass lanes.  Mixer slots
/// 0..=42 are the memory-diet/copy/CM2 interval inputs.  Slot 43, slots
/// 44..=79, the two GAPXWORD firebreaks, XMLTYPE slots 88..=95, and all
/// grand-v13 SYNSKEL/BALANCE/UTF8 slots 96..=107 never carry interval mass:
/// they are direct per-bit evidence or exact-zero pairing lanes.  The interval
/// arrays therefore store only the 43 live low slots, followed densely by the
/// six live GAPXWORD slots 80..=82 and 84..=86.  This is purely a physical
/// layout compaction of provably zero lanes; every represented lane keeps the
/// same fp64 value and operation order.  Because the v13 additions are direct
/// lanes, the compaction map itself intentionally remains the v12 map.
const INTERVAL_RATIO_INPUTS: usize = 49;
const IV_GAP_CUR_LAST: usize = 43;
const IV_GAP_GAP_PREV_LAST: usize = 44;
const IV_GAP_JOINT_LEN: usize = 45;
const IV_XWORD_LINK: usize = 46;
const IV_XWORD_HEADING: usize = 47;
const IV_XWORD_EMPH: usize = 48;
/// Reverse map from compact interval index to invariant mixer input slot.  The
/// first 43 entries are identity; the tail is the six live byte-continuation lanes.
const INTERVAL_TO_MIXER: [usize; INTERVAL_RATIO_INPUTS] = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    GAP_CUR_LAST,
    GAP_GAP_PREV_LAST,
    GAP_JOINT_LEN,
    XWORD_LINK,
    XWORD_HEADING,
    XWORD_EMPH,
];

/// p74 experimental DMC forest inputs.  They are exactly zero unless byte10
/// bit 0x20 is enabled; slot 51 remains an unused zero so the four-input
/// extension preserves pairwise accumulator boundaries.
pub const DMC_TH32: usize = 48;
pub const DMC_TH128: usize = 49;
pub const DMC_TH512: usize = 50;
pub const DMC_ZERO_PAD: usize = 51;

/// Exact p83/p87 causal conflict-gate thresholds in q12 units.  These are
/// part of the chained-extension 0x02 feature definition, not runtime tunables.
pub const DMC_COPY_GATE_CONF_Q12: u16 = 3584;
pub const DMC_COPY_GATE_MIN_AGREEMENT_Q12: u16 = 3072;

/// p73 numeric/structured-binary ResidualMap evidence pairs, shifted past the
/// p74 DMC block in the grand-v10 reconciliation.  Each byte-valued predictor
/// contributes two evidence channels; pairing is therefore preserved exactly.
/// These inputs are exact zeros whenever numeric is disabled.
pub const NUMERIC_LMS1_A: usize = 52;
pub const NUMERIC_LMS1_B: usize = 53;
pub const NUMERIC_LMS2_A: usize = 54;
pub const NUMERIC_LMS2_B: usize = 55;
pub const NUMERIC_LMS4_A: usize = 56;
pub const NUMERIC_LMS4_B: usize = 57;
pub const NUMERIC_H1_A: usize = 58;
pub const NUMERIC_H1_B: usize = 59;
pub const NUMERIC_H2_A: usize = 60;
pub const NUMERIC_H2_B: usize = 61;
pub const NUMERIC_H4_A: usize = 62;
pub const NUMERIC_H4_B: usize = 63;
pub const NUMERIC_VLIN_A: usize = 64;
pub const NUMERIC_VLIN_B: usize = 65;
pub const NUMERIC_WN_A: usize = 66;
pub const NUMERIC_WN_B: usize = 67;

/// p82 substitution-shadow copy evidence inputs.  These are passive,
/// zero-initialized per-bit evidence lanes generated after an exact copypost
/// chain contradicts.  They deliberately do not alter the canonical exact
/// chain, posterior training, hazard state, or T3 reanchor state.  Slot 71 is
/// an unused zero pairing firebreak.
pub const SHADOW_COPY: usize = 68;
pub const SHADOW_SHORT: usize = 69;
pub const SHADOW_MID: usize = 70;
pub const SHADOW_ZERO_PAD: usize = 71;

/// grand-v12 LINEMODEL-lite lanes, remapped from p84's branch-local 68..=73
/// to the first free pair-preserving block after subshadow.  Disabled streams
/// supply exact zero inputs and are bit-invisible.  Slot 79 is the pairing
/// firebreak for CAPSTATE's single lane.
pub const LINE_COL_ABOVE_CLASS: usize = 72;
pub const LINE_COL_ABOVE_PREVCLASS: usize = 73;
pub const LINE_MATCH_ABOVE: usize = 74;
pub const LINE_LEN_COL_FIRST: usize = 75;
pub const LINE_XML_INDENT: usize = 76;
pub const LINE_PREVHASH_COL: usize = 77;
/// p84 CAPSTATE-lite indirect lane.  The final branch deliberately does not
/// fold capstate into WORD_CUR/WORD_CURPREV (that experiment regressed); this
/// independent sleeping lane is the only capitalization mixer input.
pub const CAP_CUR_IND: usize = 78;
pub const LINECAP_ZERO_PAD: usize = 79;

/// grand-v12 GAPJOINT/XWORD lanes, remapped as a whole block from p88's
/// branch-local 76..=83.  The +4 shift preserves pairwise accumulator parity
/// after the LINECAP block.  Slots 83 and 87 are explicit zero firebreaks.
pub const GAP_CUR_LAST: usize = 80;
pub const GAP_GAP_PREV_LAST: usize = 81;
pub const GAP_JOINT_LEN: usize = 82;
pub const GAP_ZERO_PAD: usize = 83;
pub const XWORD_LINK: usize = 84;
pub const XWORD_HEADING: usize = 85;
pub const XWORD_EMPH: usize = 86;
pub const XWORD_ZERO_PAD: usize = 87;

/// grand-v12 XMLATTR2/TYPESTREAM2 lanes, remapped as a whole block from
/// p97's branch-local 76..=83.  The +12 shift preserves pair parity after
/// the LINECAP and GAPXWORD blocks.
pub const XMLATTR2_STATE_IN: usize = 88;
pub const XMLATTR2_ATTR_IN: usize = 89;
pub const XMLATTR2_PARENT_IN: usize = 90;
pub const XMLATTR2_CONTENT_IN: usize = 91;
pub const TYPESTREAM2_STEM_IN: usize = 92;
pub const TYPESTREAM2_TYPESEQ_IN: usize = 93;
pub const TYPESTREAM2_SENTENCE_IN: usize = 94;
pub const TYPESTREAM2_PARAGRAPH_IN: usize = 95;

/// grand-v13 SYNSKEL landmark/quantized-context indirect bit-history lanes,
/// remapped as a block from p103's branch-local 72..=75.
pub const SYNSKEL_LANE0: usize = 96;
pub const SYNSKEL_LANE1: usize = 97;
pub const SYNSKEL_LANE2: usize = 98;
pub const SYNSKEL_LANE3: usize = 99;

/// grand-v13 BALANCE closure-state indirect bit-history lanes, remapped as a
/// block from p104's branch-local 72..=75.
pub const BALANCE_CLOSER: usize = 100;
pub const BALANCE_SEQ: usize = 101;
pub const BALANCE_QUOTE: usize = 102;
pub const BALANCE_DISTANCE: usize = 103;

/// grand-v13 UTF-8 codepoint-structure indirect bit-history lanes, remapped
/// as a block from p102's branch-local 72..=75.
pub const UTF8_SEQLEN: usize = 104;
pub const UTF8_LEADCLASS: usize = 105;
pub const UTF8_CPLOW: usize = 106;
pub const UTF8_SCRIPT: usize = 107;

/// p134 sleeping u16 sample-domain residual evidence lanes.  Each predictor
/// contributes paq ResidualMap-style scaled evidence pairs; separating low and
/// high byte positions lets the integer mixer learn their very different
/// reliabilities without changing the shared sample-level histogram update.
pub const U16RES_LIN_LOW_A: usize = 108;
pub const U16RES_LIN_LOW_B: usize = 109;
pub const U16RES_LIN_HIGH_A: usize = 110;
pub const U16RES_LIN_HIGH_B: usize = 111;
pub const U16RES_REP_LOW_A: usize = 112;
pub const U16RES_REP_LOW_B: usize = 113;
pub const U16RES_REP_HIGH_A: usize = 114;
pub const U16RES_REP_HIGH_B: usize = 115;

/// p145 XRAY2D sleeping raster-geometry residual evidence lanes.  These use
/// the same paq scaled-evidence pair shape as U16RES.  The exact-width/row
/// latch is causal and detector-gated; before latch or when byte17 bit 0x40
/// is clear every lane is exact zero.
pub const XRAY2D_GAP_LOW_ACT_A: usize = 116;
pub const XRAY2D_GAP_LOW_ACT_B: usize = 117;
pub const XRAY2D_GAP_HIGH_ACT_A: usize = 118;
pub const XRAY2D_GAP_HIGH_ACT_B: usize = 119;
pub const XRAY2D_GAP_LOW_FOLD_A: usize = 120;
pub const XRAY2D_GAP_LOW_FOLD_B: usize = 121;
pub const XRAY2D_GAP_HIGH_FOLD_A: usize = 122;
pub const XRAY2D_GAP_HIGH_FOLD_B: usize = 123;

/// p144 sleeping numeric fixed-column cross-column lanes, centrally remapped
/// behind XRAY2D in the v14 integration.  The six-lane block starts on an
/// even boundary and is exact zero before the strict exact-replication +
/// progression detector wakes: replication, vertical progression, and carry
/// each contribute exact-key plus direct evidence.
pub const NUMCOL_REP_TABLE: usize = 124;
pub const NUMCOL_REP_DIRECT: usize = 125;
pub const NUMCOL_VPROG_TABLE: usize = 126;
pub const NUMCOL_VPROG_DIRECT: usize = 127;
pub const NUMCOL_CARRY_TABLE: usize = 128;
pub const NUMCOL_CARRY_DIRECT: usize = 129;

/// p117 DOMAINKEY structural keyword/frame inputs, forward-ported from the
/// v12 branch and centrally remapped behind NUMCOL as one pair-preserving
/// four-lane block.
pub const DOMAINKEY_FRAME_IN: usize = 130;
pub const DOMAINKEY_DIST_IN: usize = 131;
pub const DOMAINKEY_BIGRAM_IN: usize = 132;
pub const DOMAINKEY_SCOPE_IN: usize = 133;

/// grand-v15 central remap of p143/p158 sleeping MyISAM dynamic-row/schema
/// experts.  Branch-local slots 116..=125 collide with the v14 train; the
/// whole ten-lane pair-preserving block is appended after DOMAINKEY instead.
pub const OSDBROW_FRAME_IN: usize = 134;
pub const OSDBROW_NUMMARG_IN: usize = 135;
pub const OSDBROW_INTSEQ_IN: usize = 136;
pub const OSDBROW_FLOATSEQ_IN: usize = 137;
pub const OSDBROW_STRMARG_IN: usize = 138;
pub const OSDBROW_STRPREV1_IN: usize = 139;
pub const OSDBROW_STRPREV2_IN: usize = 140;
pub const OSDBROW_LENGTHS_IN: usize = 141;
pub const OSDBROW_STRBYTE_IN: usize = 142;
pub const OSDBROW_NUMTEXT_IN: usize = 143;

/// grand-v15 central remap of p150 strict fixed-28 sao semantic evidence
/// pairs.  SAOSPEC reuses the canonical record detector rather than a second
/// stride detector; these are direct byte-mass evidence pairs.
pub const SAOSPEC_BNDREP_A_IN: usize = 144;
pub const SAOSPEC_BNDREP_B_IN: usize = 145;
pub const SAOSPEC_BNDCARRY_A_IN: usize = 146;
pub const SAOSPEC_BNDCARRY_B_IN: usize = 147;
pub const SAOSPEC_PMLOW_A_IN: usize = 148;
pub const SAOSPEC_PMLOW_B_IN: usize = 149;
pub const SAOSPEC_PMHIGH_A_IN: usize = 150;
pub const SAOSPEC_PMHIGH_B_IN: usize = 151;

/// grand-v15 central remap of p149 sleeping zip/jar local-container structural
/// experts.  Bulk compressed payload remains deliberately inactive.
pub const ZIP_SIG_IN: usize = 152;
pub const ZIP_META_IN: usize = 153;
pub const ZIP_SIZE_IN: usize = 154;
pub const ZIP_LEN_IN: usize = 155;
pub const ZIP_NAME_HORIZ_IN: usize = 156;
pub const ZIP_NAME_VERT_IN: usize = 157;
pub const ZIP_NAME_VERT_DIRECT_IN: usize = 158;
pub const ZIP_EXTRA_PAYLOAD_IN: usize = 159;

/// Copy-posterior model modes.  The grand-v5 container format represents only
/// the measured canonical winner: FULL marginalization with the direct
/// evidence inputs disabled (`CP_AB_NO_EVIDENCE`).  SIMPLE and the remaining
/// ablation masks remain raw research modes for reproduction of the p43
/// mechanism; they are not assignable to the occupied slots 29..31 in the
/// widened grand-v4 mixer and therefore are not self-describing container
/// variants in v5.
pub const COPYPOST_OFF: u8 = 0;
pub const COPYPOST_SIMPLE: u8 = 1;
pub const COPYPOST_FULL: u8 = 2;

/// Experimental copy-posterior component ablation mask.  Bit 2 (value 4) is
/// part of the canonical v5 copypost representation because p43 measured the
/// direct margin/agreement/hazard evidence lanes as a small negative in the
/// full model.  Those lanes are simply not ported: slots 29/30/31 are already
/// PPMD and optional crown2 word-match inputs in the v4 mixer.
pub const CP_AB_NO_POSTERIOR: u8 = 1;
pub const CP_AB_NO_HAZARD: u8 = 2;
pub const CP_AB_NO_EVIDENCE: u8 = 4;
pub const CP_AB_NO_TRAIN: u8 = 8;

/// p82 substitution-shadow modes.  Mode 1 is the self-describing bounded
/// oracle experiment: at most two substitutions, a 0.45 confidence decay for
/// the second substitution, and an oracle-measured downstream-confirmation
/// confidence ramp.  Zero disables every shadow input exactly.
pub const SUBSHADOW_OFF: u8 = 0;
pub const SUBSHADOW_CANONICAL: u8 = 1;

/// Crown2 extended feature bits, stored in the version-3 header's extended
/// feature byte (header byte 8).  These are independent composable families.
pub const CROWN2_WORDMATCH: u8 = 1;
pub const CROWN2_DBLIND: u8 = 2;
pub const CROWN2_WORDIND: u8 = 4;
pub const CROWN2_MIXER2L: u8 = 8;
/// Experimental third double-indirect configuration {2,8,1,8} in slot 37.
pub const CROWN2_DBLIND3: u8 = 16;
/// Experimental large-table (2^18-entry) wordmatch variant.  Requires
/// CROWN2_WORDMATCH; changes the wordmatch model and therefore the stream.
pub const CROWN2_WMATCHBIG: u8 = 32;
pub const CROWN2_ALL: u8 = CROWN2_WORDMATCH | CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L;
pub const CROWN2_KNOWN: u8 = CROWN2_ALL | CROWN2_DBLIND3 | CROWN2_WMATCHBIG;

/// Canonical pre-v13 SSE cascade interpolation resolution: 2^5 intervals
/// plus the endpoint, hence the paq-style 33 centers.  The zero stage-width
/// array is the preset-geometry sentinel documented on FixedFeatureOptions.
pub const SSE_CASCADE_CANONICAL_QBITS: u8 = 5;
pub const SSE_CASCADE_PRESET_STAGE_BITS: [u8; 3] = [0, 0, 0];
/// The two measured grand-v13 q4 container geometries.  Exactly one is the
/// canonical default; both are representable so the composition measurement
/// and generation ablations remain self-describing.
pub const SSE13_QBITS: u8 = 4;
pub const SSE13_HETERO_STAGE_BITS: [u8; 3] = [12, 14, 12];
pub const SSE13_UNIFORM_STAGE_BITS: [u8; 3] = [15, 15, 15];

/// Optional model features in the unified fixeddirect bitstreams.
///
/// `legacy()` is the exact final-merge fixeddirect model.  The standalone
/// grand-v2 codec normally uses `grand()`; the neural fixed-hybrid ABI
/// continues to use the legacy feature set unless its caller explicitly
/// requests otherwise, so the pre-integration hybrid bitstream is unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedFeatureOptions {
    pub match_model: bool,
    pub align4: bool,
    pub align16: bool,
    pub sse: bool,
    pub text_mask: u8,
    /// Confidence margin in 12-bit probability units.  Zero disables sparse
    /// count-update skipping; 64 and 128 are the two validated margins.
    pub conf_skip_margin: u16,
    /// PPMD-style high-order escape-cascade mixer input at slot 29.
    pub ppmd: bool,
    /// Crown2 extended feature bits.  Nonzero selects the version-3 extended header.
    pub crown2: u8,
    /// p33-diet2 table geometry.  In grand-v4 this is version-3 extended-feature
    /// bit 0x40, NOT the colliding experimental feature-word bit 14 used by p33.
    pub diet2: bool,
    /// pos2lite geometry selector: zero off.  The canonical nonzero value is
    /// 83 = 8 hashed order-2 state bits plus both mod-4/mod-16 shift experts.
    /// When enabled, packed count-15 lite experts replace the positional Pos2
    /// experts at the pre-existing slots 19/20, including under diet2 where
    /// the legacy large Pos2 experts were previously absent.
    pub pos2lite: u8,
    /// Copy-chain calculus mode: 0 canonical hard selection, 1 paq-style
    /// discrete candidate uncertainty, 2 full marginalized posterior+hazard.
    /// The self-describing grand-v5 form is mode 2 with ablation bit
    /// CP_AB_NO_EVIDENCE; all-zero mode preserves every older stream exactly.
    pub copypost_mode: u8,
    /// Experimental copy-posterior component ablation mask.  In canonical v5
    /// containers this is exactly CP_AB_NO_EVIDENCE when copypost is enabled.
    pub copypost_ablate: u8,
    /// Canonical H2 RMSProp-preconditioned base-mixer training.  Off preserves
    /// every pre-v5 stream exactly; on is signaled in the v5 extension byte.
    pub preconditioner: bool,
    /// RMSProp denominator refresh stride.  One is the exact historical v5..v13
    /// rule; canonical v14 uses four and signals it through byte18 bit 0x04.
    /// Values 2/8 remain raw-research ablations unless separately allocated.
    pub precond_stride: u8,
    /// Canonical generic-text order-0 initialization.  Zero is off; mode 7 is
    /// the measured strength-1024 p48 text prior.  Other p48 research modes are
    /// intentionally not part of the v5 integration.
    pub text_prior_mode: u8,
    /// Information-mass preset.  Only 0 and canonical preset 36 are integrated;
    /// nonzero replaces binary confidence skipping with the causal multiplicity rule.
    pub info_mass: u8,
    /// Wiki structural-context expert mask.  Only zero and composition mask 7
    /// are representable in grand-v6 containers.
    pub wiki_mask: u8,
    /// Deterministic 0.95 post-update count decay for the remaining diet2
    /// positional bit experts and the canonical text indirect bit table.
    pub count_decay95: bool,
    /// Experimental SSE cascade geometry: 0 off, 1=3x16bit original,
    /// 2=3x15bit half-memory, 3=2x16bit, 4=2x15bit, 5=3x14bit.
    pub sse_cascade_geometry: u8,
    /// Cascade interpolation-grid resolution.  The grid has `(1 << qbits) + 1`
    /// centers; 5 is the pre-v13 canonical paq-style 33-center grid.
    pub sse_cascade_qbits: u8,
    /// Per-stage cascade context hash widths.  All zero means the preset
    /// geometry above supplies one uniform width and depth.  Nonzero contiguous
    /// entries are exact custom/canonical-v13 stage widths.
    pub sse_cascade_stage_bits: [u8; 3],
    /// Coarse memory-diet context profile used by the legacy numeric level ladder.
    pub diet_profile: DietProfile,
    /// Copy orders: bit 0=order4, bit1=order6, bit2=order8.
    pub match_orders: u8,
    pub match_backward_cap: usize,
    pub match_ways: usize,
    /// SSE variant: zero canonical three-lane, nonzero light speed-tier variants.
    pub sse_variant: u8,
    /// T3 indel/reanchor recovery for the causal copy substrates.  Zero/off
    /// preserves every pre-v7 stream exactly; on is signaled in byte9 bit 0x40.
    pub reanchor: bool,
    /// CM2 uncertainty-gated confidence-shaped secondary mixer inputs.
    /// Off preserves every pre-v7 stream exactly; on is signaled in byte9 bit 0x80.
    pub cm2_confidence: bool,
    /// p82 substitution-tolerant copy-chain shadows.  Zero preserves every
    /// pre-p82 stream exactly; canonical mode 1 is signaled through the
    /// chained extension byte after byte10's 0x80 escape.
    pub subshadow: u8,
    /// grand-v8 PPMD-confidence-conditioned final-mixer rows.  Off preserves
    /// every pre-v8 stream exactly; on is signaled in version-5 byte10 bit 0x01.
    pub confrows_ppmd: bool,
    /// grand-v8 reduced paq8px RecordModel: online fixed-record-length
    /// detection plus two columnar bit-history mixer inputs at slots 44/45.
    pub record: bool,
    /// grand-v8 SparseMatchModel-lite: independent masked approximate-match
    /// experts (0xDF/0x0F, stride 1, minLen 5) at slots 46/47.
    pub sparsematch: bool,
    /// p74 experimental reduced deterministic DMC forest: three adaptive
    /// bit-level suffix graphs (clone thresholds 32/128/512) at slots 48..50.
    /// Off preserves every pre-p74 stream exactly; on is signaled in version-5
    /// byte10 bit 0x20.
    pub dmc: bool,
    /// DMC graph capacity log2 per model.  Canonical self-describing streams
    /// use exactly 19 (6 MiB/model, 18 MiB/forest).  Other values are raw
    /// research geometry and are rejected in container mode.
    pub dmc_node_bits: u8,
    /// Mechanism-verified causal DMC/copy-conflict interference gate.  When
    /// enabled, the three DMC mixer inputs are zeroed for exactly the current
    /// bit iff the highest-precision causal copy hypothesis has confidence
    /// at least 3584/4096, independent candidate agreement at least
    /// 3072/4096, and the unweighted DMC input sum opposes the copy direction.
    /// The DMC state graphs still observe and adapt to the revealed bit; only
    /// their mixer evidence for this bit is suppressed.  Off preserves every
    /// pre-p87 stream exactly; on is signaled by version-5 byte10 escape 0x80 plus chained bit 0x02.
    pub dmc_copy_gate: bool,
    /// p103 syntax-skeleton/quantized-context experiment selector.  Zero is
    /// exact feature-off; canonical mode 3 is signaled in chained byte17.
    pub synskel_mode: u8,
    /// p104 delimiter/quote/wiki closure-state expert mask.  Zero is exact
    /// feature-off; canonical mask 15 is signaled in chained byte17.
    pub balance_mask: u8,
    /// p102 UTF-8/codepoint-structure expert mask.  Zero is exact feature-off;
    /// canonical mask 15 is signaled in chained byte17.
    pub utf8_mask: u8,
    /// p134 sleeping u16 sample-domain residual experts.  Off preserves every
    /// pre-p134 stream exactly; on is signaled in chained byte17 bit 0x20.
    pub u16res: bool,
    /// p145 sleeping raster-geometry GAP/folded residual lanes layered on the
    /// U16RES wake lattice.  Zero preserves every pre-p145 stream exactly;
    /// the canonical full mask is signaled in chained byte17 bit 0x40.
    pub xray2d_mask: u8,
    /// p144 sleeping numeric fixed-column cross-column experts.  Zero
    /// preserves every pre-p144 stream exactly; canonical mask 15 is signaled
    /// in chained byte18 bit 0x01.  Partial masks are raw-research ablations.
    pub numcol_mask: u8,
    /// p117 structural keyword/frame lane mask.  Zero preserves every pre-p117
    /// stream exactly; canonical DOMAINKEY_ALL is signaled by chained byte18
    /// bit 0x02.  Partial masks are raw-research ablations only.
    pub domainkey_mask: u8,
    /// p143/p158 sleeping MyISAM dynamic-row/schema experts.  Off preserves
    /// every pre-grand-v15 stream exactly; canonical use is signaled by chained
    /// byte18 bit 0x08.
    pub osdbrow: bool,
    /// Raw-research OSDBROW lane mask.  Canonical containers require 0x3ff.
    pub osdbrow_mask: u16,
    /// p150 strict fixed-28 sao semantic expert mask.  Zero is exact feature-off;
    /// canonical SAOSPEC_ALL is signaled by chained byte18 bit 0x10.  Partial
    /// masks are raw-research-only ablations.
    pub saospec_mask: u8,
    /// p149 sleeping zip/jar local-container structural expert mask.  Zero is
    /// exact feature-off; canonical ZIPSTRUCT_ALL is signaled by byte18 0x20.
    /// Partial masks are raw-research-only ablations.
    pub zipstruct_mask: u8,
    /// p73 fixed-point normalized-LMS numeric predictors at strides 1/2/4,
    /// ResidualMap evidence pairs in slots 52..=57.  Default-off specialist.
    pub numeric_lms: bool,
    /// p73 hand-coded numeric/record-row extrapolations, ResidualMap evidence
    /// pairs in slots 58..=67.  Default-off specialist.
    pub numeric_hand: bool,
    /// p84 LINEMODEL-lite causal line/column indirect experts, canonical
    /// grand-v12 slots 72..=77.  Off preserves every pre-v12 stream exactly.
    pub linemodel: bool,
    /// p84 CAPSTATE-lite capitalization microstate indirect lane at slot 78.
    /// Off preserves every pre-v12 stream exactly.
    pub capstate: bool,
    /// R-TEXTGAP T3 GAPJOINT-lite exact word x last-byte x separator-token
    /// byte-continuation experts at grand-v12 slots 80..=82.
    pub gapjoint: bool,
    /// R-TEXTGAP T4 XWORD wiki link/heading/emphasis lexical-capture experts
    /// at grand-v12 slots 84..=86.
    pub xword: bool,
    /// p97 XML attribute/parent/content/parser-transition refinement mask.
    /// Zero off; XMLATTR2_ALL is the canonical self-describing nonzero form.
    pub xmlattr_mask: u8,
    /// p97 TYPESTREAM2-lite stem/type/sentence/paragraph stream mask.
    /// Zero off; TYPESTREAM2_ALL is the canonical self-describing nonzero form.
    pub typestream_mask: u8,
}

impl FixedFeatureOptions {
    pub const fn legacy() -> Self {
        Self {
            match_model: false,
            align4: false,
            align16: false,
            sse: false,
            text_mask: 0,
            conf_skip_margin: 0,
            ppmd: false,
            crown2: 0,
            diet2: false,
            pos2lite: 0,
            copypost_mode: COPYPOST_OFF,
            copypost_ablate: 0,
            preconditioner: false,
            precond_stride: 1,
            text_prior_mode: 0,
            info_mass: INFOMASS_OFF,
            wiki_mask: 0,
            count_decay95: false,
            sse_cascade_geometry: 0,
            sse_cascade_qbits: SSE_CASCADE_CANONICAL_QBITS,
            sse_cascade_stage_bits: SSE_CASCADE_PRESET_STAGE_BITS,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
            reanchor: false,
            cm2_confidence: false,
            subshadow: SUBSHADOW_OFF,
            confrows_ppmd: false,
            record: false,
            sparsematch: false,
            dmc: false,
            dmc_node_bits: 19,
            dmc_copy_gate: false,
            synskel_mode: SYNSKEL_OFF,
            balance_mask: BALANCE_OFF,
            utf8_mask: UTF8_OFF,
            u16res: false,
            xray2d_mask: XRAY2D_OFF,
            numcol_mask: NUMCOL_OFF,
            domainkey_mask: DOMAINKEY_OFF,
            osdbrow: false,
            osdbrow_mask: OSDBROW_CANONICAL_MASK,
            saospec_mask: SAOSPEC_OFF,
            zipstruct_mask: ZIPSTRUCT_OFF,
            numeric_lms: false,
            numeric_hand: false,
            linemodel: false,
            capstate: false,
            gapjoint: false,
            xword: false,
            xmlattr_mask: 0,
            typestream_mask: 0,
        }
    }

    pub const fn match_aligned() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: false,
            text_mask: 0,
            conf_skip_margin: 0,
            ppmd: false,
            crown2: 0,
            diet2: false,
            pos2lite: 0,
            copypost_mode: COPYPOST_OFF,
            copypost_ablate: 0,
            preconditioner: false,
            precond_stride: 1,
            text_prior_mode: 0,
            info_mass: INFOMASS_OFF,
            wiki_mask: 0,
            count_decay95: false,
            sse_cascade_geometry: 0,
            sse_cascade_qbits: SSE_CASCADE_CANONICAL_QBITS,
            sse_cascade_stage_bits: SSE_CASCADE_PRESET_STAGE_BITS,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
            reanchor: false,
            cm2_confidence: false,
            subshadow: SUBSHADOW_OFF,
            confrows_ppmd: false,
            record: false,
            sparsematch: false,
            dmc: false,
            dmc_node_bits: 19,
            dmc_copy_gate: false,
            synskel_mode: SYNSKEL_OFF,
            balance_mask: BALANCE_OFF,
            utf8_mask: UTF8_OFF,
            u16res: false,
            xray2d_mask: XRAY2D_OFF,
            numcol_mask: NUMCOL_OFF,
            domainkey_mask: DOMAINKEY_OFF,
            osdbrow: false,
            osdbrow_mask: OSDBROW_CANONICAL_MASK,
            saospec_mask: SAOSPEC_OFF,
            zipstruct_mask: ZIPSTRUCT_OFF,
            numeric_lms: false,
            numeric_hand: false,
            linemodel: false,
            capstate: false,
            gapjoint: false,
            xword: false,
            xmlattr_mask: 0,
            typestream_mask: 0,
        }
    }

    /// Exact canonical grand-v2 composition (pre-PPMD).  Numeric levels 8/9
    /// inherit this for bitstream compatibility with p32-levels.
    pub const fn grand_v2() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: true,
            text_mask: TEXT_DEFAULT,
            conf_skip_margin: 64,
            ppmd: false,
            crown2: 0,
            diet2: false,
            pos2lite: 0,
            copypost_mode: COPYPOST_OFF,
            copypost_ablate: 0,
            preconditioner: false,
            precond_stride: 1,
            text_prior_mode: 0,
            info_mass: INFOMASS_OFF,
            wiki_mask: 0,
            count_decay95: false,
            sse_cascade_geometry: 0,
            sse_cascade_qbits: SSE_CASCADE_CANONICAL_QBITS,
            sse_cascade_stage_bits: SSE_CASCADE_PRESET_STAGE_BITS,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
            reanchor: false,
            cm2_confidence: false,
            subshadow: SUBSHADOW_OFF,
            confrows_ppmd: false,
            record: false,
            sparsematch: false,
            dmc: false,
            dmc_node_bits: 19,
            dmc_copy_gate: false,
            synskel_mode: SYNSKEL_OFF,
            balance_mask: BALANCE_OFF,
            utf8_mask: UTF8_OFF,
            u16res: false,
            xray2d_mask: XRAY2D_OFF,
            numcol_mask: NUMCOL_OFF,
            domainkey_mask: DOMAINKEY_OFF,
            osdbrow: false,
            osdbrow_mask: OSDBROW_CANONICAL_MASK,
            saospec_mask: SAOSPEC_OFF,
            zipstruct_mask: ZIPSTRUCT_OFF,
            numeric_lms: false,
            numeric_hand: false,
            linemodel: false,
            capstate: false,
            gapjoint: false,
            xword: false,
            xmlattr_mask: 0,
            typestream_mask: 0,
        }
    }

    /// Exact canonical grand-v3 composition: grand-v2 plus PPMD.
    pub const fn grand() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: true,
            text_mask: TEXT_DEFAULT,
            conf_skip_margin: 64,
            ppmd: true,
            crown2: 0,
            diet2: false,
            pos2lite: 0,
            copypost_mode: COPYPOST_OFF,
            copypost_ablate: 0,
            preconditioner: false,
            precond_stride: 1,
            text_prior_mode: 0,
            info_mass: INFOMASS_OFF,
            wiki_mask: 0,
            count_decay95: false,
            sse_cascade_geometry: 0,
            sse_cascade_qbits: SSE_CASCADE_CANONICAL_QBITS,
            sse_cascade_stage_bits: SSE_CASCADE_PRESET_STAGE_BITS,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
            reanchor: false,
            cm2_confidence: false,
            subshadow: SUBSHADOW_OFF,
            confrows_ppmd: false,
            record: false,
            sparsematch: false,
            dmc: false,
            dmc_node_bits: 19,
            dmc_copy_gate: false,
            synskel_mode: SYNSKEL_OFF,
            balance_mask: BALANCE_OFF,
            utf8_mask: UTF8_OFF,
            u16res: false,
            xray2d_mask: XRAY2D_OFF,
            numcol_mask: NUMCOL_OFF,
            domainkey_mask: DOMAINKEY_OFF,
            osdbrow: false,
            osdbrow_mask: OSDBROW_CANONICAL_MASK,
            saospec_mask: SAOSPEC_OFF,
            zipstruct_mask: ZIPSTRUCT_OFF,
            numeric_lms: false,
            numeric_hand: false,
            linemodel: false,
            capstate: false,
            gapjoint: false,
            xword: false,
            xmlattr_mask: 0,
            typestream_mask: 0,
        }
    }

    /// Intermediate integration composition: grand-v3 plus validated crown2.
    pub const fn crown2full() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: true,
            text_mask: TEXT_DEFAULT,
            conf_skip_margin: 64,
            ppmd: true,
            crown2: CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L | CROWN2_DBLIND3,
            diet2: false,
            pos2lite: 0,
            copypost_mode: COPYPOST_OFF,
            copypost_ablate: 0,
            preconditioner: false,
            precond_stride: 1,
            text_prior_mode: 0,
            info_mass: INFOMASS_OFF,
            wiki_mask: 0,
            count_decay95: false,
            sse_cascade_geometry: 0,
            sse_cascade_qbits: SSE_CASCADE_CANONICAL_QBITS,
            sse_cascade_stage_bits: SSE_CASCADE_PRESET_STAGE_BITS,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
            reanchor: false,
            cm2_confidence: false,
            subshadow: SUBSHADOW_OFF,
            confrows_ppmd: false,
            record: false,
            sparsematch: false,
            dmc: false,
            dmc_node_bits: 19,
            dmc_copy_gate: false,
            synskel_mode: SYNSKEL_OFF,
            balance_mask: BALANCE_OFF,
            utf8_mask: UTF8_OFF,
            u16res: false,
            xray2d_mask: XRAY2D_OFF,
            numcol_mask: NUMCOL_OFF,
            domainkey_mask: DOMAINKEY_OFF,
            osdbrow: false,
            osdbrow_mask: OSDBROW_CANONICAL_MASK,
            saospec_mask: SAOSPEC_OFF,
            zipstruct_mask: ZIPSTRUCT_OFF,
            numeric_lms: false,
            numeric_hand: false,
            linemodel: false,
            capstate: false,
            gapjoint: false,
            xword: false,
            xmlattr_mask: 0,
            typestream_mask: 0,
        }
    }

    /// Canonical grand-v4 composition: grand-v3 plus validated crown2 families
    /// and p33-diet2 memory geometry.
    pub const fn grand_diet2() -> Self {
        Self {
            match_model: true,
            align4: true,
            align16: true,
            sse: true,
            text_mask: TEXT_DEFAULT,
            conf_skip_margin: 64,
            ppmd: true,
            crown2: CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L | CROWN2_DBLIND3,
            diet2: true,
            pos2lite: 0,
            copypost_mode: COPYPOST_OFF,
            copypost_ablate: 0,
            preconditioner: false,
            precond_stride: 1,
            text_prior_mode: 0,
            info_mass: INFOMASS_OFF,
            wiki_mask: 0,
            count_decay95: false,
            sse_cascade_geometry: 0,
            sse_cascade_qbits: SSE_CASCADE_CANONICAL_QBITS,
            sse_cascade_stage_bits: SSE_CASCADE_PRESET_STAGE_BITS,
            diet_profile: DietProfile::Full,
            match_orders: 7,
            match_backward_cap: MATCH_BACKWARD_CAP,
            match_ways: MATCH_WAYS,
            sse_variant: 0,
            reanchor: false,
            cm2_confidence: false,
            subshadow: SUBSHADOW_OFF,
            confrows_ppmd: false,
            record: false,
            sparsematch: false,
            dmc: false,
            dmc_node_bits: 19,
            dmc_copy_gate: false,
            synskel_mode: SYNSKEL_OFF,
            balance_mask: BALANCE_OFF,
            utf8_mask: UTF8_OFF,
            u16res: false,
            xray2d_mask: XRAY2D_OFF,
            numcol_mask: NUMCOL_OFF,
            domainkey_mask: DOMAINKEY_OFF,
            osdbrow: false,
            osdbrow_mask: OSDBROW_CANONICAL_MASK,
            saospec_mask: SAOSPEC_OFF,
            zipstruct_mask: ZIPSTRUCT_OFF,
            numeric_lms: false,
            numeric_hand: false,
            linemodel: false,
            capstate: false,
            gapjoint: false,
            xword: false,
            xmlattr_mask: 0,
            typestream_mask: 0,
        }
    }

    pub const fn any(self) -> bool {
        self.match_model
            || self.align4
            || self.align16
            || self.sse
            || self.text_mask != 0
            || self.conf_skip_margin != 0
            || self.ppmd
            || self.crown2 != 0
            || self.diet2
            || self.pos2lite != 0
            || self.copypost_mode != COPYPOST_OFF
            || self.copypost_ablate != 0
            || self.preconditioner
            || self.precond_stride != 1
            || self.text_prior_mode != 0
            || self.info_mass != INFOMASS_OFF
            || self.wiki_mask != 0
            || self.count_decay95
            || self.sse_cascade_geometry != 0
            || self.sse_cascade_qbits != SSE_CASCADE_CANONICAL_QBITS
            || self.sse_cascade_stage_bits[0] != 0
            || self.sse_cascade_stage_bits[1] != 0
            || self.sse_cascade_stage_bits[2] != 0
            || !matches!(self.diet_profile, DietProfile::Full)
            || self.match_orders != 7
            || self.match_backward_cap != MATCH_BACKWARD_CAP
            || self.match_ways != MATCH_WAYS
            || self.sse_variant != 0
            || self.reanchor
            || self.cm2_confidence
            || self.subshadow != SUBSHADOW_OFF
            || self.confrows_ppmd
            || self.record
            || self.sparsematch
            || self.dmc
            || self.dmc_copy_gate
            || self.synskel_mode != SYNSKEL_OFF
            || self.balance_mask != BALANCE_OFF
            || self.utf8_mask != UTF8_OFF
            || self.u16res
            || self.xray2d_mask != XRAY2D_OFF
            || self.numcol_mask != NUMCOL_OFF
            || self.domainkey_mask != DOMAINKEY_OFF
            || self.osdbrow
            || self.osdbrow_mask != OSDBROW_CANONICAL_MASK
            || self.saospec_mask != SAOSPEC_OFF
            || self.zipstruct_mask != ZIPSTRUCT_OFF
            || self.numeric_lms
            || self.numeric_hand
            || self.linemodel
            || self.capstate
            || self.gapjoint
            || self.xword
            || self.xmlattr_mask != 0
            || self.typestream_mask != 0
    }
}

// paq8l logistic interpolation table.  Input logits are scaled by 256 and
// output probabilities by 4096.
const SQUASH_BASE: [i32; 33] = [
    1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348,
    3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094,
];

#[inline]
pub fn squash(d: i32) -> i32 {
    if d > 2047 {
        return 4095;
    }
    if d < -2047 {
        return 0;
    }
    let w = d & 127;
    let i = ((d >> 7) + 16) as usize;
    (SQUASH_BASE[i] * (128 - w) + SQUASH_BASE[i + 1] * w + 64) >> 7
}

fn make_stretch() -> [i16; 4096] {
    // Exactly the inversion loop in paq8l's Stretch constructor.
    let mut t = [0i16; 4096];
    let mut pi = 0usize;
    for x in -2047i32..=2047 {
        let i = squash(x) as usize;
        while pi <= i {
            t[pi] = x as i16;
            pi += 1;
        }
    }
    t[4095] = 2047;
    t
}

#[inline]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn train_delta(t: i32, err: i32) -> i32 {
    // paq8l NOASM train(): w[i]+((t[i]*err*2>>16)+1>>1).
    (((t * err * 2) >> 16) + 1) >> 1
}

#[cfg(test)]
pub(crate) fn train_delta_for_test(t: i32, err: i32) -> i32 {
    train_delta(t, err)
}

/// Integer fixed-point log2(x) for a 12-bit probability mass x in 1..=4095,
/// returned in q12 units.  This integer recurrence is part of the v6 format.
#[inline]
fn log2_q12_p12(x: u32) -> u32 {
    debug_assert!((1..4096).contains(&x));
    let k = 31 - x.leading_zeros();
    let mut z = ((x << 16) >> k) as u64;
    let mut frac = 0u32;
    for i in 1..=12u32 {
        z = (z * z) >> 16;
        if z >= (2u64 << 16) {
            z >>= 1;
            frac |= 1u32 << (12 - i);
        }
    }
    k * 4096 + frac
}

/// Ideal integer cost in q12 bits for coding `bit` with 12-bit P(bit=1)=`p1`.
#[inline]
fn bit_cost_q12(p1: i32, bit: u8) -> u32 {
    let p = p1.clamp(1, 4095) as u32;
    let correct = if bit == 1 { p } else { 4096 - p };
    12 * 4096 - log2_q12_p12(correct)
}

/// Generic small paq8l-style integer logistic mixer with runtime input and
/// context counts.  The arithmetic is exactly the paq8l/pipr pairwise integer
/// recurrence: identical pair accumulation order, identical squash table, and
/// identical input-driven training delta.  `rate` is the integer error
/// multiplier replacing the base mixer's hardwired 7.  This type backs the
/// crown2 multi-layer mixer experiment; the base layer-0 mixer remains the
/// original `PaqLogitMixer` so the mixer2l-disabled path is untouched.
pub struct BitMixer {
    weights: Vec<i16>,
    n_inputs: usize,
    n_contexts: usize,
    rate: i32,
    cxt: usize,
    pr: i32,
    active: bool,
}

impl BitMixer {
    pub fn new(n_inputs: usize, n_contexts: usize, initial_weight: i16, rate: i32) -> Self {
        assert!(n_inputs > 0 && n_contexts > 0);
        assert!(rate > 0 && rate < 64);
        Self {
            weights: vec![initial_weight; n_contexts * n_inputs],
            n_inputs,
            n_contexts,
            rate,
            cxt: 0,
            pr: 2048,
            active: false,
        }
    }

    /// Set one input's initial weight in every context.  Only meaningful
    /// before the first prediction, exactly like the base mixer's helper.
    pub fn set_initial_input_weight(&mut self, input: usize, weight: i16) {
        assert!(input < self.n_inputs);
        for cxt in 0..self.n_contexts {
            self.weights[cxt * self.n_inputs + input] = weight;
        }
    }

    pub fn predict(&mut self, inputs: &[i16], cxt: usize) -> i32 {
        assert_eq!(inputs.len(), self.n_inputs);
        assert!(cxt < self.n_contexts);
        let base = cxt * self.n_inputs;
        let sum = if self.n_inputs == MIXER_INPUTS {
            // The crown2 layer-0 companions have canonical-width rows.  LLVM
            // cannot prove that length through the
            // Vec-backed generic mixer and leaves the dot product scalar; the
            // NEON helper performs the same integer pair/shift accumulation
            // eight lanes at a time, with a scalar exact tail.
            crate::simd::dot_pairs_i16_q8(inputs, &self.weights[base..base + MIXER_INPUTS])
        } else {
            let mut sum = 0i32;
            let mut i = 0usize;
            while i < self.n_inputs {
                let t0 = inputs[i] as i32;
                let w0 = self.weights[base + i] as i32;
                let (t1, w1) = if i + 1 < self.n_inputs {
                    (inputs[i + 1] as i32, self.weights[base + i + 1] as i32)
                } else {
                    (0, 0)
                };
                sum += (t0 * w0 + t1 * w1) >> 8;
                i += 2;
            }
            sum
        };
        self.pr = squash(sum >> 8);
        self.cxt = cxt;
        self.active = true;
        self.pr
    }

    pub fn update(&mut self, y: u8, inputs: &[i16]) {
        assert!(self.active, "predict must precede update");
        assert!(y <= 1);
        assert_eq!(inputs.len(), self.n_inputs);
        let err = (((y as i32) << 12) - self.pr) * self.rate;
        let base = self.cxt * self.n_inputs;
        crate::simd::train_update_i16(&mut self.weights[base..base + self.n_inputs], inputs, err);
        self.active = false;
    }

    #[inline]
    pub fn prob(&self) -> i32 {
        self.pr
    }
}

/// Direct paq8l-style integer logistic mixer with weight vectors for bit
/// position rows plus dormant PPMD-confidence-conditioned rows.  Rows 0..7
/// are the canonical bit-position rows; rows 8..31 are used only by the
/// grand-v8 confidence-row extension and therefore cannot perturb legacy streams.
pub struct PaqLogitMixer {
    weights: [i16; MIXER_ROW_CONTEXTS * MIXER_INPUTS],
    /// Integer input-power state used only when the H2 preconditioner is enabled.
    /// Stretch inputs are bounded by 2047, so the exact EMA state is bounded by
    /// 2047^2 and is stored in u32 rather than the original reference u64.
    input_power: [u32; MIXER_ROW_CONTEXTS * MIXER_INPUTS],
    /// Cached reciprocal-square-root denominators for the raw-research
    /// reduced-frequency preconditioner.  Canonical stride-1 never reads it.
    precond_inv: [u32; MIXER_ROW_CONTEXTS * MIXER_INPUTS],
    /// Per-row visit counters for reduced-frequency denominator refresh.
    precond_ticks: [u8; MIXER_ROW_CONTEXTS],
    /// Per-row mask of lanes whose power is above the exact zero-input
    /// integer fixed-point range.  Scheduling metadata only, never an approximation.
    #[allow(dead_code)]
    input_power_live: [u64; MIXER_ROW_CONTEXTS * MIXER_MASK_WORDS],
    preconditioner: Option<PrecondParams>,
    precond_stride: u8,
    #[cfg(feature = "lane-stats")]
    lane_updates: u64,
    #[cfg(feature = "lane-stats")]
    lane_nonzero: [u64; MIXER_INPUTS],
    #[cfg(feature = "lane-stats")]
    lane_power_nonzero: [u64; MIXER_INPUTS],
    #[cfg(feature = "lane-stats")]
    lane_exp_bucket: [u64; 8],
    cxt: usize,
    pr: i32,
    active: bool,
}

impl PaqLogitMixer {
    pub fn new(initial_weight: i16) -> Self {
        Self {
            weights: [initial_weight; MIXER_ROW_CONTEXTS * MIXER_INPUTS],
            input_power: [0; MIXER_ROW_CONTEXTS * MIXER_INPUTS],
            precond_inv: [0; MIXER_ROW_CONTEXTS * MIXER_INPUTS],
            precond_ticks: [0; MIXER_ROW_CONTEXTS],
            input_power_live: [0; MIXER_ROW_CONTEXTS * MIXER_MASK_WORDS],
            preconditioner: None,
            precond_stride: 1,
            #[cfg(feature = "lane-stats")]
            lane_updates: 0,
            #[cfg(feature = "lane-stats")]
            lane_nonzero: [0; MIXER_INPUTS],
            #[cfg(feature = "lane-stats")]
            lane_power_nonzero: [0; MIXER_INPUTS],
            #[cfg(feature = "lane-stats")]
            lane_exp_bucket: [0; 8],
            cxt: 0,
            pr: 2048,
            active: false,
        }
    }

    /// Set one expert input's initial weight in every mixer row, including
    /// dormant confidence rows.  This is only meaningful before the first
    /// prediction.  New optional experts use zero initial weights: a zero
    /// weight contributes nothing, yet paq's input-driven update can still
    /// grow it when the expert supplies non-neutral evidence.  Legacy disabled
    /// slots supply an exactly zero input, so their initial weight is
    /// bit-invisible.
    pub fn set_initial_input_weight(&mut self, input: usize, weight: i16) {
        assert!(input < MIXER_INPUTS);
        for row in 0..MIXER_ROW_CONTEXTS {
            self.weights[row * MIXER_INPUTS + input] = weight;
        }
    }

    /// Enable the canonical H2 RMSProp preconditioner.  Constants are part of
    /// the v5 model definition: beta=0.999 (32735/32768), reference input
    /// magnitude 256 in Q8, epsilon amplitude 128 in Q8 as a variance floor,
    /// and the fixed-point reciprocal-square-root LUT in precond.rs.
    pub fn enable_canonical_preconditioner(&mut self) {
        self.enable_canonical_preconditioner_with_stride(1);
    }

    /// Experimental denominator-refresh operating point.  Stride 1 is the exact
    /// canonical rule.  Strides 2/4/8 refresh each row's power state and inverse
    /// denominator only every Nth training visit to that row; they are raw
    /// research modes and are deliberately not canonical container features here.
    pub fn enable_canonical_preconditioner_with_stride(&mut self, stride: u8) {
        assert!(
            !self.active,
            "preconditioner must be configured before coding"
        );
        assert!(matches!(stride, 1 | 2 | 4 | 8));
        let params = PrecondParams {
            rule: PrecondRule::RmsProp {
                beta_q15: BETA_0_999_Q15,
            },
            ref_input_q8: 256,
            eps_input_q8: 128,
            denominator_mode: DenominatorMode::RsqrtLutVarianceFloor,
        };
        self.preconditioner = Some(params);
        self.precond_stride = stride;
        let inv0 = inverse_denominator_for_params(&params, 0);
        self.precond_inv.fill(inv0);
        self.precond_ticks.fill(0);
    }

    pub fn predict(&mut self, inputs: &[i16; MIXER_INPUTS], cxt: usize) -> i32 {
        assert!(cxt < MIXER_ROW_CONTEXTS);
        let base = cxt * MIXER_INPUTS;
        let sum = crate::simd::dot_pairs_i16_q8(inputs, &self.weights[base..base + MIXER_INPUTS]);
        self.pr = squash(sum >> 8);
        self.cxt = cxt;
        self.active = true;
        self.pr
    }

    #[allow(unused_variables)]
    pub fn update(&mut self, y: u8, inputs: &[i16; MIXER_INPUTS]) {
        assert!(self.active, "predict must precede update");
        assert!(y <= 1);
        let err = (((y as i32) << 12) - self.pr) * 7;
        assert!((-32768..32768).contains(&err));
        let base = self.cxt * MIXER_INPUTS;
        #[cfg(feature = "lane-stats")]
        {
            self.lane_updates += 1;
        }
        if self.preconditioner.is_none() {
            crate::simd::train_update_i16(
                &mut self.weights[base..base + MIXER_INPUTS],
                inputs,
                err,
            );
        } else {
            let params = self.preconditioner.expect("preconditioner branch");
            let reduced = self.precond_stride != 1;
            let refresh = if reduced {
                let tick = self.precond_ticks[self.cxt];
                self.precond_ticks[self.cxt] = tick.wrapping_add(1);
                tick % self.precond_stride == 0
            } else {
                true
            };
            #[cfg(target_arch = "aarch64")]
            {
                if self.precond_stride == 1 {
                    crate::simd::train_update_precond_canonical_i16_u32(
                        &mut self.weights[base..base + MIXER_INPUTS],
                        &mut self.input_power[base..base + MIXER_INPUTS],
                        inputs,
                        err,
                    );
                } else {
                    crate::simd::train_update_precond_stride_i16_u32(
                        &mut self.weights[base..base + MIXER_INPUTS],
                        &mut self.input_power[base..base + MIXER_INPUTS],
                        &mut self.precond_inv[base..base + MIXER_INPUTS],
                        inputs,
                        err,
                        refresh,
                    );
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                // Exact zero-input skipping.  train_delta(0,err) is exactly zero and
                // clamping an already in-range i16 cannot change it.  A zero input can
                // only advance RMSProp power decay; below the proven integer fixed
                // point even that is the identity.  Build a nonzero-input mask, then
                // visit only nonzero inputs or lanes whose power is still decaying.
                let mut nonzero = [0u64; MIXER_MASK_WORDS];
                for i in 0..MIXER_INPUTS {
                    if inputs[i] != 0 {
                        nonzero[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                let mask_base = self.cxt * MIXER_MASK_WORDS;
                for word in 0..MIXER_MASK_WORDS {
                    let mask_index = mask_base + word;
                    let mut active = nonzero[word] | self.input_power_live[mask_index];
                    while active != 0 {
                        let lane_in_word = active.trailing_zeros() as usize;
                        let lane_bit = 1u64 << lane_in_word;
                        active &= active - 1;
                        let i = word * 64 + lane_in_word;
                        let index = base + i;
                        let input = inputs[i] as i32;
                        if input != 0 {
                            let inv = if refresh {
                                update_power_state(&params, &mut self.input_power[index], input);
                                let inv = inverse_denominator_for_params(
                                    &params,
                                    self.input_power[index],
                                );
                                if reduced {
                                    self.precond_inv[index] = inv;
                                }
                                inv
                            } else {
                                self.precond_inv[index]
                            };
                            if refresh {
                                if !zero_input_power_is_fixed(&params, self.input_power[index]) {
                                    self.input_power_live[mask_index] |= lane_bit;
                                } else {
                                    self.input_power_live[mask_index] &= !lane_bit;
                                }
                            }
                            let effective_input =
                                normalized_input_with_inv(&params, input, inv as i64);
                            if effective_input != 0 {
                                let wt =
                                    self.weights[index] as i32 + train_delta(effective_input, err);
                                self.weights[index] = wt.clamp(-32768, 32767) as i16;
                            }
                        } else if refresh {
                            // This lane is active only because its power is above the
                            // zero-input fixed-point range.  Advance the exact decay;
                            // no reciprocal denominator or weight update is needed.
                            update_power_state(&params, &mut self.input_power[index], 0);
                            if reduced {
                                self.precond_inv[index] = inverse_denominator_for_params(
                                    &params,
                                    self.input_power[index],
                                );
                            }
                            if !zero_input_power_is_fixed(&params, self.input_power[index]) {
                                self.input_power_live[mask_index] |= lane_bit;
                            } else {
                                self.input_power_live[mask_index] &= !lane_bit;
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "lane-stats")]
            for i in 0..MIXER_INPUTS {
                let index = base + i;
                let input = inputs[i] as i32;
                if input != 0 {
                    self.lane_nonzero[i] += 1;
                    let v = self.input_power[index] + 128 * 128;
                    if v != 0 {
                        let floor_log2 = 31 - v.leading_zeros();
                        let bucket = ((floor_log2.saturating_sub(14)) / 2).min(7) as usize;
                        self.lane_exp_bucket[bucket] += 1;
                    }
                }
                if self.input_power[index] != 0 {
                    self.lane_power_nonzero[i] += 1;
                }
            }
        }
        self.active = false;
    }

    /// Most recent raw mixer probability on the 12-bit scale.  This is the
    /// pre-SSE probability and is part of the replayed causal state.
    #[inline]
    pub fn prob(&self) -> i32 {
        self.pr
    }

    #[cfg(test)]
    pub fn weights(&self) -> &[i16] {
        &self.weights
    }
}

#[cfg(feature = "lane-stats")]
impl Drop for PaqLogitMixer {
    fn drop(&mut self) {
        let nonzero: u64 = self.lane_nonzero.iter().sum();
        let power_nonzero: u64 = self.lane_power_nonzero.iter().sum();
        eprintln!(
            "LANESTATS updates={} lane_visits={} nonzero={} ({:.2}%) power_nonzero={} ({:.2}%) exp_buckets={:?}",
            self.lane_updates,
            self.lane_updates * MIXER_INPUTS as u64,
            nonzero,
            100.0 * nonzero as f64 / (self.lane_updates.max(1) * MIXER_INPUTS as u64) as f64,
            power_nonzero,
            100.0 * power_nonzero as f64 / (self.lane_updates.max(1) * MIXER_INPUTS as u64) as f64,
            self.lane_exp_bucket,
        );
        eprintln!("LANESTATS nonzero_by_lane={:?}", self.lane_nonzero);
    }
}

/// Count-dependent secondary bit-probability estimator in the style of the
/// paq8/cmix StateMap32 APM.  Each context row contains `nodes` interpolation
/// centers in integer stretched-probability space.  The high 22 bits of each
/// packed u32 are the probability state and the low 10 bits are a capped count;
/// the count automatically reduces the learning rate as evidence accumulates.
///
/// All arithmetic here is deterministic integer arithmetic.  The only causal
/// inputs are the pre-calibration mixer probability and the bit-tree node
/// (bit position plus prior MSB prefix); the revealed bit is applied after the
/// coding decision, so decoder replay is exact.
const fn make_apm_dt() -> [u32; 1024] {
    let mut out = [0u32; 1024];
    let mut i = 0usize;
    while i < 1024 {
        out[i] = 16384u32 / (i as u32 + i as u32 + 3);
        i += 1;
    }
    out
}

static APM_DT: [u32; 1024] = make_apm_dt();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ApmGridKind {
    UniformCenters,
    /// Endpoint-inclusive paq-style interpolation grid with `2^qbits`
    /// intervals and `2^qbits + 1` centers.  At qbits=5 this is exactly the
    /// historical 33-center grid.
    PaqQuant(u8),
}

struct BitApm {
    table: Vec<u32>,
    nodes: usize,
    grid: ApmGridKind,
    limit: u32,
    last: usize,
    active: bool,
}

impl BitApm {
    fn new(contexts: usize, nodes: usize, limit: u32) -> Self {
        Self::with_grid(contexts, nodes, ApmGridKind::UniformCenters, limit)
    }

    fn with_grid(contexts: usize, nodes: usize, grid: ApmGridKind, limit: u32) -> Self {
        assert!(contexts > 0 && nodes >= 4 && nodes <= 128);
        assert!(limit > 0 && limit < 1024);
        if let ApmGridKind::PaqQuant(qbits) = grid {
            assert!((2..=6).contains(&qbits));
            assert_eq!(nodes, (1usize << qbits) + 1);
        }
        let mut table = vec![0u32; contexts * nodes];
        for c in 0..contexts {
            for j in 0..nodes {
                let x = match grid {
                    ApmGridKind::UniformCenters => {
                        (((j * 2 + 1) * 4096) / (2 * nodes)) as i32 - 2048
                    }
                    ApmGridKind::PaqQuant(qbits) => -2048 + (4096i32 >> qbits) * j as i32,
                };
                table[c * nodes + j] = ((squash(x) as u32) << 20) + 6;
            }
        }
        Self {
            table,
            nodes,
            grid,
            limit,
            last: 0,
            active: false,
        }
    }

    /// Predict using an already stretched 12-bit probability.  `x` is in the
    /// same integer logit units as paq's stretch table (-2048..2047).
    #[inline]
    fn predict(&mut self, x: i32, cxt: usize) -> i32 {
        let scaled = match self.grid {
            ApmGridKind::UniformCenters => (x + 2048) * (self.nodes as i32 - 1),
            ApmGridKind::PaqQuant(qbits) => (x + 2048) * (1i32 << qbits),
        };
        let wt = (scaled & 4095) as u32;
        let slot = ((scaled >> 12) as usize).min(self.nodes - 2);
        debug_assert!(slot + 1 < self.nodes);
        let base = cxt * self.nodes + slot;
        let a = (self.table[base] >> 13) as u64;
        let b = (self.table[base + 1] >> 13) as u64;
        let out = ((a * (4096 - wt) as u64 + b * wt as u64) >> 19) as i32;
        // cmix updates only the nearest of the two interpolated centers.
        self.last = base + ((wt >> 11) as usize);
        self.active = true;
        out
    }

    #[inline]
    fn update(&mut self, y: u8) {
        if !self.active {
            return;
        }
        let idx = self.last;
        let mut p0 = self.table[idx];
        let n = p0 & 1023;
        let pr = p0 >> 10;
        if n < self.limit {
            p0 = p0.wrapping_add(1);
        } else {
            p0 = (p0 & 0xfffffc00) | self.limit;
        }
        let target = (y as u32) << 22;
        // dt[n] = 16384/(2n+3).  In this packed representation that makes the
        // effective probability update asymptotically proportional to
        // 1/(n+1.5), while retaining a small nonzero adaptation rate at the cap.
        let dt = APM_DT[n as usize];
        let diff = (target.wrapping_sub(pr) as i32) >> 3;
        let delta = (diff as u32).wrapping_mul(dt);
        p0 = p0.wrapping_add(delta & 0xfffffc00);
        self.table[idx] = p0;
        self.active = false;
    }
}

#[inline]
fn paq_hash2(a: u8, b: u8) -> u32 {
    let (a, b) = (a as u32, b as u32);
    let h = a
        .wrapping_mul(200002979)
        .wrapping_add(b.wrapping_mul(30005491))
        .wrapping_add(0xffff_ffffu32.wrapping_mul(50004239))
        .wrapping_add(0xffff_ffffu32.wrapping_mul(70004807))
        .wrapping_add(0xffff_ffffu32.wrapping_mul(110002499));
    h ^ (h >> 9)
        ^ (a >> 2)
        ^ (b >> 3)
        ^ (0xffff_ffffu32 >> 4)
        ^ (0xffff_ffffu32 >> 5)
        ^ (0xffff_ffffu32 >> 6)
}

#[inline]
fn paq_hash3(a: u8, b: u8, c: u8) -> u32 {
    let (a, b, c) = (a as u32, b as u32, c as u32);
    let h = a
        .wrapping_mul(200002979)
        .wrapping_add(b.wrapping_mul(30005491))
        .wrapping_add(c.wrapping_mul(50004239))
        .wrapping_add(0xffff_ffffu32.wrapping_mul(70004807))
        .wrapping_add(0xffff_ffffu32.wrapping_mul(110002499));
    h ^ (h >> 9) ^ (a >> 2) ^ (b >> 3) ^ (c >> 4) ^ (0xffff_ffffu32 >> 5) ^ (0xffff_ffffu32 >> 6)
}

/// Multi-resolution bit-tree SSE/APM postprocessor.  Coarse and fine
/// confidence quantizations adapt independently and are averaged in linear
/// probability space.  Using several resolutions reduces stochastic adaptation
/// noise while retaining the long-memory count cap that is valuable at 10 MiB.
struct BitSse {
    apms: Vec<BitApm>,
    weights: Vec<i32>,
    weight_sum: i32,
    input_parts16: i32,
    cascade_apms: Vec<BitApm>,
    cascade_bits: Vec<u8>,
}

impl BitSse {
    /// Construct the canonical or a lighter speed-tier calibrator.
    ///
    /// Variant 0 is the canonical p21 configuration: 18/20/24 logit-bin APMs,
    /// count cap 1023, weights 1/2/1, and a 1/16 safety blend of the direct
    /// mixer probability.  Variants 1 and 2 retain the same count dynamics and
    /// safety blend but use fewer resolution lanes.  Variant 3 is the single
    /// 20-bin lane without the direct-input safety blend.
    fn with_variant(
        variant: u8,
        cascade_geometry: u8,
        cascade_qbits: u8,
        cascade_stage_bits: [u8; 3],
    ) -> Self {
        let (config, input_parts16): (&[(usize, u32, i32)], i32) = match variant {
            0 => (&[(18, 1023, 1), (20, 1023, 2), (24, 1023, 1)], 1),
            1 => (&[(20, 1023, 1)], 1),
            2 => (&[(18, 1023, 1), (20, 1023, 1)], 1),
            3 => (&[(20, 1023, 1)], 0),
            _ => panic!("unsupported SSE variant"),
        };
        let apms: Vec<BitApm> = config
            .iter()
            .map(|&(nodes, limit, _)| BitApm::new(256, nodes, limit))
            .collect();
        let weights: Vec<i32> = config.iter().map(|&(_, _, weight)| weight).collect();
        let weight_sum = weights.iter().sum();
        let (preset_stages, preset_bits) = match cascade_geometry {
            0 => (0, 0),
            1 => (3, 16),
            2 => (3, 15),
            3 => (2, 16),
            4 => (2, 15),
            5 => (3, 14),
            _ => panic!("unsupported SSE cascade geometry"),
        };
        assert!((2..=6).contains(&cascade_qbits));
        let mut widths = Vec::new();
        if preset_stages != 0 {
            if cascade_stage_bits == SSE_CASCADE_PRESET_STAGE_BITS {
                widths.resize(preset_stages, preset_bits);
            } else {
                for (i, &bits) in cascade_stage_bits.iter().enumerate() {
                    if bits == 0 {
                        assert!(
                            cascade_stage_bits[i..].iter().all(|&rest| rest == 0),
                            "custom SSE cascade stage widths must be contiguous from stage 1"
                        );
                        break;
                    }
                    assert!(
                        (6..=16).contains(&bits),
                        "custom SSE cascade stage widths must be in 6..=16 bits"
                    );
                    widths.push(bits);
                }
                assert!(
                    !widths.is_empty(),
                    "custom SSE cascade stages require a nonzero first width"
                );
            }
        }
        let nodes = (1usize << cascade_qbits) + 1;
        let cascade_apms = widths
            .iter()
            .map(|&bits| {
                BitApm::with_grid(
                    1usize << bits,
                    nodes,
                    ApmGridKind::PaqQuant(cascade_qbits),
                    1023,
                )
            })
            .collect();
        Self {
            apms,
            weights,
            weight_sum,
            input_parts16,
            cascade_apms,
            cascade_bits: widths,
        }
    }

    #[inline]
    fn predict(
        &mut self,
        pr: i32,
        node: usize,
        prev_byte: u8,
        prev2_byte: u8,
        prev3_byte: u8,
        stretch: &[i16; 4096],
    ) -> i32 {
        // The arithmetic coder ultimately uses 1..4094.  Clamping before the
        // APM makes the offline/probed and online bitstreams identical and
        // avoids spending adaptation budget on the two uncodable endpoints.
        let pin = pr.clamp(1, 4094);
        let x = stretch[pin as usize] as i32;
        let mut acc = 0i32;
        for (apm, &weight) in self.apms.iter_mut().zip(self.weights.iter()) {
            acc += apm.predict(x, node) * weight;
        }
        let pavg = (acc + (self.weight_sum >> 1)) / self.weight_sum;
        let mut pcur = (pavg * (16 - self.input_parts16) + pin * self.input_parts16 + 8) / 16;
        if !self.cascade_apms.is_empty() {
            let xcur = stretch[(pcur.clamp(1, 4094)) as usize] as i32;
            let mask1 = (1u32 << self.cascade_bits[0]) - 1;
            let c1 = ((node as u32) | ((prev_byte as u32) << 8)) & mask1;
            let p1 = self.cascade_apms[0].predict(xcur, c1 as usize);
            pcur = if self.cascade_apms.len() == 1 {
                p1
            } else {
                let mask2 = (1u32 << self.cascade_bits[1]) - 1;
                let c2 = ((node as u32) ^ paq_hash2(prev_byte, prev2_byte)) & mask2;
                let p2 = self.cascade_apms[1].predict(xcur, c2 as usize);
                if self.cascade_apms.len() == 2 {
                    (p1 + 2 * p2 + 1) / 3
                } else {
                    let mask3 = (1u32 << self.cascade_bits[2]) - 1;
                    let c3 = ((node as u32) ^ paq_hash3(prev_byte, prev2_byte, prev3_byte)) & mask3;
                    let p3 = self.cascade_apms[2].predict(xcur, c3 as usize);
                    (p1 + 2 * p2 + p3 + 2) / 4
                }
            };
        }
        pcur
    }

    #[inline]
    fn update(&mut self, y: u8) {
        for apm in self.apms.iter_mut() {
            apm.update(y);
        }
        for apm in self.cascade_apms.iter_mut() {
            apm.update(y);
        }
    }

    fn memory_bytes(&self) -> usize {
        self.apms.iter().map(|a| a.table.len() * 4).sum::<usize>()
            + self
                .cascade_apms
                .iter()
                .map(|a| a.table.len() * 4)
                .sum::<usize>()
    }
}

#[inline]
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

/// Quantized sparse32qs continuation evidence in a byte interval.
/// Iteration order is the table's deterministic inline-then-overflow insertion
/// order; the summed values are exact powers of two in fp64.
fn sparse32qs_count_range(table: &SparseCountTable, slot: isize, lo: usize, hi: usize) -> f64 {
    if slot < 0 {
        return 0.0;
    }
    let slot = slot as usize;
    let mut sum = 0.0f64;
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        let b = b as usize;
        if b >= lo && b < hi {
            sum += pow2_count_weight(c as u32);
        }
    }
    table.for_each_overflow(slot, |b, c| {
        let bu = b as usize;
        if bu >= lo && bu < hi {
            sum += pow2_count_weight(c);
        }
    });
    sum
}

/// Continuation masses for the eight high-child intervals on the path to one
/// already-known plaintext byte.  The encoder may use the byte it is about to
/// reveal as a scheduling hint: these are exactly the same interval masses
/// that the causal bit loop asks for, gathered in one pass instead of eight.
#[derive(Clone, Copy)]
struct SparsePathCounts {
    full: u32,
    high: [u32; 8],
}

impl SparsePathCounts {
    const fn zero() -> Self {
        Self {
            full: 0,
            high: [0; 8],
        }
    }
}

#[derive(Clone, Copy)]
struct Sparse32QSPathCounts {
    full: f64,
    high: [f64; 8],
}

impl Sparse32QSPathCounts {
    const fn zero() -> Self {
        Self {
            full: 0.0,
            high: [0.0; 8],
        }
    }
}

/// Compressed target-independent dyadic interval-count cache.
///
/// Index zero is the root interval `[0,256)`.  For a bit node whose already
/// revealed prefix has length `j` and value `partial`, index `(1<<j)|partial`
/// is the count in that node's high child.  Only 255 such high-child nodes
/// exist below the root, so the complete decoder-safe cache fits in 256 lanes.
/// The bit loop never queries low children directly: after a zero bit their
/// parent masses are formed by the existing fp64 subtraction recurrence.
type DyadicU32Cache = [u32; 256];
type DyadicU64Cache = [u64; 256];

const DYC_TABLE3: u16 = 1 << 0;
const DYC_TABLE4: u16 = 1 << 1;
const DYC_TABLE8: u16 = 1 << 2;
const DYC_TABLE16: u16 = 1 << 3;
const DYC_Q32: u16 = 1 << 4;
const DYC_TEXT_CUR: u16 = 1 << 5;
const DYC_TEXT_PREV: u16 = 1 << 6;
const DYC_TEXT_BIGRAM: u16 = 1 << 7;
const DYC_TEXT_CURPREV: u16 = 1 << 8;
const DYC_TEXT_NEST: u16 = 1 << 9;
const DYC_TEXT_TAG: u16 = 1 << 10;

const fn make_dyadic_index_tables() -> ([[u8; 8]; 256], [u8; 256]) {
    let mut indices = [[0u8; 8]; 256];
    let mut lengths = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut prefix = 0usize;
        let mut n = 0usize;
        let mut j = 0usize;
        while j < 8 {
            let bit = (b >> (7 - j)) & 1;
            if bit != 0 {
                indices[b][n] = ((1usize << j) | prefix) as u8;
                n += 1;
            }
            prefix = (prefix << 1) | bit;
            j += 1;
        }
        lengths[b] = n as u8;
        b += 1;
    }
    (indices, lengths)
}

const DYADIC_INDEX_TABLES: ([[u8; 8]; 256], [u8; 256]) = make_dyadic_index_tables();
const DYADIC_INDICES: [[u8; 8]; 256] = DYADIC_INDEX_TABLES.0;
const DYADIC_INDEX_LEN: [u8; 256] = DYADIC_INDEX_TABLES.1;

#[inline]
fn dyadic_add_u32(cache: &mut DyadicU32Cache, byte: u8, count: u32) {
    cache[0] = cache[0].wrapping_add(count);
    let b = byte as usize;
    for k in 0..DYADIC_INDEX_LEN[b] as usize {
        let idx = DYADIC_INDICES[b][k] as usize;
        cache[idx] = cache[idx].wrapping_add(count);
    }
}

#[inline]
fn dyadic_add_u64(cache: &mut DyadicU64Cache, byte: u8, count: u64) {
    cache[0] = cache[0].wrapping_add(count);
    let b = byte as usize;
    for k in 0..DYADIC_INDEX_LEN[b] as usize {
        let idx = DYADIC_INDICES[b][k] as usize;
        cache[idx] = cache[idx].wrapping_add(count);
    }
}

/// Scan one sparse continuation row once and distribute every entry into the
/// dyadic high-child nodes containing its byte.  All arithmetic is integer, so
/// this regrouping is exactly the same sum as the per-query inline/overflow
/// scans; insertion order cannot affect the result.
fn build_sparse_dyadic_u32(
    cache: &mut DyadicU32Cache,
    table: &SparseCountTable,
    slot: isize,
) -> bool {
    if slot < 0 {
        return false;
    }
    cache.fill(0);
    let slot = slot as usize;
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        dyadic_add_u32(cache, b, c as u32);
    }
    table.for_each_overflow(slot, |b, c| {
        dyadic_add_u32(cache, b, c);
    });
    true
}

#[inline]
fn pow2_count_weight_u64(count: u32) -> u64 {
    if count == 0 {
        0
    } else {
        1u64 << (31 - count.leading_zeros())
    }
}

/// sparse32qs uses the largest-power-of-two count weight rather than the raw
/// count.  Byte continuations are unique, so a row has at most 256 entries.
/// Each weight is at most 2^31 and the exact integer sum is therefore below
/// 2^39, safely exact both in u64 and when converted once to f64.  The old
/// scalar f64 accumulation was exact for the same reason (all addends are
/// powers of two spanning fewer than 53 significand bits), making the integer
/// regrouping bit-identical rather than merely associative-in-theory.
fn build_sparse32qs_dyadic(
    cache: &mut DyadicU64Cache,
    table: &SparseCountTable,
    slot: isize,
) -> bool {
    if slot < 0 {
        return false;
    }
    cache.fill(0);
    let slot = slot as usize;
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        dyadic_add_u64(cache, b, pow2_count_weight_u64(c as u32));
    }
    table.for_each_overflow(slot, |b, c| {
        dyadic_add_u64(cache, b, pow2_count_weight_u64(c));
    });
    true
}

#[inline]
fn dyadic_index(lo: usize, hi: usize, bitpos: usize, partial_byte: u8) -> usize {
    if lo == 0 && hi == 256 {
        0
    } else {
        debug_assert_eq!(hi - lo, 256usize >> (bitpos + 1));
        (1usize << bitpos) | partial_byte as usize
    }
}

#[inline]
fn path_update_u8(high: &mut [u32; 8], byte: u8, target: u8, count: u32) {
    // At depth j the query interval is the high child under the first j bits
    // of target.  A continuation byte shares those j prefix bits exactly when
    // j <= lcp(byte,target).  It contributes only when its own jth bit is one.
    let lcp = (byte ^ target).leading_zeros() as usize;
    let last = lcp.min(7);
    for j in 0..=last {
        if (byte >> (7 - j)) & 1 != 0 {
            high[j] = high[j].wrapping_add(count);
        }
    }
}

fn sparse_count_path(table: &SparseCountTable, slot: isize, target: u8) -> SparsePathCounts {
    if slot < 0 {
        return SparsePathCounts::zero();
    }
    let slot = slot as usize;
    let mut out = SparsePathCounts::zero();
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        let count = c as u32;
        out.full = out.full.wrapping_add(count);
        path_update_u8(&mut out.high, b, target, count);
    }
    table.for_each_overflow(slot, |b, count| {
        out.full = out.full.wrapping_add(count);
        path_update_u8(&mut out.high, b, target, count);
    });
    out
}

fn sparse32qs_count_path(
    table: &SparseCountTable,
    slot: isize,
    target: u8,
) -> Sparse32QSPathCounts {
    if slot < 0 {
        return Sparse32QSPathCounts::zero();
    }
    let slot = slot as usize;
    let mut out = Sparse32QSPathCounts::zero();
    for r in 0..table.nentry(slot) {
        let (b, c) = table.inline_entry(slot, r);
        let weight = pow2_count_weight(c as u32);
        out.full += weight;
        // Quantized evidence weights are powers of two and there are at most
        // 256 distinct byte entries.  Their sum is exact in f64, so gathering
        // by path depth cannot change any rounded result.
        let lcp = (b ^ target).leading_zeros() as usize;
        let last = lcp.min(7);
        for j in 0..=last {
            if (b >> (7 - j)) & 1 != 0 {
                out.high[j] += weight;
            }
        }
    }
    table.for_each_overflow(slot, |b, count| {
        let weight = pow2_count_weight(count);
        out.full += weight;
        let lcp = (b ^ target).leading_zeros() as usize;
        let last = lcp.min(7);
        for j in 0..=last {
            if (b >> (7 - j)) & 1 != 0 {
                out.high[j] += weight;
            }
        }
    });
    out
}

#[derive(Clone, Copy)]
enum PathRange {
    Full,
    HighChild(usize),
}

#[inline]
fn exact_mass(expert: &ExactMatchExpert, backoff_mass: f64, lo: usize, hi: usize) -> f64 {
    let mut p = expert.base_coeff * backoff_mass;
    let pred = expert.pred_byte;
    if pred >= 0 {
        let pu = pred as usize;
        if pu >= lo && pu < hi {
            p += expert.spike_mass;
        }
    }
    p
}

// ---------------------------------------------------------------------------
// Experimental binary-domain experts
// ---------------------------------------------------------------------------

/// Saturating bit-node counts conditioned on absolute position alignment.
///
/// The context is `(pos mod 2^shift, previous byte, bit-tree node)`, where the
/// bit-tree node implicitly contains both bitpos and the already revealed
/// prefix bits of the current byte.  Position zero uses a synthetic previous
/// byte state 256 so it cannot alias byte 0x00.  Counts saturate at 31 with a
/// deterministic both-sides halving rescale.  This is a bit-tree analogue of
/// the alignment-conditioned literal contexts used by LZMA-family coders, but
/// it is fully causal and is mixed only as evidence, never as a parse decision.
///
/// The p33-diet2 variant saturates at 15 instead and packs the two counts as
/// nibbles of one byte.  Measured in the full composition the faster saturation
/// slightly *improves* the ratio — the same bounded-memory effect as p9 —
/// while the packing halves table memory.  Both arithmetic and layout are part
/// of the format, so the variants are distinct types selected by feature bit.
enum PosCountStore {
    // Legacy grand-v2: parallel u8 lanes, count saturation at 31.
    Lanes { n0: Vec<u8>, n1: Vec<u8> },
    // p33-diet2: one byte per bit context; low nibble n0, high nibble n1,
    // count saturation at 15 so each count exactly fits its nibble.
    Packed(Vec<u8>),
    // v6 count-decay representation: Q8 fixed-point counts in u16 lanes.
    // One bit observation is 256 units; exact 19/20 rounding is part of format.
    Scaled { n0: Vec<u16>, n1: Vec<u16> },
}

/// Exact `(ones + 0.5) / (zeros + ones + 1)` posterior for the compact
/// count31/count15 stores.  Both counts are bounded by construction, so the
/// correctly rounded fp64 quotient is a finite-domain constant rather than an
/// approximation.  Zero-total entries are unreachable because callers preserve
/// the old `None` sleep state; they contain the formula's neutral value.
const fn build_count31_bit_p1() -> [[f64; 32]; 32] {
    let mut out = [[0.0f64; 32]; 32];
    let mut z = 0usize;
    while z < 32 {
        let mut o = 0usize;
        while o < 32 {
            out[z][o] = (o as f64 + 0.5) / (z as f64 + o as f64 + 1.0);
            o += 1;
        }
        z += 1;
    }
    out
}
static COUNT31_BIT_P1: [[f64; 32]; 32] = build_count31_bit_p1();

struct PositionBitExpert {
    shift: u32,
    use_prev: bool,
    prev_states: usize,
    counts: PosCountStore,
}

impl PositionBitExpert {
    const TREE_NODES: usize = 255;
    const COUNT_MAX: u8 = 31;
    const COUNT_MAX_DIET2: u8 = 15;

    fn with_prev(shift: u32, use_prev: bool) -> Self {
        Self::with_prev_diet(shift, use_prev, false, false)
    }

    fn diet2(shift: u32, use_prev: bool) -> Self {
        Self::with_prev_diet(shift, use_prev, true, false)
    }

    fn decay95(shift: u32, use_prev: bool) -> Self {
        Self::with_prev_diet(shift, use_prev, true, true)
    }

    fn with_prev_diet(shift: u32, use_prev: bool, diet2: bool, decay95: bool) -> Self {
        assert!(matches!(shift, 2 | 4));
        let phases = 1usize << shift;
        let prev_states = if use_prev { 257 } else { 1 };
        let len = phases * prev_states * Self::TREE_NODES;
        let counts = if decay95 {
            PosCountStore::Scaled {
                n0: vec![0; len],
                n1: vec![0; len],
            }
        } else if diet2 {
            PosCountStore::Packed(vec![0; len])
        } else {
            PosCountStore::Lanes {
                n0: vec![0; len],
                n1: vec![0; len],
            }
        };
        Self {
            shift,
            use_prev,
            prev_states,
            counts,
        }
    }

    #[inline]
    fn index(&self, pos: usize, prev_byte: u8, bitpos: usize, partial: u8) -> usize {
        debug_assert!(bitpos < 8);
        debug_assert_eq!(partial >> bitpos, 0);
        let phase = pos & ((1usize << self.shift) - 1);
        let prev = if self.use_prev {
            if pos == 0 {
                256usize
            } else {
                prev_byte as usize
            }
        } else {
            0
        };
        let node = ((1usize << bitpos) - 1) + partial as usize;
        (phase * self.prev_states + prev) * Self::TREE_NODES + node
    }

    #[inline]
    fn counts_at(&self, idx: usize) -> (u32, u32) {
        match &self.counts {
            PosCountStore::Lanes { n0, n1 } => (n0[idx] as u32, n1[idx] as u32),
            PosCountStore::Packed(v) => {
                let x = v[idx] as u32;
                (x & 15, x >> 4)
            }
            PosCountStore::Scaled { n0, n1 } => (n0[idx] as u32, n1[idx] as u32),
        }
    }

    /// Return the expert's conditional P(next bit=1), or None when this exact
    /// bit context has never been observed.  None means a sleeping exactly-zero
    /// mixer input; the mass bookkeeping still uses the neutral probability
    /// one half so later, more specific nodes can wake up coherently.
    #[inline]
    fn bit_p1(&self, pos: usize, prev_byte: u8, bitpos: usize, partial: u8) -> Option<f64> {
        let idx = self.index(pos, prev_byte, bitpos, partial);
        if let PosCountStore::Scaled { n0, n1 } = &self.counts {
            let z = n0[idx] as u32;
            let o = n1[idx] as u32;
            if z + o == 0 {
                None
            } else {
                Some((o as f64 + 128.0) / (z as f64 + o as f64 + 256.0))
            }
        } else {
            let (z, o) = self.counts_at(idx);
            if z + o == 0 {
                None
            } else {
                debug_assert!(z < 32 && o < 32);
                Some(COUNT31_BIT_P1[z as usize][o as usize])
            }
        }
    }

    #[inline]
    fn observe(&mut self, pos: usize, prev_byte: u8, bitpos: usize, partial: u8, bit: u8) {
        let idx = self.index(pos, prev_byte, bitpos, partial);
        match &mut self.counts {
            PosCountStore::Lanes { n0, n1 } => {
                if n0[idx] == Self::COUNT_MAX || n1[idx] == Self::COUNT_MAX {
                    n0[idx] >>= 1;
                    n1[idx] >>= 1;
                }
                if bit == 1 {
                    n1[idx] = n1[idx].wrapping_add(1);
                } else {
                    n0[idx] = n0[idx].wrapping_add(1);
                }
            }
            PosCountStore::Packed(v) => {
                let x = v[idx];
                let mut z = (x & 15) as u8;
                let mut o = (x >> 4) as u8;
                if z == Self::COUNT_MAX_DIET2 || o == Self::COUNT_MAX_DIET2 {
                    z >>= 1;
                    o >>= 1;
                }
                if bit == 1 {
                    o = o.wrapping_add(1);
                } else {
                    z = z.wrapping_add(1);
                }
                v[idx] = (o << 4) | z;
            }
            PosCountStore::Scaled { n0, n1 } => {
                if bit == 1 {
                    n1[idx] = n1[idx].saturating_add(256);
                } else {
                    n0[idx] = n0[idx].saturating_add(256);
                }
                // Exact 0.95 post-update decay, round-to-nearest ties away.
                n0[idx] = ((n0[idx] as u32 * 19 + 10) / 20) as u16;
                n1[idx] = ((n1[idx] as u32 * 19 + 10) / 20) as u16;
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        match &self.counts {
            PosCountStore::Lanes { n0, n1 } => n0.len() + n1.len(),
            PosCountStore::Packed(v) => v.len(),
            PosCountStore::Scaled { n0, n1 } => n0.len() * 2 + n1.len() * 2,
        }
    }
}

/// Hashed order-2 positional bit expert.  The full `(position phase,
/// byte-2, byte-1, bit-tree node)` context is too large for a dense u8 table,
/// so the two previous bytes are mixed to a fixed-width hashed state.  This is
/// not a replacement for the exact-order experts: it captures residual
/// `H(byte|order2,phase)` structure in executable code and fixed-length
/// database records even when no long exact copy is active.
enum Pos2CountStore {
    // Legacy grand-v2: parallel u8 lanes, count saturation at 31.
    Lanes { n0: Vec<u8>, n1: Vec<u8> },
    // p69 pos2lite: one byte per bit context; low nibble n0, high nibble n1,
    // count saturation at 15 — the same bounded-memory packing diet2 proved
    // ratio-positive for the exact positional experts.
    Packed(Vec<u8>),
}

struct Pos2BitExpert {
    shift: u32,
    state_bits: usize,
    counts: Pos2CountStore,
    // Byte-invariant dense-row base.  Position and both previous bytes are
    // constant while the eight bits of a byte are coded, so only the small
    // bit-tree node offset changes per bit.
    byte_base: usize,
}

impl Pos2BitExpert {
    const STATE_BITS: usize = 11;
    const STATES: usize = 1 << Self::STATE_BITS;
    const TREE_NODES: usize = 255;
    const COUNT_MAX: u8 = 31;
    const COUNT_MAX_LITE: u8 = 15;

    fn new(shift: u32) -> Self {
        assert!(matches!(shift, 2 | 4));
        let len = (1usize << shift) * Self::STATES * Self::TREE_NODES;
        Self {
            shift,
            state_bits: Self::STATE_BITS,
            counts: Pos2CountStore::Lanes {
                n0: vec![0; len],
                n1: vec![0; len],
            },
            byte_base: 0,
        }
    }

    /// p69 memory-reduced variant: fewer hashed order-2 states and
    /// nibble-packed count-15 statistics.  Canonical pos2lite-83 means
    /// state_bits=8 and both shift experts enabled, about 1.31 MiB total.
    fn lite(shift: u32, state_bits: usize) -> Self {
        assert!(matches!(shift, 2 | 4));
        assert!((6..=12).contains(&state_bits));
        let len = (1usize << shift) * (1usize << state_bits) * Self::TREE_NODES;
        Self {
            shift,
            state_bits,
            counts: Pos2CountStore::Packed(vec![0; len]),
            byte_base: 0,
        }
    }

    #[inline]
    fn hash2_with(prev1: u8, prev2: u8, state_bits: usize) -> usize {
        let x = ((prev1 as usize) << 8) | prev2 as usize;
        x.wrapping_mul(0x9E79) & ((1usize << state_bits) - 1)
    }

    /// Snapshot the byte-invariant positional row base.  `pos`, `prev_byte`,
    /// and `prev2_byte` cannot change while the byte's eight bits are coded;
    /// this is exactly the repeated index arithmetic it replaces, not a model
    /// approximation.
    #[inline]
    fn prepare_byte(&mut self, pos: usize, prev_byte: u8, prev2_byte: u8) {
        let phase = pos & ((1usize << self.shift) - 1);
        let state = Self::hash2_with(prev_byte, prev2_byte, self.state_bits);
        self.byte_base = (phase * (1usize << self.state_bits) + state) * Self::TREE_NODES;
    }

    #[inline]
    fn index(&self, bitpos: usize, partial: u8) -> usize {
        let node = ((1usize << bitpos) - 1) + partial as usize;
        self.byte_base + node
    }

    #[inline]
    fn counts_at(&self, idx: usize) -> (u32, u32) {
        match &self.counts {
            Pos2CountStore::Lanes { n0, n1 } => (n0[idx] as u32, n1[idx] as u32),
            Pos2CountStore::Packed(v) => {
                let x = v[idx];
                ((x & 15) as u32, (x >> 4) as u32)
            }
        }
    }

    fn bit_p1(&self, bitpos: usize, partial: u8) -> Option<f64> {
        let idx = self.index(bitpos, partial);
        let (n0, n1) = self.counts_at(idx);
        if n0 + n1 == 0 {
            None
        } else {
            debug_assert!(n0 < 32 && n1 < 32);
            Some(COUNT31_BIT_P1[n0 as usize][n1 as usize])
        }
    }

    #[inline]
    fn observe(&mut self, bitpos: usize, partial: u8, bit: u8) {
        let idx = self.index(bitpos, partial);
        match &mut self.counts {
            Pos2CountStore::Lanes { n0, n1 } => {
                if bit == 1 {
                    n1[idx] = n1[idx].saturating_add(1);
                } else {
                    n0[idx] = n0[idx].saturating_add(1);
                }
                if n0[idx] >= Self::COUNT_MAX || n1[idx] >= Self::COUNT_MAX {
                    n0[idx] = (n0[idx] + 1) >> 1;
                    n1[idx] = (n1[idx] + 1) >> 1;
                }
            }
            Pos2CountStore::Packed(v) => {
                // Same nibble packing discipline as the diet2 exact
                // positional experts: rescale before the increment when either
                // count sits at the saturation point.
                let x = v[idx];
                let mut z = x & 15;
                let mut o = x >> 4;
                if z == Self::COUNT_MAX_LITE || o == Self::COUNT_MAX_LITE {
                    z >>= 1;
                    o >>= 1;
                }
                if bit == 1 {
                    o = o.wrapping_add(1);
                } else {
                    z = z.wrapping_add(1);
                }
                v[idx] = (o << 4) | z;
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        match &self.counts {
            Pos2CountStore::Lanes { n0, n1 } => n0.len() + n1.len(),
            Pos2CountStore::Packed(v) => v.len(),
        }
    }
}

const MATCH_ORDER: usize = 8;
const SHORT_MATCH_ORDER: usize = 4;
const MID_MATCH_ORDER: usize = 6;
// Legacy grand-v2 substrate geometry.  p33-diet2 halves the associativity and
// the bucket count: in the full composition the measured cost on the Lean
// first MiB is a handful of bytes (see DIET2_RESULTS.md), because the mixer's
// other long-range experts cover most collision damage.
const MATCH_BUCKETS: usize = 1 << 16;
const MATCH_WAYS: usize = 4;
const DIET2_MATCH_BUCKETS_LOG2: usize = 15;
const DIET2_MATCH_WAYS: usize = 4;
const MATCH_CHAIN: usize = 4;
const MATCH_BACKWARD_CAP: usize = 64;
const STREAM_IO_BUFFER: usize = 64 * 1024;

#[derive(Clone)]
struct MatchWay {
    key: u64,
    // Causal byte positions.  Thirty-two bits exactly represent every stream
    // position below 4 GiB — far beyond this codec's practical throughput —
    // and encoder/decoder replay the same width on both sides, so the width
    // reduction is invisible in the bitstream.
    positions: [u32; MATCH_CHAIN],
    len: u8,
    occupied: bool,
}

impl MatchWay {
    fn empty() -> Self {
        Self {
            key: 0,
            positions: [0; MATCH_CHAIN],
            len: 0,
            occupied: false,
        }
    }
}

// ---- H3 copy-posterior support -------------------------------------------------
//
// The canonical pre-v5 substrate below hard-selects one chain candidate by
// backward extension.  Copypost mode keeps the same causal four-candidate
// chain but evaluates all candidates.  FULL mode scores them with an integer
// fixed-point softmax, marginalizes their continuation bytes, and uses an
// online hazard state machine for the copy/escape mass.  SIMPLE mode is the
// smaller hard-ranked/discrete-uncertainty research comparison.  All of this
// state is inert in COPYPOST_OFF, preserving the hard-selection path exactly.

const POST_FEATURES: usize = 10;
const POST_SCALE: i32 = 1024;
// Score and exponent inputs are Q8; posterior probabilities are Q12.  The
// trainable weights use Q16 nats so small cross-entropy updates do not vanish
// (or asymmetrically round) inside one activation.
const POST_WEIGHT_Q: u32 = 16;
const POST_LR_REFERENCE_SHIFT: i64 = 15; // reference eta=1/512 in Q16 weights
                                         // Bitwise activation training emits up to eight strongly correlated examples
                                         // per row.  Use twice that reference rate, the frozen winner selected by p43.
const POST_BIT_LR_SHIFT: i64 = POST_LR_REFERENCE_SHIFT - 1;
const POST_WEIGHT_LIMIT: i32 = 262144; // +/-4 nats in Q16
const COPY_EPS_Q12: u32 = 16; // 1/256 uniform floor inside q_copy

// p82 oracle-bounded substitution-shadow parameterization.  The first
// downstream byte after a substitution is deliberately weak (about 12%
// exact-continuation mass).  Oracle conditional exact-continuation rates then
// rise sharply with confirmations: roughly 46%, 80%, and 90%+.  A second
// substitution multiplies whichever confirmation class applies by 0.45, and
// tolerance stops after two substitutions.  These are model-definition
// integers, not runtime tuning knobs.
const SHADOW_MAX_SUBSTITUTIONS: u8 = 2;
const SHADOW_DECAY_Q12: u32 = 1843; // round(0.45*4096)
const SHADOW_CONFIRM_BASE_Q12: [u32; 4] = [492, 1884, 3277, 3686];
const HAZARD_PRIOR_COUNT: u32 = 32;
const HAZARD_DECAY_TOTAL: u16 = 256;
const HAZARD_LEN_BUCKETS: usize = 8;
const HAZARD_DIST_BUCKETS: usize = 5;
const HAZARD_MARGIN_BUCKETS: usize = 4;
const HAZARD_FAIL_BUCKETS: usize = 3;
const HAZARD_CONTEXTS: usize =
    HAZARD_LEN_BUCKETS * HAZARD_DIST_BUCKETS * HAZARD_MARGIN_BUCKETS * HAZARD_FAIL_BUCKETS;

static NEG_EXP_Q15_TABLE: OnceLock<[u16; 4097]> = OnceLock::new();

/// Integer approximation of exp(-x), x in Q8 units over [0,16], output Q15.
/// The table is generated by deterministic fixed-point recurrence from the
/// Q32 ratio round(exp(-1/256)*2^32); no libm or platform transcendental enters
/// either prediction or training.
fn neg_exp_q15_table() -> &'static [u16; 4097] {
    NEG_EXP_Q15_TABLE.get_or_init(|| {
        const RATIO_Q32: u64 = 4_278_222_805; // round(exp(-1/256) * 2^32)
        let mut out = [0u16; 4097];
        out[0] = 32768;
        let mut x = 1u64 << 32;
        for item in out.iter_mut().skip(1) {
            x = (x * RATIO_Q32 + (1u64 << 31)) >> 32;
            *item = ((x + (1u64 << 16)) >> 17).min(32768) as u16;
        }
        out
    })
}

#[inline]
fn neg_exp_q15(x_q8: i32) -> u32 {
    if x_q8 <= 0 {
        32768
    } else if x_q8 >= 4096 {
        0
    } else {
        neg_exp_q15_table()[x_q8 as usize] as u32
    }
}

#[inline]
fn len_bucket(len: usize) -> usize {
    match len {
        0..=8 => 0,
        9..=10 => 1,
        11..=12 => 2,
        13..=16 => 3,
        17..=24 => 4,
        25..=40 => 5,
        41..=72 => 6,
        _ => 7,
    }
}

#[inline]
fn distance_bucket(distance: usize) -> usize {
    match distance {
        0..=16 => 0,
        17..=256 => 1,
        257..=4096 => 2,
        4097..=65536 => 3,
        _ => 4,
    }
}

#[inline]
fn margin_bucket(margin_q12: u32) -> usize {
    if margin_q12 < 256 {
        0
    } else if margin_q12 < 1024 {
        1
    } else if margin_q12 < 2048 {
        2
    } else {
        3
    }
}

#[inline]
fn failure_bucket(fail_q12: u32) -> usize {
    if fail_q12 < 256 {
        0
    } else if fail_q12 < 1024 {
        1
    } else {
        2
    }
}

#[inline]
fn hazard_context(len: usize, distance: usize, margin_q12: u32, fail_q12: u32) -> usize {
    ((len_bucket(len) * HAZARD_DIST_BUCKETS + distance_bucket(distance)) * HAZARD_MARGIN_BUCKETS
        + margin_bucket(margin_q12))
        * HAZARD_FAIL_BUCKETS
        + failure_bucket(fail_q12)
}

/// Integer version of the canonical rational copy-length confidence ramp.
/// It is the prior mean for the hazard state machine, not the hazard itself.
#[inline]
fn confidence_ramp_q12(order: usize, len: usize) -> u32 {
    const MAXQ: u32 = 4075; // 0.995 in Q12, rounded down
    let initial = match order {
        SHORT_MATCH_ORDER => 2376, // 0.58
        MID_MATCH_ORDER => 2785,   // 0.68
        _ => 3113,                 // 0.76
    };
    let l = len.max(order).max(1) as u32;
    let order32 = order as u32;
    MAXQ - ((MAXQ - initial) * order32 + l / 2) / l
}

// Posterior feature weights are Q16 nats per full-scale (1024) feature.  They
// are deliberately moderate: backward extension remains the initial MAP
// hypothesis, while recency/repetition/alignment/agreement can override it
// when evidence conflicts.  Online integer cross-entropy training adapts them
// per order substrate from the first activation onward.
const POST_INITIAL_WEIGHTS: [i32; POST_FEATURES] = [
    0,      // common bias (softmax-invariant; retained as a gradient anchor)
    81920,  // 1.25 nats: backward extension length, capped at 64
    24576,  // 0.375 nat: nearness / inverse log distance
    12288,  // 0.1875 nat: distance divisible by four
    12288,  // 0.1875 nat: distance divisible by sixteen (phase-preserving)
    32768,  // 0.5 nat: distance repeated in recent successful-copy cache
    8192,   // 0.125 nat: chain recency (newer candidates)
    32768,  // 0.5 nat: active continuation length at activation
    -32768, // -0.5 nat: recent-failure x weak-backward-extension interaction
    32768,  // 0.5 nat: continuation-byte agreement among chain candidates
];

#[derive(Clone, Copy)]
struct CopyCandidate {
    start: usize,
    next: usize,
    distance: usize,
    back: usize,
    len: usize,
    /// Recency order in the original chain scan: zero is newest.
    chain_rank: usize,
    /// Baseline hard-selection rank: zero is the canonical winner.
    hard_rank: usize,
    byte: u8,
    pi_q12: u16,
    features: [i16; POST_FEATURES],
    alive: bool,
}

impl CopyCandidate {
    const fn empty() -> Self {
        Self {
            start: 0,
            next: 0,
            distance: 0,
            back: 0,
            len: 0,
            chain_rank: 0,
            hard_rank: usize::MAX,
            byte: 0,
            pi_q12: 0,
            features: [0; POST_FEATURES],
            alive: false,
        }
    }
}

/// Passive downstream continuation state retained after the exact copypost
/// chain contradicts.  `pi_q12` is the frozen copypost-relative candidate
/// posterior at shadow entry; `scale_q12` is the substitution/confirmation
/// confidence that this candidate's source alignment is still useful.  The
/// product is intentionally not renormalized to one: missing confidence falls
/// back to uniform byte noise inside the shadow evidence evaluator.
#[derive(Clone, Copy)]
struct ShadowCandidate {
    next: usize,
    distance: usize,
    len: usize,
    byte: u8,
    pi_q12: u16,
    substitutions: u8,
    confirmations: u8,
    scale_q12: u16,
    alive: bool,
}

impl ShadowCandidate {
    const fn empty() -> Self {
        Self {
            next: 0,
            distance: 0,
            len: 0,
            byte: 0,
            pi_q12: 0,
            substitutions: 0,
            confirmations: 0,
            scale_q12: 0,
            alive: false,
        }
    }
}

#[derive(Clone, Copy)]
struct PosteriorTrainRow {
    features: [[i16; POST_FEATURES]; MATCH_CHAIN],
    pi_q12: [u16; MATCH_CHAIN],
    bytes: [u8; MATCH_CHAIN],
    count: usize,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Default)]
struct CopyEvidence {
    active: bool,
    uncertain: bool,
    bit1_q12: u16,
    margin_q12: u16,
    agreement_q12: u16,
    hazard_q12: u16,
    strength_q32: u32,
}

#[inline]
fn hard_candidate_better(
    back: usize,
    repeated: bool,
    aligned: bool,
    chain_rank: usize,
    best_back: usize,
    best_repeated: bool,
    best_aligned: bool,
    best_chain_rank: usize,
) -> bool {
    back > best_back
        || (back == best_back && repeated && !best_repeated)
        || (back == best_back && repeated == best_repeated && aligned && !best_aligned)
        || (back == best_back
            && repeated == best_repeated
            && aligned == best_aligned
            && chain_rank < best_chain_rank)
}

/// Causal exact-match copy substrate.
///
/// This is the bit-tree descendant of p11's Python LZ expert.  A trailing
/// exact eight-byte key activates a prior occurrence; the active source is
/// then followed online until the revealed byte contradicts it.  Unlike the
/// order-8 exact-match metadata already present in the diet tables, this
/// substrate keeps a four-deep candidate chain per key, scores candidates by
/// causal backward extension, and survives table collisions better through a
/// four-way associative cache.  It never uses future target bytes: backward
/// extension inspects only positions before the byte currently being coded.
///
/// The important bit-tree property is that confidence is a *byte-copy*
/// posterior reinterpreted bitwise.  At bitpos k with all prior bits equal to
/// the predicted byte prefix, the probability that the next bit continues the
/// copy rises as a posterior exact-byte hypothesis; once a prefix bit
/// contradicts the prediction the expert sleeps for the rest of that byte
/// instead of charging the remaining bits with a stale point mass.
struct MatchCopyExpert {
    order: usize,
    backward_cap: usize,
    ways: Vec<MatchWay>,
    victims: Vec<u8>,
    nways: usize,
    bucket_mask: usize,
    len_victim: bool,

    active_src_next: isize,
    active_len: usize,
    active_distance: usize,
    active_target_start: isize,
    active_rep: bool,
    // T3 indel/reanchor state.  With `reanchor` disabled every field is inert
    // and the pre-v7 hard-selection/copypost paths replay exactly.  In the
    // hard substrate the backup is the paq/zmix lengthBak/indexBak analogue.
    // In copypost mode the same backup is injected back as a one-candidate
    // recovery chain after the live chain has failed, so copypost
    // marginalization and indel recovery compose instead of replacing each
    // other.
    reanchor: bool,
    backup_src: isize,
    backup_len: usize,
    backup_distance: usize,
    backup_patience: usize,
    in_recovery: bool,
    recovery_stable: usize,
    recent_distances: [usize; 4],
    recent_len: usize,

    valid: bool,
    key: u64,
    pred_byte: i32,
    pred_len: usize,
    pred_distance: usize,
    byte_confidence: f64,

    // Experimental H3 copy-posterior state.  These fields are completely
    // inert in COPYPOST_OFF; the legacy active_* path above is then replayed
    // bit-for-bit.  FULL/SIMPLE instead keep all currently plausible chain
    // candidates alive until the causal bit/byte prefix contradicts them.
    copypost_mode: u8,
    copypost_ablate: u8,
    candidates: [CopyCandidate; MATCH_CHAIN],
    candidate_count: usize,
    copypost_active: bool,
    posterior_weights: [i32; POST_FEATURES],
    pending_posterior: Option<PosteriorTrainRow>,
    hazard_success: [u16; HAZARD_CONTEXTS],
    hazard_failure: [u16; HAZARD_CONTEXTS],
    hazard_last_context: usize,
    hazard_last_q12: u32,
    fail_ema_q12: u32,
    margin_last_q12: u32,
    agreement_last_q12: u32,

    // p82 passive substitution-shadow state.  It is updated only after the
    // exact chain machinery above has made its normal byte-boundary decision;
    // therefore exact-copy posterior/hazard and T3 reanchor replay are not
    // modified.  The lanes are zero whenever subshadow_mode is off.
    subshadow_mode: u8,
    shadow_candidates: [ShadowCandidate; MATCH_CHAIN],
    shadow_count: usize,
    shadow_active: bool,
    shadow_pred_byte: i32,
    stat_shadow_activations: usize,
    stat_shadow_positions: usize,
    stat_shadow_correct: usize,
    stat_shadow_mismatch: usize,
    stat_shadow_substitutions: usize,
    stat_shadow_suppressed: usize,

    stat_positions: usize,
    stat_predictions: usize,
    stat_correct: usize,
    stat_mismatch: usize,
    stat_activations: usize,
    stat_max_len: usize,
    stat_max_distance: usize,
    stat_max_correct_distance: usize,
    stat_far_predictions: usize,
    stat_far_correct: usize,
}

impl MatchCopyExpert {
    fn new(order: usize) -> Self {
        Self::with_geometry(
            order,
            MATCH_BUCKETS.trailing_zeros() as usize,
            MATCH_WAYS,
            false,
            MATCH_BACKWARD_CAP,
        )
    }

    fn diet2(order: usize) -> Self {
        Self::with_geometry(
            order,
            DIET2_MATCH_BUCKETS_LOG2,
            DIET2_MATCH_WAYS,
            true,
            MATCH_BACKWARD_CAP,
        )
    }

    fn with_level_options(order: usize, backward_cap: usize, ways: usize) -> Self {
        Self::with_geometry(
            order,
            MATCH_BUCKETS.trailing_zeros() as usize,
            ways,
            false,
            backward_cap,
        )
    }

    fn with_geometry(
        order: usize,
        buckets_log2: usize,
        nways: usize,
        len_victim: bool,
        backward_cap: usize,
    ) -> Self {
        assert!(matches!(
            order,
            SHORT_MATCH_ORDER | MID_MATCH_ORDER | MATCH_ORDER
        ));
        assert!(matches!(nways, 1 | 2 | 4));
        assert!(backward_cap <= MATCH_BACKWARD_CAP);
        let buckets = 1usize << buckets_log2;
        Self {
            order,
            backward_cap,
            ways: vec![MatchWay::empty(); buckets * nways],
            victims: vec![0; buckets],
            nways,
            bucket_mask: buckets - 1,
            len_victim,
            active_src_next: -1,
            active_len: 0,
            active_distance: 0,
            active_target_start: -1,
            active_rep: false,
            reanchor: false,
            backup_src: -1,
            backup_len: 0,
            backup_distance: 0,
            backup_patience: 0,
            in_recovery: false,
            recovery_stable: 0,
            recent_distances: [0; 4],
            recent_len: 0,
            valid: false,
            key: 0,
            pred_byte: -1,
            pred_len: 0,
            pred_distance: 0,
            byte_confidence: 0.0,
            copypost_mode: COPYPOST_OFF,
            copypost_ablate: 0,
            candidates: [CopyCandidate::empty(); MATCH_CHAIN],
            candidate_count: 0,
            copypost_active: false,
            posterior_weights: POST_INITIAL_WEIGHTS,
            pending_posterior: None,
            hazard_success: [0; HAZARD_CONTEXTS],
            hazard_failure: [0; HAZARD_CONTEXTS],
            hazard_last_context: 0,
            hazard_last_q12: 0,
            fail_ema_q12: 0,
            margin_last_q12: 0,
            agreement_last_q12: 0,
            subshadow_mode: SUBSHADOW_OFF,
            shadow_candidates: [ShadowCandidate::empty(); MATCH_CHAIN],
            shadow_count: 0,
            shadow_active: false,
            shadow_pred_byte: -1,
            stat_shadow_activations: 0,
            stat_shadow_positions: 0,
            stat_shadow_correct: 0,
            stat_shadow_mismatch: 0,
            stat_shadow_substitutions: 0,
            stat_shadow_suppressed: 0,
            stat_positions: 0,
            stat_predictions: 0,
            stat_correct: 0,
            stat_mismatch: 0,
            stat_activations: 0,
            stat_max_len: 0,
            stat_max_distance: 0,
            stat_max_correct_distance: 0,
            stat_far_predictions: 0,
            stat_far_correct: 0,
        }
    }

    /// Select the experimental copy-posterior calculus before coding begins.
    /// This is a constructor-time model-mode switch only; leaving the mode off
    /// makes every added field inert and preserves the hard-candidate path.
    fn with_copypost(mut self, copypost_mode: u8, copypost_ablate: u8) -> Self {
        assert!(copypost_mode <= COPYPOST_FULL);
        assert!(copypost_ablate <= 15);
        self.copypost_mode = copypost_mode;
        self.copypost_ablate = copypost_ablate;
        self
    }

    /// Enable T3 backup/reanchor recovery in this copy substrate.  This is a
    /// constructor-time model-mode switch only; with the feature disabled all
    /// additional state is inert and older bitstreams replay exactly.
    fn set_reanchor(&mut self, enabled: bool) {
        self.reanchor = enabled;
    }

    /// Select the p82 passive substitution-shadow experiment.  Mode zero makes
    /// every piece of shadow state inert; canonical mode one is deliberately
    /// small and fixed so the container needs only one chained feature bit.
    fn set_subshadow(&mut self, mode: u8) {
        assert!(matches!(mode, SUBSHADOW_OFF | SUBSHADOW_CANONICAL));
        self.subshadow_mode = mode;
    }

    #[inline]
    fn clear_shadow(&mut self) {
        self.shadow_candidates = [ShadowCandidate::empty(); MATCH_CHAIN];
        self.shadow_count = 0;
        self.shadow_active = false;
        self.shadow_pred_byte = -1;
    }

    #[inline]
    fn shadow_scale_q12(substitutions: u8, confirmations: u8) -> u32 {
        let mut scale = SHADOW_CONFIRM_BASE_Q12[confirmations.min(3) as usize];
        for _ in 1..substitutions {
            scale = (scale * SHADOW_DECAY_Q12 + 2048) >> 12;
        }
        scale.max(1)
    }

    /// Exact-copy priority rule.  A live exact/recovery chain in the same
    /// substrate suppresses the passive shadow input but does not erase its
    /// state.  This is the deliberate T3/copypost composition boundary: exact
    /// stock or +-1/+-2 reanchored evidence is trusted first, while the shadow
    /// is reserved for the same-position substitution hypothesis that those
    /// exact mechanisms cannot represent.
    #[inline]
    fn shadow_exact_active(&self) -> bool {
        if self.copypost_mode != COPYPOST_OFF {
            self.copypost_active
        } else {
            self.active_src_next >= 0
        }
    }

    /// Convert the just-contradicted copypost chain into a passive shadow.
    /// The contradictory source byte has now been consumed, so every retained
    /// candidate starts one byte downstream with one substitution and zero
    /// downstream confirmations.  This function does not touch the copypost
    /// kill/reanchor path that follows it.
    fn arm_shadow_from_copypost_candidates(&mut self) {
        self.clear_shadow();
        if self.subshadow_mode == SUBSHADOW_OFF {
            return;
        }
        let mut write = 0usize;
        for i in 0..self.candidate_count {
            let c = self.candidates[i];
            if !c.alive || write >= MATCH_CHAIN {
                continue;
            }
            let mut sc = ShadowCandidate::empty();
            sc.next = c.next.saturating_add(1);
            sc.distance = c.distance;
            sc.len = c.len.saturating_add(1);
            sc.pi_q12 = c.pi_q12;
            sc.substitutions = 1;
            sc.confirmations = 0;
            sc.scale_q12 = Self::shadow_scale_q12(1, 0) as u16;
            sc.alive = true;
            self.shadow_candidates[write] = sc;
            write += 1;
        }
        self.shadow_count = write;
        self.shadow_active = write != 0;
        if self.shadow_active {
            self.stat_shadow_activations += 1;
        }
    }

    /// Load the causal source byte for the current target position.  A shadow
    /// remains strictly lockstep causal: source and target both advance by one
    /// byte, so the source byte must be strictly before `pos` in the already
    /// revealed history on encoder and decoder alike.
    fn prepare_shadow<H: ByteHistoryStorage>(&mut self, pos: usize, history: &H) {
        self.shadow_pred_byte = -1;
        if self.subshadow_mode == SUBSHADOW_OFF || !self.shadow_active {
            return;
        }
        let mut write = 0usize;
        for i in 0..self.shadow_count {
            let mut sc = self.shadow_candidates[i];
            if sc.alive && sc.next < pos && sc.next < history.len() {
                if let Some(byte) = history.get(sc.next) {
                    sc.byte = byte;
                    self.shadow_candidates[write] = sc;
                    write += 1;
                }
            }
        }
        self.shadow_count = write;
        self.shadow_active = write != 0;
        if !self.shadow_active {
            return;
        }

        // Diagnostic byte MAP: posterior-weighted candidate mass, aggregating
        // candidates that happen to predict the same byte.  MATCH_CHAIN is
        // only four, so the pairwise aggregation avoids a per-byte 256-entry
        // scratch array in the codec hot path.
        let mut best_mass = 0u64;
        let mut best_byte = 0u8;
        for i in 0..self.shadow_count {
            let ci = self.shadow_candidates[i];
            let imass = ci.pi_q12 as u64 * ci.scale_q12 as u64;
            let mut total = imass;
            for j in (i + 1)..self.shadow_count {
                let cj = self.shadow_candidates[j];
                if cj.byte == ci.byte {
                    total += cj.pi_q12 as u64 * cj.scale_q12 as u64;
                }
            }
            if total > best_mass {
                best_mass = total;
                best_byte = ci.byte;
            }
        }
        if best_mass != 0 {
            self.shadow_pred_byte = best_byte as i32;
        }
        if self.shadow_exact_active() {
            self.stat_shadow_suppressed += 1;
        } else {
            self.stat_shadow_positions += 1;
        }
    }

    /// Marginal next-bit probability for the passive shadow in q12.  The
    /// algebra mirrors copypost's exact byte-vs-uniform-noise conditioning,
    /// except each candidate's mass is additionally scaled by its
    /// substitution/confirmation class.  Once the causal prefix contradicts
    /// every candidate's source byte, the lane sleeps for the rest of that
    /// byte: the continuation cannot identify which substituted byte occurred.
    fn shadow_bit_q12(&self, bitpos: usize, partial: u8) -> Option<u16> {
        if self.subshadow_mode == SUBSHADOW_OFF
            || !self.shadow_active
            || self.shadow_count == 0
            || bitpos >= 8
            || self.shadow_exact_active()
        {
            return None;
        }
        let mut total_mass = 0u64;
        for i in 0..self.shadow_count {
            let c = &self.shadow_candidates[i];
            if c.alive {
                total_mass += c.pi_q12 as u64 * c.scale_q12 as u64;
            }
        }
        if total_mass == 0 {
            return None;
        }
        let total_eff = ((total_mass + 2048) / 4096).min(4096);
        let uniform = 4096u64 - total_eff;
        let scale = 1u64 << bitpos;
        let mut survivors = 0usize;
        let mut all = 0u64;
        let mut one = 0u64;
        for i in 0..self.shadow_count {
            let c = &self.shadow_candidates[i];
            if !c.alive || !Self::prefix_matches(c.byte, bitpos, partial) {
                continue;
            }
            survivors += 1;
            let mass = (c.pi_q12 as u64 * c.scale_q12 as u64) * scale;
            all += mass;
            if (c.byte >> (7 - bitpos)) & 1 != 0 {
                one += mass;
            }
        }
        if survivors == 0 {
            return None;
        }
        let den = uniform * 4096 + all;
        let num = uniform * 2048 + one;
        if den == 0 {
            return Some(2048);
        }
        Some((((num * 4096) + den / 2) / den).clamp(1, 4095) as u16)
    }

    /// Reveal the current byte to the shadow before the exact chain update.
    /// Exact bytes are downstream confirmations; mismatches consume the
    /// bounded substitution budget.  A second substitution costs another
    /// deterministic 0.45 confidence factor; a third retires the candidate.
    fn update_shadow(&mut self, byte: u8) {
        if self.subshadow_mode == SUBSHADOW_OFF || !self.shadow_active {
            return;
        }
        let suppressed = self.shadow_exact_active();
        if !suppressed && self.shadow_pred_byte >= 0 {
            if self.shadow_pred_byte == byte as i32 {
                self.stat_shadow_correct += 1;
            } else {
                self.stat_shadow_mismatch += 1;
            }
        }
        let mut write = 0usize;
        for i in 0..self.shadow_count {
            let mut sc = self.shadow_candidates[i];
            if sc.byte == byte {
                sc.confirmations = sc.confirmations.saturating_add(1);
            } else {
                sc.substitutions = sc.substitutions.saturating_add(1);
                sc.confirmations = 0;
                self.stat_shadow_substitutions += 1;
            }
            if sc.substitutions <= SHADOW_MAX_SUBSTITUTIONS {
                sc.scale_q12 = Self::shadow_scale_q12(sc.substitutions, sc.confirmations) as u16;
                sc.next = sc.next.saturating_add(1);
                sc.len = sc.len.saturating_add(1);
                self.shadow_candidates[write] = sc;
                write += 1;
            }
        }
        self.shadow_count = write;
        self.shadow_active = write != 0;
        if !self.shadow_active {
            self.shadow_pred_byte = -1;
        }
    }

    #[inline]
    fn clear_backup(&mut self) {
        self.backup_src = -1;
        self.backup_len = 0;
        self.backup_distance = 0;
        self.backup_patience = 0;
        self.in_recovery = false;
        self.recovery_stable = 0;
    }

    #[inline]
    fn clear_active(&mut self) {
        self.active_src_next = -1;
        self.active_len = 0;
        self.active_distance = 0;
        self.active_target_start = -1;
        self.active_rep = false;
    }

    #[inline]
    fn backup_active(&mut self) {
        if self.active_src_next >= 0 && self.backup_src < 0 {
            self.backup_src = self.active_src_next;
            self.backup_len = self.active_len;
            self.backup_distance = self.active_distance;
            self.backup_patience = 0;
        }
    }

    /// Advance the backup one source byte and probe stock,+1,-1,+2,-2 against
    /// the just-revealed target byte.  This is the zmix indel-recovery probe
    /// order adapted to linear causal positions.  The hit index itself must be
    /// strictly causal (`idx < pos`), so a positive reanchor cannot alias the
    /// target byte currently being decoded.  Patience is three consecutive
    /// failed byte boundaries.
    fn probe_backup<H: ByteHistoryStorage>(
        &mut self,
        byte: u8,
        pos: usize,
        history: &H,
    ) -> Option<usize> {
        self.backup_src += 1;
        self.backup_len = self.backup_len.saturating_add(1);
        let base = self.backup_src;
        let mut hit = None;
        for off in [0isize, 1, -1, 2, -2] {
            let idx = base + off;
            if idx < 0 {
                continue;
            }
            let idx = idx as usize;
            if idx < pos && history.get(idx) == Some(byte) {
                hit = Some(idx);
                break;
            }
        }
        if hit.is_some() {
            self.backup_patience = 0;
        } else {
            self.backup_patience += 1;
            if self.backup_patience >= 3 {
                self.clear_backup();
            }
        }
        hit
    }

    /// Hard-selection T3 bit observer.  The first contradictory bit backups
    /// the active source and clears it; the exact-byte hypothesis then remains
    /// asleep for the rest of that byte.  A contradiction during recovery
    /// abandons both the candidate and the backup.
    fn observe_reanchor_bit(&mut self, bitpos: usize, partial: u8, bit: u8) {
        if !self.reanchor || self.pred_byte < 0 || bitpos >= 8 {
            return;
        }
        let pred = self.pred_byte as u8;
        if bitpos != 0 && partial != (pred >> (8 - bitpos)) {
            return;
        }
        let expected = (pred >> (7 - bitpos)) & 1;
        if bit == expected {
            return;
        }
        if self.in_recovery {
            self.clear_active();
            self.clear_backup();
        } else {
            self.backup_active();
            self.clear_active();
        }
    }

    /// Copypost composition observer.  Copypost keeps alternate chain
    /// candidates alive, so the backup is only a shadow of the selected winner
    /// and does not disturb the live chain.  If the chain subsequently fails,
    /// the backup is probed at byte boundaries and may return as a recovery
    /// candidate; if a normal chain survives, it has priority over the backup.
    fn observe_reanchor_copypost_bit(&mut self, bitpos: usize, partial: u8, bit: u8) {
        if !self.reanchor || self.pred_byte < 0 || bitpos >= 8 {
            return;
        }
        let pred = self.pred_byte as u8;
        if bitpos != 0 && partial != (pred >> (8 - bitpos)) {
            return;
        }
        let expected = (pred >> (7 - bitpos)) & 1;
        if bit != expected && !self.in_recovery {
            self.backup_active();
        }
    }

    /// Install a successful backup probe as a one-candidate copypost recovery
    /// chain.  The hit byte itself has just been revealed, so continuation
    /// starts one source byte later.  The distance is recomputed from the
    /// reanchored source and therefore can differ by the indel shift.
    fn inject_copypost_recovery(&mut self, idx: usize, pos: usize) {
        let distance = pos.saturating_sub(idx);
        let len = self.backup_len;
        let mut cand = CopyCandidate::empty();
        cand.next = idx + 1;
        cand.distance = distance;
        cand.back = len.saturating_sub(self.order);
        cand.len = len;
        cand.chain_rank = 0;
        cand.hard_rank = 0;
        cand.pi_q12 = 4096;
        cand.alive = true;
        self.candidates[0] = cand;
        self.candidate_count = 1;
        self.copypost_active = true;
        self.pending_posterior = None;

        self.active_src_next = (idx + 1) as isize;
        self.active_len = len;
        self.active_distance = distance;
        self.active_target_start = pos as isize;
        self.active_rep = self.have_recent_distance(distance);
        self.in_recovery = true;
        self.recovery_stable = 0;
        self.stat_activations += 1;
    }

    #[inline]
    fn note_failed_copy_distance(&mut self) {
        let len = if self.backup_src >= 0 {
            self.backup_len
        } else {
            self.active_len
        };
        let distance = if self.backup_src >= 0 {
            self.backup_distance
        } else {
            self.active_distance
        };
        if len >= self.order + 2 {
            self.note_distance(distance);
        }
    }

    #[inline]
    fn bucket_index(&self, key: u64) -> usize {
        (mix64(key) as usize) & self.bucket_mask
    }

    fn find_way(&self, key: u64) -> Option<usize> {
        let base = self.bucket_index(key) * self.nways;
        for w in 0..self.nways {
            let idx = base + w;
            let way = &self.ways[idx];
            if way.occupied && way.key == key {
                return Some(idx);
            }
        }
        None
    }

    fn insert(&mut self, key: u64, pos: usize) {
        let bucket = self.bucket_index(key);
        let base = bucket * self.nways;
        let mut empty = None;
        for w in 0..self.nways {
            let idx = base + w;
            if self.ways[idx].occupied && self.ways[idx].key == key {
                let way = &mut self.ways[idx];
                let pos32 = pos as u32;
                if way.len == 0 || way.positions[(way.len - 1) as usize] != pos32 {
                    if (way.len as usize) < MATCH_CHAIN {
                        way.positions[way.len as usize] = pos32;
                        way.len += 1;
                    } else {
                        way.positions.copy_within(1..MATCH_CHAIN, 0);
                        way.positions[MATCH_CHAIN - 1] = pos32;
                    }
                }
                return;
            }
            if empty.is_none() && !self.ways[idx].occupied {
                empty = Some(idx);
            }
        }

        let idx = if let Some(idx) = empty {
            idx
        } else if self.len_victim {
            // p33-diet2 eviction: keep the ways that have proven reuse.  The
            // primary key is the confirmation-chain length (a frequency
            // proxy); ties are broken by the oldest last-seen position (a
            // recency proxy).  Round-robin eviction discarded a four-deep
            // hot way as readily as a stale single-hit way, which is what
            // made the halved substrate regress on the ten-MiB validation
            // input; this policy recovered five thousand bytes there at zero
            // memory cost.  The scan order is fixed, so encoder and decoder
            // pick the same victim deterministically.
            let start = self.victims[bucket] as usize;
            let mut best = start;
            let w0 = &self.ways[base + start];
            let mut bestlen = w0.len;
            let mut bestpos = w0.positions[(w0.len - 1) as usize];
            for w in 1..self.nways {
                let cand = (start + w) & (self.nways - 1);
                let cw = &self.ways[base + cand];
                let cpos = cw.positions[(cw.len - 1) as usize];
                if cw.len < bestlen || (cw.len == bestlen && cpos < bestpos) {
                    best = cand;
                    bestlen = cw.len;
                    bestpos = cpos;
                }
            }
            self.victims[bucket] = ((best + 1) & (self.nways - 1)) as u8;
            base + best
        } else {
            let victim = self.victims[bucket] as usize;
            self.victims[bucket] = ((victim + 1) & (self.nways - 1)) as u8;
            base + victim
        };
        let way = &mut self.ways[idx];
        way.key = key;
        way.positions = [0; MATCH_CHAIN];
        way.positions[0] = pos as u32;
        way.len = 1;
        way.occupied = true;
    }

    #[inline]
    fn confidence(&self, len: usize) -> f64 {
        // Measured order-8 continuation accuracy is roughly 0.66-0.80 for the
        // first few copied bytes on the binary benchmarks and rises above 0.95
        // only after tens of confirmations.  This is the same rational ramp
        // shape as p11, with a slightly lower initial posterior for order 8.
        const MAXQ: f64 = 0.995;
        // Order-4 activation is much noisier than order-8 activation.  Keep
        // the same confirmation ramp shape, but start from the measured
        // short-match posterior rather than the long-match posterior.
        let initial = match self.order {
            SHORT_MATCH_ORDER => 0.58,
            MID_MATCH_ORDER => 0.68,
            _ => 0.76,
        };
        let l = len.max(self.order) as f64;
        MAXQ - (MAXQ - initial) * (self.order as f64 / l)
    }

    // ---- copypost candidate-chain machinery ----

    #[inline]
    fn candidate_features(
        &self,
        back: usize,
        distance: usize,
        repeated: bool,
        chain_rank: usize,
        len: usize,
        agreement_count: usize,
        agreement_denom: usize,
    ) -> [i16; POST_FEATURES] {
        let back_q = (back.min(self.backward_cap) * 16).min(POST_SCALE as usize) as i32;
        let logdist = if distance <= 1 {
            0usize
        } else {
            usize::BITS as usize - 1 - distance.leading_zeros() as usize
        };
        let near_q = (POST_SCALE as usize).saturating_sub(logdist.min(20) * 51) as i32;
        let recency_q = ((MATCH_CHAIN - 1 - chain_rank.min(MATCH_CHAIN - 1)) as i32) * POST_SCALE
            / (MATCH_CHAIN as i32 - 1);
        let len_q = (len.min(128) * 8).min(POST_SCALE as usize) as i32;
        let weak_q = POST_SCALE - back_q;
        let failure_interaction =
            ((self.fail_ema_q12 as i32) * weak_q / POST_SCALE).min(POST_SCALE);
        let agreement_q = if agreement_denom == 0 {
            POST_SCALE
        } else {
            (agreement_count as i32) * POST_SCALE / agreement_denom as i32
        };
        [
            POST_SCALE as i16,
            back_q as i16,
            near_q as i16,
            if distance & 3 == 0 {
                POST_SCALE as i16
            } else {
                0
            },
            if distance & 15 == 0 {
                POST_SCALE as i16
            } else {
                0
            },
            if repeated { POST_SCALE as i16 } else { 0 },
            recency_q as i16,
            len_q as i16,
            failure_interaction as i16,
            agreement_q as i16,
        ]
    }

    fn assign_hard_ranks(&mut self) {
        for cand in self.candidates.iter_mut() {
            cand.hard_rank = usize::MAX;
        }
        for rank in 0..self.candidate_count {
            let mut best: Option<usize> = None;
            for i in 0..self.candidate_count {
                if self.candidates[i].hard_rank != usize::MAX {
                    continue;
                }
                if let Some(b) = best {
                    let c = &self.candidates[i];
                    let d = &self.candidates[b];
                    let crep = self.have_recent_distance(c.distance);
                    let drep = self.have_recent_distance(d.distance);
                    if hard_candidate_better(
                        c.back,
                        crep,
                        c.distance & 3 == 0,
                        c.chain_rank,
                        d.back,
                        drep,
                        d.distance & 3 == 0,
                        d.chain_rank,
                    ) {
                        best = Some(i);
                    }
                } else {
                    best = Some(i);
                }
            }
            if let Some(b) = best {
                self.candidates[b].hard_rank = rank;
            }
        }
    }

    /// Fixed-point softmax over activation candidates.  Scores are Q8 nats;
    /// posterior outputs are Q12 and normalized to sum exactly 4096.
    fn score_posterior(&self) -> [u16; MATCH_CHAIN] {
        let mut out = [0u16; MATCH_CHAIN];
        let count = self.candidate_count;
        if count == 0 {
            return out;
        }
        if count == 1 || (self.copypost_ablate & CP_AB_NO_POSTERIOR) != 0 {
            let each = 4096u32 / count as u32;
            let mut acc = 0u32;
            for i in 0..count {
                if i + 1 == count {
                    out[i] = (4096 - acc) as u16;
                } else {
                    out[i] = each as u16;
                    acc += each;
                }
            }
            return out;
        }

        let mut scores = [0i32; MATCH_CHAIN];
        let mut max_score = i32::MIN;
        for i in 0..count {
            let mut sum = 0i64;
            for f in 0..POST_FEATURES {
                sum += self.posterior_weights[f] as i64 * self.candidates[i].features[f] as i64;
            }
            // Weights are Q16 nats per Q1024 feature.  Shift down by the
            // feature scale plus eight fractional weight bits to produce Q8.
            // Round-to-nearest avoids a systematic negative-score bias.
            let shift = 10 + (POST_WEIGHT_Q - 8);
            let half = 1i64 << (shift - 1);
            scores[i] = (if sum >= 0 {
                (sum + half) >> shift
            } else {
                -(((-sum) + half) >> shift)
            }) as i32;
            max_score = max_score.max(scores[i]);
        }
        let mut exps = [0u32; MATCH_CHAIN];
        let mut total = 0u32;
        for i in 0..count {
            let diff = (max_score - scores[i]).min(4095);
            exps[i] = neg_exp_q15(diff).max(1);
            total += exps[i];
        }
        let mut acc = 0u32;
        for i in 0..count {
            if i + 1 == count {
                out[i] = (4096u32 - acc) as u16;
            } else {
                let v = (exps[i] * 4096 + total / 2) / total;
                out[i] = v.min(4096 - acc) as u16;
                acc += out[i] as u32;
            }
        }
        out
    }

    fn posterior_margin(pi: &[u16; MATCH_CHAIN], count: usize) -> (u32, usize) {
        if count == 0 {
            return (0, usize::MAX);
        }
        let mut best = usize::MAX;
        let mut second = usize::MAX;
        for i in 0..count {
            if best == usize::MAX || pi[i] > pi[best] {
                second = best;
                best = i;
            } else if second == usize::MAX || pi[i] > pi[second] {
                second = i;
            }
        }
        let margin = if count == 1 || second == usize::MAX {
            4096
        } else {
            pi[best] as u32 - pi[second] as u32
        };
        (margin, best)
    }

    fn hazard_probability(&self, base_q12: u32, ctx: usize) -> u32 {
        if (self.copypost_ablate & CP_AB_NO_HAZARD) != 0 || self.copypost_mode == COPYPOST_SIMPLE {
            return base_q12;
        }
        let s = self.hazard_success[ctx] as u32;
        let f = self.hazard_failure[ctx] as u32;
        let den = HAZARD_PRIOR_COUNT + s + f;
        let num = base_q12 * HAZARD_PRIOR_COUNT + 4096 * s;
        ((num + den / 2) / den).min(4096)
    }

    fn train_hazard(&mut self, success: bool) {
        if (self.copypost_ablate & CP_AB_NO_HAZARD) != 0 || self.copypost_mode == COPYPOST_SIMPLE {
            return;
        }
        let ctx = self.hazard_last_context;
        if self.hazard_success[ctx] + self.hazard_failure[ctx] >= HAZARD_DECAY_TOTAL {
            self.hazard_success[ctx] >>= 1;
            self.hazard_failure[ctx] >>= 1;
        }
        if success {
            self.hazard_success[ctx] = self.hazard_success[ctx].saturating_add(1);
        } else {
            self.hazard_failure[ctx] = self.hazard_failure[ctx].saturating_add(1);
        }
    }

    /// Online bit-cross-entropy posterior update for the activation row.
    ///
    /// The causal prefix is part of the target: candidates already eliminated
    /// by earlier bits cannot win this bit.  Among prefix-surviving candidates,
    /// the target is the softmax mass conditioned on the just-revealed bit.
    /// If every survivor misses the bit there is no relative candidate target;
    /// hazard/escape rather than candidate identity owns that outcome.  The
    /// row probabilities are the probabilities actually used for prediction at
    /// activation, so the update does not consume any future information.
    fn train_posterior_bit_row(
        &mut self,
        row: PosteriorTrainRow,
        bitpos: usize,
        partial: u8,
        bit: u8,
    ) {
        if (self.copypost_ablate & (CP_AB_NO_POSTERIOR | CP_AB_NO_TRAIN)) != 0
            || row.count < 2
            || bitpos >= 8
        {
            return;
        }
        let mut correct_mask = 0u8;
        let mut survivor_mass = 0u32;
        let mut correct_mass = 0u32;
        for i in 0..row.count {
            if !Self::prefix_matches(row.bytes[i], bitpos, partial) {
                continue;
            }
            survivor_mass += row.pi_q12[i] as u32;
            let cand_bit = (row.bytes[i] >> (7 - bitpos)) & 1;
            if cand_bit == bit {
                correct_mask |= 1 << i;
                correct_mass += row.pi_q12[i] as u32;
            }
        }
        if survivor_mass == 0 || correct_mass == 0 {
            return;
        }
        for i in 0..row.count {
            if !Self::prefix_matches(row.bytes[i], bitpos, partial) {
                continue;
            }
            let correct = correct_mask & (1 << i) != 0;
            // Condition both the prediction and target on prefix survival.
            // This is the exact softmax gradient for the marginal bit
            // cross-entropy; using the unrenormalized activation pi here would
            // introduce a spurious common-mode gradient after the first bit.
            let pred = ((row.pi_q12[i] as u32) * 4096 + survivor_mass / 2) / survivor_mass;
            let target = if correct {
                ((row.pi_q12[i] as u32) * 4096 + correct_mass / 2) / correct_mass
            } else {
                0
            };
            let err = pred as i32 - target as i32;
            for f in 0..POST_FEATURES {
                let x = row.features[i][f] as i64;
                // Truncation toward zero is deliberately sign-symmetric.  The
                // Q16 weight representation retains small updates that the
                // original Q8 experiment either lost or rounded with a sign
                // bias.  POST_BIT_LR_SHIFT is one octave above the reference
                // rate; this was the best nearby fixed bitwise rate on the
                // 1MiB probe and is then frozen for validation.
                let delta = (err as i64 * x) / (1i64 << POST_BIT_LR_SHIFT);
                self.posterior_weights[f] = (self.posterior_weights[f] as i64 - delta)
                    .clamp(-(POST_WEIGHT_LIMIT as i64), POST_WEIGHT_LIMIT as i64)
                    as i32;
            }
        }
    }

    /// Reveal one bit of the pending activation row.  Encoder and decoder both
    /// call this after coding the bit and before advancing the partial-byte
    /// prefix, preserving exactly the information available to each side.
    fn observe_copypost_bit(&mut self, bitpos: usize, partial: u8, bit: u8) {
        if self.copypost_mode == COPYPOST_FULL {
            if let Some(row) = self.pending_posterior {
                self.train_posterior_bit_row(row, bitpos, partial, bit);
            }
        }
        self.observe_reanchor_copypost_bit(bitpos, partial, bit);
    }

    fn activate_copypost_chain<H: ByteHistoryStorage>(
        &mut self,
        key: u64,
        pos: usize,
        history: &H,
    ) -> bool {
        let current_start = pos - self.order;
        let Some(way_index) = self.find_way(key) else {
            return false;
        };
        let way = &self.ways[way_index];
        let mut count = 0usize;
        for ri in (0..way.len as usize).rev() {
            let cand = way.positions[ri] as usize;
            if cand >= current_start || count >= MATCH_CHAIN {
                continue;
            }
            let distance = current_start - cand;
            let lim = self.backward_cap.min(cand).min(current_start);
            let mut back = 0usize;
            while back < lim && history.bytes_eq(current_start - 1 - back, cand - 1 - back) {
                back += 1;
            }
            let src_next = cand + self.order;
            if src_next >= pos || src_next >= history.len() {
                continue;
            }
            let Some(src_byte) = history.get(src_next) else {
                continue;
            };
            let chain_rank = count;
            let mut nc = CopyCandidate::empty();
            nc.start = cand;
            nc.next = src_next;
            nc.distance = distance;
            nc.back = back;
            nc.len = self.order + back;
            nc.chain_rank = chain_rank;
            nc.byte = src_byte;
            nc.alive = true;
            self.candidates[count] = nc;
            count += 1;
        }
        if count == 0 {
            self.candidate_count = 0;
            return false;
        }
        self.candidate_count = count;
        self.assign_hard_ranks();

        let bytes = [
            self.candidates[0].byte,
            if count > 1 {
                self.candidates[1].byte
            } else {
                0
            },
            if count > 2 {
                self.candidates[2].byte
            } else {
                0
            },
            if count > 3 {
                self.candidates[3].byte
            } else {
                0
            },
        ];
        for i in 0..count {
            let c = self.candidates[i];
            let repeated = self.have_recent_distance(c.distance);
            let mut agree = 0usize;
            for j in 0..count {
                if j != i && bytes[j] == c.byte {
                    agree += 1;
                }
            }
            self.candidates[i].features = self.candidate_features(
                c.back,
                c.distance,
                repeated,
                c.chain_rank,
                c.len,
                agree,
                count.saturating_sub(1),
            );
        }
        let pi = self.score_posterior();
        for i in 0..count {
            self.candidates[i].pi_q12 = pi[i];
        }
        if self.copypost_mode == COPYPOST_FULL {
            let mut features = [[0i16; POST_FEATURES]; MATCH_CHAIN];
            for i in 0..count {
                features[i] = self.candidates[i].features;
            }
            self.pending_posterior = Some(PosteriorTrainRow {
                features,
                pi_q12: pi,
                bytes,
                count,
            });
        }
        self.copypost_active = true;
        self.stat_activations += 1;
        true
    }

    fn finish_copypost_prepare(&mut self) {
        if !self.copypost_active || self.candidate_count == 0 {
            return;
        }
        let count = self.candidate_count;
        let mut pi = [0u16; MATCH_CHAIN];
        for i in 0..count {
            pi[i] = self.candidates[i].pi_q12;
        }
        let (margin, post_winner) = Self::posterior_margin(&pi, count);

        // SIMPLE uses the baseline hard rank.  FULL uses the posterior MAP
        // candidate for metadata/diagnostics, while coding uses the whole
        // marginalized candidate distribution rather than this hard winner.
        let winner = if self.copypost_mode == COPYPOST_SIMPLE {
            let mut w = 0usize;
            for i in 1..count {
                if self.candidates[i].hard_rank < self.candidates[w].hard_rank {
                    w = i;
                }
            }
            w
        } else {
            post_winner.min(count - 1)
        };
        let wc = self.candidates[winner];

        // Agreement is the posterior mass (FULL) or unweighted candidate
        // fraction (SIMPLE) assigned to the winner's continuation byte.
        let agreement = if self.copypost_mode == COPYPOST_SIMPLE {
            let mut agree_count = 0u32;
            for i in 0..count {
                if self.candidates[i].byte == wc.byte {
                    agree_count += 1;
                }
            }
            agree_count * 4096 / count as u32
        } else {
            let mut mass = 0u32;
            for i in 0..count {
                if self.candidates[i].byte == wc.byte {
                    mass += self.candidates[i].pi_q12 as u32;
                }
            }
            mass.min(4096)
        };

        let base = confidence_ramp_q12(self.order, wc.len);
        let simple_margin = if count > 1 {
            let mut same = true;
            for i in 1..count {
                same &= self.candidates[i].byte == self.candidates[0].byte;
            }
            if same {
                4096
            } else {
                0
            }
        } else {
            4096
        };
        let effective_margin = if self.copypost_mode == COPYPOST_SIMPLE {
            simple_margin
        } else {
            margin
        };
        let hctx = hazard_context(wc.len, wc.distance, effective_margin, self.fail_ema_q12);
        let mut hazard = self.hazard_probability(base, hctx);
        if self.reanchor && self.in_recovery && self.recovery_stable < 3 {
            // The hard T3 path scales the exact-byte recovery confidence as
            // 0.5+(r-0.5)*3/4 for MINLEN_RM=3.  In copypost the hazard mass is
            // the corresponding copy-continuation confidence, so apply the
            // same centering in integer Q12.  Rust's truncating signed
            // division is part of this deterministic format rule.
            let centered = hazard as i32 - 2048;
            hazard = (2048 + centered * 3 / 4).clamp(1, 4096) as u32;
        }
        self.hazard_last_context = hctx;
        self.hazard_last_q12 = hazard;
        self.margin_last_q12 = effective_margin;
        self.agreement_last_q12 = agreement;

        self.pred_byte = wc.byte as i32;
        self.pred_distance = wc.distance;
        self.pred_len = wc.len;
        self.active_src_next = wc.next as isize;
        self.active_len = wc.len;
        self.active_distance = wc.distance;
        self.active_rep = self.have_recent_distance(wc.distance);
        self.byte_confidence = if self.copypost_mode == COPYPOST_SIMPLE {
            let mut confidence = self.confidence(wc.len);
            if self.reanchor && self.in_recovery && self.recovery_stable < 3 {
                confidence = 0.5 + (confidence - 0.5) * 0.75;
            }
            confidence
        } else {
            hazard as f64 / 4096.0
        };
        self.stat_predictions += 1;
        self.note_prediction_distance(wc.distance);
    }

    fn prepare_copypost<H: ByteHistoryStorage>(&mut self, key: u64, pos: usize, history: &H) {
        self.valid = pos >= self.order;
        self.key = key;
        self.pred_byte = -1;
        self.pred_len = 0;
        self.pred_distance = 0;
        self.byte_confidence = 0.0;
        self.stat_positions += 1;
        if !self.valid {
            self.candidate_count = 0;
            self.copypost_active = false;
            self.pending_posterior = None;
            return;
        }

        // Continuing candidates advance causally in lockstep with the target.
        // A candidate dropped at a byte boundary never returns in this run;
        // within a byte, prefix filtering in bit_p1/evidence is stateless.
        if self.copypost_active {
            let mut write = 0usize;
            for i in 0..self.candidate_count {
                let mut c = self.candidates[i];
                if c.alive && c.next < pos && c.next < history.len() {
                    if let Some(byte) = history.get(c.next) {
                        c.byte = byte;
                        self.candidates[write] = c;
                        write += 1;
                    }
                }
            }
            self.candidate_count = write;
            self.copypost_active = write != 0;
        }
        if !self.copypost_active {
            self.pending_posterior = None;
            self.activate_copypost_chain(key, pos, history);
        }
        self.finish_copypost_prepare();
    }

    #[inline]
    fn prefix_matches(byte: u8, bitpos: usize, partial: u8) -> bool {
        if bitpos == 0 {
            true
        } else {
            partial == (byte >> (8 - bitpos))
        }
    }

    fn simple_candidate_index(&self, bitpos: usize, partial: u8) -> Option<usize> {
        if !self.copypost_active {
            return None;
        }
        let mut best: Option<usize> = None;
        for i in 0..self.candidate_count {
            let c = &self.candidates[i];
            if !c.alive || !Self::prefix_matches(c.byte, bitpos, partial) {
                continue;
            }
            if best.map_or(true, |b| c.hard_rank < self.candidates[b].hard_rank) {
                best = Some(i);
            }
        }
        best
    }

    /// Marginalized continuation bit probability in Q12 under
    /// uniform_escape + copy_mass * sum_j pi_j delta(continuation_j).
    /// Prefix conditioning is exact: the uniform byte noise loses a factor
    /// two per matching prefix bit, while point-mass candidates either survive
    /// the prefix or drop out.
    fn full_bit_q12(&self, bitpos: usize, partial: u8) -> Option<u16> {
        if !self.copypost_active || self.candidate_count == 0 || bitpos >= 8 {
            return None;
        }
        let hazard = self.hazard_last_q12.min(4096);
        let copy_total = ((4096 - COPY_EPS_Q12) * hazard + 2048) / 4096;
        let uniform = 4096u64 - copy_total as u64;
        let scale = 1u64 << bitpos;
        let mut all = 0u64;
        let mut one = 0u64;
        for i in 0..self.candidate_count {
            let c = &self.candidates[i];
            if !c.alive || !Self::prefix_matches(c.byte, bitpos, partial) {
                continue;
            }
            // Keep the q12*q12 numerator unnormalized; a compensating factor
            // of 4096 is included in the uniform terms below, so it cancels.
            let mass = copy_total as u64 * c.pi_q12 as u64;
            all += mass * scale;
            if (c.byte >> (7 - bitpos)) & 1 != 0 {
                one += mass * scale;
            }
        }
        let den = uniform * 4096 + all;
        let num = uniform * 2048 + one;
        if den == 0 {
            return Some(2048);
        }
        Some((((num * 4096) + den / 2) / den).min(4096) as u16)
    }

    fn copypost_bit_p1(&self, bitpos: usize, partial: u8) -> Option<f64> {
        if self.copypost_mode == COPYPOST_FULL {
            return self
                .full_bit_q12(bitpos, partial)
                .map(|q| q as f64 / 4096.0);
        }
        let idx = self.simple_candidate_index(bitpos, partial)?;
        let cand = self.candidates[idx];
        // Same exact-byte posterior shape as the canonical expert, but the
        // selected candidate may change when the causal prefix eliminates the
        // original winner.  This is the simple multi-candidate comparison.
        const INV2POW: [f64; 8] = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125];
        let r = self.confidence(cand.len);
        let posterior = r / (r + (1.0 - r) * INV2POW[bitpos]);
        let p_matches_pred_bit = 0.5 + 0.5 * posterior;
        let pred_bit = (cand.byte >> (7 - bitpos)) & 1;
        Some(if pred_bit == 1 {
            p_matches_pred_bit
        } else {
            1.0 - p_matches_pred_bit
        })
    }

    #[allow(dead_code)]
    fn copypost_evidence(&self, bitpos: usize, partial: u8) -> CopyEvidence {
        let mut out = CopyEvidence {
            hazard_q12: self.hazard_last_q12.min(4096) as u16,
            margin_q12: self.margin_last_q12.min(4096) as u16,
            agreement_q12: self.agreement_last_q12.min(4096) as u16,
            ..CopyEvidence::default()
        };
        if !self.copypost_active || self.candidate_count == 0 || bitpos >= 8 {
            return out;
        }

        if self.copypost_mode == COPYPOST_FULL {
            let mut mass0 = 0u32;
            let mut mass1 = 0u32;
            let mut total = 0u32;
            let mut best = 0u32;
            let mut second = 0u32;
            for i in 0..self.candidate_count {
                let c = &self.candidates[i];
                if !c.alive || !Self::prefix_matches(c.byte, bitpos, partial) {
                    continue;
                }
                let mass = c.pi_q12 as u32;
                total += mass;
                if (c.byte >> (7 - bitpos)) & 1 != 0 {
                    mass1 += mass;
                } else {
                    mass0 += mass;
                }
                if mass > best {
                    second = best;
                    best = mass;
                } else if mass > second {
                    second = mass;
                }
            }
            if total == 0 {
                return out;
            }
            out.active = true;
            out.uncertain = mass0 != 0 && mass1 != 0;
            out.bit1_q12 = self.full_bit_q12(bitpos, partial).unwrap_or(2048);
            out.margin_q12 = if total == best {
                4096
            } else {
                (((best - second) * 4096 + total / 2) / total).min(4096) as u16
            };
            let bitmass = mass0.max(mass1);
            out.agreement_q12 = ((bitmass * 4096 + total / 2) / total).min(4096) as u16;
        } else {
            let mut n0 = 0u32;
            let mut n1 = 0u32;
            for i in 0..self.candidate_count {
                let c = &self.candidates[i];
                if !c.alive || !Self::prefix_matches(c.byte, bitpos, partial) {
                    continue;
                }
                if (c.byte >> (7 - bitpos)) & 1 != 0 {
                    n1 += 1;
                } else {
                    n0 += 1;
                }
            }
            let Some(idx) = self.simple_candidate_index(bitpos, partial) else {
                return out;
            };
            let cand = self.candidates[idx];
            out.active = true;
            out.uncertain = n0 != 0 && n1 != 0;
            let total = n0 + n1;
            out.agreement_q12 = if total == 0 {
                0
            } else {
                (n0.max(n1) * 4096 / total) as u16
            };
            out.margin_q12 = if out.uncertain { 0 } else { 4096 };
            out.hazard_q12 = confidence_ramp_q12(self.order, cand.len) as u16;
            let pred_bit = (cand.byte >> (7 - bitpos)) & 1;
            // Direct evidence only needs an oriented sign; approximate the
            // canonical exact-byte posterior in integer form.
            let r = confidence_ramp_q12(self.order, cand.len) as u64;
            let inv = 1u64 << bitpos;
            let post_num = r * inv;
            let post_den = r * inv + (4096 - r);
            let posterior_q12 = if post_den == 0 {
                0
            } else {
                (post_num * 4096 + post_den / 2) / post_den
            };
            let centered = 2048 + posterior_q12 / 2;
            out.bit1_q12 = if pred_bit == 1 {
                centered.min(4096) as u16
            } else {
                (4096u64 - centered).max(1) as u16
            };
        }
        let h = out.hazard_q12 as u32;
        let a = out.agreement_q12 as u32;
        out.strength_q32 = h * a * 256;
        out
    }

    fn update_copypost<H: ByteHistoryStorage>(&mut self, byte: u8, pos: usize, history: &H) {
        // Passive shadows observe the byte before the exact chain's normal
        // byte-boundary state transition.  Consequently arming a fresh shadow
        // later in this function cannot double-count the contradiction byte.
        self.update_shadow(byte);
        let mut correct_mask = 0u8;
        let mut any_correct = false;
        for i in 0..self.candidate_count {
            if self.candidates[i].alive && self.candidates[i].byte == byte {
                correct_mask |= 1 << i;
                any_correct = true;
            }
        }

        if self.pred_byte >= 0 {
            if byte as i32 == self.pred_byte {
                self.stat_correct += 1;
                self.note_correct_distance(self.pred_distance);
            } else {
                self.stat_mismatch += 1;
            }
        }

        if self.copypost_active {
            self.train_hazard(any_correct);
            let target = if any_correct { 4096u32 } else { 0 };
            self.fail_ema_q12 = (self.fail_ema_q12 * 7 + target + 4) >> 3;
        }
        // Activation-row posterior training is bitwise and happens causally in
        // observe_copypost_bit as the byte is revealed.  At byte end the row is
        // spent; subsequent continuation bytes are filtering/hazard evidence,
        // not fresh feature rows.
        self.pending_posterior = None;

        if any_correct {
            if self.reanchor && self.in_recovery {
                self.recovery_stable += 1;
                if self.recovery_stable >= 3 {
                    // MINLEN_RM=3: after three stable recovered bytes the copy
                    // is normal again and the backup is purged.  The copypost
                    // candidate itself continues as an ordinary chain member.
                    self.clear_backup();
                }
            }
            let mut mass = 0u32;
            for i in 0..self.candidate_count {
                if correct_mask & (1 << i) != 0 {
                    mass += self.candidates[i].pi_q12 as u32;
                }
            }
            let mut write = 0usize;
            for i in 0..self.candidate_count {
                if correct_mask & (1 << i) == 0 {
                    continue;
                }
                let mut c = self.candidates[i];
                c.next += 1;
                c.len += 1;
                if self.copypost_mode == COPYPOST_FULL && mass != 0 {
                    c.pi_q12 = (((c.pi_q12 as u32) * 4096 + mass / 2) / mass).min(4096) as u16;
                }
                self.stat_max_len = self.stat_max_len.max(c.len);
                self.candidates[write] = c;
                write += 1;
            }
            // Make the conditional posterior sum exactly one even after
            // independent rounding.  Residual goes to the first survivor;
            // scan order is deterministic and part of the format.
            if self.copypost_mode == COPYPOST_FULL && write != 0 {
                let sum: u32 = self.candidates[..write]
                    .iter()
                    .map(|c| c.pi_q12 as u32)
                    .sum();
                if sum != 4096 {
                    let first = self.candidates[0].pi_q12 as i32 + 4096i32 - sum as i32;
                    self.candidates[0].pi_q12 = first.clamp(1, 4096) as u16;
                }
            }
            self.candidate_count = write;
            self.copypost_active = write != 0;
        } else if self.copypost_active {
            self.note_failed_copy_distance();
            self.arm_shadow_from_copypost_candidates();
            self.candidate_count = 0;
            self.copypost_active = false;
            self.active_src_next = -1;
            self.active_len = 0;
            self.active_distance = 0;
            self.active_target_start = -1;
            self.active_rep = false;
            if self.reanchor && self.in_recovery {
                // A contradiction while already in recovery abandons both the
                // recovery candidate and the backup; it is not reprobed.
                self.clear_backup();
            }
        }

        if self.reanchor && self.backup_src >= 0 && !self.in_recovery {
            // Probe at every byte boundary while a backup survives.  If a
            // normal copypost chain is still alive, a hit merely consumes the
            // backup: paq/zmix candidate priority prefers the normal copy over
            // a recovery candidate.  Only an empty chain is reseeded.
            if let Some(idx) = self.probe_backup(byte, pos, history) {
                if self.copypost_active {
                    self.clear_backup();
                } else {
                    self.inject_copypost_recovery(idx, pos);
                }
            }
        }

        if self.valid {
            let start = pos - self.order;
            self.insert(self.key, start);
        }
    }

    #[inline]
    fn note_prediction_distance(&mut self, distance: usize) {
        if cfg!(feature = "match-diagnostics") {
            self.stat_max_distance = self.stat_max_distance.max(distance);
            if distance > 65536 {
                self.stat_far_predictions += 1;
            }
        }
    }

    #[inline]
    fn note_correct_distance(&mut self, distance: usize) {
        if cfg!(feature = "match-diagnostics") {
            self.stat_max_correct_distance = self.stat_max_correct_distance.max(distance);
            if distance > 65536 {
                self.stat_far_correct += 1;
            }
        }
    }

    fn set_prediction(&mut self, byte: u8, distance: usize, len: usize) {
        self.pred_byte = byte as i32;
        self.pred_distance = distance;
        self.pred_len = len;
        let mut confidence = self.confidence(len);
        if self.reanchor && self.in_recovery && self.recovery_stable < 3 {
            // MINLEN_RM=3: recovery evidence is useful before the copy has
            // re-established itself, but it is less reliable than a normal
            // continuation.  Shrink the excess over one-half by the measured
            // conservative 3/4 factor for the first three stable bytes.
            confidence = 0.5 + (confidence - 0.5) * 0.75;
        }
        self.byte_confidence = confidence;
        self.stat_predictions += 1;
        self.note_prediction_distance(distance);
    }

    fn prepare<H: ByteHistoryStorage>(&mut self, key: u64, pos: usize, history: &H) {
        if self.copypost_mode != COPYPOST_OFF {
            self.prepare_copypost(key, pos, history);
            self.prepare_shadow(pos, history);
            return;
        }
        self.valid = pos >= self.order;
        self.key = key;
        self.pred_byte = -1;
        self.pred_len = 0;
        self.pred_distance = 0;
        self.byte_confidence = 0.0;
        self.stat_positions += 1;
        if !self.valid {
            return;
        }

        if self.active_src_next >= 0 {
            let src = self.active_src_next as usize;
            if src < pos && src < history.len() {
                if let Some(byte) = history.get(src) {
                    self.set_prediction(byte, self.active_distance, self.active_len);
                    return;
                }
            }
            self.active_src_next = -1;
            self.active_len = 0;
            self.active_distance = 0;
            self.active_target_start = -1;
        }

        let current_start = pos - self.order;
        let Some(way_index) = self.find_way(key) else {
            return;
        };
        let way = &self.ways[way_index];
        let mut best_start = usize::MAX;
        let mut best_back = 0usize;
        let mut best_distance = 0usize;
        for ri in (0..way.len as usize).rev() {
            let cand = way.positions[ri] as usize;
            if cand >= current_start {
                continue;
            }
            let distance = current_start - cand;
            let lim = self.backward_cap.min(cand).min(current_start);
            let mut back = 0usize;
            while back < lim && history.bytes_eq(current_start - 1 - back, cand - 1 - back) {
                back += 1;
            }
            // Longer causal backward extension is the primary evidence.  Ties
            // keep the nearer candidate because iteration is newest-to-oldest;
            // an aligned-distance tie is preferred as a weak binary-structure
            // prior but never overrides a longer exact backward match.
            let aligned = distance & 3 == 0;
            let repeated = self.have_recent_distance(distance);
            let best_aligned = best_distance != 0 && (best_distance & 3) == 0;
            let best_repeated = best_distance != 0 && self.have_recent_distance(best_distance);
            if best_start == usize::MAX
                || back > best_back
                || (back == best_back && repeated && !best_repeated)
                || (back == best_back && repeated == best_repeated && aligned && !best_aligned)
            {
                best_start = cand;
                best_back = back;
                best_distance = distance;
            }
        }
        if best_start == usize::MAX {
            return;
        }
        let src_next = best_start + self.order;
        if src_next >= pos || src_next >= history.len() {
            return;
        }
        let Some(src_byte) = history.get(src_next) else {
            return;
        };
        self.active_src_next = src_next as isize;
        self.active_len = self.order + best_back;
        self.active_distance = best_distance;
        self.active_target_start = current_start as isize;
        self.active_rep = self.have_recent_distance(best_distance);
        self.stat_activations += 1;
        self.set_prediction(src_byte, best_distance, self.active_len);
    }

    #[inline]
    fn have_recent_distance(&self, distance: usize) -> bool {
        distance != 0 && self.recent_distances[..self.recent_len].contains(&distance)
    }

    #[inline]
    fn note_distance(&mut self, distance: usize) {
        if distance == 0 {
            return;
        }
        if let Some(i) = self.recent_distances[..self.recent_len]
            .iter()
            .position(|&d| d == distance)
        {
            self.recent_distances[..=i].rotate_right(1);
            return;
        }
        if self.recent_len < self.recent_distances.len() {
            self.recent_len += 1;
        }
        self.recent_distances[..self.recent_len].rotate_right(1);
        self.recent_distances[0] = distance;
    }

    #[inline]
    fn rep_evidence(&self) -> bool {
        self.pred_byte >= 0 && self.active_rep
    }

    #[inline]
    fn align_evidence(&self) -> bool {
        self.pred_byte >= 0 && self.pred_distance != 0 && (self.pred_distance & 3) == 0
    }

    #[inline]
    fn far_evidence(&self) -> bool {
        self.pred_byte >= 0 && self.pred_distance > 65536
    }

    /// Conditional P(next bit=1) under the copy hypothesis, or None when the
    /// expert is asleep.  A contradictory prefix puts it to sleep for the
    /// remainder of the byte: at that point the exact-byte copy hypothesis is
    /// already false, so continuing to emit the predicted byte's lower bits
    /// would only double-pay the endpoint error.
    fn bit_p1(&self, bitpos: usize, partial: u8) -> Option<f64> {
        if self.copypost_mode != COPYPOST_OFF {
            return self.copypost_bit_p1(bitpos, partial);
        }
        if self.pred_byte < 0 || bitpos >= 8 {
            return None;
        }
        let pred = self.pred_byte as u8;
        if bitpos != 0 {
            let pred_prefix = pred >> (8 - bitpos);
            if partial != pred_prefix {
                return None;
            }
        }
        // Exact-byte posterior after k matching prefix bits, assuming the
        // alternative is non-copy bit noise.  This deliberately avoids a hard
        // parse decision: it is only the shape of this expert's evidence.
        const INV2POW: [f64; 8] = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125];
        let r = self.byte_confidence;
        let posterior = r / (r + (1.0 - r) * INV2POW[bitpos]);
        let p_matches_pred_bit = 0.5 + 0.5 * posterior;
        let pred_bit = (pred >> (7 - bitpos)) & 1;
        Some(if pred_bit == 1 {
            p_matches_pred_bit
        } else {
            1.0 - p_matches_pred_bit
        })
    }

    fn update<H: ByteHistoryStorage>(&mut self, byte: u8, pos: usize, history: &H) {
        if self.copypost_mode != COPYPOST_OFF {
            self.update_copypost(byte, pos, history);
            return;
        }
        if self.pred_byte >= 0 {
            if byte as i32 == self.pred_byte {
                self.stat_correct += 1;
                self.note_correct_distance(self.pred_distance);
                if self.active_src_next >= 0 {
                    self.active_src_next += 1;
                    self.active_len += 1;
                    self.stat_max_len = self.stat_max_len.max(self.active_len);
                    if self.reanchor && self.in_recovery {
                        self.recovery_stable += 1;
                        if self.recovery_stable >= 3 {
                            // MINLEN_RM=3: after three stable recovered bytes
                            // the copy is normal again and the backup is purged.
                            self.clear_backup();
                        }
                    }
                }
            } else {
                self.stat_mismatch += 1;
                self.note_failed_copy_distance();
                self.clear_active();
            }
        }

        if self.reanchor && self.backup_src >= 0 && !self.in_recovery {
            if let Some(idx) = self.probe_backup(byte, pos, history) {
                if self.active_src_next < 0 {
                    // `idx` corresponds to the just-revealed target byte, so
                    // the next prediction starts one byte later.  The effective
                    // reanchored distance can differ by the indel shift.
                    self.active_src_next = (idx + 1) as isize;
                    self.active_len = self.backup_len;
                    self.active_distance = pos.saturating_sub(idx);
                    self.active_target_start = pos as isize;
                    self.active_rep = self.have_recent_distance(self.active_distance);
                    self.in_recovery = true;
                    self.recovery_stable = 0;
                } else {
                    // paq/zmix candidate priority prefers an already normal
                    // match over a recovery candidate.
                    self.clear_backup();
                }
            }
        }

        if self.valid {
            let start = pos - self.order;
            self.insert(self.key, start);
        }
    }

    fn shadow_report(&self) -> String {
        format!(
            "shadowact={} shadowpos={} shadowcorrect={} shadowmismatch={} shadowsubs={} shadowsupp={}",
            self.stat_shadow_activations,
            self.stat_shadow_positions,
            self.stat_shadow_correct,
            self.stat_shadow_mismatch,
            self.stat_shadow_substitutions,
            self.stat_shadow_suppressed,
        )
    }

    fn memory_bytes(&self) -> usize {
        // Logical fixed table bytes, excluding Vec object overhead.
        self.ways.len() * std::mem::size_of::<MatchWay>() + self.victims.len()
    }

    fn report(&self) -> String {
        let accuracy = if self.stat_predictions != 0 {
            self.stat_correct as f64 / self.stat_predictions as f64
        } else {
            0.0
        };
        if cfg!(feature = "match-diagnostics") {
            format!(
                "matchmem={}B activations={} predictions={} correct={} mismatch={} acc={:.4} maxlen={} maxdist={} maxcorrectdist={} farpred={} farcorrect={}",
                self.memory_bytes(),
                self.stat_activations,
                self.stat_predictions,
                self.stat_correct,
                self.stat_mismatch,
                accuracy,
                self.stat_max_len,
                self.stat_max_distance,
                self.stat_max_correct_distance,
                self.stat_far_predictions,
                self.stat_far_correct,
            )
        } else {
            format!(
                "matchmem={}B activations={} predictions={} correct={} mismatch={} acc={:.4} maxlen={}",
                self.memory_bytes(),
                self.stat_activations,
                self.stat_predictions,
                self.stat_correct,
                self.stat_mismatch,
                accuracy,
                self.stat_max_len,
            )
        }
    }
}

/// Mirror the base mixer's initial weight pattern into a crown2 companion
/// mixer: paq's uniform 128 for the memory-diet inputs and exactly zero for
/// every optional expert input, so companion mixtures begin with the same
/// cold-start geometry as the base mixer.
fn init_crown2_companion_weights(m: &mut BitMixer, wiki_active: bool) {
    for input in [
        MATCH_COPY,
        ALIGN4,
        ALIGN16,
        MATCH_REP,
        MATCH_ALIGN,
        MATCH_FAR,
        POS4,
        POS16,
        MATCH_SHORT,
        POS2_4,
        POS2_16,
        MATCH_MID,
        WORD_CUR,
        WORD_PREV,
        WORD_BIGRAM,
        WORD_CURPREV,
        TEXT_NEST,
        TEXT_TAG,
        TEXT_INDIRECT16,
        PPMD,
        WMATCH_CUR,
        WMATCH_CURPREV,
        WMATCH_BIGRAM,
        DBLIND_A,
        DBLIND_B,
        WORDIND_CUR,
        WORDIND_PREV,
        WORDIND_BIGRAM,
        DBLIND_C,
        WIKI_STEM_CUR,
        CM2_SPARSE8_CONF,
        CM2_PPMD_CONF,
        CM2_COPY_CONF,
        43,
        RECORD_COL,
        RECORD_VERT,
        SPARSE_DF,
        SPARSE_0F,
        DMC_TH32,
        DMC_TH128,
        DMC_TH512,
        DMC_ZERO_PAD,
        NUMERIC_LMS1_A,
        NUMERIC_LMS1_B,
        NUMERIC_LMS2_A,
        NUMERIC_LMS2_B,
        NUMERIC_LMS4_A,
        NUMERIC_LMS4_B,
        NUMERIC_H1_A,
        NUMERIC_H1_B,
        NUMERIC_H2_A,
        NUMERIC_H2_B,
        NUMERIC_H4_A,
        NUMERIC_H4_B,
        NUMERIC_VLIN_A,
        NUMERIC_VLIN_B,
        NUMERIC_WN_A,
        NUMERIC_WN_B,
        SHADOW_COPY,
        SHADOW_SHORT,
        SHADOW_MID,
        SHADOW_ZERO_PAD,
        LINE_COL_ABOVE_CLASS,
        LINE_COL_ABOVE_PREVCLASS,
        LINE_MATCH_ABOVE,
        LINE_LEN_COL_FIRST,
        LINE_XML_INDENT,
        LINE_PREVHASH_COL,
        CAP_CUR_IND,
        LINECAP_ZERO_PAD,
        GAP_CUR_LAST,
        GAP_GAP_PREV_LAST,
        GAP_JOINT_LEN,
        GAP_ZERO_PAD,
        XWORD_LINK,
        XWORD_HEADING,
        XWORD_EMPH,
        XWORD_ZERO_PAD,
        XMLATTR2_STATE_IN,
        XMLATTR2_ATTR_IN,
        XMLATTR2_PARENT_IN,
        XMLATTR2_CONTENT_IN,
        TYPESTREAM2_STEM_IN,
        TYPESTREAM2_TYPESEQ_IN,
        TYPESTREAM2_SENTENCE_IN,
        TYPESTREAM2_PARAGRAPH_IN,
        SYNSKEL_LANE0,
        SYNSKEL_LANE1,
        SYNSKEL_LANE2,
        SYNSKEL_LANE3,
        BALANCE_CLOSER,
        BALANCE_SEQ,
        BALANCE_QUOTE,
        BALANCE_DISTANCE,
        UTF8_SEQLEN,
        UTF8_LEADCLASS,
        UTF8_CPLOW,
        UTF8_SCRIPT,
        DOMAINKEY_FRAME_IN,
        DOMAINKEY_DIST_IN,
        DOMAINKEY_BIGRAM_IN,
        DOMAINKEY_SCOPE_IN,
        SAOSPEC_BNDREP_A_IN,
        SAOSPEC_BNDREP_B_IN,
        SAOSPEC_BNDCARRY_A_IN,
        SAOSPEC_BNDCARRY_B_IN,
        SAOSPEC_PMLOW_A_IN,
        SAOSPEC_PMLOW_B_IN,
        SAOSPEC_PMHIGH_A_IN,
        SAOSPEC_PMHIGH_B_IN,
    ] {
        m.set_initial_input_weight(input, 0);
    }
    if wiki_active {
        m.set_initial_input_weight(WIKI_STEM_PREV, 0);
    }
}

#[inline]
fn match_substrate(order: usize, diet2: bool) -> MatchCopyExpert {
    if diet2 {
        MatchCopyExpert::diet2(order)
    } else {
        MatchCopyExpert::new(order)
    }
}

#[inline]
fn match_substrate_with_copypost(
    order: usize,
    diet2: bool,
    backward_cap: usize,
    ways: usize,
    copypost_mode: u8,
    copypost_ablate: u8,
    reanchor: bool,
    subshadow: u8,
) -> MatchCopyExpert {
    let base = if diet2 {
        match_substrate(order, true)
    } else {
        MatchCopyExpert::with_level_options(order, backward_cap, ways)
    };
    let mut out = base.with_copypost(copypost_mode, copypost_ablate);
    out.set_reanchor(reanchor);
    out.set_subshadow(subshadow);
    out
}

#[inline]
fn position_bit_expert(
    shift: u32,
    use_prev: bool,
    diet2: bool,
    decay95: bool,
) -> PositionBitExpert {
    if decay95 {
        PositionBitExpert::decay95(shift, use_prev)
    } else if diet2 {
        PositionBitExpert::diet2(shift, use_prev)
    } else {
        PositionBitExpert::with_prev(shift, use_prev)
    }
}

/// Fixed-point bitwise mixer over the bounded-memory dieted context experts.
///
/// Expert probabilities are evaluated only on the binary interval needed at
/// the current bit node.  The interval masses are deterministic fp64 because
/// the underlying memory-diet expert coefficients are fp64; every quantity
/// entering the adaptive mixer and arithmetic coder is then quantized through
/// paq's integer 12-bit/logit representation.
pub struct DirectFixedPointByteMixer<H = FullByteHistory> {
    byte_mixer: ByteMixer,
    logit_mixer: PaqLogitMixer,
    stretch: [i16; 4096],
    parent: [f64; INTERVAL_RATIO_INPUTS],
    one: [f64; INTERVAL_RATIO_INPUTS],
    lo: usize,
    size: usize,
    mid: usize,
    bitpos: usize,
    partial_byte: u8,
    byte_prepared: bool,
    external: Option<Box<[f64; 256]>>,
    external_required: bool,
    ppmd: Option<PpmdExpert>,
    match_model: Option<MatchCopyExpert>,
    short_match_model: Option<MatchCopyExpert>,
    mid_match_model: Option<MatchCopyExpert>,
    align4: Option<PositionBitExpert>,
    align16: Option<PositionBitExpert>,
    pos4: Option<PositionBitExpert>,
    pos16: Option<PositionBitExpert>,
    pos2_4: Option<Pos2BitExpert>,
    pos2_16: Option<Pos2BitExpert>,
    text: Option<TextByteExperts>,
    wiki: Option<WikiCtxExperts>,
    bit_sse: Option<BitSse>,
    cm2_confidence: bool,
    // grand-v8 PPMD-confidence-row state.  The PPMD byte distribution cannot
    // change inside a byte, so its confidence bin is cached at bitpos zero;
    // this is a speed optimization, not a model difference.  The counts are
    // diagnostics only and never influence prediction or adaptation.
    confrows_ppmd: bool,
    ppmd_conf_bin: usize,
    confbin_counts: [u64; CONFIDENCE_BINS],
    // grand-v8 experimental-then-integrated binary-structure experts.  When
    // their feature bits are off these objects are absent and slots 44..=47
    // contribute exactly zero in every pre-v8-compatible stream.
    record: Option<RecordModelLite>,
    sparse_df: Option<SparseMatchExpert>,
    sparse_0f: Option<SparseMatchExpert>,
    // p74 adaptive suffix-state graphs.  This is present only in
    // byte10-bit-0x20 streams; otherwise slots 48..50 remain exactly zero.
    dmc: Option<DmcForestLite>,
    // p87 causal DMC/copy-conflict gate (chained-extension bit 0x02).  The count is
    // diagnostic only; the predicate itself uses solely pre-bit causal state.
    dmc_copy_gate: bool,
    dmc_copy_gate_bits: u64,
    // p73 numeric/structured-binary ResidualMap experts.  The object is absent
    // unless at least one numeric family is enabled; disabled family contexts
    // are skipped inside the model and their slots remain exact zeros.
    numeric: Option<NumericModel>,
    // p84 causal line/column indirect experts.  CAPSTATE lives inside
    // TextByteExperts because it keys the pre-existing lexical state rather
    // than duplicating it.
    linemodel: Option<LineModelLite>,
    // p88 GAPJOINT/XWORD lexical-capture byte experts.  These feed the
    // grand-v12-remapped slots 80..=87 and are absent when both families off.
    gapxword: Option<GapXWordExperts>,
    // grand-v13 structural/text passengers.  Absence is exact feature-off at
    // slots 96..=107; no lane aliases or mutates any incumbent expert state.
    synskel: Option<SynSkelExperts>,
    balance: Option<BalanceExperts>,
    utf8: Option<Utf8Experts>,
    // p134 sleeping u16 sample-domain residual family.  Absence is exact
    // feature-off at slots 108..=115; the stride-2 detector keeps inputs zero
    // until the u16 high-byte parity signature is causally established.
    u16res: Option<U16ResExperts>,
    // p144 sleeping numeric fixed-column family.  Absence is exact
    // feature-off at slots 124..=129; the strict cross-column detector keeps
    // inputs zero until exact replication and progression evidence coincide.
    numcol: Option<NumColExperts>,
    // p117 delimiter-triggered structural keyword/frame experts.  Absent
    // exactly when the byte18 DOMAINKEY feature bit is clear.
    domainkey: Option<DomainKeyExperts>,
    // grand-v15 structured-domain passengers.  OSDBROW and ZIPSTRUCT own
    // sleeping parser/table families here.  SAOSPEC lives inside RecordModelLite
    // because it deliberately reuses the canonical detector/ring.
    osdbrow: Option<OsdbRowExperts>,
    zipstruct: Option<ZipStructExperts>,
    crown2_lex: Option<Crown2Lexical>,
    wmatch_cur: Option<WordMatchExpert>,
    wmatch_curprev: Option<WordMatchExpert>,
    wmatch_bigram: Option<WordMatchExpert>,
    dblind_a: Option<DoubleIndirectExpert>,
    dblind_b: Option<DoubleIndirectExpert>,
    dblind_c: Option<DoubleIndirectExpert>,
    wordind_cur: Option<WordIndirectExpert>,
    wordind_prev: Option<WordIndirectExpert>,
    wordind_bigram: Option<WordIndirectExpert>,
    // crown2 item-4 multi-layer contextual mixer.  When enabled, the output
    // probability is produced by a second-layer mixer over the stretched
    // outputs of three layer-0 mixtures of the same expert inputs: the base
    // mixer (rate 7), a slow reference mixture (rate 2), and a
    // copy-regime-conditional mixture (rate 7, sixteen weight-vector
    // contexts).  This is the bounded integer analogue of cmix's multi-layer
    // contextual mixing stack.
    l0_slow: Option<BitMixer>,
    l0_copy: Option<BitMixer>,
    l1: Option<BitMixer>,
    conf_skip_margin: u16,
    copypost_enabled: bool,
    byte_confident: bool,
    info_mass: u8,
    byte_confident64: bool,
    byte_cost_q12: u32,
    last_final_p1: i32,
    iw_context_age64_o4: bool,
    path_valid: bool,
    // Performance-only memo of which dynamic binary experts were awake in
    // the masses_in_range evaluation for the current bit.  The evaluation
    // already had to compute that exact Option to form coherent interval
    // masses; reusing the presence bit avoids a second identical table
    // probe/division in the sleep gate.  It never influences model state.
    bit_awake: Cell<u64>,
    // Snapshot of the exact mixer inputs for the bit awaiting training.  One
    // shared snapshot replaces per-mixer copies; inputs are pure functions of
    // pre-bit state and cannot change before update_bit.
    pending_inputs: [i16; MIXER_INPUTS],
    pending_l1_inputs: [i16; 3],
    path3: SparsePathCounts,
    path4: SparsePathCounts,
    path8: SparsePathCounts,
    path16: SparsePathCounts,
    path32qs: Sparse32QSPathCounts,
    // Target-independent dyadic interval-count caches.  These are evaluation
    // caches only: continuation tables remain the authoritative causal model
    // state, and the integer regrouping cannot alter any count or downstream
    // fp64 operation.  `dyadic_valid` is reset and repopulated once per byte.
    dyadic_valid: u16,
    dyadic_table3: DyadicU32Cache,
    dyadic_table4: DyadicU32Cache,
    dyadic_table8: DyadicU32Cache,
    dyadic_table16: DyadicU32Cache,
    dyadic_q32: DyadicU64Cache,
    dyadic_text_cur: DyadicU32Cache,
    dyadic_text_prev: DyadicU32Cache,
    dyadic_text_bigram: DyadicU32Cache,
    dyadic_text_curprev: DyadicU32Cache,
    dyadic_text_nest: DyadicU32Cache,
    dyadic_text_tag: DyadicU32Cache,
    // Causal byte history exists only when the match substrate is enabled.
    // It is needed by both encoder and decoder and contains bytes before the
    // current position only; no future input bytes are visible to prepare().
    // Canonical streams use the unbounded vector-backed variant because copy
    // distances are not format-limited; bounded windows exist only for raw,
    // non-self-describing experiments.
    history: H,
    prev_byte: u8,
    prev2_byte: u8,
    prev3_byte: u8,
    // Encoder-only ideal-cost/copy-regime accounting.  These fields are
    // write-only diagnostic metadata with respect to the codec: no prediction,
    // update, container, or arithmetic-coder path reads them.  Decoder objects
    // leave cost_tracking false and therefore skip even the accounting.
    copy_regime_active: bool,
    copy_regime_wrong: bool,
    copy_regime_order: u8,
    cost_tracking: bool,
    cost_total_bits: f64,
    cost_bitpos_bits: [f64; 8],
    cost_copy_active_bits: f64,
    cost_copy_active_count: u64,
    cost_copy_correct_bits: f64,
    cost_copy_correct_count: u64,
    cost_copy_wrong_bits: f64,
    cost_copy_wrong_count: u64,
    cost_no_copy_bits: f64,
    cost_no_copy_count: u64,
}

impl DirectFixedPointByteMixer<FullByteHistory> {
    pub fn new() -> Self {
        Self::with_zoo32(false)
    }

    pub fn with_zoo32(zoo32: bool) -> Self {
        Self::with_options(zoo32, false)
    }

    pub fn with_options(zoo32: bool, external_required: bool) -> Self {
        Self::with_feature_options(zoo32, external_required, FixedFeatureOptions::legacy())
    }

    /// Construct the canonical model.  Canonical copy distances are unbounded,
    /// so this uses direct full-vector history with no runtime window-mode test.
    pub fn with_feature_options(
        zoo32: bool,
        external_required: bool,
        features: FixedFeatureOptions,
    ) -> Self {
        Self::with_history_storage(zoo32, external_required, features, FullByteHistory::new())
    }
}

impl<H: ByteHistoryStorage> DirectFixedPointByteMixer<H> {
    /// Construct a model over caller-selected history storage.  Windowed storage
    /// is not a canonical format mode; it is used only by the explicitly raw
    /// experimental streaming entry points.
    fn with_history_storage(
        zoo32: bool,
        external_required: bool,
        features: FixedFeatureOptions,
        history: H,
    ) -> Self {
        let mut logit_mixer = PaqLogitMixer::new(128);
        // New experts start at zero weight.  Because paq training depends on
        // the input rather than the old weight, useful evidence can grow these
        // weights quickly, while a harmful expert begins exactly neutral instead
        // of taxing the vulnerable cold-start region.  When a feature is off its
        // input is always zero, so these assignments are invisible in legacy
        // bitstreams.
        logit_mixer.set_initial_input_weight(MATCH_COPY, 0);
        logit_mixer.set_initial_input_weight(ALIGN4, 0);
        logit_mixer.set_initial_input_weight(ALIGN16, 0);
        logit_mixer.set_initial_input_weight(MATCH_REP, 0);
        logit_mixer.set_initial_input_weight(MATCH_ALIGN, 0);
        logit_mixer.set_initial_input_weight(MATCH_FAR, 0);
        logit_mixer.set_initial_input_weight(POS4, 0);
        logit_mixer.set_initial_input_weight(POS16, 0);
        logit_mixer.set_initial_input_weight(MATCH_SHORT, 0);
        logit_mixer.set_initial_input_weight(POS2_4, 0);
        logit_mixer.set_initial_input_weight(POS2_16, 0);
        logit_mixer.set_initial_input_weight(MATCH_MID, 0);
        logit_mixer.set_initial_input_weight(WORD_CUR, 0);
        logit_mixer.set_initial_input_weight(WORD_PREV, 0);
        logit_mixer.set_initial_input_weight(WORD_BIGRAM, 0);
        logit_mixer.set_initial_input_weight(WORD_CURPREV, 0);
        logit_mixer.set_initial_input_weight(TEXT_NEST, 0);
        logit_mixer.set_initial_input_weight(TEXT_TAG, 0);
        logit_mixer.set_initial_input_weight(TEXT_INDIRECT16, 0);
        logit_mixer.set_initial_input_weight(PPMD, 0);
        logit_mixer.set_initial_input_weight(WMATCH_CUR, 0);
        logit_mixer.set_initial_input_weight(WMATCH_CURPREV, 0);
        logit_mixer.set_initial_input_weight(WMATCH_BIGRAM, 0);
        logit_mixer.set_initial_input_weight(DBLIND_A, 0);
        logit_mixer.set_initial_input_weight(DBLIND_B, 0);
        logit_mixer.set_initial_input_weight(WORDIND_CUR, 0);
        logit_mixer.set_initial_input_weight(WORDIND_PREV, 0);
        logit_mixer.set_initial_input_weight(WORDIND_BIGRAM, 0);
        logit_mixer.set_initial_input_weight(DBLIND_C, 0);
        logit_mixer.set_initial_input_weight(WIKI_STEM_CUR, 0);
        logit_mixer.set_initial_input_weight(CM2_SPARSE8_CONF, 0);
        logit_mixer.set_initial_input_weight(CM2_PPMD_CONF, 0);
        logit_mixer.set_initial_input_weight(CM2_COPY_CONF, 0);
        // Slot 43 is reserved and remains zero-input in every format.
        logit_mixer.set_initial_input_weight(43, 0);
        logit_mixer.set_initial_input_weight(RECORD_COL, 0);
        logit_mixer.set_initial_input_weight(RECORD_VERT, 0);
        logit_mixer.set_initial_input_weight(SPARSE_DF, 0);
        logit_mixer.set_initial_input_weight(SPARSE_0F, 0);
        logit_mixer.set_initial_input_weight(DMC_TH32, 0);
        logit_mixer.set_initial_input_weight(DMC_TH128, 0);
        logit_mixer.set_initial_input_weight(DMC_TH512, 0);
        logit_mixer.set_initial_input_weight(DMC_ZERO_PAD, 0);
        for slot in NUMERIC_LMS1_A..=NUMERIC_WN_B {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in SHADOW_COPY..=SHADOW_ZERO_PAD {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in LINE_COL_ABOVE_CLASS..=LINECAP_ZERO_PAD {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in GAP_CUR_LAST..=XWORD_ZERO_PAD {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in XMLATTR2_STATE_IN..=TYPESTREAM2_PARAGRAPH_IN {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in SYNSKEL_LANE0..=UTF8_SCRIPT {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in U16RES_LIN_LOW_A..=XRAY2D_GAP_HIGH_FOLD_B {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in NUMCOL_REP_TABLE..=NUMCOL_CARRY_DIRECT {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in DOMAINKEY_FRAME_IN..=DOMAINKEY_SCOPE_IN {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        // Passenger-fidelity note: every new primary-mixer lane is zero initialized.
        // Companion crown2 zero initialization is intentionally asymmetric:
        // SAOSPEC's passenger branch zeroed its companion lanes, while OSDBROW
        // and ZIPSTRUCT deliberately did not.  Preserve that exact behavior.
        for slot in OSDBROW_FRAME_IN..=OSDBROW_NUMTEXT_IN {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in SAOSPEC_BNDREP_A_IN..=SAOSPEC_PMHIGH_B_IN {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        for slot in ZIP_SIG_IN..=ZIP_EXTRA_PAYLOAD_IN {
            logit_mixer.set_initial_input_weight(slot, 0);
        }
        if features.wiki_mask != 0 {
            // Slot 15 remains the external-hybrid lane when wiki is off.  In
            // the mutually exclusive wiki composition it is a zero-initialized
            // structural input exactly like the other p51 lanes.
            logit_mixer.set_initial_input_weight(WIKI_STEM_PREV, 0);
        }
        if features.preconditioner {
            logit_mixer.enable_canonical_preconditioner_with_stride(features.precond_stride);
        }
        let crown2 = features.crown2;
        let crown2_lex =
            (crown2 & (CROWN2_WORDMATCH | CROWN2_WORDIND) != 0).then(Crown2Lexical::new);
        assert!(features.text_prior_mode == 0 || features.text_prior_mode == 7);
        assert!(matches!(
            features.info_mass,
            INFOMASS_OFF | INFOMASS_PRESET36
        ));
        let mut byte_mixer =
            ByteMixer::with_profile_geometry(zoo32, features.diet_profile, features.diet2);
        if features.text_prior_mode == 7 {
            byte_mixer.install_zero_text_prior(1024);
        }
        Self {
            byte_mixer,
            logit_mixer,
            stretch: make_stretch(),
            parent: [0.0; INTERVAL_RATIO_INPUTS],
            one: [0.0; INTERVAL_RATIO_INPUTS],
            lo: 0,
            size: 256,
            mid: 128,
            bitpos: 0,
            partial_byte: 0,
            byte_prepared: false,
            external: None,
            external_required,
            ppmd: features.ppmd.then(PpmdExpert::new),
            match_model: (features.match_model && features.match_orders & 4 != 0).then(|| {
                match_substrate_with_copypost(
                    MATCH_ORDER,
                    features.diet2,
                    features.match_backward_cap,
                    features.match_ways,
                    features.copypost_mode,
                    features.copypost_ablate,
                    features.reanchor,
                    features.subshadow,
                )
            }),
            short_match_model: (features.match_model && features.match_orders & 1 != 0).then(
                || {
                    match_substrate_with_copypost(
                        SHORT_MATCH_ORDER,
                        features.diet2,
                        features.match_backward_cap,
                        features.match_ways,
                        features.copypost_mode,
                        features.copypost_ablate,
                        features.reanchor,
                        features.subshadow,
                    )
                },
            ),
            mid_match_model: (features.match_model && features.match_orders & 2 != 0).then(|| {
                match_substrate_with_copypost(
                    MID_MATCH_ORDER,
                    features.diet2,
                    features.match_backward_cap,
                    features.match_ways,
                    features.copypost_mode,
                    features.copypost_ablate,
                    features.reanchor,
                    features.subshadow,
                )
            }),
            align4: features
                .align4
                .then(|| position_bit_expert(2, true, features.diet2, features.count_decay95)),
            align16: features
                .align16
                .then(|| position_bit_expert(4, true, features.diet2, features.count_decay95)),
            pos4: features
                .align4
                .then(|| position_bit_expert(2, false, features.diet2, features.count_decay95)),
            pos16: features
                .align16
                .then(|| position_bit_expert(4, false, features.diet2, features.count_decay95)),
            pos2_4: {
                let spec = features.pos2lite;
                let sb = (spec / 10) as usize;
                let smask = spec % 10;
                if spec != 0 && smask & 1 != 0 && features.align4 {
                    Some(Pos2BitExpert::lite(2, sb))
                } else {
                    (features.align4 && !features.diet2).then(|| Pos2BitExpert::new(2))
                }
            },
            pos2_16: {
                let spec = features.pos2lite;
                let sb = (spec / 10) as usize;
                let smask = spec % 10;
                if spec != 0 && smask & 2 != 0 && features.align16 {
                    Some(Pos2BitExpert::lite(4, sb))
                } else {
                    (features.align16 && !features.diet2).then(|| Pos2BitExpert::new(4))
                }
            },
            text: (features.text_mask != 0 || features.capstate).then(|| {
                TextByteExperts::with_diet_decay_cap(
                    features.text_mask,
                    features.diet2,
                    features.count_decay95,
                    features.capstate,
                )
            }),
            wiki: (features.wiki_mask != 0
                || features.xmlattr_mask != 0
                || features.typestream_mask != 0)
                .then(|| {
                    WikiCtxExperts::new_with_extensions(
                        features.wiki_mask,
                        features.xmlattr_mask,
                        features.typestream_mask,
                    )
                }),
            bit_sse: if features.sse {
                Some(BitSse::with_variant(
                    features.sse_variant,
                    features.sse_cascade_geometry,
                    features.sse_cascade_qbits,
                    features.sse_cascade_stage_bits,
                ))
            } else {
                None
            },
            cm2_confidence: features.cm2_confidence,
            confrows_ppmd: features.confrows_ppmd,
            ppmd_conf_bin: 0,
            confbin_counts: [0; CONFIDENCE_BINS],
            record: features
                .record
                .then(|| RecordModelLite::new_with_saospec(features.saospec_mask)),
            sparse_df: features
                .sparsematch
                .then(|| SparseMatchExpert::new(0xDF, 5, 16)),
            sparse_0f: features
                .sparsematch
                .then(|| SparseMatchExpert::new(0x0F, 5, 16)),
            dmc: features
                .dmc
                .then(|| DmcForestLite::with_node_bits(features.dmc_node_bits as usize)),
            dmc_copy_gate: features.dmc_copy_gate,
            dmc_copy_gate_bits: 0,
            numeric: (features.numeric_lms || features.numeric_hand)
                .then(|| NumericModel::new(features.numeric_lms, features.numeric_hand)),
            linemodel: features.linemodel.then(LineModelLite::new),
            gapxword: (features.gapjoint || features.xword)
                .then(|| GapXWordExperts::new(features.gapjoint, features.xword)),
            synskel: (features.synskel_mode != SYNSKEL_OFF)
                .then(|| SynSkelExperts::new(features.synskel_mode)),
            balance: (features.balance_mask != BALANCE_OFF)
                .then(|| BalanceExperts::new(features.balance_mask)),
            utf8: (features.utf8_mask != UTF8_OFF).then(|| Utf8Experts::new(features.utf8_mask)),
            u16res: features
                .u16res
                .then(|| U16ResExperts::with_raster_mask(features.xray2d_mask)),
            numcol: (features.numcol_mask != NUMCOL_OFF)
                .then(|| NumColExperts::new(features.numcol_mask)),
            domainkey: (features.domainkey_mask != DOMAINKEY_OFF)
                .then(|| DomainKeyExperts::new(features.domainkey_mask)),
            osdbrow: features
                .osdbrow
                .then(|| OsdbRowExperts::new_with_mask(features.osdbrow_mask)),
            zipstruct: (features.zipstruct_mask != ZIPSTRUCT_OFF)
                .then(|| ZipStructExperts::new(features.zipstruct_mask)),
            wmatch_cur: (crown2 & CROWN2_WORDMATCH != 0).then(|| {
                if crown2 & CROWN2_WMATCHBIG != 0 {
                    WordMatchExpert::with_buckets(WordMatchKey::Cur, 1 << 18)
                } else {
                    WordMatchExpert::new(WordMatchKey::Cur)
                }
            }),
            wmatch_curprev: (crown2 & CROWN2_WORDMATCH != 0).then(|| {
                if crown2 & CROWN2_WMATCHBIG != 0 {
                    WordMatchExpert::with_buckets(WordMatchKey::CurPrev, 1 << 18)
                } else {
                    WordMatchExpert::new(WordMatchKey::CurPrev)
                }
            }),
            wmatch_bigram: (crown2 & CROWN2_WORDMATCH != 0).then(|| {
                if crown2 & CROWN2_WMATCHBIG != 0 {
                    WordMatchExpert::with_buckets(WordMatchKey::Bigram, 1 << 18)
                } else {
                    WordMatchExpert::new(WordMatchKey::Bigram)
                }
            }),
            // cmix double-indirect representatives beyond p26's {2,8,2,8}:
            // {1,8,1,8} is the shortest exact configuration and {1,8,3,8}
            // the deepest order-1 continuation fingerprint in cmix's list.
            dblind_a: (crown2 & CROWN2_DBLIND != 0)
                .then(|| DoubleIndirectExpert::new(1, 8, 1, 8, 1 << 16)),
            dblind_b: (crown2 & CROWN2_DBLIND != 0)
                .then(|| DoubleIndirectExpert::new(1, 8, 3, 8, 1 << 16)),
            dblind_c: (crown2 & CROWN2_DBLIND3 != 0)
                .then(|| DoubleIndirectExpert::new(2, 8, 1, 8, 1 << 16)),
            wordind_cur: (crown2 & CROWN2_WORDIND != 0)
                .then(|| WordIndirectExpert::new(WordIndirectKey::Cur, 1 << 16)),
            wordind_prev: (crown2 & CROWN2_WORDIND != 0)
                .then(|| WordIndirectExpert::new(WordIndirectKey::Prev, 1 << 16)),
            wordind_bigram: (crown2 & CROWN2_WORDIND != 0)
                .then(|| WordIndirectExpert::new(WordIndirectKey::PrevBigram, 1 << 16)),
            crown2_lex,
            l0_slow: (crown2 & CROWN2_MIXER2L != 0).then(|| {
                let mut m = BitMixer::new(MIXER_INPUTS, BIT_CONTEXTS, 128, 2);
                init_crown2_companion_weights(&mut m, features.wiki_mask != 0);
                m
            }),
            l0_copy: (crown2 & CROWN2_MIXER2L != 0).then(|| {
                let mut m = BitMixer::new(MIXER_INPUTS, 2 * BIT_CONTEXTS, 128, 7);
                init_crown2_companion_weights(&mut m, features.wiki_mask != 0);
                m
            }),
            l1: (crown2 & CROWN2_MIXER2L != 0)
                .then(|| BitMixer::new(3, MIXER_ROW_CONTEXTS, 128, 7)),
            conf_skip_margin: features.conf_skip_margin,
            copypost_enabled: features.match_model && features.copypost_mode != COPYPOST_OFF,
            byte_confident: true,
            info_mass: features.info_mass,
            byte_confident64: true,
            byte_cost_q12: 0,
            last_final_p1: 2048,
            iw_context_age64_o4: false,
            path_valid: false,
            bit_awake: Cell::new(0),
            pending_inputs: [0; MIXER_INPUTS],
            pending_l1_inputs: [0; 3],
            path3: SparsePathCounts::zero(),
            path4: SparsePathCounts::zero(),
            path8: SparsePathCounts::zero(),
            path16: SparsePathCounts::zero(),
            path32qs: Sparse32QSPathCounts::zero(),
            dyadic_valid: 0,
            dyadic_table3: [0; 256],
            dyadic_table4: [0; 256],
            dyadic_table8: [0; 256],
            dyadic_table16: [0; 256],
            dyadic_q32: [0; 256],
            dyadic_text_cur: [0; 256],
            dyadic_text_prev: [0; 256],
            dyadic_text_bigram: [0; 256],
            dyadic_text_curprev: [0; 256],
            dyadic_text_nest: [0; 256],
            dyadic_text_tag: [0; 256],
            history,
            prev_byte: 0,
            prev2_byte: 0,
            prev3_byte: 0,
            copy_regime_active: false,
            copy_regime_wrong: false,
            copy_regime_order: 0,
            cost_tracking: false,
            cost_total_bits: 0.0,
            cost_bitpos_bits: [0.0; 8],
            cost_copy_active_bits: 0.0,
            cost_copy_active_count: 0,
            cost_copy_correct_bits: 0.0,
            cost_copy_correct_count: 0,
            cost_copy_wrong_bits: 0.0,
            cost_copy_wrong_count: 0,
            cost_no_copy_bits: 0.0,
            cost_no_copy_count: 0,
        }
    }

    #[inline]
    fn awake_p1(&self, slot: usize, p1: Option<f64>) -> f64 {
        if let Some(p) = p1 {
            self.bit_awake.set(self.bit_awake.get() | (1u64 << slot));
            p
        } else {
            0.5
        }
    }

    #[inline]
    fn was_awake(&self, slot: usize) -> bool {
        self.bit_awake.get() & (1u64 << slot) != 0
    }

    /// Build the per-byte target-independent continuation-count caches.  The
    /// encoder already has plaintext-hinted path counts for the n-gram tables,
    /// so `include_model_rows` is true only for the unhinted/decoder path.
    /// Sleeping text rows have no plaintext-path cache and are gathered in
    /// both modes.  Every cache row is repopulated after that row's ordinary
    /// causal prepare() has run and before the first interval-mass query.
    fn prepare_dyadic_caches(&mut self, include_model_rows: bool) {
        self.dyadic_valid = 0;
        if include_model_rows {
            let diet = self.byte_mixer.diet_profile();
            let ppmd_active = self.ppmd.is_some();
            {
                let bm = &self.byte_mixer;
                let bo = &bm.backoff;
                if bo.mlecoef[3] != 0.0
                    && build_sparse_dyadic_u32(&mut self.dyadic_table3, &bo.table3, bo.slot3)
                {
                    self.dyadic_valid |= DYC_TABLE3;
                }
                if build_sparse_dyadic_u32(&mut self.dyadic_table4, &bm.table4, bo.slot4) {
                    self.dyadic_valid |= DYC_TABLE4;
                }
                // In PPMD streams the primary sparse8 lane is subordinated.
                // Its count is needed in such streams only when the CM2 lane
                // will actually consume it; otherwise the scan is dead work
                // and can be elided without changing any model value.
                let need_sparse8 = diet.use_table8()
                    && bm.sparse8.slot >= 0
                    && (!ppmd_active || (self.cm2_confidence && bm.sparse8.n >= 3));
                if need_sparse8
                    && build_sparse_dyadic_u32(&mut self.dyadic_table8, &bm.table8, bm.sparse8.slot)
                {
                    self.dyadic_valid |= DYC_TABLE8;
                }
                if !ppmd_active
                    && diet.use_table16()
                    && bm.sparse16.slot >= 0
                    && build_sparse_dyadic_u32(
                        &mut self.dyadic_table16,
                        &bm.table16,
                        bm.sparse16.slot,
                    )
                {
                    self.dyadic_valid |= DYC_TABLE16;
                }
                if bm.zoo32 && bm.sparse32qs.participating {
                    if let Some(table32) = bm.table32.as_ref() {
                        if build_sparse32qs_dyadic(
                            &mut self.dyadic_q32,
                            table32,
                            bm.sparse32qs.slot,
                        ) {
                            self.dyadic_valid |= DYC_Q32;
                        }
                    }
                }
            }
        }
        if let Some(text) = self.text.as_ref() {
            if text.cur.participating
                && build_sparse_dyadic_u32(
                    &mut self.dyadic_text_cur,
                    &text.table_cur,
                    text.cur.slot,
                )
            {
                self.dyadic_valid |= DYC_TEXT_CUR;
            }
            if text.prev.participating
                && build_sparse_dyadic_u32(
                    &mut self.dyadic_text_prev,
                    &text.table_prev,
                    text.prev.slot,
                )
            {
                self.dyadic_valid |= DYC_TEXT_PREV;
            }
            if text.bigram.participating
                && build_sparse_dyadic_u32(
                    &mut self.dyadic_text_bigram,
                    &text.table_bigram,
                    text.bigram.slot,
                )
            {
                self.dyadic_valid |= DYC_TEXT_BIGRAM;
            }
            if text.curprev.participating
                && build_sparse_dyadic_u32(
                    &mut self.dyadic_text_curprev,
                    &text.table_curprev,
                    text.curprev.slot,
                )
            {
                self.dyadic_valid |= DYC_TEXT_CURPREV;
            }
            if text.nest.participating
                && build_sparse_dyadic_u32(
                    &mut self.dyadic_text_nest,
                    &text.table_nest,
                    text.nest.slot,
                )
            {
                self.dyadic_valid |= DYC_TEXT_NEST;
            }
            if text.tag.participating
                && build_sparse_dyadic_u32(
                    &mut self.dyadic_text_tag,
                    &text.table_tag,
                    text.tag.slot,
                )
            {
                self.dyadic_valid |= DYC_TEXT_TAG;
            }
        }
    }

    #[inline]
    fn sparse_count_maybe_dyadic(
        &self,
        valid: u16,
        cache: &DyadicU32Cache,
        table: &SparseCountTable,
        slot: isize,
        lo: usize,
        hi: usize,
    ) -> u32 {
        if self.dyadic_valid & valid != 0 {
            cache[dyadic_index(lo, hi, self.bitpos, self.partial_byte)]
        } else {
            sparse_count_range(table, slot, lo, hi)
        }
    }

    #[inline]
    fn sleeping_mass_maybe_dyadic(
        &self,
        expert: &SleepingByteExpert,
        table: &SparseCountTable,
        valid: u16,
        cache: &DyadicU32Cache,
        backoff_mass: f64,
        lo: usize,
        hi: usize,
    ) -> f64 {
        if !expert.participating || expert.slot < 0 {
            return 0.0;
        }
        let count = self.sparse_count_maybe_dyadic(valid, cache, table, expert.slot, lo, hi);
        sleeping_byte_mass_from_count(expert, backoff_mass, count)
    }

    /// Compute the memory-diet byte experts' masses in byte-value interval [lo,hi).
    /// Unused optional mixer inputs remain exactly zero.  `path` is present
    /// only in the encoder, where the plaintext byte legally selects which
    /// aligned high-child interval will be needed next; it never selects a
    /// different numerical model.
    fn masses_in_range_impl(
        &self,
        lo: usize,
        hi: usize,
        path: Option<PathRange>,
    ) -> [f64; INTERVAL_RATIO_INPUTS] {
        let bm = &self.byte_mixer;
        let bo = &bm.backoff;
        let diet = bm.diet_profile();
        let len = (hi - lo) as f64;
        self.bit_awake.set(0);
        // In ppmd streams the escape cascade already blends the shared
        // order-4/8/16 count evidence with zero-frequency escape estimation.
        // Their old fixed-alpha direct mixer inputs are therefore suppressed
        // as a format-level subordination rule; the tables themselves remain
        // live for backoff, exact-match, and cascade state.
        let ppmd_active = self.ppmd.is_some();

        // Zero-order prior mass.  alpha=0.25 exactly, so the numerator needs
        // only an integer count sum plus len/4.
        // The three dense backoff rows are scanned over exactly the same
        // interval.  Integer interval sums are associative, so one fused NEON
        // pass is exactly the three independent scalar sums while touching
        // each row only once per node.
        let base1 = bo.k1 << 8;
        let (c1, c2, zcounts) = crate::simd::sum_dense_node_ranges(
            &bo.count1[base1..base1 + 256],
            bm.dense2.row_slice(bo.k2),
            &bm.zero_counts,
            lo,
            hi,
        );
        let zmass = (zcounts as f64 + 0.25 * len) / (bm.zero_total as f64 + 64.0);
        let mut backoff_mass = bo.base_coeff * zmass;

        if bo.mlecoef[1] != 0.0 {
            backoff_mass += bo.mlecoef[1] * c1 as f64;
        }
        if bo.mlecoef[2] != 0.0 {
            backoff_mass += bo.mlecoef[2] * c2 as f64;
        }
        if bo.mlecoef[3] != 0.0 {
            let c3 = match path {
                Some(PathRange::Full) => self.path3.full,
                Some(PathRange::HighChild(depth)) => self.path3.high[depth],
                None => self.sparse_count_maybe_dyadic(
                    DYC_TABLE3,
                    &self.dyadic_table3,
                    &bo.table3,
                    bo.slot3,
                    lo,
                    hi,
                ),
            };
            backoff_mass += bo.mlecoef[3] * c3 as f64;
        }
        // Backoff order-4 and sparse order-4 probe exactly the same key in the
        // same table.  Evaluate the interval count once and reuse the identical
        // integer for both coefficients.
        let c4 = match path {
            Some(PathRange::Full) => self.path4.full,
            Some(PathRange::HighChild(depth)) => self.path4.high[depth],
            None => self.sparse_count_maybe_dyadic(
                DYC_TABLE4,
                &self.dyadic_table4,
                &bm.table4,
                bo.slot4,
                lo,
                hi,
            ),
        };
        if bo.mlecoef[4] != 0.0 {
            backoff_mass += bo.mlecoef[4] * c4 as f64;
        }

        let mut out = [0.0f64; INTERVAL_RATIO_INPUTS];
        if diet.use_table4() {
            out[EXACT4] = exact_mass(&bm.exact4, backoff_mass, lo, hi);
        }
        if diet.use_table8() {
            out[EXACT8] = exact_mass(&bm.exact8, backoff_mass, lo, hi);
        }
        if diet.use_table16() {
            out[EXACT16] = exact_mass(&bm.exact16, backoff_mass, lo, hi);
        }

        out[SPARSE2] = bm.sparse2.base_coeff * backoff_mass;
        if bm.sparse2.slot >= 0 {
            out[SPARSE2] += c2 as f64 / bm.sparse2.den;
        }
        if !ppmd_active && diet.use_table4() {
            out[SPARSE4] = bm.sparse4.base_coeff * backoff_mass;
            if bm.sparse4.slot >= 0 {
                debug_assert_eq!(bm.sparse4.slot, bo.slot4);
                out[SPARSE4] += c4 as f64 / bm.sparse4.den;
            }
        }
        if diet.use_table8() {
            let mut sparse8_mass = bm.sparse8.base_coeff * backoff_mass;
            // With PPMD active the primary sparse8 output is deliberately
            // subordinated.  The count is then read only by a mature CM2 side
            // input; outside that case the scan is dead work and skipping it
            // cannot change any mixer-visible value.
            let need_c8 = bm.sparse8.slot >= 0
                && (!ppmd_active || (self.cm2_confidence && bm.sparse8.n >= 3));
            if need_c8 {
                let c8 = match path {
                    Some(PathRange::Full) => self.path8.full,
                    Some(PathRange::HighChild(depth)) => self.path8.high[depth],
                    None => self.sparse_count_maybe_dyadic(
                        DYC_TABLE8,
                        &self.dyadic_table8,
                        &bm.table8,
                        bm.sparse8.slot,
                        lo,
                        hi,
                    ),
                };
                sparse8_mass += c8 as f64 / bm.sparse8.den;
            }
            if !ppmd_active {
                out[SPARSE8] = sparse8_mass;
            }
            if self.cm2_confidence && bm.sparse8.n >= 3 {
                // In PPMD streams the primary sparse8 input remains deliberately
                // subordinated at zero.  This is a separate uncertainty-gated
                // probe of the underlying order-8 count evidence.
                out[CM2_SPARSE8_CONF] = sparse8_mass;
            }
        }
        if !ppmd_active && diet.use_table16() {
            out[SPARSE16] = bm.sparse16.base_coeff * backoff_mass;
            if bm.sparse16.slot >= 0 {
                let c16 = match path {
                    Some(PathRange::Full) => self.path16.full,
                    Some(PathRange::HighChild(depth)) => self.path16.high[depth],
                    None => self.sparse_count_maybe_dyadic(
                        DYC_TABLE16,
                        &self.dyadic_table16,
                        &bm.table16,
                        bm.sparse16.slot,
                        lo,
                        hi,
                    ),
                };
                out[SPARSE16] += c16 as f64 / bm.sparse16.den;
            }
        }
        if bm.zoo32 && bm.sparse32qs.participating {
            if let Some(table32) = bm.table32.as_ref() {
                out[SPARSE32QS] = bm.sparse32qs.base_coeff * backoff_mass;
                let q32 = match path {
                    Some(PathRange::Full) => self.path32qs.full,
                    Some(PathRange::HighChild(depth)) => self.path32qs.high[depth],
                    None => {
                        if self.dyadic_valid & DYC_Q32 != 0 {
                            self.dyadic_q32[dyadic_index(lo, hi, self.bitpos, self.partial_byte)]
                                as f64
                        } else {
                            sparse32qs_count_range(table32, bm.sparse32qs.slot, lo, hi)
                        }
                    }
                };
                out[SPARSE32QS] += q32 / bm.sparse32qs.den;
            }
        }
        out[BACKOFF] = backoff_mass;
        if let Some(ppmd) = self.ppmd.as_ref() {
            // The cascade distribution is strictly positive and normalized.
            // Interval mass is the ascending-order partial sum, identical on
            // the encoder-hinted and decoder paths.
            let dist = ppmd.dist();
            let mut s = 0.0f64;
            for &x in &dist[lo..hi] {
                s += x;
            }
            out[PPMD] = s;
        }
        if let Some(text) = self.text.as_ref() {
            out[WORD_CUR] = self.sleeping_mass_maybe_dyadic(
                &text.cur,
                &text.table_cur,
                DYC_TEXT_CUR,
                &self.dyadic_text_cur,
                backoff_mass,
                lo,
                hi,
            );
            out[WORD_PREV] = self.sleeping_mass_maybe_dyadic(
                &text.prev,
                &text.table_prev,
                DYC_TEXT_PREV,
                &self.dyadic_text_prev,
                backoff_mass,
                lo,
                hi,
            );
            out[WORD_BIGRAM] = self.sleeping_mass_maybe_dyadic(
                &text.bigram,
                &text.table_bigram,
                DYC_TEXT_BIGRAM,
                &self.dyadic_text_bigram,
                backoff_mass,
                lo,
                hi,
            );
            out[WORD_CURPREV] = self.sleeping_mass_maybe_dyadic(
                &text.curprev,
                &text.table_curprev,
                DYC_TEXT_CURPREV,
                &self.dyadic_text_curprev,
                backoff_mass,
                lo,
                hi,
            );
            out[TEXT_NEST] = self.sleeping_mass_maybe_dyadic(
                &text.nest,
                &text.table_nest,
                DYC_TEXT_NEST,
                &self.dyadic_text_nest,
                backoff_mass,
                lo,
                hi,
            );
            out[TEXT_TAG] = self.sleeping_mass_maybe_dyadic(
                &text.tag,
                &text.table_tag,
                DYC_TEXT_TAG,
                &self.dyadic_text_tag,
                backoff_mass,
                lo,
                hi,
            );
        }
        if let Some(gx) = self.gapxword.as_ref() {
            out[IV_GAP_CUR_LAST] = GapXWordExperts::mass(
                &gx.gap_cur_last,
                &gx.table_gap_cur_last,
                backoff_mass,
                lo,
                hi,
            );
            out[IV_GAP_GAP_PREV_LAST] = GapXWordExperts::mass(
                &gx.gap_gap_prev_last,
                &gx.table_gap_gap_prev_last,
                backoff_mass,
                lo,
                hi,
            );
            out[IV_GAP_JOINT_LEN] = GapXWordExperts::mass(
                &gx.gap_joint_len,
                &gx.table_gap_joint_len,
                backoff_mass,
                lo,
                hi,
            );
            out[IV_XWORD_LINK] =
                GapXWordExperts::mass(&gx.x_link, &gx.table_x_link, backoff_mass, lo, hi);
            out[IV_XWORD_HEADING] =
                GapXWordExperts::mass(&gx.x_heading, &gx.table_x_heading, backoff_mass, lo, hi);
            out[IV_XWORD_EMPH] =
                GapXWordExperts::mass(&gx.x_emph, &gx.table_x_emph, backoff_mass, lo, hi);
        }
        if let Some(ext) = self.external.as_ref() {
            out[EXTERNAL] = ext[lo..hi].iter().sum();
        }

        // Dynamic bit-tree experts are represented by a coherent product of
        // binary conditional probabilities along the coded prefix.  At the
        // byte root their parent mass is one.  At each child node the upper-half
        // mass is parent*P(bit=1); the generic reveal update then leaves
        // parent*P(bit=0) or parent*P(bit=1) on the selected path.  Only ratios
        // enter quantization, so this is exactly the desired binary expert
        // input without materializing 256 byte probabilities.  Sleeping
        // experts use p=1/2 for mass bookkeeping but are forced to an exactly
        // zero mixer input in bit_prob().
        let root = lo == 0 && hi == 256;
        if let Some(mm) = self.match_model.as_ref() {
            if root {
                out[MATCH_COPY] = 1.0;
                out[MATCH_REP] = 1.0;
                out[MATCH_ALIGN] = 1.0;
                out[MATCH_FAR] = 1.0;
            } else {
                let p1 = self.awake_p1(MATCH_COPY, mm.bit_p1(self.bitpos, self.partial_byte));
                out[MATCH_COPY] = self.parent[MATCH_COPY] * p1;
                out[MATCH_REP] = self.parent[MATCH_REP] * p1;
                out[MATCH_ALIGN] = self.parent[MATCH_ALIGN] * p1;
                out[MATCH_FAR] = self.parent[MATCH_FAR] * p1;
            }
        }
        if self.cm2_confidence {
            if let Some(ppmd) = self.ppmd.as_ref() {
                // Only duplicate cascade evidence after orders >=4 consume a
                // meaningful fraction of the unit cascade mass; below that the
                // distribution is mostly low-order/backoff smoothing.
                if ppmd.high_order_mass() >= 0.25 {
                    out[CM2_PPMD_CONF] = out[PPMD];
                }
            }
            if let Some(mm) = self.match_model.as_ref() {
                // Order-8 length twenty is approximately the 0.90 point on the
                // rational byte-copy confidence ramp.  Immature copy hypotheses
                // remain visible only through the primary input.
                if mm.pred_byte >= 0 && mm.active_len >= MATCH_ORDER + 12 {
                    out[CM2_COPY_CONF] = out[MATCH_COPY];
                }
            }
        }
        if let Some(mm) = self.short_match_model.as_ref() {
            if root {
                out[MATCH_SHORT] = 1.0;
            } else {
                let p1 = self.awake_p1(MATCH_SHORT, mm.bit_p1(self.bitpos, self.partial_byte));
                out[MATCH_SHORT] = self.parent[MATCH_SHORT] * p1;
            }
        }
        if let Some(mm) = self.mid_match_model.as_ref() {
            if root {
                out[MATCH_MID] = 1.0;
            } else {
                let p1 = self.awake_p1(MATCH_MID, mm.bit_p1(self.bitpos, self.partial_byte));
                out[MATCH_MID] = self.parent[MATCH_MID] * p1;
            }
        }
        if let Some(align) = self.align4.as_ref() {
            if root {
                out[ALIGN4] = 1.0;
            } else {
                let p1 = self.awake_p1(
                    ALIGN4,
                    align.bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.bitpos,
                        self.partial_byte,
                    ),
                );
                out[ALIGN4] = self.parent[ALIGN4] * p1;
            }
        }
        if let Some(align) = self.align16.as_ref() {
            if root {
                out[ALIGN16] = 1.0;
            } else {
                let p1 = self.awake_p1(
                    ALIGN16,
                    align.bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.bitpos,
                        self.partial_byte,
                    ),
                );
                out[ALIGN16] = self.parent[ALIGN16] * p1;
            }
        }
        if let Some(posexp) = self.pos4.as_ref() {
            if root {
                out[POS4] = 1.0;
            } else {
                let p1 = self.awake_p1(
                    POS4,
                    posexp.bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.bitpos,
                        self.partial_byte,
                    ),
                );
                out[POS4] = self.parent[POS4] * p1;
            }
        }
        if let Some(posexp) = self.pos16.as_ref() {
            if root {
                out[POS16] = 1.0;
            } else {
                let p1 = self.awake_p1(
                    POS16,
                    posexp.bit_p1(
                        self.byte_mixer.position(),
                        self.prev_byte,
                        self.bitpos,
                        self.partial_byte,
                    ),
                );
                out[POS16] = self.parent[POS16] * p1;
            }
        }
        for (expert, slot) in [
            (self.pos2_4.as_ref(), POS2_4),
            (self.pos2_16.as_ref(), POS2_16),
        ] {
            if let Some(p2) = expert {
                if root {
                    out[slot] = 1.0;
                } else {
                    let p1 = self.awake_p1(slot, p2.bit_p1(self.bitpos, self.partial_byte));
                    out[slot] = self.parent[slot] * p1;
                }
            }
        }
        // Crown2 word-match copy experts use the same coherent binary
        // parent-product representation as the byte-order copy experts.  The
        // double-indirect and sparse-word indirect experts are per-bit binary
        // experts and bypass the interval-mass path exactly like the p26
        // indirect expert.
        for (expert, slot) in [
            (self.wmatch_cur.as_ref(), WMATCH_CUR),
            (self.wmatch_curprev.as_ref(), WMATCH_CURPREV),
            (self.wmatch_bigram.as_ref(), WMATCH_BIGRAM),
        ] {
            if let Some(wm) = expert {
                if root {
                    out[slot] = 1.0;
                } else {
                    let p1 = self.awake_p1(slot, wm.bit_p1(self.bitpos));
                    out[slot] = self.parent[slot] * p1;
                }
            }
        }
        out
    }

    #[inline]
    fn masses_in_range(&self, lo: usize, hi: usize) -> [f64; INTERVAL_RATIO_INPUTS] {
        self.masses_in_range_impl(lo, hi, None)
    }

    #[inline]
    fn masses_in_encode_path(
        &self,
        lo: usize,
        hi: usize,
        range: PathRange,
    ) -> [f64; INTERVAL_RATIO_INPUTS] {
        debug_assert!(self.path_valid);
        self.masses_in_range_impl(lo, hi, Some(range))
    }

    /// Byte-boundary preparation for the crown2 context experts.  Keys are
    /// computed from the causal lexical state, which at this point describes
    /// only bytes before the current position.  The same sequence runs in
    /// encoder and decoder.
    fn prepare_crown2(&mut self) {
        if self.crown2_lex.is_none() && self.dblind_a.is_none() {
            return;
        }
        let pos = self.byte_mixer.position();
        if let Some(lex) = self.crown2_lex {
            let key_cur = WordMatchExpert::context_key(WordMatchKey::Cur, &lex);
            let key_curprev = WordMatchExpert::context_key(WordMatchKey::CurPrev, &lex);
            let key_bigram = WordMatchExpert::context_key(WordMatchKey::Bigram, &lex);
            if let Some(wm) = self.wmatch_cur.as_mut() {
                wm.prepare(key_cur, pos, &self.history);
            }
            if let Some(wm) = self.wmatch_curprev.as_mut() {
                wm.prepare(key_curprev, pos, &self.history);
            }
            if let Some(wm) = self.wmatch_bigram.as_mut() {
                wm.prepare(key_bigram, pos, &self.history);
            }
            if let Some(wi) = self.wordind_cur.as_mut() {
                wi.prepare_context(&lex);
            }
            if let Some(wi) = self.wordind_prev.as_mut() {
                wi.prepare_context(&lex);
            }
            if let Some(wi) = self.wordind_bigram.as_mut() {
                wi.prepare_context(&lex);
            }
        }
    }

    /// Highest-precision active byte-order copy prediction at this bit node.
    /// Order 8 is preferred, then order 6, then order 4.  This read-only probe
    /// is used by encoder diagnostics and by the causal DMC conflict gate;
    /// model inputs continue to use each substrate independently exactly as before.
    fn copy_regime_p1_order(&self, bitpos: usize, partial: u8) -> Option<(f64, u8)> {
        if let Some(mm) = self.match_model.as_ref() {
            if let Some(p) = mm.bit_p1(bitpos, partial) {
                return Some((p, MATCH_ORDER as u8));
            }
        }
        if let Some(mm) = self.mid_match_model.as_ref() {
            if let Some(p) = mm.bit_p1(bitpos, partial) {
                return Some((p, MID_MATCH_ORDER as u8));
            }
        }
        if let Some(mm) = self.short_match_model.as_ref() {
            if let Some(p) = mm.bit_p1(bitpos, partial) {
                return Some((p, SHORT_MATCH_ORDER as u8));
            }
        }
        None
    }

    /// Detailed form of the same highest-precision copy probe used by the
    /// interference measurement.  The returned tuple is probability, order,
    /// byte-copy hazard, posterior margin, and byte agreement.  All fields are
    /// strictly causal at the current bit node; encoder and decoder compute
    /// them from the same already-revealed prefix and model tables.
    fn copy_regime_detailed(&self, bitpos: usize, partial: u8) -> Option<(f64, u8, u16, u16, u16)> {
        let probe = |mm: &MatchCopyExpert, order: usize| {
            mm.bit_p1(bitpos, partial).map(|p| {
                (
                    p,
                    order as u8,
                    mm.hazard_last_q12.min(4096) as u16,
                    mm.margin_last_q12.min(4096) as u16,
                    mm.agreement_last_q12.min(4096) as u16,
                )
            })
        };
        if let Some(mm) = self.match_model.as_ref() {
            if let Some(x) = probe(mm, MATCH_ORDER) {
                return Some(x);
            }
        }
        if let Some(mm) = self.mid_match_model.as_ref() {
            if let Some(x) = probe(mm, MID_MATCH_ORDER) {
                return Some(x);
            }
        }
        if let Some(mm) = self.short_match_model.as_ref() {
            if let Some(x) = probe(mm, SHORT_MATCH_ORDER) {
                return Some(x);
            }
        }
        None
    }

    /// Causal byte-boundary copy regime for encoder-side cost anatomy.  Exact
    /// copy-wrongness is unknowable before the plaintext byte is revealed;
    /// copy-active is the honest decodable superset.  The resulting labels are
    /// never consulted by the model.
    fn prepare_copy_regime(&mut self) {
        self.copy_regime_wrong = false;
        if let Some((_p, order)) = self.copy_regime_p1_order(0, 0) {
            self.copy_regime_active = true;
            self.copy_regime_order = order;
        } else {
            self.copy_regime_active = false;
            self.copy_regime_order = 0;
        }
    }

    /// Ex-post operational copy-wrong bit label: the highest-precision active
    /// copy hypothesis pointed the other way.  Balanced exact-one-half
    /// marginal predictions are unknown rather than wrong, matching the prior
    /// cost-anatomy convention.
    fn observe_copy_regime_bit(&mut self, bit: u8, copy_p1: Option<(f64, u8)>) {
        if !self.copy_regime_active || self.copy_regime_wrong {
            return;
        }
        if let Some((p, _order)) = copy_p1 {
            if (p > 0.5 && bit == 0) || (p < 0.5 && bit == 1) {
                self.copy_regime_wrong = true;
            }
        }
    }

    /// Capture the causal order-4 exact-match recurrence gate used by
    /// information-mass preset 36.  `prepare_keys_only` has already resolved
    /// the same table slot; age is measured between context start positions.
    fn prepare_infomass_gate(&mut self) {
        self.iw_context_age64_o4 = false;
        if self.info_mass == INFOMASS_OFF {
            return;
        }
        let pos = self.byte_mixer.position();
        if pos < SHORT_MATCH_ORDER || !self.byte_mixer.diet_profile().use_table4() {
            return;
        }
        let slot = self.byte_mixer.exact4.slot;
        if slot < 0 {
            return;
        }
        let stored = self.byte_mixer.table4.position(slot as usize);
        if stored == 0 {
            return;
        }
        let current_start = pos - SHORT_MATCH_ORDER;
        let previous_start = (stored - 1) as usize;
        if previous_start <= current_start {
            self.iw_context_age64_o4 = current_start - previous_start <= 64;
        }
    }

    /// Final causal integer multiplicity for preset 36: mass 2 only for a
    /// byte costing at least 8 bits whose order-4 context recurs within 64
    /// positions; mass 0 when every bit was already correct within margin 64;
    /// otherwise unit mass.  The first eight positions always use unit mass.
    fn iw_count_mass(&self) -> u8 {
        if self.info_mass == INFOMASS_OFF || self.byte_mixer.position() < MATCH_ORDER {
            return 1;
        }
        let high_cost = self.byte_cost_q12 >= 8 * 4096;
        if high_cost && self.iw_context_age64_o4 {
            2
        } else if self.byte_confident64 {
            0
        } else {
            1
        }
    }

    /// Byte-boundary preparation for positional order-2 experts.  This is the
    /// same byte-invariant deactivation/caching discipline as the indirect
    /// experts: the causal position and two previous bytes are constant for
    /// all eight bits, so the dense row base is computed once per byte.
    fn prepare_pos2_rows(&mut self) {
        if self.pos2_4.is_none() && self.pos2_16.is_none() {
            return;
        }
        let pos = self.byte_mixer.position();
        let prev = self.prev_byte;
        let prev2 = self.prev2_byte;
        if let Some(p2) = self.pos2_4.as_mut() {
            p2.prepare_byte(pos, prev, prev2);
        }
        if let Some(p2) = self.pos2_16.as_mut() {
            p2.prepare_byte(pos, prev, prev2);
        }
    }

    /// Byte-boundary preparation for the grand-v8 binary-structure experts.
    /// The record model derives its columnar contexts from detector state that
    /// only ever describes bytes before `pos`; the sparse-match experts hash
    /// the masked trailing bytes and probe the position table in exactly the
    /// same order on encoder and decoder.
    fn prepare_v8_structure(&mut self) {
        if self.record.is_none()
            && self.sparse_df.is_none()
            && self.sparse_0f.is_none()
            && self.numeric.is_none()
        {
            return;
        }
        let pos = self.byte_mixer.position();
        if let Some(rec) = self.record.as_mut() {
            rec.prepare(pos);
        }
        if let Some(sm) = self.sparse_df.as_mut() {
            sm.prepare(pos, &self.history);
        }
        if let Some(sm) = self.sparse_0f.as_mut() {
            sm.prepare(pos, &self.history);
        }
        if let Some(num) = self.numeric.as_mut() {
            num.prepare(pos);
        }
    }

    /// Byte-boundary DMC forest maintenance.  Unlike the table-based experts
    /// the graph's current node already advances bit-causally; this hook only
    /// implements paq's deterministic reset schedule for saturated fast graphs
    /// before the first bit of a byte.
    fn prepare_p74_dmc(&mut self) {
        if let Some(dmc) = self.dmc.as_mut() {
            dmc.prepare_byte();
        }
    }

    /// Encoder-only preparation.  The plaintext byte is already in hand in an
    /// encoder, so all eight high-child continuation masses on its bit path
    /// can be collected in one table pass.  This is purely an evaluation-order
    /// cache: decode and the unhinted streaming path still ask for the same
    /// masses one bit at a time, and the parent/one recurrence is unchanged.
    fn prepare_byte_for_encode(&mut self, byte: u8) {
        if self.external_required && self.external.is_none() {
            panic!("external-expert mixer requires set_external before every byte");
        }
        self.byte_mixer.prepare_keys_only();
        self.prepare_infomass_gate();
        if let Some(ppmd) = self.ppmd.as_mut() {
            ppmd.prepare_distribution(&mut self.byte_mixer);
        }
        {
            let bm = &self.byte_mixer;
            let bo = &bm.backoff;
            self.path3 = sparse_count_path(&bo.table3, bo.slot3, byte);
            self.path4 = sparse_count_path(&bm.table4, bo.slot4, byte);
            let ppmd_active = self.ppmd.is_some();
            self.path8 = if ppmd_active && !self.cm2_confidence {
                SparsePathCounts::zero()
            } else {
                sparse_count_path(&bm.table8, bm.sparse8.slot, byte)
            };
            self.path16 = if ppmd_active {
                SparsePathCounts::zero()
            } else {
                sparse_count_path(&bm.table16, bm.sparse16.slot, byte)
            };
            self.path32qs = if bm.zoo32 && bm.sparse32qs.participating {
                bm.table32
                    .as_ref()
                    .map_or_else(Sparse32QSPathCounts::zero, |table32| {
                        sparse32qs_count_path(table32, bm.sparse32qs.slot, byte)
                    })
            } else {
                Sparse32QSPathCounts::zero()
            };
        }
        self.path_valid = true;
        if let Some(text) = self.text.as_mut() {
            text.prepare_byte();
        }
        if let Some(wiki) = self.wiki.as_mut() {
            wiki.prepare_byte();
        }
        if let Some(gx) = self.gapxword.as_mut() {
            gx.prepare_byte();
        }
        if let Some(mm) = self.match_model.as_mut() {
            let key = self.byte_mixer.contexts().4;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if let Some(mm) = self.short_match_model.as_mut() {
            let key = self.byte_mixer.contexts().3;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if let Some(mm) = self.mid_match_model.as_mut() {
            let key = self.byte_mixer.contexts().2;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if self.cost_tracking {
            self.prepare_copy_regime();
        }
        self.prepare_crown2();
        self.prepare_pos2_rows();
        self.prepare_v8_structure();
        self.prepare_p74_dmc();
        if let Some(line) = self.linemodel.as_mut() {
            line.prepare_byte(self.byte_mixer.position());
        }
        if let Some(synskel) = self.synskel.as_mut() {
            synskel.prepare_byte(self.byte_mixer.position());
        }
        if let Some(balance) = self.balance.as_mut() {
            balance.prepare_byte();
        }
        if let Some(utf8) = self.utf8.as_mut() {
            utf8.prepare_byte();
        }
        if let Some(u16res) = self.u16res.as_mut() {
            u16res.prepare(self.byte_mixer.position());
        }
        if let Some(numcol) = self.numcol.as_mut() {
            numcol.prepare(self.byte_mixer.position());
        }
        if let Some(dk) = self.domainkey.as_mut() {
            dk.prepare_byte();
        }
        if let Some(osdbrow) = self.osdbrow.as_mut() {
            osdbrow.prepare(self.byte_mixer.position());
        }
        if let Some(zipstruct) = self.zipstruct.as_mut() {
            zipstruct.prepare(self.byte_mixer.position());
        }
        self.prepare_dyadic_caches(false);
        self.parent = self.masses_in_encode_path(0, 256, PathRange::Full);
        self.lo = 0;
        self.size = 256;
        self.mid = 128;
        self.bitpos = 0;
        self.partial_byte = 0;
        self.byte_confident = true;
        self.byte_confident64 = true;
        self.byte_cost_q12 = 0;
        self.byte_prepared = true;
    }

    fn prepare_byte(&mut self) {
        if self.external_required && self.external.is_none() {
            panic!("external-expert mixer requires set_external before every byte");
        }
        self.byte_mixer.prepare_keys_only();
        self.prepare_infomass_gate();
        if let Some(ppmd) = self.ppmd.as_mut() {
            ppmd.prepare_distribution(&mut self.byte_mixer);
        }
        if let Some(text) = self.text.as_mut() {
            text.prepare_byte();
        }
        if let Some(wiki) = self.wiki.as_mut() {
            wiki.prepare_byte();
        }
        if let Some(gx) = self.gapxword.as_mut() {
            gx.prepare_byte();
        }
        if let Some(mm) = self.match_model.as_mut() {
            // contexts().4 is the exact trailing eight bytes.  prepare_keys_only
            // has already established the same causal context ordering as the
            // memory-diet experts; the match table probe itself does not mutate.
            let key = self.byte_mixer.contexts().4;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if let Some(mm) = self.short_match_model.as_mut() {
            let key = self.byte_mixer.contexts().3;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if let Some(mm) = self.mid_match_model.as_mut() {
            // contexts().2 is the trailing six-byte key.
            let key = self.byte_mixer.contexts().2;
            mm.prepare(key, self.byte_mixer.position(), &self.history);
        }
        if self.cost_tracking {
            self.prepare_copy_regime();
        }
        self.prepare_crown2();
        self.prepare_pos2_rows();
        self.prepare_v8_structure();
        self.prepare_p74_dmc();
        if let Some(line) = self.linemodel.as_mut() {
            line.prepare_byte(self.byte_mixer.position());
        }
        if let Some(synskel) = self.synskel.as_mut() {
            synskel.prepare_byte(self.byte_mixer.position());
        }
        if let Some(balance) = self.balance.as_mut() {
            balance.prepare_byte();
        }
        if let Some(utf8) = self.utf8.as_mut() {
            utf8.prepare_byte();
        }
        if let Some(u16res) = self.u16res.as_mut() {
            u16res.prepare(self.byte_mixer.position());
        }
        if let Some(numcol) = self.numcol.as_mut() {
            numcol.prepare(self.byte_mixer.position());
        }
        if let Some(dk) = self.domainkey.as_mut() {
            dk.prepare_byte();
        }
        if let Some(osdbrow) = self.osdbrow.as_mut() {
            osdbrow.prepare(self.byte_mixer.position());
        }
        if let Some(zipstruct) = self.zipstruct.as_mut() {
            zipstruct.prepare(self.byte_mixer.position());
        }
        self.prepare_dyadic_caches(true);
        self.parent = self.masses_in_range(0, 256);
        self.lo = 0;
        self.size = 256;
        self.mid = 128;
        self.bitpos = 0;
        self.partial_byte = 0;
        self.byte_confident = true;
        self.byte_confident64 = true;
        self.byte_cost_q12 = 0;
        self.byte_prepared = true;
    }

    /// Return P(next bit=1) as a 12-bit integer for the current bit position.
    /// When `encode_byte` is present the caller is the batch encoder and the
    /// byte is only a scheduling hint for the precomputed exact path scans.
    fn bit_prob_impl(&mut self, encode_byte: Option<u8>) -> i32 {
        if !self.byte_prepared {
            if let Some(byte) = encode_byte {
                self.prepare_byte_for_encode(byte);
            } else {
                self.prepare_byte();
            }
        }
        if let Some(byte) = encode_byte {
            debug_assert_eq!(
                self.partial_byte,
                ((byte as u16) >> (8 - self.bitpos)) as u8
            );
        }
        let half = self.size >> 1;
        self.mid = self.lo + half;
        let hi = self.lo + self.size;
        self.one = if encode_byte.is_some() {
            self.masses_in_encode_path(self.mid, hi, PathRange::HighChild(self.bitpos))
        } else {
            self.masses_in_range(self.mid, hi)
        };
        let mut inputs = [0i16; MIXER_INPUTS];
        let mut ratio_terms = [0.0f64; INTERVAL_RATIO_INPUTS];
        crate::simd::ratio_terms_4095_half(&mut ratio_terms, &self.one, &self.parent);
        for e in 0..INTERVAL_RATIO_INPUTS {
            if self.parent[e] != 0.0 {
                // ratio_terms contains exactly the division, multiplication,
                // and addition sequence of quantize_f64_ratio_p12; only the
                // lane-independent floor/clamp/conversion is done here.
                let q = ratio_terms[e].floor().clamp(0.0, 4095.0) as u16;
                inputs[INTERVAL_TO_MIXER[e]] = self.stretch[q as usize];
            }
        }
        if self.cm2_confidence {
            // Secondary inputs are half-scale duplicates of mature primary
            // evidence.  Halving keeps them confidence-shaped side information
            // rather than simply doubling already trained primary logits.
            inputs[CM2_SPARSE8_CONF] >>= 1;
            inputs[CM2_PPMD_CONF] >>= 1;
            inputs[CM2_COPY_CONF] >>= 1;
        }
        // Force sleeping dynamic experts to exact zero.  Their mass tree still
        // uses one half at unobserved nodes, preserving coherent probabilities
        // if a more specific descendant wakes later in the same byte; the zero
        // input itself neither affects the mixed logit nor trains its weight.
        if let Some(mm) = self.match_model.as_ref() {
            let asleep = !self.was_awake(MATCH_COPY);
            if asleep {
                inputs[MATCH_COPY] = 0;
            }
            if asleep || !mm.rep_evidence() {
                inputs[MATCH_REP] = 0;
            }
            if asleep || !mm.align_evidence() {
                inputs[MATCH_ALIGN] = 0;
            }
            if asleep || !mm.far_evidence() {
                inputs[MATCH_FAR] = 0;
            }
        }
        if self.short_match_model.is_some() && !self.was_awake(MATCH_SHORT) {
            inputs[MATCH_SHORT] = 0;
        }
        if self.mid_match_model.is_some() && !self.was_awake(MATCH_MID) {
            inputs[MATCH_MID] = 0;
        }
        if self.align4.is_some() && !self.was_awake(ALIGN4) {
            inputs[ALIGN4] = 0;
        }
        if self.align16.is_some() && !self.was_awake(ALIGN16) {
            inputs[ALIGN16] = 0;
        }
        if self.pos4.is_some() && !self.was_awake(POS4) {
            inputs[POS4] = 0;
        }
        if self.pos16.is_some() && !self.was_awake(POS16) {
            inputs[POS16] = 0;
        }
        for (expert, slot) in [
            (self.pos2_4.as_ref(), POS2_4),
            (self.pos2_16.as_ref(), POS2_16),
        ] {
            if expert.is_some() && !self.was_awake(slot) {
                inputs[slot] = 0;
            }
        }
        // Crown2 word-match copy experts sleep exactly like the byte-order
        // copy experts: no continuation source means an exactly zero input.
        for (expert, slot) in [
            (self.wmatch_cur.as_ref(), WMATCH_CUR),
            (self.wmatch_curprev.as_ref(), WMATCH_CURPREV),
            (self.wmatch_bigram.as_ref(), WMATCH_BIGRAM),
        ] {
            if expert.is_some() && !self.was_awake(slot) {
                inputs[slot] = 0;
            }
        }
        // The indirect text context is a true per-bit binary expert rather
        // than a byte-mass expert.  Its table emits an already quantized
        // conditional P(bit=1); bypass the interval-ratio path exactly as in
        // the p26 design, but keep the unified grand slot assignment.
        if let Some(text) = self.text.as_mut() {
            let bitctx = ((1usize << self.bitpos) | self.partial_byte as usize) as u8;
            if let Some(q) = text.indirect_input(bitctx) {
                inputs[TEXT_INDIRECT16] = self.stretch[q as usize];
            }
        }
        // Wiki structural contexts are indirect bit-history experts in the
        // same lineage as TEXT_INDIRECT16.  They are remapped as documented
        // at the slot constants; sleeping contexts contribute exact zero.
        let bitctx8 = ((1usize << self.bitpos) | self.partial_byte as usize) as u8;
        if let Some(wiki) = self.wiki.as_mut() {
            if let Some(q) = wiki.coarse_input(bitctx8) {
                inputs[WIKI_PARSE_COARSE] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.fine_input(bitctx8) {
                inputs[WIKI_PARSE_FINE] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.entity_input(bitctx8) {
                inputs[WIKI_ENTITY] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.stem_cur_input(bitctx8) {
                inputs[WIKI_STEM_CUR] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.stem_prev_input(bitctx8) {
                inputs[WIKI_STEM_PREV] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.xml_state_input(bitctx8) {
                inputs[XMLATTR2_STATE_IN] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.xml_attr_input(bitctx8) {
                inputs[XMLATTR2_ATTR_IN] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.xml_parent_input(bitctx8) {
                inputs[XMLATTR2_PARENT_IN] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.xml_content_input(bitctx8) {
                inputs[XMLATTR2_CONTENT_IN] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.ts_stem_input(bitctx8) {
                inputs[TYPESTREAM2_STEM_IN] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.ts_typeseq_input(bitctx8) {
                inputs[TYPESTREAM2_TYPESEQ_IN] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.ts_sentence_input(bitctx8) {
                inputs[TYPESTREAM2_SENTENCE_IN] = self.stretch[q as usize];
            }
            if let Some(q) = wiki.ts_paragraph_input(bitctx8) {
                inputs[TYPESTREAM2_PARAGRAPH_IN] = self.stretch[q as usize];
            }
        }
        // Crown2 double-indirect and sparse-word indirect contexts are the
        // same kind of per-bit binary experts as the p26 indirect input.
        if let Some(di) = self.dblind_a.as_mut() {
            if let Some(q) = di.input(bitctx8, 0x1D1BEC71000u64) {
                inputs[DBLIND_A] = self.stretch[q as usize];
            }
        }
        if let Some(di) = self.dblind_b.as_mut() {
            if let Some(q) = di.input(bitctx8, 0x1D1BEC72000u64) {
                inputs[DBLIND_B] = self.stretch[q as usize];
            }
        }
        if let Some(di) = self.dblind_c.as_mut() {
            if let Some(q) = di.input(bitctx8, 0x1D1BEC73000u64) {
                inputs[DBLIND_C] = self.stretch[q as usize];
            }
        }
        if self.crown2_lex.is_some() {
            if let Some(wi) = self.wordind_cur.as_mut() {
                if let Some(q) = wi.input(bitctx8) {
                    inputs[WORDIND_CUR] = self.stretch[q as usize];
                }
            }
            if let Some(wi) = self.wordind_prev.as_mut() {
                if let Some(q) = wi.input(bitctx8) {
                    inputs[WORDIND_PREV] = self.stretch[q as usize];
                }
            }
            if let Some(wi) = self.wordind_bigram.as_mut() {
                if let Some(q) = wi.input(bitctx8) {
                    inputs[WORDIND_BIGRAM] = self.stretch[q as usize];
                }
            }
        }
        // grand-v8 record-model columnar experts are per-bit binary experts in
        // exactly the indirect-expert style: their tables emit a quantized
        // conditional P(bit=1), and a context with no evidence contributes an
        // exactly zero mixer input.  The sparse-match experts emit direct
        // logit-domain confidence evidence in paq's additive-input units;
        // their inactive state is exactly zero as well.
        if let Some(rec) = self.record.as_mut() {
            if let Some(q) = rec.col_input(bitctx8) {
                inputs[RECORD_COL] = self.stretch[q as usize];
            }
            if let Some(q) = rec.vert_input(bitctx8) {
                inputs[RECORD_VERT] = self.stretch[q as usize];
            }
        }
        if let Some(sm) = self.sparse_df.as_ref() {
            inputs[SPARSE_DF] = sm.input(self.bitpos);
        }
        if let Some(sm) = self.sparse_0f.as_ref() {
            inputs[SPARSE_0F] = sm.input(self.bitpos);
        }
        // p74 DMC count predictions are count-only paq `st1` logits.  A
        // perfectly balanced node is forced to exact zero rather than feeding
        // the one-unit stretch-table asymmetry as noise; this preserves the
        // sleeping-input discipline for untouched regions of the initial
        // order-1 forest.  Any count imbalance is real causal evidence and is
        // allowed to train its zero-initialized mixer weight.
        if let Some(dmc) = self.dmc.as_ref() {
            let dq = dmc.inputs_q12();
            for (q, slot) in [(dq[0], DMC_TH32), (dq[1], DMC_TH128), (dq[2], DMC_TH512)] {
                inputs[slot] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
        }
        // p87 causal conflict gate, replicating exactly the p83 counterfactual:
        // copy confidence >= 3584/4096, candidate agreement >= 3072/4096 and
        // unweighted DMC lane-sum opposed to the copy direction.  The suppression
        // is bit-level only: the DMC graphs are not reset or skipped and still
        // observe the revealed bit in update_bit().
        if self.dmc_copy_gate && self.dmc.is_some() {
            if let Some((copy_p1, _order, _haz, _margin, agreement)) =
                self.copy_regime_detailed(self.bitpos, self.partial_byte)
            {
                let copy_q = (copy_p1 * 4096.0).round().clamp(0.0, 4096.0) as i32;
                let copy_conf = ((copy_q - 2048).abs() * 2).min(4096) as u16;
                let dmc_sum =
                    inputs[DMC_TH32] as i32 + inputs[DMC_TH128] as i32 + inputs[DMC_TH512] as i32;
                let conflict = dmc_sum != 0 && ((dmc_sum > 0) != (copy_p1 > 0.5));
                if copy_conf >= DMC_COPY_GATE_CONF_Q12
                    && agreement >= DMC_COPY_GATE_MIN_AGREEMENT_Q12
                    && conflict
                {
                    inputs[DMC_TH32] = 0;
                    inputs[DMC_TH128] = 0;
                    inputs[DMC_TH512] = 0;
                    self.dmc_copy_gate_bits += 1;
                }
            }
        }
        // p73 numeric linear-prediction evidence.  ResidualMap turns each
        // byte-valued prediction into two next-bit evidence channels.  High-error
        // or inactive predictors return exact zeros inside NumericModel.
        if let Some(num) = self.numeric.as_ref() {
            for c in 0..NUMERIC_CONTEXTS {
                let (a, b) = num.input_pair(c, self.bitpos, self.partial_byte, &self.stretch);
                let slot = NUMERIC_LMS1_A + c * 2;
                inputs[slot] = a;
                inputs[slot + 1] = b;
            }
        }
        // p84 line/column indirect bit-history inputs.  Each table is
        // sleeping until its exact bit-node context has trained evidence.
        if let Some(line) = self.linemodel.as_mut() {
            for (ctx, slot) in [
                LINE_COL_ABOVE_CLASS,
                LINE_COL_ABOVE_PREVCLASS,
                LINE_MATCH_ABOVE,
                LINE_LEN_COL_FIRST,
                LINE_XML_INDENT,
                LINE_PREVHASH_COL,
            ]
            .into_iter()
            .enumerate()
            {
                if let Some(q) = line.input(ctx, bitctx8) {
                    inputs[slot] = self.stretch[q as usize];
                }
            }
        }
        // CAPSTATE's additional indirect lane.  The capitalization bits in
        // WORD_CUR/WORD_CURPREV were already folded into those byte-expert
        // keys during prepare_byte and need no extra mixer input.
        if let Some(text) = self.text.as_mut() {
            if let Some(q) = text.cap_input(bitctx8) {
                inputs[CAP_CUR_IND] = self.stretch[q as usize];
            }
        }

        // p82 passive substitution-shadow evidence.  These are direct per-bit
        // conditional-probability inputs in the same style as the indirect
        // binary experts, rather than modifications to the canonical copypost
        // posterior.  Exact/recovery copy activity in the same substrate
        // suppresses the shadow inside shadow_bit_q12; neutral or asleep
        // states are exactly zero and therefore neither mix nor train.
        if let Some(mm) = self.match_model.as_ref() {
            if let Some(q) = mm.shadow_bit_q12(self.bitpos, self.partial_byte) {
                inputs[SHADOW_COPY] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
        }
        if let Some(mm) = self.short_match_model.as_ref() {
            if let Some(q) = mm.shadow_bit_q12(self.bitpos, self.partial_byte) {
                inputs[SHADOW_SHORT] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
        }
        if let Some(mm) = self.mid_match_model.as_ref() {
            if let Some(q) = mm.shadow_bit_q12(self.bitpos, self.partial_byte) {
                inputs[SHADOW_MID] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
        }

        // grand-v13 syntax/closure/UTF-8 lanes are indirect binary contexts.
        // First-use bit nodes train invisibly; exact neutral q12 is forced to
        // zero for BALANCE/UTF8 just as in their passenger branches.
        if let Some(synskel) = self.synskel.as_mut() {
            for lane in 0..SYNSKEL_LANES {
                if let Some(q) = synskel.input(lane, bitctx8) {
                    inputs[SYNSKEL_LANE0 + lane] = self.stretch[q as usize];
                }
            }
        }
        if let Some(balance) = self.balance.as_mut() {
            if let Some(q) = balance.closer_input(bitctx8) {
                inputs[BALANCE_CLOSER] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            if let Some(q) = balance.seq_input(bitctx8) {
                inputs[BALANCE_SEQ] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            if let Some(q) = balance.quote_input(bitctx8) {
                inputs[BALANCE_QUOTE] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            if let Some(q) = balance.distance_input(bitctx8) {
                inputs[BALANCE_DISTANCE] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
        }
        if let Some(utf8) = self.utf8.as_mut() {
            if let Some(q) = utf8.seq_input(bitctx8) {
                inputs[UTF8_SEQLEN] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            if let Some(q) = utf8.lead_input(bitctx8) {
                inputs[UTF8_LEADCLASS] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            if let Some(q) = utf8.cplow_input(bitctx8) {
                inputs[UTF8_CPLOW] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            if let Some(q) = utf8.script_input(bitctx8) {
                inputs[UTF8_SCRIPT] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
        }

        // p134 u16 sample-domain residual evidence.  Low-byte lanes are exact
        // zero on high-byte positions and vice versa; before the stride-2
        // parity detector latches, all eight lanes are exact zero and do not
        // train because paq's input-driven training delta is zero for zero inputs.
        if let Some(u16res) = self.u16res.as_ref() {
            let pairs = u16res.input_pairs(self.bitpos, self.partial_byte, &self.stretch);
            inputs[U16RES_LIN_LOW_A] = pairs[0].0;
            inputs[U16RES_LIN_LOW_B] = pairs[0].1;
            inputs[U16RES_LIN_HIGH_A] = pairs[1].0;
            inputs[U16RES_LIN_HIGH_B] = pairs[1].1;
            inputs[U16RES_REP_LOW_A] = pairs[2].0;
            inputs[U16RES_REP_LOW_B] = pairs[2].1;
            inputs[U16RES_REP_HIGH_A] = pairs[3].0;
            inputs[U16RES_REP_HIGH_B] = pairs[3].1;
            let rp = u16res.raster_input_pairs(self.bitpos, self.partial_byte, &self.stretch);
            inputs[XRAY2D_GAP_LOW_ACT_A] = rp[0].0;
            inputs[XRAY2D_GAP_LOW_ACT_B] = rp[0].1;
            inputs[XRAY2D_GAP_HIGH_ACT_A] = rp[1].0;
            inputs[XRAY2D_GAP_HIGH_ACT_B] = rp[1].1;
            inputs[XRAY2D_GAP_LOW_FOLD_A] = rp[2].0;
            inputs[XRAY2D_GAP_LOW_FOLD_B] = rp[2].1;
            inputs[XRAY2D_GAP_HIGH_FOLD_A] = rp[3].0;
            inputs[XRAY2D_GAP_HIGH_FOLD_B] = rp[3].1;
        }

        // p144 numeric fixed-column cross-column evidence.  The table lanes
        // use exact-key sleeping-first-use BinaryContextTables; the direct
        // replication lane is independently confidence-shaped.  All four are
        // exact zero when the family is absent or its strict detector sleeps.
        if let Some(numcol) = self.numcol.as_mut() {
            if let Some(q) = numcol.rep_table_input(self.bitpos, self.partial_byte, bitctx8) {
                inputs[NUMCOL_REP_TABLE] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            inputs[NUMCOL_REP_DIRECT] =
                numcol.rep_direct_input(self.bitpos, self.partial_byte, &self.stretch);
            if let Some(q) = numcol.vprog_input(self.bitpos, self.partial_byte, bitctx8) {
                inputs[NUMCOL_VPROG_TABLE] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            inputs[NUMCOL_VPROG_DIRECT] =
                numcol.vprog_direct_input(self.bitpos, self.partial_byte, &self.stretch);
            if let Some(q) = numcol.carry_input(self.bitpos, self.partial_byte, bitctx8) {
                inputs[NUMCOL_CARRY_TABLE] = if q == 2048 {
                    0
                } else {
                    self.stretch[q as usize]
                };
            }
            inputs[NUMCOL_CARRY_DIRECT] =
                numcol.carry_direct_input(self.bitpos, self.partial_byte, &self.stretch);
        }

        // p117 structural keyword/frame bit-history inputs.  Each exact-key
        // table is sleeping on first use; inactive and absent states remain
        // exact zero.
        if let Some(dk) = self.domainkey.as_mut() {
            if let Some(q) = dk.input(DOMAINKEY_CTX_FRAME, bitctx8) {
                inputs[DOMAINKEY_FRAME_IN] = self.stretch[q as usize];
            }
            if let Some(q) = dk.input(DOMAINKEY_CTX_DIST, bitctx8) {
                inputs[DOMAINKEY_DIST_IN] = self.stretch[q as usize];
            }
            if let Some(q) = dk.input(DOMAINKEY_CTX_BIGRAM, bitctx8) {
                inputs[DOMAINKEY_BIGRAM_IN] = self.stretch[q as usize];
            }
            if let Some(q) = dk.input(DOMAINKEY_CTX_SCOPE, bitctx8) {
                inputs[DOMAINKEY_SCOPE_IN] = self.stretch[q as usize];
            }
        }

        // grand-v15 OSDBROW schema/frame indirect and coherent byte-histogram
        // lanes.  Exact-zero sleeping/first-use states neither mix nor train.
        if let Some(osdbrow) = self.osdbrow.as_mut() {
            for lane in 0..OSDBROW_LANES {
                if let Some(q) = osdbrow.input(lane, bitctx8) {
                    inputs[OSDBROW_FRAME_IN + lane] = if q == 2048 {
                        0
                    } else {
                        self.stretch[q as usize]
                    };
                }
            }
        }

        // grand-v15 SAOSPEC strict fixed-28 semantic byte-mass evidence pairs.
        // The core is inside RecordModelLite and is exact zero while asleep or
        // at non-target columns.
        if let Some(rec) = self.record.as_ref() {
            let pairs = rec.saospec_input_pairs(self.bitpos, self.partial_byte, &self.stretch);
            inputs[SAOSPEC_BNDREP_A_IN] = pairs[0].0;
            inputs[SAOSPEC_BNDREP_B_IN] = pairs[0].1;
            inputs[SAOSPEC_BNDCARRY_A_IN] = pairs[1].0;
            inputs[SAOSPEC_BNDCARRY_B_IN] = pairs[1].1;
            inputs[SAOSPEC_PMLOW_A_IN] = pairs[2].0;
            inputs[SAOSPEC_PMLOW_B_IN] = pairs[2].1;
            inputs[SAOSPEC_PMHIGH_A_IN] = pairs[3].0;
            inputs[SAOSPEC_PMHIGH_B_IN] = pairs[3].1;
        }

        // grand-v15 zip/jar local-container structural evidence.  Scanning,
        // central-directory, CRC, and bulk-payload inactive phases contribute
        // neither logit nor training evidence.
        if let Some(zipstruct) = self.zipstruct.as_mut() {
            if let Some(q) = zipstruct.sig_input(bitctx8) {
                inputs[ZIP_SIG_IN] = self.stretch[q as usize];
            }
            if let Some(q) = zipstruct.meta_input(bitctx8) {
                inputs[ZIP_META_IN] = self.stretch[q as usize];
            }
            if let Some(q) = zipstruct.size_input(bitctx8) {
                inputs[ZIP_SIZE_IN] = self.stretch[q as usize];
            }
            if let Some(q) = zipstruct.len_input(bitctx8) {
                inputs[ZIP_LEN_IN] = self.stretch[q as usize];
            }
            if let Some(q) = zipstruct.name_input(bitctx8) {
                inputs[ZIP_NAME_HORIZ_IN] = self.stretch[q as usize];
            }
            if let Some(q) = zipstruct.vert_input(self.bitpos, self.partial_byte, bitctx8) {
                inputs[ZIP_NAME_VERT_IN] = self.stretch[q as usize];
            }
            inputs[ZIP_NAME_VERT_DIRECT_IN] =
                zipstruct.vert_direct_input(self.bitpos, self.partial_byte, &self.stretch);
            if let Some(q) = zipstruct.extra_payload_input(bitctx8) {
                inputs[ZIP_EXTRA_PAYLOAD_IN] = self.stretch[q as usize];
            }
        }

        // T7/grand-v8 PPMD-confidence-conditioned final-mixer rows.  The
        // maximum byte probability in the current PPMD distribution is fixed
        // before the first bit of the byte and is therefore causal for all
        // eight bit positions.  Rows 0..7 remain the exact legacy rows; only
        // nonzero confidence bins select rows 8..31.
        let conf_bin = if self.confrows_ppmd {
            if self.bitpos == 0 {
                self.ppmd_conf_bin = if let Some(ppmd) = self.ppmd.as_ref() {
                    let mut pmax = 0.0f64;
                    for &x in ppmd.dist().iter() {
                        if x > pmax {
                            pmax = x;
                        }
                    }
                    if pmax < 0.5 {
                        0
                    } else if pmax < 0.75 {
                        1
                    } else if pmax < 0.9 {
                        2
                    } else {
                        3
                    }
                } else {
                    0
                };
            }
            self.ppmd_conf_bin
        } else {
            0
        };
        let final_row = if self.confrows_ppmd {
            self.confbin_counts[conf_bin] += 1;
            self.bitpos + BIT_CONTEXTS * conf_bin
        } else {
            self.bitpos
        };

        self.pending_inputs = inputs;
        let pr = if self.l1.is_some() {
            // crown2 multi-layer mixing.  The base mixer predicts exactly as
            // in the single-layer format; two companion layer-0 mixtures see
            // the same inputs, and a second-layer mixer combines their
            // stretched output probabilities.  Every mixer trains greedily on
            // the revealed bit against its own output, mirroring cmix's
            // per-mixer logistic updates.  The base mixer's state and output
            // are not altered by the presence of the extra layers.
            let pr0 = self.logit_mixer.predict(&inputs, self.bitpos);
            let pr1 = self
                .l0_slow
                .as_mut()
                .expect("mixer2l companion")
                .predict(&inputs, self.bitpos);
            let copy_active = inputs[MATCH_COPY] != 0
                || inputs[MATCH_SHORT] != 0
                || inputs[MATCH_MID] != 0
                || (self.wmatch_cur.is_some() && inputs[WMATCH_CUR] != 0)
                || (self.wmatch_curprev.is_some() && inputs[WMATCH_CURPREV] != 0)
                || (self.wmatch_bigram.is_some() && inputs[WMATCH_BIGRAM] != 0);
            let copy_cxt = self.bitpos | ((copy_active as usize) << 3);
            let pr2 = self
                .l0_copy
                .as_mut()
                .expect("mixer2l companion")
                .predict(&inputs, copy_cxt);
            let lin = [
                self.stretch[pr0 as usize],
                self.stretch[pr1 as usize],
                self.stretch[pr2 as usize],
            ];
            self.pending_l1_inputs = lin;
            self.l1
                .as_mut()
                .expect("mixer2l second layer")
                .predict(&lin, final_row)
        } else {
            self.logit_mixer.predict(&inputs, final_row)
        };
        let final_p1 = if let Some(sse) = self.bit_sse.as_mut() {
            // The sentinel partial-byte form is exactly paq's c0: bit position
            // is implicit in its highest set bit and the low bits are the prior
            // MSB-first prefix at this byte-tree node.
            let node = (1usize << self.bitpos) | self.partial_byte as usize;
            sse.predict(
                pr,
                node,
                self.prev_byte,
                self.prev2_byte,
                self.prev3_byte,
                &self.stretch,
            )
        } else {
            pr
        };
        self.last_final_p1 = final_p1;
        final_p1
    }

    /// Return P(next bit=1) as a 12-bit integer for the current bit position.
    pub fn bit_prob(&mut self) -> i32 {
        self.bit_prob_impl(None)
    }

    /// Encoder-hinted version of `bit_prob`.  It is private to this module so
    /// mismatched byte hints cannot be supplied through the streaming ABI.
    #[inline]
    fn bit_prob_for_encode(&mut self, byte: u8) -> i32 {
        self.bit_prob_impl(Some(byte))
    }

    /// Reveal one bit, train the integer mixer, and update byte state after
    /// the eighth bit.  This is exactly the streaming operation available to
    /// both encoder and decoder.
    pub fn update_bit(&mut self, bit: u8) {
        assert!(bit <= 1);
        // Encoder-only ideal-cost accounting.  The ex-post copy-wrong label is
        // causal after reveal (encoder and decoder both know the bit at this
        // point), but on this branch it is used solely for diagnostic metadata
        // and never for a model decision.  The probability is the final q12
        // value already supplied to the arithmetic coder, including SSE.
        if self.cost_tracking {
            let bitpos_before = self.bitpos;
            let copy_p1 = self.copy_regime_p1_order(bitpos_before, self.partial_byte);
            self.observe_copy_regime_bit(bit, copy_p1);
            let p = self.last_final_p1.clamp(1, 4094) as f64;
            let pc = if bit == 1 { p } else { 4096.0 - p };
            let bit_cost = -(pc / 4096.0).log2();
            self.cost_total_bits += bit_cost;
            self.cost_bitpos_bits[bitpos_before] += bit_cost;
            if let Some(osdbrow) = self.osdbrow.as_mut() {
                osdbrow.observe_cost(bit_cost);
            }
            if self.copy_regime_active {
                self.cost_copy_active_bits += bit_cost;
                self.cost_copy_active_count += 1;
                if self.copy_regime_wrong {
                    self.cost_copy_wrong_bits += bit_cost;
                    self.cost_copy_wrong_count += 1;
                } else {
                    self.cost_copy_correct_bits += bit_cost;
                    self.cost_copy_correct_count += 1;
                }
            } else {
                self.cost_no_copy_bits += bit_cost;
                self.cost_no_copy_count += 1;
            }
        }
        // Confidence-skip tracking uses the raw integer-mixer probability for
        // the bit just coded, before any weight update.  This deliberately
        // preserves the causal rule measured in p19 even when SSE is enabled;
        // the interaction is explicitly part of the grand-v2 format rather
        // than a post-hoc use of the calibrated probability.
        // The mixer2l composition uses the final pre-SSE layer-1 probability
        // as "the raw integer-mixer probability"; the single-layer composition
        // keeps the grand-v2 base-mixer rule.  Information-mass confidence uses
        // exactly the same causal probability definition.
        let raw_pr = if let Some(l1) = self.l1.as_ref() {
            l1.prob()
        } else {
            self.logit_mixer.prob()
        };
        if self.conf_skip_margin != 0 {
            let m = self.conf_skip_margin as i32;
            let confident_correct = if bit == 1 {
                raw_pr >= 4096 - m
            } else {
                raw_pr <= m
            };
            self.byte_confident &= confident_correct;
        }
        if self.info_mass != INFOMASS_OFF {
            let close64 = if bit == 1 {
                raw_pr >= 4096 - 64
            } else {
                raw_pr <= 64
            };
            self.byte_confident64 &= close64;
            self.byte_cost_q12 = self
                .byte_cost_q12
                .saturating_add(bit_cost_q12(self.last_final_p1, bit));
        }
        {
            let inputs = &self.pending_inputs;
            self.logit_mixer.update(bit, inputs);
        }
        if let Some(m) = self.l0_slow.as_mut() {
            m.update(bit, &self.pending_inputs);
        }
        if let Some(m) = self.l0_copy.as_mut() {
            m.update(bit, &self.pending_inputs);
        }
        if let Some(m) = self.l1.as_mut() {
            m.update(bit, &self.pending_l1_inputs);
        }
        if let Some(sse) = self.bit_sse.as_mut() {
            sse.update(bit);
        }
        if let Some(text) = self.text.as_mut() {
            text.update_indirect_bit(bit);
        }
        if let Some(wiki) = self.wiki.as_mut() {
            wiki.update_bit(bit);
        }
        if let Some(line) = self.linemodel.as_mut() {
            line.update_bit(bit);
        }
        {
            // Copy-bit observers consume the just-revealed bit while
            // `partial_byte` still contains only the previously revealed
            // prefix.  Encoder and decoder preserve this exact ordering.
            let bitpos = self.bitpos;
            let partial = self.partial_byte;
            if self.copypost_enabled {
                if let Some(mm) = self.match_model.as_mut() {
                    mm.observe_copypost_bit(bitpos, partial, bit);
                }
                if let Some(mm) = self.short_match_model.as_mut() {
                    mm.observe_copypost_bit(bitpos, partial, bit);
                }
                if let Some(mm) = self.mid_match_model.as_mut() {
                    mm.observe_copypost_bit(bitpos, partial, bit);
                }
            } else {
                // Hard-selection reanchor is feature-gated internally; with
                // T3 off these calls return immediately and older streams are
                // replayed exactly.
                if let Some(mm) = self.match_model.as_mut() {
                    mm.observe_reanchor_bit(bitpos, partial, bit);
                }
                if let Some(mm) = self.short_match_model.as_mut() {
                    mm.observe_reanchor_bit(bitpos, partial, bit);
                }
                if let Some(mm) = self.mid_match_model.as_mut() {
                    mm.observe_reanchor_bit(bitpos, partial, bit);
                }
            }
        }
        if let Some(wm) = self.wmatch_cur.as_mut() {
            wm.update_bit(bit);
        }
        if let Some(wm) = self.wmatch_curprev.as_mut() {
            wm.update_bit(bit);
        }
        if let Some(wm) = self.wmatch_bigram.as_mut() {
            wm.update_bit(bit);
        }
        if let Some(di) = self.dblind_a.as_mut() {
            di.update_bit(bit);
        }
        if let Some(di) = self.dblind_b.as_mut() {
            di.update_bit(bit);
        }
        if let Some(di) = self.dblind_c.as_mut() {
            di.update_bit(bit);
        }
        if let Some(wi) = self.wordind_cur.as_mut() {
            wi.update_bit(bit);
        }
        if let Some(wi) = self.wordind_prev.as_mut() {
            wi.update_bit(bit);
        }
        if let Some(wi) = self.wordind_bigram.as_mut() {
            wi.update_bit(bit);
        }

        // Bit-level positional statistics are updated immediately after the
        // bit is revealed, before the partial-byte prefix advances.  Encoder
        // and decoder replay exactly this ordering.
        let pos_before = self.byte_mixer.position();
        let prev_byte = self.prev_byte;
        if let Some(align) = self.align4.as_mut() {
            align.observe(pos_before, prev_byte, self.bitpos, self.partial_byte, bit);
        }
        if let Some(align) = self.align16.as_mut() {
            align.observe(pos_before, prev_byte, self.bitpos, self.partial_byte, bit);
        }
        if let Some(posexp) = self.pos4.as_mut() {
            posexp.observe(pos_before, prev_byte, self.bitpos, self.partial_byte, bit);
        }
        if let Some(posexp) = self.pos16.as_mut() {
            posexp.observe(pos_before, prev_byte, self.bitpos, self.partial_byte, bit);
        }
        if let Some(p2) = self.pos2_4.as_mut() {
            p2.observe(self.bitpos, self.partial_byte, bit);
        }
        if let Some(p2) = self.pos2_16.as_mut() {
            p2.observe(self.bitpos, self.partial_byte, bit);
        }

        // grand-v8 per-bit updates.  The record tables train the bit-tree
        // node prepared during this bit's input computation.  The sparse-match
        // kill rule examines the bit just revealed at position self.bitpos
        // before the prefix advances, exactly reproducing paq's prefix-kill
        // timing relative to the next bit's input.
        if let Some(rec) = self.record.as_mut() {
            rec.update_bit(bit);
        }
        if let Some(sm) = self.sparse_df.as_mut() {
            sm.update_bit(bit, self.bitpos);
        }
        if let Some(sm) = self.sparse_0f.as_mut() {
            sm.update_bit(bit, self.bitpos);
        }
        // DMC state advances strictly from the revealed bit.  Cloning uses
        // only the pre-update transition count and existing child counts, so
        // this update is exactly replayable by the decoder.
        if let Some(dmc) = self.dmc.as_mut() {
            dmc.update_bit(bit);
        }
        if let Some(synskel) = self.synskel.as_mut() {
            synskel.update_bit(bit);
        }
        if let Some(balance) = self.balance.as_mut() {
            balance.update_bit(bit);
        }
        if let Some(utf8) = self.utf8.as_mut() {
            utf8.update_bit(bit);
        }
        if let Some(numcol) = self.numcol.as_mut() {
            numcol.update_bit(bit);
        }
        if let Some(dk) = self.domainkey.as_mut() {
            dk.update_bit(bit);
        }
        if let Some(osdbrow) = self.osdbrow.as_mut() {
            osdbrow.update_bit(bit);
        }
        if let Some(zipstruct) = self.zipstruct.as_mut() {
            zipstruct.update_bit(bit);
        }

        self.partial_byte = (self.partial_byte << 1) | bit;
        let half = self.size >> 1;
        if bit == 1 {
            self.parent = self.one;
            self.lo = self.mid;
        } else {
            for e in 0..INTERVAL_RATIO_INPUTS {
                if self.parent[e] != 0.0 {
                    self.parent[e] -= self.one[e];
                    // Roundoff can produce a tiny negative residual for a nearly
                    // empty lower interval.  The exact mathematical mass remains
                    // positive because every base expert has smoothed support.
                    if self.parent[e] <= 0.0 {
                        self.parent[e] = f64::MIN_POSITIVE;
                    }
                }
            }
        }
        self.size = half;
        self.bitpos += 1;
        if self.bitpos == 8 {
            let byte = self.partial_byte;
            if let Some(text) = self.text.as_mut() {
                text.update_byte(byte);
            }
            if let Some(wiki) = self.wiki.as_mut() {
                wiki.update_byte(byte);
            }
            if let Some(gx) = self.gapxword.as_mut() {
                gx.update_byte(byte);
            }
            if let Some(ppmd) = self.ppmd.as_mut() {
                // Owned order-5/6/7 and rolling order-10/12 tables are updated
                // for every revealed byte.  Shared tables still obey the
                // confidence-skip rule below; both choices are causal and are
                // part of the grand-v3 bitstream definition.
                ppmd.update(byte);
            }
            if self.info_mass != INFOMASS_OFF {
                let mass = self.iw_count_mass();
                self.byte_mixer.update_statistics_infomass(byte, mass);
            } else {
                let skip_sparse = self.conf_skip_margin != 0
                    && self.byte_confident
                    && self.byte_mixer.position() >= 8;
                if skip_sparse {
                    self.byte_mixer.update_statistics_skip_sparse(byte);
                } else {
                    self.byte_mixer.update_statistics(byte);
                }
            }
            let copy_history = &self.history;
            if let Some(mm) = self.match_model.as_mut() {
                mm.update(byte, pos_before, copy_history);
            }
            if let Some(mm) = self.short_match_model.as_mut() {
                mm.update(byte, pos_before, copy_history);
            }
            if let Some(mm) = self.mid_match_model.as_mut() {
                mm.update(byte, pos_before, copy_history);
            }
            // Crown2 byte-boundary state advances after the byte is fully
            // revealed, in the same order on encoder and decoder: first the
            // continuation-position inserts keyed on this byte's prepare-time
            // contexts, then the double-indirect fingerprint state, then the
            // lexical state that the next byte's keys will derive from.
            if let Some(wm) = self.wmatch_cur.as_mut() {
                wm.update_byte(pos_before);
            }
            if let Some(wm) = self.wmatch_curprev.as_mut() {
                wm.update_byte(pos_before);
            }
            if let Some(wm) = self.wmatch_bigram.as_mut() {
                wm.update_byte(pos_before);
            }
            if let Some(di) = self.dblind_a.as_mut() {
                di.update_byte(byte);
            }
            if let Some(di) = self.dblind_b.as_mut() {
                di.update_byte(byte);
            }
            if let Some(di) = self.dblind_c.as_mut() {
                di.update_byte(byte);
            }
            if let Some(lex) = self.crown2_lex.as_mut() {
                lex.update_byte(byte);
            }
            // The record detector consumes the fully revealed byte at its
            // exact position after every other byte-boundary reader, before
            // the next byte's prepare re-derives columnar contexts from it.
            if let Some(rec) = self.record.as_mut() {
                rec.update_byte(byte, pos_before);
            }
            // Numeric residual histograms and their independent record-period
            // detector consume the fully revealed byte after all prediction uses.
            if let Some(num) = self.numeric.as_mut() {
                num.update_byte(byte, pos_before);
            }
            if let Some(line) = self.linemodel.as_mut() {
                line.update_byte(byte, pos_before);
            }
            if let Some(synskel) = self.synskel.as_mut() {
                synskel.update_byte(byte, pos_before);
            }
            if let Some(balance) = self.balance.as_mut() {
                balance.update_byte(byte);
            }
            if let Some(utf8) = self.utf8.as_mut() {
                utf8.update_byte(byte, pos_before);
            }
            if let Some(u16res) = self.u16res.as_mut() {
                u16res.update_byte(byte, pos_before);
            }
            if let Some(numcol) = self.numcol.as_mut() {
                numcol.update_byte(byte, pos_before);
            }
            if let Some(dk) = self.domainkey.as_mut() {
                dk.update_byte(byte);
            }
            if let Some(osdbrow) = self.osdbrow.as_mut() {
                osdbrow.update_byte(byte, pos_before);
            }
            if let Some(zipstruct) = self.zipstruct.as_mut() {
                zipstruct.update_byte(byte, pos_before);
            }
            if self.match_model.is_some()
                || self.short_match_model.is_some()
                || self.mid_match_model.is_some()
                || self.wmatch_cur.is_some()
                || self.sparse_df.is_some()
                || self.sparse_0f.is_some()
            {
                self.history.push(byte);
            }
            self.prev3_byte = self.prev2_byte;
            self.prev2_byte = self.prev_byte;
            self.prev_byte = byte;
            self.bitpos = 0;
            self.partial_byte = 0;
            self.lo = 0;
            self.size = 256;
            self.byte_prepared = false;
            self.external = None;
            self.path_valid = false;
        }
    }

    /// Supply the external neural expert's normalized byte distribution for
    /// the next byte.  The distribution is copied; caller mutation cannot
    /// affect the replayed model.  Values must be finite and nonnegative.
    pub fn set_external(&mut self, dist: &[f64; 256]) -> Result<(), &'static str> {
        if self.byte_prepared {
            return Err("external distribution must be supplied before the byte is prepared");
        }
        let mut total = 0.0f64;
        for &x in dist.iter() {
            if !x.is_finite() || x < 0.0 {
                return Err("external distribution must be finite and nonnegative");
            }
            total += x;
        }
        if !(total > 0.0) || !total.is_finite() {
            return Err("external distribution must have positive finite mass");
        }
        self.external = Some(Box::new(*dist));
        Ok(())
    }

    pub fn clear_external(&mut self) {
        if !self.byte_prepared {
            self.external = None;
        }
    }

    /// Diagnostic access to the integer logit-mixer weights of one bit
    /// position context.  This is not part of the bitstream definition.
    pub fn logit_weights(&self, cxt: usize) -> [i16; MIXER_INPUTS] {
        assert!(cxt < BIT_CONTEXTS);
        let mut out = [0i16; MIXER_INPUTS];
        let base = cxt * MIXER_INPUTS;
        out.copy_from_slice(&self.logit_mixer.weights[base..base + MIXER_INPUTS]);
        out
    }

    /// Enable encoder-side ideal bit-cost accounting.  Decoder instances never
    /// call this.  The accounting is write-only metadata: it cannot influence
    /// bitstream replay or cross-process determinism.
    pub fn enable_cost_tracking(&mut self) {
        self.cost_tracking = true;
    }

    /// Reserve causal history capacity when the caller knows the plaintext
    /// length.  This is a pure allocation-layout hint: byte contents, model
    /// updates, and the emitted bitstream are unchanged, but avoiding doubling
    /// reallocations removes large transient copy peaks on enwik-scale inputs.
    pub fn reserve_history(&mut self, additional: usize) {
        if self.match_model.is_some()
            || self.short_match_model.is_some()
            || self.mid_match_model.is_some()
            || self.wmatch_cur.is_some()
        {
            self.history.reserve(additional);
        }
    }

    /// Logical table-memory report forwarded from the memory-diet state, with
    /// diagnostic counters for the experimental binary-domain experts.  The
    /// report is stderr-side metadata only and is not represented in the stream.
    pub fn memory_report(&self) -> String {
        let mut out = self.byte_mixer.memory_report();
        if let Some(ppmd) = self.ppmd.as_ref() {
            out.push_str(" ");
            out.push_str(&ppmd.memory_report());
        }
        if let Some(mm) = self.match_model.as_ref() {
            out.push_str(" ");
            out.push_str(&mm.report());
            if mm.subshadow_mode != SUBSHADOW_OFF {
                out.push_str(" ");
                out.push_str(&mm.shadow_report());
            }
        }
        if let Some(mm) = self.short_match_model.as_ref() {
            out.push_str(" short");
            out.push_str(&mm.report());
            if mm.subshadow_mode != SUBSHADOW_OFF {
                out.push_str(" short");
                out.push_str(&mm.shadow_report());
            }
        }
        if let Some(mm) = self.mid_match_model.as_ref() {
            out.push_str(" mid");
            out.push_str(&mm.report());
            if mm.subshadow_mode != SUBSHADOW_OFF {
                out.push_str(" mid");
                out.push_str(&mm.shadow_report());
            }
        }
        let a4 = self
            .align4
            .as_ref()
            .map_or(0, PositionBitExpert::memory_bytes);
        let a16 = self
            .align16
            .as_ref()
            .map_or(0, PositionBitExpert::memory_bytes);
        let p4 = self
            .pos4
            .as_ref()
            .map_or(0, PositionBitExpert::memory_bytes);
        let p16 = self
            .pos16
            .as_ref()
            .map_or(0, PositionBitExpert::memory_bytes);
        let q4 = self.pos2_4.as_ref().map_or(0, Pos2BitExpert::memory_bytes);
        let q16 = self.pos2_16.as_ref().map_or(0, Pos2BitExpert::memory_bytes);
        if a4 + a16 + p4 + p16 + q4 + q16 != 0 {
            out.push_str(&format!(" alignmem={}B", a4 + a16 + p4 + p16 + q4 + q16));
        }
        if let Some(text) = self.text.as_ref() {
            out.push_str(" ");
            out.push_str(&text.memory_report());
        }
        if let Some(wiki) = self.wiki.as_ref() {
            out.push_str(&format!(" wikictx={}B", wiki.memory_bytes()));
        }
        if let Some(gx) = self.gapxword.as_ref() {
            out.push_str(" ");
            out.push_str(&gx.memory_report());
        }
        if let Some(sse) = self.bit_sse.as_ref() {
            out.push_str(&format!(" bitsse={}B", sse.memory_bytes()));
        }
        for wm in [
            self.wmatch_cur.as_ref(),
            self.wmatch_curprev.as_ref(),
            self.wmatch_bigram.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            out.push_str(" ");
            out.push_str(&wm.report());
        }
        let dblind_mem: usize = [
            self.dblind_a.as_ref(),
            self.dblind_b.as_ref(),
            self.dblind_c.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(DoubleIndirectExpert::memory_bytes)
        .sum();
        if dblind_mem != 0 {
            out.push_str(&format!(" dblindmem={}B", dblind_mem));
        }
        let wordind_mem: usize = [
            self.wordind_cur.as_ref(),
            self.wordind_prev.as_ref(),
            self.wordind_bigram.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(WordIndirectExpert::memory_bytes)
        .sum();
        if wordind_mem != 0 {
            out.push_str(&format!(" wordindmem={}B", wordind_mem));
        }
        if self.confrows_ppmd {
            out.push_str(&format!(
                " confbins={}/{}/{}/{}",
                self.confbin_counts[0],
                self.confbin_counts[1],
                self.confbin_counts[2],
                self.confbin_counts[3]
            ));
        }
        if let Some(rec) = self.record.as_ref() {
            out.push_str(" ");
            out.push_str(&rec.report());
        }
        for sm in [self.sparse_df.as_ref(), self.sparse_0f.as_ref()]
            .into_iter()
            .flatten()
        {
            out.push_str(" ");
            out.push_str(&sm.report());
        }
        if let Some(dmc) = self.dmc.as_ref() {
            out.push_str(" ");
            out.push_str(&dmc.report());
        }
        if self.dmc_copy_gate {
            out.push_str(&format!(" dmcgatebits={}", self.dmc_copy_gate_bits));
        }
        if let Some(num) = self.numeric.as_ref() {
            out.push_str(" ");
            out.push_str(&num.report());
        }
        if let Some(line) = self.linemodel.as_ref() {
            out.push_str(" ");
            out.push_str(&line.report());
        }
        if let Some(synskel) = self.synskel.as_ref() {
            out.push_str(" ");
            out.push_str(&synskel.report());
        }
        if let Some(balance) = self.balance.as_ref() {
            out.push_str(" ");
            out.push_str(&balance.report());
        }
        if let Some(utf8) = self.utf8.as_ref() {
            out.push_str(" ");
            out.push_str(&utf8.report());
        }
        if let Some(u16res) = self.u16res.as_ref() {
            out.push_str(" ");
            out.push_str(&u16res.report());
        }
        if let Some(numcol) = self.numcol.as_ref() {
            out.push_str(" ");
            out.push_str(&numcol.report());
        }
        if let Some(dk) = self.domainkey.as_ref() {
            out.push_str(" ");
            out.push_str(&dk.report());
        }
        if let Some(osdbrow) = self.osdbrow.as_ref() {
            out.push_str(" ");
            out.push_str(&osdbrow.report());
        }
        if let Some(zipstruct) = self.zipstruct.as_ref() {
            out.push_str(" ");
            out.push_str(&zipstruct.report());
        }
        if self.cost_tracking {
            out.push_str(&format!(
                " costbits={:.3} copyact={:.3}/{} copycorrect={:.3}/{} copywrong={:.3}/{} nocopy={:.3}/{} bitposcost={:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1}",
                self.cost_total_bits,
                self.cost_copy_active_bits,
                self.cost_copy_active_count,
                self.cost_copy_correct_bits,
                self.cost_copy_correct_count,
                self.cost_copy_wrong_bits,
                self.cost_copy_wrong_count,
                self.cost_no_copy_bits,
                self.cost_no_copy_count,
                self.cost_bitpos_bits[0],
                self.cost_bitpos_bits[1],
                self.cost_bitpos_bits[2],
                self.cost_bitpos_bits[3],
                self.cost_bitpos_bits[4],
                self.cost_bitpos_bits[5],
                self.cost_bitpos_bits[6],
                self.cost_bitpos_bits[7]
            ));
            if let Some(osdbrow) = self.osdbrow.as_ref() {
                out.push_str(&osdbrow.cost_report());
            }
        }
        #[cfg(feature = "match-diagnostics")]
        {
            out.push_str(crate::text_experts::binary_probe_stats_report().as_str());
        }
        out
    }
}

impl Default for DirectFixedPointByteMixer {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn coding_p12(pr: i32) -> u32 {
    (pr as u32).clamp(1, TOTAL - 2)
}

/// Encode with the direct-segment fixed-point evaluator.
pub fn adaptive_encode_fixed_direct(data: &[u8]) -> Vec<u8> {
    adaptive_encode_fixed_direct_with_options(data, false)
}

pub fn adaptive_encode_fixed_direct_with_options(data: &[u8], zoo32: bool) -> Vec<u8> {
    adaptive_encode_fixed_direct_with_report_options(data, zoo32).0
}

/// Encode and retain a memory report.  The report is diagnostic only; it is
/// not part of the bitstream.
pub fn adaptive_encode_fixed_direct_with_report(data: &[u8]) -> (Vec<u8>, String) {
    adaptive_encode_fixed_direct_with_report_options(data, false)
}

pub fn adaptive_encode_fixed_direct_with_report_options(
    data: &[u8],
    zoo32: bool,
) -> (Vec<u8>, String) {
    adaptive_encode_fixed_direct_with_report_feature_options(
        data,
        zoo32,
        FixedFeatureOptions::legacy(),
    )
}

pub fn adaptive_encode_fixed_direct_with_report_feature_options(
    data: &[u8],
    zoo32: bool,
    features: FixedFeatureOptions,
) -> (Vec<u8>, String) {
    let mut model = DirectFixedPointByteMixer::with_feature_options(zoo32, false, features);
    model.reserve_history(data.len());
    // The arithmetic payload is byte-oriented but produced bit-by-bit.  A
    // moderate up-front reserve avoids early vector reallocations without
    // changing the bitstream.
    let mut encoder = ArithmeticEncoder::with_capacity(TOTAL, data.len() / 8 + 64);
    for &byte in data {
        for bitpos in 0..8 {
            let bit = (byte >> (7 - bitpos)) & 1;
            let p1 = coding_p12(model.bit_prob_for_encode(byte));
            encoder.write_binary::<TOTAL_SHIFT>(p1, bit);
            model.update_bit(bit);
        }
    }
    let report = model.memory_report();
    (encoder.finish(), report)
}

/// Encode from a byte reader to a byte writer with bounded I/O storage.
///
/// The model sees exactly the same byte sequence and uses the same arithmetic
/// state transitions as the in-memory encoder, so the produced payload bytes
/// are bit-identical.  Only the input chunk buffer and compressed-output
/// staging buffer are bounded; canonical match history is still unbounded by
/// format necessity and is reported honestly in STREAMV5_RESULTS measurements.
pub fn adaptive_encode_stream_with_feature_options<R: Read, W: Write>(
    input: R,
    output: W,
    zoo32: bool,
    features: FixedFeatureOptions,
) -> io::Result<(usize, String)> {
    adaptive_encode_stream_inner(
        input,
        output,
        zoo32,
        features,
        FullByteHistory::new(),
        None,
        false,
    )
}

/// Experimental-window form of the streaming encoder.  A `Some` window is not
/// the canonical format and must only be used for raw streams with a matching
/// decoder invocation.  The once-per-call branch selects a monomorphized model;
/// canonical compression itself still compiles to direct full-vector history.
pub fn adaptive_encode_stream_with_feature_options_and_window<R: Read, W: Write>(
    input: R,
    output: W,
    zoo32: bool,
    features: FixedFeatureOptions,
    history_window: Option<usize>,
    history_len_hint: Option<usize>,
) -> io::Result<(usize, String)> {
    adaptive_encode_stream_with_feature_options_and_window_costdiag(
        input,
        output,
        zoo32,
        features,
        history_window,
        history_len_hint,
        false,
    )
}

/// Encoder-side diagnostic form of the streaming encoder.  `costdiag` enables
/// write-only ideal-cost/copy-regime accounting in the returned report; the
/// arithmetic payload remains byte-identical either way.
pub fn adaptive_encode_stream_with_feature_options_and_window_costdiag<R: Read, W: Write>(
    input: R,
    output: W,
    zoo32: bool,
    features: FixedFeatureOptions,
    history_window: Option<usize>,
    history_len_hint: Option<usize>,
    costdiag: bool,
) -> io::Result<(usize, String)> {
    match history_window {
        None => adaptive_encode_stream_inner(
            input,
            output,
            zoo32,
            features,
            FullByteHistory::new(),
            history_len_hint,
            costdiag,
        ),
        Some(window) => adaptive_encode_stream_inner(
            input,
            output,
            zoo32,
            features,
            WindowByteHistory::new(window),
            history_len_hint,
            costdiag,
        ),
    }
}

fn adaptive_encode_stream_inner<H: ByteHistoryStorage, R: Read, W: Write>(
    mut input: R,
    output: W,
    zoo32: bool,
    features: FixedFeatureOptions,
    history: H,
    history_len_hint: Option<usize>,
    costdiag: bool,
) -> io::Result<(usize, String)> {
    let mut model =
        DirectFixedPointByteMixer::with_history_storage(zoo32, false, features, history);
    if costdiag {
        model.enable_cost_tracking();
    }
    if let Some(n) = history_len_hint {
        model.reserve_history(n);
    }
    let mut encoder = ArithmeticEncoder::streaming(TOTAL, output, STREAM_IO_BUFFER);
    let mut buf = vec![0u8; STREAM_IO_BUFFER];
    let mut input_bytes = 0usize;
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        input_bytes += n;
        for &byte in &buf[..n] {
            for bitpos in 0..8 {
                let bit = (byte >> (7 - bitpos)) & 1;
                let p1 = coding_p12(model.bit_prob_for_encode(byte));
                encoder.write_binary::<TOTAL_SHIFT>(p1, bit);
                model.update_bit(bit);
            }
        }
    }
    let report = model.memory_report();
    encoder.finish()?;
    Ok((input_bytes, report))
}

/// Decode exactly `num_bytes` bytes from a compressed reader to a plaintext
/// writer with bounded I/O storage.  The arithmetic bit sequence and model
/// updates are identical to the in-memory decoder.
pub fn adaptive_decode_stream_with_feature_options<R: Read, W: Write>(
    input: R,
    num_bytes: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
    output: W,
) -> io::Result<()> {
    adaptive_decode_stream_inner(
        input,
        num_bytes,
        zoo32,
        features,
        output,
        FullByteHistory::new(),
        None,
    )
}

/// Experimental-window form of the streaming decoder.  The window must match
/// the window used by the corresponding raw encoder invocation.  As in encoding,
/// the mode branch happens once and then uses statically dispatched history.
pub fn adaptive_decode_stream_with_feature_options_and_window<R: Read, W: Write>(
    input: R,
    num_bytes: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
    output: W,
    history_window: Option<usize>,
    history_len_hint: Option<usize>,
) -> io::Result<()> {
    match history_window {
        None => adaptive_decode_stream_inner(
            input,
            num_bytes,
            zoo32,
            features,
            output,
            FullByteHistory::new(),
            history_len_hint,
        ),
        Some(window) => adaptive_decode_stream_inner(
            input,
            num_bytes,
            zoo32,
            features,
            output,
            WindowByteHistory::new(window),
            history_len_hint,
        ),
    }
}

fn adaptive_decode_stream_inner<H: ByteHistoryStorage, R: Read, W: Write>(
    input: R,
    num_bytes: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
    mut output: W,
    history: H,
    history_len_hint: Option<usize>,
) -> io::Result<()> {
    let mut model =
        DirectFixedPointByteMixer::with_history_storage(zoo32, false, features, history);
    if let Some(n) = history_len_hint {
        model.reserve_history(n);
    }
    let buffered = BufReader::with_capacity(STREAM_IO_BUFFER, input);
    let mut decoder = ArithmeticDecoder::streaming(buffered, TOTAL);
    let mut out = Vec::with_capacity(STREAM_IO_BUFFER);
    for _ in 0..num_bytes {
        let mut byte = 0u8;
        for _ in 0..8 {
            let p1 = coding_p12(model.bit_prob());
            let bit = decoder.read_binary::<TOTAL_SHIFT>(p1);
            byte = (byte << 1) | bit;
            model.update_bit(bit);
        }
        out.push(byte);
        if out.len() == STREAM_IO_BUFFER {
            output.write_all(&out)?;
            out.clear();
        }
    }
    if !out.is_empty() {
        output.write_all(&out)?;
    }
    output.flush()?;
    decoder.finish_input()?;
    Ok(())
}

/// Decode exactly `num_bytes` bytes from a fixed-point bitwise payload.
pub fn adaptive_decode_fixed_direct(encoded: &[u8], num_bytes: usize) -> Vec<u8> {
    adaptive_decode_fixed_direct_with_options(encoded, num_bytes, false)
}

pub fn adaptive_decode_fixed_direct_with_options(
    encoded: &[u8],
    num_bytes: usize,
    zoo32: bool,
) -> Vec<u8> {
    adaptive_decode_fixed_direct_with_feature_options(
        encoded,
        num_bytes,
        zoo32,
        FixedFeatureOptions::legacy(),
    )
}

pub fn adaptive_decode_fixed_direct_with_feature_options(
    encoded: &[u8],
    num_bytes: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
) -> Vec<u8> {
    let mut model = DirectFixedPointByteMixer::with_feature_options(zoo32, false, features);
    model.reserve_history(num_bytes);
    let mut decoder = ArithmeticDecoder::new(encoded, TOTAL);
    let mut result = Vec::with_capacity(num_bytes);
    for _ in 0..num_bytes {
        let mut byte = 0u8;
        for _ in 0..8 {
            let p1 = coding_p12(model.bit_prob());
            let bit = decoder.read_binary::<TOTAL_SHIFT>(p1);
            byte = (byte << 1) | bit;
            model.update_bit(bit);
        }
        result.push(byte);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squash_reference_values() {
        assert_eq!(squash(-5000), 0);
        assert_eq!(squash(-2047), 1);
        assert_eq!(squash(-256), 1101);
        assert_eq!(squash(0), 2047);
        assert_eq!(squash(256), 2994);
        assert_eq!(squash(2048), 4095);
    }

    #[test]
    fn count31_posterior_lut_matches_direct_quotient_domain() {
        for z in 0..32usize {
            for o in 0..32usize {
                let direct = (o as f64 + 0.5) / (z as f64 + o as f64 + 1.0);
                assert_eq!(COUNT31_BIT_P1[z][o].to_bits(), direct.to_bits());
            }
        }
    }

    #[test]
    fn train_delta_zero_input_is_exactly_zero() {
        for err in [-28665, -7, 0, 7, 28665] {
            assert_eq!(train_delta(0, err), 0);
        }
    }

    #[test]
    fn small_roundtrips() {
        for data in [
            &b""[..],
            &b"\0"[..],
            &b"A"[..],
            &b"hello world hello world hello world"[..],
            &[0, 1, 2, 3, 250, 251, 252, 253, 254, 255][..],
        ] {
            let enc = adaptive_encode_fixed_direct(data);
            assert_eq!(adaptive_decode_fixed_direct(&enc, data.len()), data);
        }
    }

    #[test]
    fn deterministic_repeated_encode() {
        let data = b"the same deterministic bytes the same deterministic bytes";
        let a = adaptive_encode_fixed_direct(data);
        let b = adaptive_encode_fixed_direct(data);
        assert_eq!(a, b);
    }

    #[test]
    fn crown2_ppmd_small_roundtrips() {
        let default_crown = CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L | CROWN2_DBLIND3;
        let all_crown = CROWN2_ALL | CROWN2_DBLIND3 | CROWN2_WMATCHBIG;
        for data in [
            &b""[..],
            &b"\0"[..],
            &b"A"[..],
            &b"hello world hello world hello world"[..],
            &[0, 1, 2, 3, 250, 251, 252, 253, 254, 255][..],
            &[7u8; 300][..],
        ] {
            for crown2 in [
                0,
                CROWN2_MIXER2L,
                CROWN2_DBLIND,
                CROWN2_DBLIND3,
                CROWN2_WORDIND,
                default_crown,
                all_crown,
            ] {
                for ppmd in [false, true] {
                    let mut features = FixedFeatureOptions::crown2full();
                    features.crown2 = crown2;
                    features.ppmd = ppmd;
                    let enc = adaptive_encode_fixed_direct_with_report_feature_options(
                        data, true, features,
                    )
                    .0;
                    let dec = adaptive_decode_fixed_direct_with_feature_options(
                        &enc,
                        data.len(),
                        true,
                        features,
                    );
                    assert_eq!(dec, data, "crown2 roundtrip crown2={crown2} ppmd={ppmd}");
                    let enc2 = adaptive_encode_fixed_direct_with_report_feature_options(
                        data, true, features,
                    )
                    .0;
                    assert_eq!(enc, enc2, "crown2 determinism crown2={crown2} ppmd={ppmd}");
                }
            }
        }
    }

    #[test]
    fn reanchor_small_roundtrips() {
        let mut indel = Vec::new();
        for _ in 0..12 {
            indel.extend_from_slice(b"abcabcabcabc");
        }
        indel.extend_from_slice(b"XYZ");
        for _ in 0..12 {
            indel.extend_from_slice(b"abcabcabcabc");
        }
        for data in [
            &b""[..],
            &b"abcabcabcxyzabcabcabcabcabcxyzabcabcabc"[..],
            &indel[..],
            &[7u8; 300][..],
        ] {
            for use_copypost in [false, true] {
                let mut features = FixedFeatureOptions::grand_diet2();
                if use_copypost {
                    features.copypost_mode = COPYPOST_FULL;
                    features.copypost_ablate = CP_AB_NO_EVIDENCE;
                }
                features.reanchor = true;
                let enc =
                    adaptive_encode_fixed_direct_with_report_feature_options(data, true, features)
                        .0;
                let dec = adaptive_decode_fixed_direct_with_feature_options(
                    &enc,
                    data.len(),
                    true,
                    features,
                );
                assert_eq!(dec, data, "reanchor roundtrip copypost={use_copypost}");
                let enc2 =
                    adaptive_encode_fixed_direct_with_report_feature_options(data, true, features)
                        .0;
                assert_eq!(enc, enc2, "reanchor determinism copypost={use_copypost}");
            }
        }
    }

    #[test]
    fn cm2_confidence_small_roundtrips() {
        for data in [
            &b""[..],
            &b"A"[..],
            &b"hello world hello world hello world"[..],
            &[7u8; 300][..],
        ] {
            let mut features = FixedFeatureOptions::grand_diet2();
            features.copypost_mode = COPYPOST_FULL;
            features.copypost_ablate = CP_AB_NO_EVIDENCE;
            features.cm2_confidence = true;
            let enc =
                adaptive_encode_fixed_direct_with_report_feature_options(data, true, features).0;
            let dec =
                adaptive_decode_fixed_direct_with_feature_options(&enc, data.len(), true, features);
            assert_eq!(dec, data);
            let enc2 =
                adaptive_encode_fixed_direct_with_report_feature_options(data, true, features).0;
            assert_eq!(enc, enc2);
        }
    }

    #[test]
    fn v8_passenger_small_roundtrips_and_determinism() {
        let mut table = Vec::new();
        for i in 0..600u32 {
            table.extend_from_slice(&(i % 17).to_le_bytes());
            table.extend_from_slice(&(i.wrapping_mul(37) % 251).to_le_bytes());
            table.extend_from_slice(b"fixed-record-row");
        }
        let text = b"Mixed CASE mixed case Mixed CASE fixed fixed fixed fixed";
        for data in [&table[..], &text[..], &b""[..]] {
            for (confrows, record, sparsematch) in [
                (true, false, false),
                (false, true, false),
                (false, false, true),
                (true, true, true),
            ] {
                let mut features = FixedFeatureOptions::grand_diet2();
                features.copypost_mode = COPYPOST_FULL;
                features.copypost_ablate = CP_AB_NO_EVIDENCE;
                features.preconditioner = true;
                features.reanchor = true;
                features.cm2_confidence = true;
                features.confrows_ppmd = confrows;
                features.record = record;
                features.sparsematch = sparsematch;
                let enc =
                    adaptive_encode_fixed_direct_with_report_feature_options(data, true, features)
                        .0;
                let dec = adaptive_decode_fixed_direct_with_feature_options(
                    &enc,
                    data.len(),
                    true,
                    features,
                );
                assert_eq!(
                    dec, data,
                    "v8 roundtrip confrows={confrows} record={record} sparse={sparsematch}"
                );
                let enc2 =
                    adaptive_encode_fixed_direct_with_report_feature_options(data, true, features)
                        .0;
                assert_eq!(enc, enc2, "v8 encode determinism");
            }
        }
    }

    #[test]
    fn subshadow_roundtrips_determinism_and_reports_activity() {
        // Repeated anchors with single-byte substitutions are the mechanism's
        // design point: exact chains contradict, but downstream continuation
        // remains aligned at the same position.
        let mut data = Vec::new();
        for i in 0..140u32 {
            data.extend_from_slice(b"substitution shadow anchor phrase with downstream structure ");
            data.push(if i % 5 == 0 { b'X' } else { b'a' });
            data.extend_from_slice(b"tail-tail-tail-tail\n");
        }
        let mut features = streaming_v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.subshadow = SUBSHADOW_CANONICAL;
        let (batch, report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert!(report.contains("shadowact="));
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&batch, data.len(), true, features);
        assert_eq!(dec, data, "subshadow batch roundtrip");
        let (batch2, _) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert_eq!(batch, batch2, "subshadow encode determinism");
        let mut streamed_payload = Vec::new();
        adaptive_encode_stream_with_feature_options(
            std::io::Cursor::new(&data),
            &mut streamed_payload,
            true,
            features,
        )
        .unwrap();
        assert_eq!(streamed_payload, batch, "subshadow streaming=batch");

        // Feature-off remains the exact pre-p82 model for the same otherwise
        // canonical feature set, including the widened but zero-input mixer.
        features.subshadow = SUBSHADOW_OFF;
        let (off, _) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        let dec_off =
            adaptive_decode_fixed_direct_with_feature_options(&off, data.len(), true, features);
        assert_eq!(dec_off, data, "feature-off roundtrip");
    }

    #[test]
    fn p74_dmc_roundtrips_determinism_streaming_and_costdiag_neutral() {
        let mut data = Vec::new();
        for i in 0..160u32 {
            data.extend_from_slice(b"dynamic markov suffix structure adaptive adaptive ");
            data.extend_from_slice(&(i % 31).to_le_bytes());
            data.extend_from_slice(b" variable-length-context probe\n");
        }
        let mut features = streaming_v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.sparsematch = true;
        features.dmc = true;
        let (batch, report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert!(report.contains("dmc32mem="));
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&batch, data.len(), true, features);
        assert_eq!(dec, data, "p74 dmc batch roundtrip");
        let (batch2, _) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert_eq!(batch, batch2, "p74 dmc encode determinism");

        let mut streamed_payload = Vec::new();
        adaptive_encode_stream_with_feature_options(
            std::io::Cursor::new(&data),
            &mut streamed_payload,
            true,
            features,
        )
        .unwrap();
        assert_eq!(streamed_payload, batch, "p74 dmc streaming=batch");

        let mut diag_payload = Vec::new();
        let (_, diag_report) = adaptive_encode_stream_with_feature_options_and_window_costdiag(
            std::io::Cursor::new(&data),
            &mut diag_payload,
            true,
            features,
            None,
            Some(data.len()),
            true,
        )
        .unwrap();
        assert_eq!(diag_payload, batch, "costdiag must not alter payload");
        assert!(diag_report.contains("costbits="));
        assert!(diag_report.contains("copywrong="));
    }

    #[test]
    fn dmc_copy_gate_roundtrips_determinism_and_streaming() {
        let mut data = Vec::new();
        for i in 0..160u32 {
            data.extend_from_slice(b"copy confident repeated exact suffix ");
            data.extend_from_slice(&(i % 13).to_le_bytes());
            data.extend_from_slice(b" while the dmc forest learns conflicting continuations\n");
        }
        let mut features = streaming_v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.sparsematch = true;
        features.pos2lite = 83;
        features.dmc = true;
        features.dmc_copy_gate = true;
        let (batch, report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert!(report.contains("dmcgatebits="));
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&batch, data.len(), true, features);
        assert_eq!(dec, data, "dmcgate batch roundtrip");
        let (batch2, _) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert_eq!(batch, batch2, "dmcgate encode determinism");

        let mut streamed_payload = Vec::new();
        adaptive_encode_stream_with_feature_options(
            std::io::Cursor::new(&data),
            &mut streamed_payload,
            true,
            features,
        )
        .unwrap();
        assert_eq!(streamed_payload, batch, "dmcgate streaming=batch");
    }

    #[test]
    fn grandv10_pos2_numeric_roundtrips_determinism_and_streaming() {
        let mut data = Vec::new();
        for row in 0..90u32 {
            data.extend_from_slice(b"fixed-record numeric binary row ");
            data.extend_from_slice(&row.to_le_bytes());
            data.extend_from_slice(&(row * 17).to_le_bytes());
            data.extend_from_slice(b"   ");
        }
        let mut features = streaming_v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.sparsematch = true;
        features.pos2lite = 83;
        features.numeric_lms = true;
        features.numeric_hand = true;
        let (batch, report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert!(report.contains("numericmem="));
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&batch, data.len(), true, features);
        assert_eq!(dec, data, "grand-v10 pos2+numeric batch roundtrip");
        let (batch2, _) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert_eq!(batch, batch2, "grand-v10 pos2+numeric encode determinism");
        let mut streamed_payload = Vec::new();
        adaptive_encode_stream_with_feature_options(
            std::io::Cursor::new(&data),
            &mut streamed_payload,
            true,
            features,
        )
        .unwrap();
        assert_eq!(
            streamed_payload, batch,
            "grand-v10 pos2+numeric streaming=batch"
        );
    }

    #[test]
    fn p84_linecap_roundtrips_determinism_and_streaming() {
        let mut data = Vec::new();
        for row in 0..120u32 {
            data.extend_from_slice(
                format!(
                    "  <row id=\"{}\">Capitalized ALLCAPS lowercase</row>\n",
                    row
                )
                .as_bytes(),
            );
            data.extend_from_slice(b"  <row id=\"next\">Capitalized ALLCAPS lowercase</row>\n");
        }
        let mut features = streaming_v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.sparsematch = true;
        features.pos2lite = 83;
        features.dmc = true;
        features.linemodel = true;
        features.capstate = true;
        let (batch, report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert!(report.contains("linemem="));
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&batch, data.len(), true, features);
        assert_eq!(dec, data, "p84 linecap batch roundtrip");
        let (batch2, _) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert_eq!(batch, batch2, "p84 linecap encode determinism");
        let mut streamed_payload = Vec::new();
        adaptive_encode_stream_with_feature_options(
            std::io::Cursor::new(&data),
            &mut streamed_payload,
            true,
            features,
        )
        .unwrap();
        assert_eq!(streamed_payload, batch, "p84 linecap streaming=batch");
    }

    #[test]
    fn v8_sparse_record_streaming_matches_batch() {
        let mut data = Vec::new();
        for i in 0..120u32 {
            data.extend_from_slice(b"CaseInsensitive caseinsensitive prefix ");
            data.extend_from_slice(&(i % 23).to_le_bytes());
            data.extend_from_slice(b" rowtail rowtail\n");
        }
        let mut features = streaming_v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.record = true;
        features.sparsematch = true;
        let (batch, _) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        let mut streamed_payload = Vec::new();
        adaptive_encode_stream_with_feature_options(
            std::io::Cursor::new(&data),
            &mut streamed_payload,
            true,
            features,
        )
        .unwrap();
        assert_eq!(streamed_payload, batch);
        let mut decoded = Vec::new();
        adaptive_decode_stream_with_feature_options(
            std::io::Cursor::new(&streamed_payload),
            data.len(),
            true,
            features,
            &mut decoded,
        )
        .unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn grand_ppmd_small_roundtrips() {
        for data in [
            &b""[..],
            &b"\0"[..],
            &b"A"[..],
            &b"hello world hello world hello world"[..],
            &[0, 1, 2, 3, 250, 251, 252, 253, 254, 255][..],
            &[7u8; 300][..],
        ] {
            for zoo32 in [false, true] {
                let features = FixedFeatureOptions::grand();
                let enc =
                    adaptive_encode_fixed_direct_with_report_feature_options(data, zoo32, features)
                        .0;
                let dec = adaptive_decode_fixed_direct_with_feature_options(
                    &enc,
                    data.len(),
                    zoo32,
                    features,
                );
                assert_eq!(dec, data, "grand ppmd roundtrip zoo32={zoo32}");
                let enc2 =
                    adaptive_encode_fixed_direct_with_report_feature_options(data, zoo32, features)
                        .0;
                assert_eq!(enc, enc2, "grand ppmd encode determinism zoo32={zoo32}");
            }
        }
    }

    #[test]
    fn grand_ppmd_longer_pseudo_random_roundtrip() {
        // Deterministic pseudo-random-ish bytes exercise collision and
        // overflow paths in the owned order-5/6/7 tables and hi lanes while
        // the full grand feature composition is active.
        let mut data = Vec::new();
        let mut state = 0x12345678u32;
        for i in 0..40_000u32 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((state >> 24) as u8 ^ (i % 31) as u8);
        }
        let features = FixedFeatureOptions::grand();
        let (enc, _report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&enc, data.len(), true, features);
        assert_eq!(dec, data);
    }

    #[test]
    fn u16res_sleeping_lane_roundtrip_and_determinism() {
        // Smooth little-endian u16 samples with small deterministic low-byte
        // noise: enough stride-2 high-byte stability to wake the detector.
        let mut data = Vec::new();
        let mut sample = 7000u32;
        for i in 0..4096u32 {
            sample = sample
                .wrapping_add(17 + ((i.wrapping_mul(37) >> 3) & 15))
                .wrapping_sub((i >> 7) & 7);
            data.extend_from_slice(&(sample as u16).to_le_bytes());
        }
        let mut features = FixedFeatureOptions::grand();
        features.u16res = true;
        let (enc, report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert!(report.contains("u16resmem="));
        assert!(report.contains("awake=true"), "{report}");
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&enc, data.len(), true, features);
        assert_eq!(dec, data);
        let enc2 =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features).0;
        assert_eq!(enc, enc2);
    }

    #[test]
    fn numcol_sleeping_lane_roundtrip_and_determinism() {
        // Numeric-like 24-byte rows: little-endian counters/progressions,
        // constants, two noise bytes, and exact replication of the first noise
        // byte into cols16..19.  This exercises detector wake plus all lanes.
        let mut data = Vec::new();
        let mut noise = 0x39u8;
        for i in 0..96u32 {
            noise = noise.wrapping_mul(73).wrapping_add(41);
            data.extend_from_slice(&i.to_le_bytes());
            data.extend_from_slice(&((i.wrapping_mul(7)) as u16).to_le_bytes());
            data.push(noise);
            data.push((noise >> 6) & 3);
            data.extend_from_slice(b"ABC!");
            data.extend_from_slice(&(i.wrapping_mul(3)).to_le_bytes());
            data.extend_from_slice(&[noise, noise, noise, noise]);
            data.extend_from_slice(b"    ");
        }
        let mut features = FixedFeatureOptions::grand();
        features.numcol_mask = crate::numcol_experts::NUMCOL_ALL;
        let (enc, report) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        assert!(report.contains("numcolmem="));
        assert!(report.contains("awake=true"), "{report}");
        let dec =
            adaptive_decode_fixed_direct_with_feature_options(&enc, data.len(), true, features);
        assert_eq!(dec, data);
        let enc2 =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features).0;
        assert_eq!(enc, enc2);
    }

    fn streaming_v5_features() -> FixedFeatureOptions {
        let mut features = FixedFeatureOptions::grand_diet2();
        features.copypost_mode = COPYPOST_FULL;
        features.copypost_ablate = CP_AB_NO_EVIDENCE;
        features.preconditioner = true;
        features
    }

    #[test]
    fn streaming_fixed_codec_matches_batch_and_roundtrips() {
        let mut data = Vec::new();
        for i in 0..80usize {
            data.extend_from_slice(b"the streaming bit-exactness oracle block ");
            data.extend_from_slice(&(i as u32).to_be_bytes());
            data.extend_from_slice(b" -- repeated suffix repeated suffix\n");
        }
        for features in [
            FixedFeatureOptions::legacy(),
            FixedFeatureOptions::grand(),
            streaming_v5_features(),
        ] {
            let (batch, _) =
                adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
            let mut streamed_payload = Vec::new();
            let (streamed_len, _) = adaptive_encode_stream_with_feature_options(
                std::io::Cursor::new(&data),
                &mut streamed_payload,
                true,
                features,
            )
            .unwrap();
            assert_eq!(streamed_len, data.len());
            assert_eq!(streamed_payload, batch);

            let mut decoded = Vec::new();
            adaptive_decode_stream_with_feature_options(
                std::io::Cursor::new(&streamed_payload),
                data.len(),
                true,
                features,
                &mut decoded,
            )
            .unwrap();
            assert_eq!(decoded, data);
        }
    }

    #[test]
    fn streaming_fixed_codec_matches_batch_with_crown2_wordmatch() {
        let mut data = Vec::new();
        for i in 0..60usize {
            data.extend_from_slice(b"<article>word match continuation streaming test</article>\n");
            data.extend_from_slice(&(i as u32).to_be_bytes());
        }
        let mut features = streaming_v5_features();
        features.crown2 |= CROWN2_WORDMATCH;
        let (batch, _) =
            adaptive_encode_fixed_direct_with_report_feature_options(&data, true, features);
        let mut streamed_payload = Vec::new();
        adaptive_encode_stream_with_feature_options(
            std::io::Cursor::new(&data),
            &mut streamed_payload,
            true,
            features,
        )
        .unwrap();
        assert_eq!(streamed_payload, batch);
        let mut decoded = Vec::new();
        adaptive_decode_stream_with_feature_options(
            std::io::Cursor::new(&streamed_payload),
            data.len(),
            true,
            features,
            &mut decoded,
        )
        .unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn dyadic_cache_matches_sparse_range_scans() {
        let mut table = SparseCountTable::new(16, 2, false);
        let slot = table.slot_for_update(0xD1A11C);
        // Exercise both inline entries and a deterministic overflow chain,
        // including repeated counts and zero bits in every prefix position.
        for rep in 0..23u32 {
            let byte = (rep.wrapping_mul(53).wrapping_add(17) & 0xff) as u8;
            for _ in 0..=rep % 5 {
                table.increment(slot, byte);
            }
        }
        let mut cache = [0u32; 256];
        assert!(build_sparse_dyadic_u32(&mut cache, &table, slot as isize));
        assert_eq!(cache[0], sparse_count_range(&table, slot as isize, 0, 256));
        for bitpos in 0..8usize {
            let width = 256usize >> (bitpos + 1);
            for partial in 0usize..(1usize << bitpos) {
                let lo = (partial << (8 - bitpos)) + width;
                let hi = lo + width;
                let idx = dyadic_index(lo, hi, bitpos, partial as u8);
                assert_eq!(
                    cache[idx],
                    sparse_count_range(&table, slot as isize, lo, hi),
                    "bitpos={bitpos} partial={partial} interval=[{lo},{hi})"
                );
            }
        }

        let mut qcache = [0u64; 256];
        assert!(build_sparse32qs_dyadic(&mut qcache, &table, slot as isize));
        assert_eq!(
            qcache[0] as f64,
            sparse32qs_count_range(&table, slot as isize, 0, 256)
        );
        for bitpos in 0..8usize {
            let width = 256usize >> (bitpos + 1);
            for partial in 0usize..(1usize << bitpos) {
                let lo = (partial << (8 - bitpos)) + width;
                let hi = lo + width;
                let idx = dyadic_index(lo, hi, bitpos, partial as u8);
                assert_eq!(
                    qcache[idx] as f64,
                    sparse32qs_count_range(&table, slot as isize, lo, hi),
                    "q32 bitpos={bitpos} partial={partial} interval=[{lo},{hi})"
                );
            }
        }
    }

    #[test]
    fn experimental_windowed_history_raw_stream_roundtrips() {
        let mut data = Vec::new();
        for i in 0..40usize {
            data.extend_from_slice(b"windowed match history experiment ");
            data.extend_from_slice(&(i as u16).to_be_bytes());
        }
        let mut features = streaming_v5_features();
        // Window eviction is raw-research-only, but the grand-v8 sparse-match
        // experts consume history through the same absolute-position trait as
        // the copy substrate.  Enable every v8 passenger here so evicted-slot
        // replay is symmetrically covered rather than implicitly assuming a
        // full vector.  Record does not read history directly, but exercising
        // it in the same stream guards its byte-position accounting.
        features.confrows_ppmd = true;
        features.record = true;
        features.sparsematch = true;
        let window = Some(256usize);
        let mut payload = Vec::new();
        adaptive_encode_stream_with_feature_options_and_window(
            std::io::Cursor::new(&data),
            &mut payload,
            true,
            features,
            window,
            None,
        )
        .unwrap();
        let mut decoded = Vec::new();
        adaptive_decode_stream_with_feature_options_and_window(
            std::io::Cursor::new(&payload),
            data.len(),
            true,
            features,
            &mut decoded,
            window,
            None,
        )
        .unwrap();
        assert_eq!(decoded, data);
    }
}
