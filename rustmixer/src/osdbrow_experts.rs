//! p143 sleeping MyISAM dynamic-row/frame experts for OSDB-like data.
//!
//! The NORACLE3 decomposition showed that the large osdb oracle gap is not a
//! generic database effect: the first MiB is a sequence of small MyISAM
//! dynamic blocks whose payloads have a fixed causal schema.  Row bytes are
//! therefore badly misaligned for ordinary fixed-period experts, but exactly
//! aligned once the type-1/type-3 block header and the two causal string
//! length bytes are tracked.
//!
//! This module implements that parser as a sleeping expert family.  All keys
//! are byte-invariant functions of bytes already decoded; bit-node identity is
//! folded in by `BinaryContextTable`, and first-use contexts train invisibly.
//! Before the detector has completed several structurally valid rows every
//! lane is inactive, so the family neither mixes nor trains.  A structural
//! contradiction after wake poisons the family permanently rather than risking
//! collateral adaptation on non-OSDB data.
//!
//! The lanes deliberately separate four mechanisms:
//!
//! * block/frame control state (type, length, alignment padding, row control);
//! * binary integer/float column marginals and causal byte-prefix/carry state;
//! * bounded string positional marginals and order-1/order-2 predecessor state;
//! * schema length state, including the causal row-length residual available
//!   at the address-length byte.  This is schema arithmetic, not a recency or
//!   memorization model of the length sequence.
//!
//! Everything is deterministic integer arithmetic and replayed in the same
//! order by encoder and decoder.

use crate::diet_experts::mix64;
use crate::text_experts::BinaryContextTable;

pub const OSDBROW_LANES: usize = 10;
pub const OSDBROW_FRAME: usize = 0;
pub const OSDBROW_NUMMARG: usize = 1;
pub const OSDBROW_INTSEQ: usize = 2;
pub const OSDBROW_FLOATSEQ: usize = 3;
pub const OSDBROW_STRMARG: usize = 4;
pub const OSDBROW_STRPREV1: usize = 5;
pub const OSDBROW_STRPREV2: usize = 6;
pub const OSDBROW_LENGTHS: usize = 7;
pub const OSDBROW_STRBYTE: usize = 8;
pub const OSDBROW_NUMTEXT: usize = 9;
pub const OSDBROW_BINARY_LANES: usize = 8;
pub const OSDBROW_CANONICAL_MASK: u16 = (1u16 << OSDBROW_LANES) - 1;

const MAX_ROW_LEN: usize = 192;
const WAKE_ROWS: u32 = 4;

// Block scanner phases.
const BP_TYPE: u8 = 0;
const BP_LEN_HI: u8 = 1;
const BP_LEN_LO: u8 = 2;
const BP_UNUSED: u8 = 3;
const BP_ROW: u8 = 4;
const BP_PAD: u8 = 5;

// Row schema phases.  In the normal fixed form FIXED covers relative payload
// bytes 0..=21 and byte 22 is the decimal-length byte.  In the zero-col_int
// omission form the four col_int bytes are physically absent, so FIXED ends at
// relative byte 17 instead; the parser tracks that causal bitmap variant.
const FP_FIXED: u8 = 0;
const FP_DEC_LEN: u8 = 1;
const FP_DEC: u8 = 2;
const FP_DATE_LEN: u8 = 3;
const FP_DATE: u8 = 4;
const FP_CODE: u8 = 5;
const FP_NAME: u8 = 6;
const FP_ADDR_LEN: u8 = 7;
const FP_ADDR: u8 = 8;
const FP_END: u8 = 9;

// Coarse byte roles used by the contexts and diagnostics.
const ROLE_NONE: u8 = 0;
const ROLE_BLOCK_TYPE: u8 = 1;
const ROLE_LEN_HI: u8 = 2;
const ROLE_LEN_LO: u8 = 3;
const ROLE_UNUSED: u8 = 4;
const ROLE_PADDING: u8 = 5;
const ROLE_FLAGS: u8 = 6;
const ROLE_NULLMAP: u8 = 7;
const ROLE_NUMERIC: u8 = 8;
const ROLE_DEC_LEN: u8 = 9;
const ROLE_DEC: u8 = 10;
const ROLE_DATE_LEN: u8 = 11;
const ROLE_DATE: u8 = 12;
const ROLE_CODE: u8 = 13;
const ROLE_NAME: u8 = 14;
const ROLE_ADDR_LEN: u8 = 15;
const ROLE_ADDR: u8 = 16;
const ROLE_ROW_EXTRA: u8 = 17;

#[inline]
fn packed2(a: u64, b: u64, ns: u64) -> u64 {
    mix64(ns ^ a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
}

#[inline]
fn packed4(a: u64, b: u64, c: u64, d: u64, ns: u64) -> u64 {
    mix64(
        ns ^ a.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ c.wrapping_mul(0x1656_67B1_9E37_79F9)
            ^ d.wrapping_mul(0xD6E8_FEB8_6659_3D39),
    )
}

#[inline]
fn ascii_printable(byte: u8) -> bool {
    (0x20..=0x7e).contains(&byte)
}

// p158 byte-valued histogram lanes.  Unlike the bit-node BinaryContextTable
// lanes above, these tables maintain one coherent 256-way byte distribution
// per schema context and derive all eight MSB-first bit probabilities from
// that distribution.  Counts are scaled by eight so a small symmetric binary
// prior (one count unit per side) expresses the structural prior that these
// schema-aligned small-cardinality contexts are usually low entropy, while
// still adapting to genuinely ambiguous first-character/length collisions.
//
// p170 representation note: the p158 counts are already u8 saturating counts;
// there is no free u16->u8 narrowing left to harvest.  The sparse modes below
// instead exploit the measured fact that most rows have only one or a few
// nonzero byte counts.  They are exact logical representations: zero counts
// are implicit in the inline small row, and rows which exceed the inline
// width spill to a dense 256-count side row without changing the visible
// count sequence.  SparseLazy additionally allocates a backing entry only the
// first time a direct-mapped logical slot is touched; untouched slots are
// exactly the zero/empty entries of the dense direct-mapped table.
pub const OSDBHIST_DENSE: u8 = 0;
pub const OSDBHIST_SPARSE: u8 = 1;
pub const OSDBHIST_LAZYSPARSE: u8 = 2;
pub const OSDBHIST_DEFAULT_SLOTS: usize = 16384;
const HIST_UNIT: u8 = 8;
const HIST_TOTAL_LIMIT: u16 = 1024;
const HIST_PRIOR: u64 = 1;
const SPARSE_K: usize = 4;
const NO_DENSE_ROW: u32 = u32::MAX;
const NO_SPARSE_SLOT: u32 = u32::MAX;
// Logical field bytes in SparseHistEntry, excluding Rust alignment padding.
// This parallels the long-standing logical-table accounting used elsewhere in
// the codec; allocated capacity is reported separately for dynamic lazy rows.
const SPARSE_ENTRY_LOGICAL_BYTES: usize = 8 + 4 + 2 + 1 + SPARSE_K + SPARSE_K;

#[derive(Clone)]
struct ByteHistEntry {
    key: u64,
    total: u16,
    counts: [u8; 256],
}

impl ByteHistEntry {
    fn empty() -> Self {
        Self {
            key: 0,
            total: 0,
            counts: [0; 256],
        }
    }
}

#[derive(Clone)]
struct SparseHistEntry {
    key: u64,
    dense_index: u32,
    total: u16,
    len: u8,
    syms: [u8; SPARSE_K],
    counts: [u8; SPARSE_K],
}

impl SparseHistEntry {
    fn empty() -> Self {
        Self {
            key: 0,
            dense_index: NO_DENSE_ROW,
            total: 0,
            len: 0,
            syms: [0; SPARSE_K],
            counts: [0; SPARSE_K],
        }
    }
}

enum HistStorage {
    Dense(Vec<ByteHistEntry>),
    SparseDirect(Vec<SparseHistEntry>),
    SparseLazy {
        slot_entries: Vec<u32>,
        entries: Vec<SparseHistEntry>,
    },
}

/// Optional encoder/decoder-neutral census for the memory mission.  It is
/// allocated only under PIPR_OSDBHIST_CENSUS=1, is never used by predictions,
/// and is excluded from osdbrowmem logical model accounting.
struct HistCensus {
    touched: Vec<u64>,
    updates: Vec<u32>,
    prepares: u64,
    participating: u64,
    firstuse: u64,
    replacements_live: u64,
    replacements_dead: u64,
    replacements_created: u64,
}

impl HistCensus {
    fn new(slots: usize) -> Self {
        Self {
            touched: vec![0; slots.div_ceil(64)],
            updates: vec![0; slots],
            prepares: 0,
            participating: 0,
            firstuse: 0,
            replacements_live: 0,
            replacements_dead: 0,
            replacements_created: 0,
        }
    }

    #[inline]
    fn mark_update(&mut self, slot: usize) {
        self.touched[slot / 64] |= 1u64 << (slot & 63);
        self.updates[slot] = self.updates[slot].saturating_add(1);
    }

    fn touched_slots(&self) -> usize {
        self.touched
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }
}

/// Exact-key direct-mapped byte histogram with a cumulative snapshot for the
/// currently prepared dense context.  The table is write-only with respect to
/// the detector and is replayed identically by encoder and decoder.
struct ByteHistogramTable {
    storage: HistStorage,
    mask: usize,
    active_context: bool,
    participating: bool,
    update_index: usize,
    // Cache the lazy backing-entry ordinal for the currently prepared context.
    // Without this, every one of the eight bit probes repeated the slot->entry
    // indirection; the cache is representation-only and does not alter the
    // logical direct-mapped table.
    active_entry_index: u32,
    pending_key: u64,
    cum: [u32; 257],
    dense_rows: Vec<[u8; 256]>,
    census: Option<Box<HistCensus>>,
}

impl ByteHistogramTable {
    #[cfg(test)]
    fn new(slots: usize) -> Self {
        Self::with_config(slots, OSDBHIST_DENSE, false)
    }

    fn with_config(slots: usize, mode: u8, census: bool) -> Self {
        assert!(slots.is_power_of_two() && slots >= 16);
        let storage = match mode {
            OSDBHIST_DENSE => HistStorage::Dense(vec![ByteHistEntry::empty(); slots]),
            OSDBHIST_SPARSE => HistStorage::SparseDirect(vec![SparseHistEntry::empty(); slots]),
            OSDBHIST_LAZYSPARSE => HistStorage::SparseLazy {
                slot_entries: vec![NO_SPARSE_SLOT; slots],
                entries: Vec::new(),
            },
            _ => panic!("unknown osdb byte-histogram mode {mode}"),
        };
        Self {
            storage,
            mask: slots - 1,
            active_context: false,
            participating: false,
            update_index: 0,
            active_entry_index: NO_SPARSE_SLOT,
            pending_key: 0,
            cum: [0; 257],
            dense_rows: Vec::new(),
            census: census.then(|| Box::new(HistCensus::new(slots))),
        }
    }

    fn slots(&self) -> usize {
        self.mask + 1
    }

    fn cum_from_dense(counts: &[u8; 256]) -> [u32; 257] {
        let mut cum = [0u32; 257];
        let mut acc = 0u32;
        for v in 0..256usize {
            cum[v] = acc;
            acc += counts[v] as u32;
        }
        cum[256] = acc;
        cum
    }

    /// Byte-boundary exact-context probe.  First-use contexts deliberately do
    /// not participate; they become visible only after one complete byte has
    /// been revealed, preserving the sleeping-expert neutrality discipline.
    fn prepare(&mut self, context: u64, active: bool) {
        self.active_context = active;
        self.participating = false;
        self.update_index = 0;
        self.active_entry_index = NO_SPARSE_SLOT;
        self.pending_key = 0;
        if !active {
            return;
        }
        let key = context | 1;
        let home = (mix64(key) as usize) & self.mask;
        self.update_index = home;
        self.pending_key = key;
        if let Some(census) = self.census.as_mut() {
            census.prepares += 1;
        }

        let mut dense_row_for_hit = None;
        let hit = match &self.storage {
            HistStorage::Dense(entries) => {
                let entry = &entries[home];
                entry.key == key && entry.total != 0
            }
            HistStorage::SparseDirect(entries) => {
                let entry = &entries[home];
                self.active_entry_index = home as u32;
                if entry.key == key && entry.total != 0 {
                    if entry.dense_index != NO_DENSE_ROW {
                        dense_row_for_hit = Some(entry.dense_index as usize);
                    }
                    true
                } else {
                    false
                }
            }
            HistStorage::SparseLazy {
                slot_entries,
                entries,
            } => {
                let entry_index = slot_entries[home];
                self.active_entry_index = entry_index;
                if entry_index != NO_SPARSE_SLOT {
                    let entry = &entries[entry_index as usize];
                    if entry.key == key && entry.total != 0 {
                        if entry.dense_index != NO_DENSE_ROW {
                            dense_row_for_hit = Some(entry.dense_index as usize);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        };
        if !hit {
            if let Some(census) = self.census.as_mut() {
                census.firstuse += 1;
            }
            return;
        }

        match &self.storage {
            HistStorage::Dense(entries) => {
                self.cum = Self::cum_from_dense(&entries[home].counts);
            }
            HistStorage::SparseDirect(_) | HistStorage::SparseLazy { .. } => {
                if let Some(row_index) = dense_row_for_hit {
                    self.cum = Self::cum_from_dense(&self.dense_rows[row_index]);
                }
            }
        }
        self.participating = true;
        if let Some(census) = self.census.as_mut() {
            census.participating += 1;
        }
    }

    #[inline]
    fn bit_window_masses(&self, bitpos: usize, partial: u8) -> (u64, u64) {
        debug_assert!(bitpos < 8);
        let range = 1usize << (7 - bitpos);
        let base = if bitpos == 0 {
            0usize
        } else {
            ((partial as usize) << (8 - bitpos)) & 0xff
        };
        let n0 = (self.cum[base + range] - self.cum[base]) as u64;
        let n1 = (self.cum[base + 2 * range] - self.cum[base + range]) as u64;
        (n0, n1)
    }

    #[inline]
    fn sparse_bit_window_masses(
        &self,
        entry: &SparseHistEntry,
        bitpos: usize,
        partial: u8,
    ) -> (u64, u64) {
        if entry.dense_index != NO_DENSE_ROW {
            return self.bit_window_masses(bitpos, partial);
        }
        let mut n0 = 0u64;
        let mut n1 = 0u64;
        for i in 0..entry.len as usize {
            let sym = entry.syms[i] as usize;
            let prefix_matches = bitpos == 0 || (sym >> (8 - bitpos)) == partial as usize;
            if !prefix_matches {
                continue;
            }
            let count = entry.counts[i] as u64;
            if ((sym >> (7 - bitpos)) & 1) == 0 {
                n0 += count;
            } else {
                n1 += count;
            }
        }
        (n0, n1)
    }

    /// Return a q12 probability for the next bit in the coherent byte
    /// distribution.  `bitctx` is the codec's leading-one partial-byte form.
    fn input_q12(&self, bitctx: u8) -> Option<u16> {
        if !self.participating {
            return None;
        }
        debug_assert!(bitctx != 0);
        let bitpos = (7 - bitctx.leading_zeros()) as usize;
        let partial = if bitpos == 0 {
            0
        } else {
            bitctx & ((1u8 << bitpos) - 1)
        };
        let (n0, n1) = match &self.storage {
            HistStorage::Dense(_) => self.bit_window_masses(bitpos, partial),
            HistStorage::SparseDirect(entries) => {
                self.sparse_bit_window_masses(&entries[self.update_index], bitpos, partial)
            }
            HistStorage::SparseLazy { entries, .. } => {
                let idx = self.active_entry_index;
                debug_assert_ne!(idx, NO_SPARSE_SLOT);
                self.sparse_bit_window_masses(&entries[idx as usize], bitpos, partial)
            }
        };
        let q = ((n1 + HIST_PRIOR) * 4095) / (n0 + n1 + 2 * HIST_PRIOR);
        Some(q.min(4095) as u16)
    }

    /// Apply the exact bounded-count update sequence to one sparse logical row.
    /// The visible count vector is bit-for-bit the dense [u8;256] vector:
    /// absent small-row symbols are zero, while oversubscribed rows spill to a
    /// dense side row and continue under exactly the dense rules.
    fn update_sparse_entry(
        entry: &mut SparseHistEntry,
        dense_rows: &mut Vec<[u8; 256]>,
        key: u64,
        byte: u8,
    ) -> (bool, bool) {
        let mut replacement_live = false;
        let mut replacement_dead = false;
        if entry.key != key {
            replacement_live = entry.total != 0;
            replacement_dead = entry.key != 0 && entry.total == 0;
            entry.key = key;
            entry.total = 0;
            entry.len = 0;
            entry.syms = [0; SPARSE_K];
            entry.counts = [0; SPARSE_K];
            if entry.dense_index != NO_DENSE_ROW {
                dense_rows[entry.dense_index as usize] = [0; 256];
            }
        }
        if entry.total + HIST_UNIT as u16 >= HIST_TOTAL_LIMIT {
            if entry.dense_index != NO_DENSE_ROW {
                let row = &mut dense_rows[entry.dense_index as usize];
                let mut total = 0u16;
                for count in row.iter_mut() {
                    *count >>= 1;
                    total += *count as u16;
                }
                entry.total = total;
            } else {
                let mut write = 0usize;
                let mut total = 0u16;
                for read in 0..entry.len as usize {
                    let count = entry.counts[read] >> 1;
                    if count != 0 {
                        entry.syms[write] = entry.syms[read];
                        entry.counts[write] = count;
                        total += count as u16;
                        write += 1;
                    }
                }
                entry.len = write as u8;
                entry.total = total;
            }
        }

        if entry.dense_index != NO_DENSE_ROW {
            let row = &mut dense_rows[entry.dense_index as usize];
            row[byte as usize] = row[byte as usize].saturating_add(HIST_UNIT);
        } else {
            let mut found = None;
            for i in 0..entry.len as usize {
                if entry.syms[i] == byte {
                    found = Some(i);
                    break;
                }
            }
            if let Some(i) = found {
                entry.counts[i] = entry.counts[i].saturating_add(HIST_UNIT);
            } else if (entry.len as usize) < SPARSE_K {
                let i = entry.len as usize;
                entry.syms[i] = byte;
                entry.counts[i] = HIST_UNIT;
                entry.len += 1;
            } else {
                let mut row = [0u8; 256];
                for i in 0..entry.len as usize {
                    row[entry.syms[i] as usize] = entry.counts[i];
                }
                row[byte as usize] = row[byte as usize].saturating_add(HIST_UNIT);
                dense_rows.push(row);
                entry.dense_index = (dense_rows.len() - 1) as u32;
                entry.len = 0;
                entry.syms = [0; SPARSE_K];
                entry.counts = [0; SPARSE_K];
            }
        }
        entry.total = entry.total.saturating_add(HIST_UNIT as u16);
        (replacement_live, replacement_dead)
    }

    /// Reveal the complete byte for the prepared context.  Key replacement is
    /// deterministic direct-mapped collision handling; counts are halved when
    /// the scaled total reaches the bounded geometry limit.
    fn update(&mut self, byte: u8) {
        if !self.active_context {
            return;
        }
        let idx = self.update_index;
        let mut replacement_live = false;
        let mut replacement_dead = false;
        let mut created = false;
        match &mut self.storage {
            HistStorage::Dense(entries) => {
                let entry = &mut entries[idx];
                if entry.key != self.pending_key {
                    replacement_live = entry.total != 0;
                    replacement_dead = entry.key != 0 && entry.total == 0;
                    entry.key = self.pending_key;
                    entry.total = 0;
                    entry.counts = [0; 256];
                }
                if entry.total + HIST_UNIT as u16 >= HIST_TOTAL_LIMIT {
                    let mut total = 0u16;
                    for count in &mut entry.counts {
                        *count >>= 1;
                        total += *count as u16;
                    }
                    entry.total = total;
                }
                entry.counts[byte as usize] = entry.counts[byte as usize].saturating_add(HIST_UNIT);
                entry.total = entry.total.saturating_add(HIST_UNIT as u16);
            }
            HistStorage::SparseDirect(entries) => {
                let (live, dead) = Self::update_sparse_entry(
                    &mut entries[idx],
                    &mut self.dense_rows,
                    self.pending_key,
                    byte,
                );
                replacement_live = live;
                replacement_dead = dead;
            }
            HistStorage::SparseLazy {
                slot_entries,
                entries,
            } => {
                let entry_index = if slot_entries[idx] == NO_SPARSE_SLOT {
                    created = true;
                    let new_index = entries.len() as u32;
                    slot_entries[idx] = new_index;
                    entries.push(SparseHistEntry::empty());
                    new_index as usize
                } else {
                    slot_entries[idx] as usize
                };
                let (live, dead) = Self::update_sparse_entry(
                    &mut entries[entry_index],
                    &mut self.dense_rows,
                    self.pending_key,
                    byte,
                );
                replacement_live = live;
                replacement_dead = dead;
            }
        }
        if let Some(census) = self.census.as_mut() {
            census.mark_update(idx);
            census.replacements_live += u64::from(replacement_live);
            census.replacements_dead += u64::from(replacement_dead);
            census.replacements_created += u64::from(created);
        }
    }

    fn memory_bytes(&self) -> usize {
        let base = match &self.storage {
            // Keep p158's field-logical dense accounting for direct comparison
            // with the published 13,797,576B osdbrowmem number.
            HistStorage::Dense(entries) => entries.len() * (8 + 2 + 256),
            HistStorage::SparseDirect(entries) => entries.len() * SPARSE_ENTRY_LOGICAL_BYTES,
            HistStorage::SparseLazy {
                slot_entries,
                entries,
            } => slot_entries.len() * 4 + entries.len() * SPARSE_ENTRY_LOGICAL_BYTES,
        };
        base + self.dense_rows.len() * 256 + self.cum.len() * 4
    }

    /// Conservative allocated backing memory for dynamically growing vectors.
    /// For exact preallocated geometries this equals memory_bytes; lazy rows
    /// can temporarily have Vec capacity larger than their live entry count.
    fn allocated_memory_bytes(&self) -> usize {
        let base = match &self.storage {
            HistStorage::Dense(entries) => entries.capacity() * (8 + 2 + 256),
            HistStorage::SparseDirect(entries) => entries.capacity() * SPARSE_ENTRY_LOGICAL_BYTES,
            HistStorage::SparseLazy {
                slot_entries,
                entries,
            } => slot_entries.capacity() * 4 + entries.capacity() * SPARSE_ENTRY_LOGICAL_BYTES,
        };
        base + self.dense_rows.capacity() * 256 + self.cum.len() * 4
    }

    fn census_report(&self, label: &str) -> String {
        let Some(census) = self.census.as_ref() else {
            return String::new();
        };
        let slots = self.slots();
        let mut nonzero_buckets = [0u64; 8];
        let mut end_nonempty = 0u64;
        let mut end_count_mass = 0u64;
        fn bucket(nonzero: usize) -> usize {
            match nonzero {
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
        fn scan_dense_counts(
            counts: &[u8; 256],
            nonzero_buckets: &mut [u64; 8],
            end_nonempty: &mut u64,
            end_count_mass: &mut u64,
            total: u16,
        ) {
            if total != 0 {
                *end_nonempty += 1;
                *end_count_mass += total as u64;
                let nz = counts.iter().filter(|&&c| c != 0).count();
                nonzero_buckets[bucket(nz)] += 1;
            }
        }
        match &self.storage {
            HistStorage::Dense(entries) => {
                for entry in entries {
                    scan_dense_counts(
                        &entry.counts,
                        &mut nonzero_buckets,
                        &mut end_nonempty,
                        &mut end_count_mass,
                        entry.total,
                    );
                }
            }
            HistStorage::SparseDirect(entries) => {
                for entry in entries {
                    if entry.total == 0 {
                        continue;
                    }
                    end_nonempty += 1;
                    end_count_mass += entry.total as u64;
                    let nz = if entry.dense_index != NO_DENSE_ROW {
                        self.dense_rows[entry.dense_index as usize]
                            .iter()
                            .filter(|&&c| c != 0)
                            .count()
                    } else {
                        entry.len as usize
                    };
                    nonzero_buckets[bucket(nz)] += 1;
                }
            }
            HistStorage::SparseLazy { entries, .. } => {
                for entry in entries {
                    if entry.total == 0 {
                        continue;
                    }
                    end_nonempty += 1;
                    end_count_mass += entry.total as u64;
                    let nz = if entry.dense_index != NO_DENSE_ROW {
                        self.dense_rows[entry.dense_index as usize]
                            .iter()
                            .filter(|&&c| c != 0)
                            .count()
                    } else {
                        entry.len as usize
                    };
                    nonzero_buckets[bucket(nz)] += 1;
                }
            }
        }

        let mut ranked_updates = census.updates.clone();
        ranked_updates.sort_unstable_by(|a, b| b.cmp(a));
        let total_updates: u64 = ranked_updates.iter().map(|&x| x as u64).sum();
        let share_permille = |n: usize| -> u64 {
            if total_updates == 0 {
                0
            } else {
                ranked_updates
                    .iter()
                    .take(n)
                    .map(|&x| x as u64)
                    .sum::<u64>()
                    * 1000
                    / total_updates
            }
        };
        let cover = |pct: u64| -> usize {
            if total_updates == 0 {
                return 0;
            }
            let mut acc = 0u64;
            for (i, &u) in ranked_updates.iter().enumerate() {
                acc += u as u64;
                if acc * 100 >= total_updates * pct {
                    return i + 1;
                }
            }
            ranked_updates.len()
        };
        let top1n = (slots / 100).max(1);
        let top10n = (slots / 10).max(1);
        format!(
            " {label}hist slots={} touched={}({:.2}%) endnonempty={} prep={} part={} firstuse={} repllive={} repldead={} created={} updtop1pm={} updtop10pm={} cover50={} cover90={} endmass={} nz={}/{}/{}/{}/{}/{}/{}/{} denseoverflow={}",
            slots,
            census.touched_slots(),
            census.touched_slots() as f64 * 100.0 / slots as f64,
            end_nonempty,
            census.prepares,
            census.participating,
            census.firstuse,
            census.replacements_live,
            census.replacements_dead,
            census.replacements_created,
            share_permille(top1n),
            share_permille(top10n),
            cover(50),
            cover(90),
            end_count_mass,
            nonzero_buckets[0],
            nonzero_buckets[1],
            nonzero_buckets[2],
            nonzero_buckets[3],
            nonzero_buckets[4],
            nonzero_buckets[5],
            nonzero_buckets[6],
            nonzero_buckets[7],
            self.dense_rows.len(),
        )
    }
}

/// Causal MyISAM dynamic-row scanner plus exact-key binary-context and
/// byte-histogram lanes.  The scanner is intentionally small and strict: lengths are bounded
/// to the observed dynamic-row family, the dynamic-pack/null-control shape is
/// validated, length fields must be schema consistent, and string bytes must
/// remain printable.  The exact target rows satisfy those constraints; the
/// point of validation is not generality but a causal negative-control gate.
pub struct OsdbRowExperts {
    block_phase: u8,
    block_type: u8,
    block_start: usize,
    len_hi: usize,
    row_len: usize,
    unused: usize,
    pad_left: usize,
    rel: usize,
    row_index: u32,

    field_phase: u8,
    field_index: usize,
    dec_len: usize,
    date_len: usize,
    addr_len: usize,
    addr_full: bool,
    null_byte: u8,
    omit_col_int: bool,
    row_valid: bool,
    row: [u8; MAX_ROW_LEN],

    valid_run: u32,
    valid_rows: u32,
    invalid_rows: u32,
    awake: bool,
    poisoned: bool,

    keys: [u64; OSDBROW_LANES],
    active: [bool; OSDBROW_LANES],
    lane_mask: u16,
    tables: Vec<BinaryContextTable>,
    strbyte_hist: ByteHistogramTable,
    // Present only in the canonical two-table geometry.  In the raw shared-row
    // probe both temporal lane families use strbyte_hist as one exact-key
    // backing table; NAME/ADDRESS and DECIMAL/DATE roles are mutually exclusive
    // at every byte, so a single prepared view is sufficient.
    numtext_hist: Option<ByteHistogramTable>,
    shared_hists: bool,

    stat_bytes: u64,
    stat_awake_bytes: u64,
    stat_lane_active: [u64; OSDBROW_LANES],
    stat_role_counts: [u64; 18],

    // Encoder-only positional cost anatomy.  These counts are write-only
    // diagnostic metadata: no prediction, detector, arithmetic-coder, or
    // container path reads them.  They are populated only when the outer model
    // is explicitly run with --costdiag.
    cost_role_bits: [f64; 18],
    cost_numeric_bits: [[f64; 4]; 5],
    cost_string_bits: [[f64; 80]; 5],
}

impl OsdbRowExperts {
    pub fn new() -> Self {
        Self::new_with_mask(OSDBROW_CANONICAL_MASK)
    }

    /// Lane constructor used by canonical containers and raw lane ablations.
    /// The backing byte histograms use the exact lazy sparse representation;
    /// this is an internal representation swap, not a wire-visible mode.
    /// Canonical containers always use
    /// mask 0x3ff; masked-off lanes are inactive and therefore neither mix nor train.
    /// Mask 0xff exactly selects the original eight p143 binary-context lanes.
    pub fn new_with_mask(lane_mask: u16) -> Self {
        Self::new_with_config(lane_mask, OSDBHIST_LAZYSPARSE, OSDBHIST_DEFAULT_SLOTS)
    }

    /// p170 raw-research representation constructor.  The dense/16,384-slot
    /// geometry is the canonical p158 behavior; sparse modes are exact logical
    /// representations of that same geometry, while noncanonical slot counts
    /// deliberately price changed collision behavior.
    pub fn new_with_config(lane_mask: u16, hist_mode: u8, hist_slots: usize) -> Self {
        Self::new_with_representation(lane_mask, hist_mode, hist_slots, false)
    }

    /// Shared-histogram research probe.  The two lane families are temporally
    /// disjoint by construction, but sharing one backing table changes direct-
    /// mapped collision behavior across families and is therefore deliberately
    /// raw-only/non-bitstream-neutral.
    pub fn new_with_representation(
        lane_mask: u16,
        hist_mode: u8,
        hist_slots: usize,
        shared_hists: bool,
    ) -> Self {
        let hist_census = std::env::var_os("PIPR_OSDBHIST_CENSUS").is_some();
        Self {
            block_phase: BP_TYPE,
            block_type: 0,
            block_start: 0,
            len_hi: 0,
            row_len: 0,
            unused: 0,
            pad_left: 0,
            rel: 0,
            row_index: 0,
            field_phase: FP_END,
            field_index: 0,
            dec_len: 0,
            date_len: 0,
            addr_len: 0,
            addr_full: false,
            null_byte: 0,
            omit_col_int: false,
            row_valid: false,
            row: [0; MAX_ROW_LEN],
            valid_run: 0,
            valid_rows: 0,
            invalid_rows: 0,
            awake: false,
            poisoned: false,
            keys: [0; OSDBROW_LANES],
            active: [false; OSDBROW_LANES],
            lane_mask,
            tables: vec![
                BinaryContextTable::new(1 << 14, 2), // frame control
                BinaryContextTable::new(1 << 13, 2), // numeric marginal
                BinaryContextTable::new(1 << 15, 2), // integer prefix/range
                BinaryContextTable::new(1 << 15, 2), // float prefix/representation
                BinaryContextTable::new(1 << 14, 2), // string positional marginal
                BinaryContextTable::new(1 << 16, 2), // string predecessor
                BinaryContextTable::new(1 << 16, 2), // string order-2 predecessor
                BinaryContextTable::new(1 << 14, 2), // schema lengths
            ],
            strbyte_hist: ByteHistogramTable::with_config(hist_slots, hist_mode, hist_census),
            numtext_hist: (!shared_hists)
                .then(|| ByteHistogramTable::with_config(hist_slots, hist_mode, hist_census)),
            shared_hists,
            stat_bytes: 0,
            stat_awake_bytes: 0,
            stat_lane_active: [0; OSDBROW_LANES],
            stat_role_counts: [0; 18],
            cost_role_bits: [0.0; 18],
            cost_numeric_bits: [[0.0; 4]; 5],
            cost_string_bits: [[0.0; 80]; 5],
        }
    }

    #[inline]
    fn detector_live(&self) -> bool {
        self.awake && !self.poisoned
    }

    /// Classify the byte about to be coded.  Scanner state is advanced only
    /// after a full byte is revealed, so this function is causal at byte
    /// boundaries without inspecting any future plaintext.
    fn classify(&self) -> (u8, usize, usize) {
        match self.block_phase {
            BP_TYPE => (ROLE_BLOCK_TYPE, 0, 0),
            BP_LEN_HI => (ROLE_LEN_HI, 0, 0),
            BP_LEN_LO => (ROLE_LEN_LO, 0, 0),
            BP_UNUSED => (ROLE_UNUSED, 0, 0),
            BP_PAD => (ROLE_PADDING, 0, self.unused.saturating_sub(self.pad_left)),
            BP_ROW => match self.field_phase {
                FP_FIXED => {
                    if self.rel == 0 {
                        (ROLE_FLAGS, 0, 0)
                    } else if self.rel == 1 {
                        (ROLE_NULLMAP, 0, 0)
                    } else if (2..22).contains(&self.rel) {
                        let mut z = self.rel - 2;
                        // In the zero/omitted-col_int form (flag bit 0x02),
                        // the four col_int bytes are physically absent and all
                        // later fixed numeric columns shift one slot earlier.
                        // Keep lane keys in schema-column coordinates rather
                        // than fragile physical offsets.
                        if self.omit_col_int && z >= 4 {
                            z += 4;
                        }
                        (ROLE_NUMERIC, z / 4, z % 4)
                    } else {
                        (ROLE_ROW_EXTRA, 0, self.rel)
                    }
                }
                FP_DEC_LEN => (ROLE_DEC_LEN, 0, 0),
                FP_DEC => (ROLE_DEC, 0, self.field_index),
                FP_DATE_LEN => (ROLE_DATE_LEN, 0, 0),
                FP_DATE => (ROLE_DATE, 0, self.field_index),
                FP_CODE => (ROLE_CODE, 0, self.field_index),
                FP_NAME => (ROLE_NAME, 0, self.field_index),
                FP_ADDR_LEN => (ROLE_ADDR_LEN, 0, 0),
                FP_ADDR => (ROLE_ADDR, 0, self.field_index),
                FP_END => (ROLE_ROW_EXTRA, 0, self.rel),
                _ => (ROLE_ROW_EXTRA, 0, self.rel),
            },
            _ => (ROLE_NONE, 0, 0),
        }
    }

    #[inline]
    fn numeric_prefix_class(&self, field: usize, byte_index: usize, float: bool) -> u64 {
        debug_assert!(byte_index > 0 && byte_index < 4);
        let base = 2 + field * 4 - usize::from(self.omit_col_int && field >= 2) * 4;
        let b0 = self.row[base] as u64;
        let b1 = self.row[base + 1] as u64;
        let b2 = self.row[base + 2] as u64;
        if float {
            // The two float columns take a small repeated set of binary32
            // values.  Their little-endian low byte nearly determines the next
            // byte; use progressively richer exact prefix evidence there.
            match byte_index {
                1 => b0,
                2 => b1 | ((b0 >> 4) << 8),
                3 => b2 | ((b1 >> 4) << 8),
                _ => 0,
            }
        } else {
            // Integer columns are mostly uniform low bytes.  Coarse prefixes
            // avoid spending the lane on independent noise while retaining the
            // high-byte edge/carry constraints of bounded ranges.
            match byte_index {
                1 => b0 >> 4,
                2 => (b1 >> 2) | ((b0 >> 6) << 6),
                3 => b2 | ((b1 >> 6) << 8),
                _ => 0,
            }
        }
    }

    /// Hash the causal byte prefix immediately before the current string byte.
    /// `cap` bounds the order for high-cardinality date strings; name/address
    /// use the full available prefix.  The current relative byte position minus
    /// the schema index is the field start, so no future bytes are read.
    fn string_prefix_hash(&self, index: usize, cap: usize, domain: u64) -> u64 {
        let take = index.min(cap).min(self.rel);
        let start = self.rel - take;
        let mut h = domain ^ 0xcbf2_9ce4_8422_2325u64;
        for i in start..self.rel {
            h = (h ^ self.row[i] as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Exact little-endian binary32 bits of the second float column.  The
    /// omitted-zero-col_int row form shifts physical bytes but not the logical
    /// schema column, mirroring numeric_prefix_class.
    fn float2_bits(&self) -> u64 {
        let base = 2 + 4 * 4 - usize::from(self.omit_col_int) * 4;
        (self.row[base] as u64)
            | ((self.row[base + 1] as u64) << 8)
            | ((self.row[base + 2] as u64) << 16)
            | ((self.row[base + 3] as u64) << 24)
    }

    /// Byte-boundary preparation.  The parser/detector state is already the
    /// state after all bytes before this position.  Lane activation is exact
    /// zero while sleeping or poisoned.
    pub fn prepare(&mut self, _pos: usize) {
        let (role, field, index) = self.classify();
        self.stat_role_counts[role as usize] += 1;
        self.active = [false; OSDBROW_LANES];
        self.keys = [0; OSDBROW_LANES];
        if !self.detector_live() {
            self.strbyte_hist.prepare(0, false);
            if let Some(numtext) = self.numtext_hist.as_mut() {
                numtext.prepare(0, false);
            }
            return;
        }
        self.stat_awake_bytes += 1;
        let row_len64 = self.row_len as u64;
        let type64 = self.block_type as u64;
        let role64 = role as u64;
        let index64 = index as u64;
        let field64 = field as u64;

        // Lane 0: broad block/frame control state.  This covers bytes whose
        // distribution is determined by block framing rather than payload content.
        if matches!(
            role,
            ROLE_BLOCK_TYPE | ROLE_LEN_HI | ROLE_PADDING | ROLE_FLAGS | ROLE_NULLMAP
        ) {
            let pad_index = if role == ROLE_PADDING { index64 } else { 0 };
            self.active[OSDBROW_FRAME] = true;
            self.keys[OSDBROW_FRAME] = packed4(
                role64,
                type64,
                row_len64 & 7,
                ((self.block_start & 3) as u64)
                    | (pad_index << 2)
                    | (((self.row_index as u64) & 1) << 4),
                0x05DB_0000_0000_0001,
            );
        }

        // Lane 1: exact numeric-column marginal keyed by schema column and
        // little-endian byte position.  The two unconstrained integer columns
        // have essentially uniform low bytes; active contexts there can only
        // learn finite-probe noise, so the marginal lane starts at the causal
        // range-significant high bytes.  col_signed and both repeated binary32
        // columns retain every byte position because even their low bytes have
        // strongly nonuniform bounded/representation marginals.
        let numeric_marginal_position = role == ROLE_NUMERIC
            && match field {
                0 => index >= 2,
                1 => index == 3,
                _ => true,
            };
        if numeric_marginal_position {
            self.active[OSDBROW_NUMMARG] = true;
            self.keys[OSDBROW_NUMMARG] = packed2(field64, index64, 0x05DB_0000_0000_0002);
        }

        // Lane 2: bounded integer-column byte-prefix/carry classes.  Uniform
        // low/random payload bytes have no stationary causal marginal prize;
        // exact-prefix conditioning there would mostly memorize this probe's
        // nonrepeating keys.  Restrict the lane to positions with a real
        // little-endian range/frame mechanism: col_key byte 2 (bounded carry
        // edge) and byte 3, col_int byte 3, and the three zero high bytes of
        // col_signed.  Coarse prefixes still avoid fragmenting on independent
        // random noise where prefix evidence is used at all.
        let integer_range_position = role == ROLE_NUMERIC
            && match field {
                0 => index == 2 || index == 3,
                1 => index == 3,
                2 => index > 0,
                _ => false,
            };
        if integer_range_position {
            // Only col_key byte 2 has a nontrivial causal carry edge worth
            // conditioning (the low 16 bits are already known when that 0/1
            // byte is coded).  The remaining active positions are constant or
            // bounded high-byte marginals; extra prefixes there fragment the
            // same mechanism without adding stationary information.
            let prefix = if field == 0 && index == 2 {
                self.numeric_prefix_class(field, index, false)
            } else {
                0
            };
            self.active[OSDBROW_INTSEQ] = true;
            self.keys[OSDBROW_INTSEQ] = packed4(field64, index64, prefix, 0, 0x05DB_0000_0000_0003);
        }

        // Lane 3: binary32 representation prefix state.  Unlike the integer
        // columns, the two float fields have strong exact low-byte-to-next-byte
        // constraints from their small representable value set.
        if role == ROLE_NUMERIC && field >= 3 && index > 0 {
            let prefix = self.numeric_prefix_class(field, index, true);
            self.active[OSDBROW_FLOATSEQ] = true;
            self.keys[OSDBROW_FLOATSEQ] =
                packed4(field64, index64, prefix, 0, 0x05DB_0000_0000_0004);
        }

        // Lanes 4..6: bounded string bodies.  Positional marginals capture the
        // generator/alphabet shape; predecessor lanes capture the deterministic
        // continuation structure of the small repeated name/address candidate
        // families.  Index zero has no predecessor and is inactive in lanes 5/6.
        // Address bytes also key the causal effective address length (the length
        // byte just coded, or exact 80 in the nullmap-zero full-width form).
        // That length is schema state, not the noncausal length-sequence oracle
        // artifact: in this row family length plus the first address character
        // selects a small repeated candidate family much more sharply than the
        // positional marginal alone.
        if matches!(
            role,
            ROLE_DEC | ROLE_DATE | ROLE_CODE | ROLE_NAME | ROLE_ADDR
        ) {
            let string_class = match role {
                ROLE_DEC => 0u64,
                ROLE_DATE => 1u64,
                ROLE_CODE => 2u64,
                ROLE_NAME => 3u64,
                _ => 4u64,
            };
            let len_class = match role {
                ROLE_ADDR => self.addr_len as u64 + 1,
                ROLE_DEC => self.dec_len as u64 + 1,
                ROLE_DATE => self.date_len as u64 + 1,
                _ => 0,
            };
            let class_len = string_class | (len_class << 4);
            self.active[OSDBROW_STRMARG] = true;
            self.keys[OSDBROW_STRMARG] = packed4(class_len, index64, 0, 0, 0x05DB_0000_0000_0005);
            // The ten-byte code column is a fresh bounded-alphabet nonce in
            // every row, not a repeated candidate string.  Its accidental
            // predecessor pairs therefore only dilute/evict the repeated-name
            // and repeated-address predecessor states.  Keep code in the
            // positional marginal lane, but reserve both predecessor lanes for
            // the genuinely recurrent string bodies.
            let recurrent_string = matches!(role, ROLE_DEC | ROLE_NAME | ROLE_ADDR);
            // Order-1 evidence is the decisive bridge at the second byte of a
            // repeated candidate string and remains measurably useful later as
            // weaker complementary evidence beside the richer order-2 lane.
            if recurrent_string && index > 0 && self.rel > 0 {
                let p1 = self.row[self.rel - 1] as u64;
                self.active[OSDBROW_STRPREV1] = true;
                self.keys[OSDBROW_STRPREV1] =
                    packed4(class_len, index64, p1, 0, 0x05DB_0000_0000_0006);
            }
            if recurrent_string && index > 1 && self.rel > 1 {
                let p1 = self.row[self.rel - 1] as u64;
                let p2 = self.row[self.rel - 2] as u64;
                self.active[OSDBROW_STRPREV2] = true;
                self.keys[OSDBROW_STRPREV2] =
                    packed4(class_len, index64, p1, p2, 0x05DB_0000_0000_0007);
            }
        }

        // Lane 7: schema length bytes.  Row length is causal once both length
        // bytes are complete; decimal/date lengths are causal at their own
        // positions only in the directional sense encoded below.  At the
        // address-length byte the remaining row length is an exact causal
        // residual, so this lane learns the schema relation rather than a
        // positional recurrence of lengths.
        if matches!(
            role,
            ROLE_LEN_LO | ROLE_UNUSED | ROLE_DEC_LEN | ROLE_DATE_LEN | ROLE_ADDR_LEN
        ) {
            let (a, b, c) = match role {
                ROLE_LEN_LO => (type64, (self.block_start & 3) as u64, 0),
                ROLE_UNUSED => (type64, row_len64 & 0xff, (self.block_start & 3) as u64),
                ROLE_DEC_LEN => (row_len64 & 0x7f, self.null_byte as u64, type64),
                ROLE_DATE_LEN => (row_len64 & 0x7f, self.dec_len as u64, self.null_byte as u64),
                ROLE_ADDR_LEN => {
                    let expected = self.row_len.saturating_sub(self.rel + 1) as u64;
                    (expected, self.dec_len as u64, self.date_len as u64)
                }
                _ => (0, 0, 0),
            };
            self.active[OSDBROW_LENGTHS] = true;
            self.keys[OSDBROW_LENGTHS] = packed4(role64, a, b, c, 0x05DB_0000_0000_0008);
        }

        // Lane 8: coherent byte-valued small-candidate string histogram.  The
        // full causal prefix (plus address length where present) is the key.
        // In this schema the first two name bytes, or address length plus the
        // first address byte, identify a recurrent candidate; positions after
        // that are deterministic continuations.  A byte-coherent histogram
        // supplies one consistent distribution to all eight bit positions
        // rather than eight independently adapting bit-node rows.
        if matches!(role, ROLE_NAME | ROLE_ADDR) {
            let string_class = if role == ROLE_NAME { 3u64 } else { 4u64 };
            let len_class = if role == ROLE_ADDR {
                self.addr_len as u64 + 1
            } else {
                0
            };
            let class_len = string_class | (len_class << 4);
            let prefix = self.string_prefix_hash(index, usize::MAX, 0x5154_5242_5954_4501);
            self.active[OSDBROW_STRBYTE] = true;
            self.keys[OSDBROW_STRBYTE] =
                packed4(class_len, index64, prefix, 0, 0x05DB_0000_0000_0009);
        }

        // Lane 9: numeric/text cross-field structure.  The decimal column is a
        // deterministic decimal rendering of the already decoded second
        // binary32 float in this benchmark schema, so decimal length/body keys
        // use those exact causal bits.  Date lanes use length plus a bounded
        // order-2 causal prefix: enough for calendar syntax without shattering
        // the high-cardinality date distribution into one-use full-date keys.
        if matches!(role, ROLE_DEC_LEN | ROLE_DEC | ROLE_DATE_LEN | ROLE_DATE) {
            let (domain, key_index, evidence, len_evidence) = match role {
                ROLE_DEC_LEN => (0u64, 0u64, self.float2_bits(), 0u64),
                ROLE_DEC => (1u64, index64, self.float2_bits(), self.dec_len as u64),
                ROLE_DATE_LEN => (2u64, 0u64, row_len64 & 0xff, self.dec_len as u64),
                ROLE_DATE => {
                    let prefix = self.string_prefix_hash(index, 2, 0x4441_5445_4259_5401);
                    (3u64, index64, prefix, self.date_len as u64)
                }
                _ => (0, 0, 0, 0),
            };
            self.active[OSDBROW_NUMTEXT] = true;
            self.keys[OSDBROW_NUMTEXT] = packed4(
                domain,
                key_index,
                evidence,
                len_evidence,
                0x05DB_0000_0000_000a,
            );
        }

        for lane in 0..OSDBROW_LANES {
            self.active[lane] &= (self.lane_mask & (1u16 << lane)) != 0;
            if self.active[lane] {
                self.stat_lane_active[lane] += 1;
            }
        }
        if self.shared_hists {
            debug_assert!(!(self.active[OSDBROW_STRBYTE] && self.active[OSDBROW_NUMTEXT]));
            let shared_active = self.active[OSDBROW_STRBYTE] || self.active[OSDBROW_NUMTEXT];
            let shared_key = if self.active[OSDBROW_STRBYTE] {
                self.keys[OSDBROW_STRBYTE]
            } else {
                self.keys[OSDBROW_NUMTEXT]
            };
            self.strbyte_hist.prepare(shared_key, shared_active);
        } else {
            self.strbyte_hist
                .prepare(self.keys[OSDBROW_STRBYTE], self.active[OSDBROW_STRBYTE]);
            if let Some(numtext) = self.numtext_hist.as_mut() {
                numtext.prepare(self.keys[OSDBROW_NUMTEXT], self.active[OSDBROW_NUMTEXT]);
            }
        }
    }

    #[inline]
    pub fn input(&mut self, lane: usize, bitctx: u8) -> Option<u16> {
        debug_assert!(lane < OSDBROW_LANES);
        if lane < OSDBROW_BINARY_LANES {
            self.tables[lane].prepare(self.keys[lane], self.active[lane], bitctx);
            self.tables[lane].prediction_q12()
        } else if lane == OSDBROW_STRBYTE || self.shared_hists {
            self.strbyte_hist.input_q12(bitctx)
        } else {
            self.numtext_hist
                .as_ref()
                .expect("canonical separate NUMTEXT histogram")
                .input_q12(bitctx)
        }
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        for table in &mut self.tables {
            table.update(bit);
        }
    }

    #[inline]
    fn invalidate_current_row(&mut self) {
        self.row_valid = false;
    }

    #[inline]
    fn invalid_stream_structure(&mut self) {
        self.valid_run = 0;
        if self.awake {
            self.poisoned = true;
        }
    }

    fn begin_row(&mut self) {
        self.block_phase = BP_ROW;
        self.rel = 0;
        self.field_phase = FP_FIXED;
        self.field_index = 0;
        self.dec_len = 0;
        self.date_len = 0;
        self.addr_len = 0;
        self.addr_full = false;
        self.null_byte = 0;
        self.omit_col_int = false;
        self.row_valid = true;
    }

    fn finish_row(&mut self) {
        let valid_end = self.row_valid && self.field_phase == FP_END;
        if valid_end {
            self.valid_rows += 1;
            self.valid_run += 1;
            if self.valid_run >= WAKE_ROWS {
                self.awake = true;
            }
        } else {
            self.invalid_rows += 1;
            self.valid_run = 0;
            if self.awake {
                self.poisoned = true;
            }
        }
        self.row_index = self.row_index.wrapping_add(1);
        self.block_phase = BP_TYPE;
        self.field_phase = FP_END;
    }

    fn advance_row_byte(&mut self, byte: u8) {
        if self.rel >= MAX_ROW_LEN {
            self.invalidate_current_row();
            return;
        }
        self.row[self.rel] = byte;
        match self.field_phase {
            FP_FIXED => {
                if self.rel == 0 {
                    // OSDB rows use the dynamic-pack bitmap shape 0x60.  Bit
                    // 0x02 is the zero/empty omission bit for col_int: when it
                    // is set MyISAM physically omits those four bytes rather
                    // than storing zeroes.  One rare benchmark row exercises
                    // this form; accepting it is causal format parsing, not a
                    // lookup of future payload bytes.
                    self.omit_col_int = byte & 0x02 != 0;
                    if byte != 0x60 && byte != 0x62 {
                        self.invalidate_current_row();
                    }
                } else if self.rel == 1 {
                    if !matches!(byte, 0 | 2) {
                        self.invalidate_current_row();
                    }
                    self.null_byte = byte;
                }
                let fixed_end = if self.omit_col_int { 17 } else { 21 };
                if self.rel == fixed_end {
                    self.field_phase = FP_DEC_LEN;
                    self.field_index = 0;
                }
            }
            FP_DEC_LEN => {
                self.dec_len = byte as usize;
                if !(11..=14).contains(&self.dec_len) {
                    self.invalidate_current_row();
                }
                self.field_phase = FP_DEC;
                self.field_index = 0;
            }
            FP_DEC => {
                if !(byte.is_ascii_digit() || byte == b'-' || byte == b'.') {
                    self.invalidate_current_row();
                }
                self.field_index += 1;
                if self.field_index == self.dec_len {
                    self.field_phase = FP_DATE_LEN;
                    self.field_index = 0;
                }
            }
            FP_DATE_LEN => {
                self.date_len = byte as usize;
                if !(8..=10).contains(&self.date_len) {
                    self.invalidate_current_row();
                }
                self.field_phase = FP_DATE;
                self.field_index = 0;
            }
            FP_DATE => {
                if !(byte.is_ascii_digit() || byte == b'/') {
                    self.invalidate_current_row();
                }
                self.field_index += 1;
                if self.field_index == self.date_len {
                    self.field_phase = FP_CODE;
                    self.field_index = 0;
                }
            }
            FP_CODE => {
                if !ascii_printable(byte) {
                    self.invalidate_current_row();
                }
                self.field_index += 1;
                if self.field_index == 10 {
                    self.field_phase = FP_NAME;
                    self.field_index = 0;
                }
            }
            FP_NAME => {
                if !ascii_printable(byte) {
                    self.invalidate_current_row();
                }
                self.field_index += 1;
                if self.field_index == 20 {
                    let following = self.rel + 1;
                    let remaining = self.row_len.saturating_sub(following);
                    if self.null_byte == 0 && remaining == 80 {
                        self.addr_full = true;
                        self.addr_len = 80;
                        self.field_phase = FP_ADDR;
                    } else {
                        self.addr_full = false;
                        self.field_phase = FP_ADDR_LEN;
                    }
                    self.field_index = 0;
                }
            }
            FP_ADDR_LEN => {
                self.addr_len = byte as usize;
                let following = self.rel + 1;
                let remaining = self.row_len.saturating_sub(following);
                if self.addr_len != remaining || remaining == 0 {
                    self.invalidate_current_row();
                }
                self.field_phase = FP_ADDR;
                self.field_index = 0;
            }
            FP_ADDR => {
                if !ascii_printable(byte) {
                    self.invalidate_current_row();
                }
                self.field_index += 1;
                if self.field_index == self.addr_len {
                    self.field_phase = FP_END;
                    self.field_index = 0;
                }
            }
            FP_END => {
                self.invalidate_current_row();
            }
            _ => {
                self.invalidate_current_row();
            }
        }
    }

    /// Reveal one complete byte at absolute position `pos`.  Encoder and
    /// decoder use exactly the same state-machine ordering.
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        match self.block_phase {
            BP_TYPE => {
                if byte == 1 || byte == 3 {
                    self.block_type = byte;
                    self.block_start = pos;
                    self.block_phase = BP_LEN_HI;
                } else {
                    self.invalid_stream_structure();
                }
            }
            BP_LEN_HI => {
                self.len_hi = byte as usize;
                if byte != 0 {
                    self.invalid_stream_structure();
                }
                self.block_phase = BP_LEN_LO;
            }
            BP_LEN_LO => {
                self.row_len = (self.len_hi << 8) | byte as usize;
                if !(72..=MAX_ROW_LEN).contains(&self.row_len) {
                    self.invalid_stream_structure();
                }
                if self.block_type == 1 {
                    self.unused = 0;
                    self.pad_left = 0;
                    self.begin_row();
                } else {
                    self.block_phase = BP_UNUSED;
                }
            }
            BP_UNUSED => {
                self.unused = byte as usize;
                if self.unused > 3 {
                    self.invalid_stream_structure();
                }
                self.pad_left = self.unused;
                self.begin_row();
            }
            BP_ROW => {
                self.advance_row_byte(byte);
                self.rel += 1;
                if self.rel == self.row_len {
                    if self.pad_left != 0 {
                        self.block_phase = BP_PAD;
                    } else {
                        self.finish_row();
                    }
                }
            }
            BP_PAD => {
                if byte != 0 {
                    self.invalidate_current_row();
                }
                self.pad_left = self.pad_left.saturating_sub(1);
                if self.pad_left == 0 {
                    self.finish_row();
                }
            }
            _ => {
                self.invalid_stream_structure();
            }
        }
        // Byte-valued histogram lanes train once per complete byte.  Their
        // prepared contexts describe the byte just coded; inactive/sleeping
        // contexts are no-ops inside the table implementations.
        self.strbyte_hist.update(byte);
        if let Some(numtext) = self.numtext_hist.as_mut() {
            numtext.update(byte);
        }
        self.stat_bytes += 1;
    }

    /// Encoder-only positional cost observer.  This is deliberately outside
    /// the modeling path and is called only when `--costdiag` is active.  It
    /// charges each already-coded bit to the schema position classified at the
    /// current byte boundary.  No model state depends on these counters.
    pub fn observe_cost(&mut self, bit_cost: f64) {
        let (role, field, index) = self.classify();
        self.cost_role_bits[role as usize] += bit_cost;
        if role == ROLE_NUMERIC && field < 5 && index < 4 {
            self.cost_numeric_bits[field][index] += bit_cost;
        }
        let string_class = match role {
            ROLE_DEC => Some(0usize),
            ROLE_DATE => Some(1usize),
            ROLE_CODE => Some(2usize),
            ROLE_NAME => Some(3usize),
            ROLE_ADDR => Some(4usize),
            _ => None,
        };
        if let Some(class) = string_class {
            if index < 80 {
                self.cost_string_bits[class][index] += bit_cost;
            }
        }
    }

    fn append_cost_csv(out: &mut String, label: &str, values: &[f64]) {
        out.push_str(label);
        for (i, value) in values.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str(&format!("{:.1}", value / 8.0));
        }
    }

    /// Compact byte-cost anatomy in schema coordinates.  Numeric entries are
    /// flattened as field-major little-endian byte positions.  String arrays
    /// are decimal/date/code/name/address, each by index; unused tail entries
    /// in shorter fields remain zero.
    pub fn cost_report(&self) -> String {
        let mut out = String::new();
        Self::append_cost_csv(&mut out, " osdbrolecostB=", &self.cost_role_bits);
        let numeric: Vec<f64> = self
            .cost_numeric_bits
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        Self::append_cost_csv(&mut out, " osdbnumcostB=", &numeric);
        let labels = [
            " osdbdeccostB=",
            " osdbdatecostB=",
            " osdbcodecostB=",
            " osdbnamecostB=",
            " osdbaddrcostB=",
        ];
        for class in 0..5 {
            Self::append_cost_csv(&mut out, labels[class], &self.cost_string_bits[class]);
        }
        out
    }

    pub fn awake(&self) -> bool {
        self.detector_live()
    }

    pub fn memory_bytes(&self) -> usize {
        self.tables
            .iter()
            .map(BinaryContextTable::memory_bytes)
            .sum::<usize>()
            + self.strbyte_hist.memory_bytes()
            + self
                .numtext_hist
                .as_ref()
                .map_or(0, ByteHistogramTable::memory_bytes)
            + self.row.len()
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.tables
            .iter()
            .map(BinaryContextTable::memory_bytes)
            .sum::<usize>()
            + self.strbyte_hist.allocated_memory_bytes()
            + self
                .numtext_hist
                .as_ref()
                .map_or(0, ByteHistogramTable::allocated_memory_bytes)
            + self.row.len()
    }

    pub fn histogram_memory_bytes(&self) -> (usize, usize, usize, usize) {
        (
            self.strbyte_hist.memory_bytes(),
            self.numtext_hist
                .as_ref()
                .map_or(0, ByteHistogramTable::memory_bytes),
            self.strbyte_hist.allocated_memory_bytes(),
            self.numtext_hist
                .as_ref()
                .map_or(0, ByteHistogramTable::allocated_memory_bytes),
        )
    }

    pub fn report(&self) -> String {
        let (strhistmem, numhistmem, strhistalloc, numhistalloc) = self.histogram_memory_bytes();
        let mut out = format!(
            "osdbrowmem={}B osdbrowmemalloc={}B osdbhistmem={}/{}B osdbhistalloc={}/{}B mask=0x{:03x} awake={} poisoned={} validrun={} validrows={} invalidrows={} bytes={} active={} lanes={}/{}/{}/{}/{}/{}/{}/{}/{}/{} roles={}/{}/{}/{}/{}/{}/{}/{}/{}",
            self.memory_bytes(),
            self.allocated_memory_bytes(),
            strhistmem,
            numhistmem,
            strhistalloc,
            numhistalloc,
            self.lane_mask,
            self.detector_live(),
            self.poisoned,
            self.valid_run,
            self.valid_rows,
            self.invalid_rows,
            self.stat_bytes,
            self.stat_awake_bytes,
            self.stat_lane_active[0],
            self.stat_lane_active[1],
            self.stat_lane_active[2],
            self.stat_lane_active[3],
            self.stat_lane_active[4],
            self.stat_lane_active[5],
            self.stat_lane_active[6],
            self.stat_lane_active[7],
            self.stat_lane_active[8],
            self.stat_lane_active[9],
            self.stat_role_counts[ROLE_BLOCK_TYPE as usize],
            self.stat_role_counts[ROLE_LEN_LO as usize],
            self.stat_role_counts[ROLE_PADDING as usize],
            self.stat_role_counts[ROLE_NUMERIC as usize],
            self.stat_role_counts[ROLE_CODE as usize],
            self.stat_role_counts[ROLE_NAME as usize],
            self.stat_role_counts[ROLE_ADDR_LEN as usize],
            self.stat_role_counts[ROLE_ADDR as usize],
            self.stat_role_counts[ROLE_ROW_EXTRA as usize],
        );
        out.push_str(&self.strbyte_hist.census_report("strbyte"));
        if let Some(numtext) = self.numtext_hist.as_ref() {
            out.push_str(&numtext.census_report("numtext"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_scanner(rows: &[Vec<u8>], type3: bool) -> OsdbRowExperts {
        let mut x = OsdbRowExperts::new();
        let mut pos = 0usize;
        for row in rows {
            let typ = if type3 { 3 } else { 1 };
            x.update_byte(typ, pos);
            pos += 1;
            x.update_byte(0, pos);
            pos += 1;
            x.update_byte(row.len() as u8, pos);
            pos += 1;
            let unused = if type3 {
                let u = ((4 - (row.len() & 3)) & 3) as u8;
                x.update_byte(u, pos);
                pos += 1;
                u
            } else {
                0
            };
            for &b in row {
                x.update_byte(b, pos);
                pos += 1;
            }
            for _ in 0..unused {
                x.update_byte(0, pos);
                pos += 1;
            }
            x.prepare(pos);
        }
        x
    }

    /// Construct one schema-valid row with a two-digit decimal, nine-byte date,
    /// ten-byte code, twenty-byte name, and length-prefixed address.
    fn valid_row(dec: &[u8], date: &[u8], addr: &[u8]) -> Vec<u8> {
        assert!(dec.len() == 11 || dec.len() == 12 || dec.len() == 13 || dec.len() == 14);
        assert!((8..=10).contains(&date.len()));
        let mut row = vec![0x60, 2];
        row.extend_from_slice(&[0; 20]);
        row.push(dec.len() as u8);
        row.extend_from_slice(dec);
        row.push(date.len() as u8);
        row.extend_from_slice(date);
        row.extend_from_slice(b"abcdefghij");
        row.extend_from_slice(b"ABCDEFGHIJ1234567890");
        if addr.len() == 80 {
            row[1] = 0;
            row.extend_from_slice(addr);
        } else {
            row.push(addr.len() as u8);
            row.extend_from_slice(addr);
        }
        row
    }

    #[test]
    fn detector_wakes_after_valid_rows() {
        let row = valid_row(b"123456789.00", b"1/2/1900", b"abc");
        assert_eq!(row.len(), 78);
        let x = feed_scanner(&vec![row.clone(); 4], true);
        assert!(x.awake());
        assert_eq!(x.valid_rows, 4);
        assert!(!x.poisoned);
    }

    #[test]
    fn detector_accepts_mixed_length_and_full80_rows() {
        let short = valid_row(b"123456789.00", b"1/2/1900", b"abc");
        let full = valid_row(b"123456789.00", b"1/2/1900", &[b'x'; 80]);
        assert_eq!(full[1], 0, "full80 rows use the zero nullmap form");
        assert_eq!(full.len(), 154);
        let x = feed_scanner(
            &[short.clone(), full.clone(), short.clone(), full.clone()],
            true,
        );
        assert!(x.awake());
        assert_eq!(x.valid_rows, 4);
        assert_eq!(x.invalid_rows, 0);
        assert!(!x.poisoned);
    }

    #[test]
    fn detector_accepts_omitted_zero_col_int_rows() {
        let normal = valid_row(b"123456789.00", b"1/2/1900", b"abc");
        // MyISAM dynamic packing omits zero numeric columns physically.  For
        // the zero-col_int edge row, flag bit 0x02 is set and rel6..9 vanish;
        // col_signed and the two floats therefore shift four bytes earlier.
        let mut omitted = normal[..6].to_vec();
        omitted.extend_from_slice(&normal[10..]);
        omitted[0] = 0x62;
        assert_eq!(omitted.len() + 4, normal.len());
        let x = feed_scanner(
            &[
                normal.clone(),
                omitted.clone(),
                normal.clone(),
                omitted.clone(),
            ],
            true,
        );
        assert!(x.awake());
        assert_eq!(x.valid_rows, 4);
        assert_eq!(x.invalid_rows, 0);
        assert!(!x.poisoned);
    }

    #[test]
    fn detector_rejects_bad_type_and_schema() {
        let mut x = OsdbRowExperts::new();
        x.update_byte(9, 0);
        assert!(!x.awake());
        let mut row = valid_row(b"123456789.00", b"1/2/1900", b"abc");
        row[0] = 0x61;
        let y = feed_scanner(&vec![row; 8], true);
        assert!(!y.awake());
        assert_eq!(y.valid_rows, 0);
    }

    #[test]
    fn sleeping_inputs_are_zero_before_wake() {
        let row = valid_row(b"123456789.00", b"1/2/1900", b"abc");
        let mut x = OsdbRowExperts::new();
        x.prepare(0);
        assert!(x.input(OSDBROW_STRMARG, 1).is_none());
        assert!(x.input(OSDBROW_STRBYTE, 1).is_none());
        assert!(x.input(OSDBROW_NUMTEXT, 1).is_none());
        let z = feed_scanner(&vec![row; 2], true);
        assert!(!z.awake());
    }

    #[test]
    fn byte_histogram_is_first_use_neutral_then_recurrent() {
        let mut h = ByteHistogramTable::new(16);
        h.prepare(42, true);
        assert_eq!(h.input_q12(1), None, "first use must abstain exactly");
        h.update(b'A');

        h.prepare(42, true);
        let first_bit_zero = h.input_q12(1).expect("trained context participates");
        assert!(first_bit_zero < 2048, "0x41 has MSB zero");
        let second_bit_one_given_zero = h.input_q12(2).expect("prefix branch participates");
        assert!(
            second_bit_one_given_zero > 2048,
            "0x41 has bit6 one after a zero MSB"
        );

        h.prepare(44, true);
        assert_eq!(
            h.input_q12(1),
            None,
            "distinct exact key remains first-use neutral"
        );
        h.prepare(42, false);
        assert_eq!(h.input_q12(1), None, "inactive/masked context abstains");
    }

    #[test]
    fn sparse_byte_histograms_are_exact_dense_logical_representations() {
        let mut dense = ByteHistogramTable::with_config(64, OSDBHIST_DENSE, false);
        let mut sparse = ByteHistogramTable::with_config(64, OSDBHIST_SPARSE, false);
        let mut lazy = ByteHistogramTable::with_config(64, OSDBHIST_LAZYSPARSE, false);
        for step in 0..2800usize {
            // Recurring contexts with deliberately varying bytes exercise
            // first-use neutrality, direct-mapped replacement, and spill beyond
            // the four-symbol inline rows.  The first 320 steps concentrate on
            // one context so the 1024-unit rescale path and u8 saturation edge
            // are covered exactly as well.
            let (context, byte) = if step < 320 {
                let byte = if step < 220 {
                    42u8
                } else {
                    ((step * 37) & 0xff) as u8
                };
                (777u64, byte)
            } else {
                let context = ((step * 11 + (step / 7) * 3) % 31) as u64;
                let byte = ((step * 73 + context as usize * 19 + (step / 11)) & 0xff) as u8;
                (context, byte)
            };
            dense.prepare(context, true);
            sparse.prepare(context, true);
            lazy.prepare(context, true);
            for bitctx in [1u8, 2, 3, 5, 17, 64, 128, 255] {
                let want = dense.input_q12(bitctx);
                assert_eq!(
                    sparse.input_q12(bitctx),
                    want,
                    "sparse step {step} bitctx {bitctx}"
                );
                assert_eq!(
                    lazy.input_q12(bitctx),
                    want,
                    "lazy step {step} bitctx {bitctx}"
                );
            }
            dense.update(byte);
            sparse.update(byte);
            lazy.update(byte);
        }
        assert!(
            !sparse.dense_rows.is_empty() && !lazy.dense_rows.is_empty(),
            "differential test must exercise dense-overflow spill rows"
        );
    }

    #[test]
    fn canonical_osdbrow_mask_covers_all_ten_lanes() {
        assert_eq!(OSDBROW_LANES, 10);
        assert_eq!(OSDBROW_CANONICAL_MASK, 0x3ff);
        assert_eq!(OsdbRowExperts::new().lane_mask, 0x3ff);
        assert_eq!(OsdbRowExperts::new_with_mask(0xff).lane_mask, 0xff);
    }
}
