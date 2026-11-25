//! Online context-count and exact-match experts ported from matcher.py.
//!
//! The integer table behavior is part of the compressed format.  In particular,
//! open-addressed probing, collision replacement, uint8 count rescaling, sparse
//! inline continuation order, and overflow insertion order all mirror the Python
//! implementation exactly.

use std::collections::HashMap;

pub const ROLL_BASE: u64 = 1099511628211;
pub const ROLL_POW16: u64 = 0x21e53a2d2fb67c3b;
pub const ROLL_POW32: u64 = 0xb4335c3acad212fb;
pub const COUNT_MAX: u8 = 255;
pub const SPARSE_ALPHA: f64 = 0.0005;

#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

#[inline]
pub fn roll_hash(h: u64, outgoing: u8, incoming: u8, powbase: u64) -> u64 {
    h.wrapping_sub((outgoing as u64).wrapping_mul(powbase))
        .wrapping_mul(ROLL_BASE)
        .wrapping_add(incoming as u64)
}

/// Exact dense continuation counts for two-byte contexts.  This is the dense
/// perfect-index table shared by the sparse order-2 expert and the backoff
/// order-2 component in the Python reference.
pub struct DenseOrder2Counts {
    // Row-major [65536][256].
    pub counts: Vec<u8>,
    pub total: Vec<u32>,
}

impl DenseOrder2Counts {
    pub fn new() -> Self {
        Self {
            counts: vec![0u8; 65536 * 256],
            total: vec![0u32; 65536],
        }
    }

    #[inline]
    pub fn row_slice(&self, context: usize) -> &[u8] {
        let base = context << 8;
        &self.counts[base..base + 256]
    }

    pub fn increment(&mut self, context: usize, byte: u8) {
        debug_assert!(context < 65536);
        let base = context << 8;
        let idx = base + byte as usize;
        if self.counts[idx] == COUNT_MAX {
            let mut sum = 0u32;
            for x in &mut self.counts[base..base + 256] {
                *x >>= 1;
                sum += *x as u32;
            }
            self.total[context] = sum;
        }
        self.counts[idx] = self.counts[idx].wrapping_add(1);
        self.total[context] = self.total[context].wrapping_add(1);
    }
}

/// Fixed-memory open-addressed context table with sparse continuations.
/// Overflow counts deliberately use u32 rather than u8: matcher.py stores
/// overflow entries in a Python dict and only applies the 255-overflow rescale
/// test to inline entries.  Preserving that implementation detail is required
/// for bit compatibility in high-entropy collision-heavy contexts.
#[repr(C)]
#[derive(Clone, Copy)]
struct ProbeMeta {
    key: u64,
    used: u8,
    _pad: [u8; 7],
}

impl ProbeMeta {
    const EMPTY: Self = Self {
        key: 0,
        used: 0,
        _pad: [0; 7],
    };
}

pub struct SparseCountTable {
    pub slots: usize,
    mask: usize,
    cap: usize,
    // Key and occupancy live in one cache line.  Open-addressed probes otherwise
    // pay two independent large-array cache misses for every candidate slot.
    meta: Vec<ProbeMeta>,
    total: Vec<u32>,
    nentry: Vec<u8>,
    // Row-major [slots][cap].
    ebytes: Vec<u8>,
    ecount: Vec<u8>,
    // Per-slot continuation entries in Python-dict insertion order.  A boxed
    // vector per slot avoids hashing in the hot path; most slots are None and
    // therefore cost only one pointer.
    overflow: Vec<Option<Box<Vec<(u8, u32)>>>>,
    positions: Option<Vec<u64>>,
    confirmations: Option<Vec<u8>>,

    occupied: usize,
    // Once the open-addressed table is completely occupied this side index
    // preserves exact probe/replacement semantics without scanning millions of
    // candidates merely to prove that a key is absent.  It is only an index;
    // all visible table state remains in the open-addressed arrays.
    full_index: Option<HashMap<u64, usize>>,
    probe_valid: bool,
    probe_key: u64,
    probe_slot: isize,
    probe_insert: usize,
    probe_replace: bool,
}

impl SparseCountTable {
    pub fn new(slots: usize, cap: usize, match_metadata: bool) -> Self {
        assert!(slots >= 16 && slots.is_power_of_two());
        assert!((1..=32).contains(&cap));
        Self {
            slots,
            mask: slots - 1,
            cap,
            meta: vec![ProbeMeta::EMPTY; slots],
            total: vec![0u32; slots],
            nentry: vec![0u8; slots],
            ebytes: vec![0u8; slots * cap],
            ecount: vec![0u8; slots * cap],
            overflow: vec![None; slots],
            positions: match_metadata.then(|| vec![0u64; slots]),
            confirmations: match_metadata.then(|| vec![0u8; slots]),
            occupied: 0,
            full_index: None,
            probe_valid: false,
            probe_key: 0,
            probe_slot: -1,
            probe_insert: 0,
            probe_replace: false,
        }
    }

    /// Return the occupied slot for `key`, or -1.  Insertion information is
    /// cached exactly as in the Python implementation.
    pub fn probe(&mut self, key: u64) -> isize {
        if self.probe_valid && key == self.probe_key {
            return self.probe_slot;
        }
        let i0 = (mix64(key) as usize) & self.mask;
        if let Some(index) = &self.full_index {
            // In a mathematically full table the Python scan can end only at a
            // matching key or, for an absent key, after wrapping all the way
            // around and choosing deterministic replacement at i0.
            if let Some(&slot) = index.get(&key) {
                self.probe_valid = true;
                self.probe_key = key;
                self.probe_slot = slot as isize;
                self.probe_insert = slot;
                self.probe_replace = false;
                return slot as isize;
            }
            self.probe_valid = true;
            self.probe_key = key;
            self.probe_slot = -1;
            self.probe_insert = i0;
            self.probe_replace = true;
            return -1;
        }

        let mut i = i0;
        loop {
            if self.meta[i].used == 0 {
                self.probe_valid = true;
                self.probe_key = key;
                self.probe_slot = -1;
                self.probe_insert = i;
                self.probe_replace = false;
                return -1;
            }
            if self.meta[i].key == key {
                self.probe_valid = true;
                self.probe_key = key;
                self.probe_slot = i as isize;
                self.probe_insert = i;
                self.probe_replace = false;
                return i as isize;
            }
            i = (i + 1) & self.mask;
            if i == i0 {
                // Completely full: deterministic replacement at the initial slot.
                self.build_full_index();
                self.probe_valid = true;
                self.probe_key = key;
                self.probe_slot = -1;
                self.probe_insert = i0;
                self.probe_replace = true;
                return -1;
            }
        }
    }

    fn build_full_index(&mut self) {
        if self.full_index.is_some() {
            return;
        }
        let mut index = HashMap::with_capacity(self.slots);
        for (slot, meta) in self.meta.iter().enumerate() {
            if meta.used != 0 {
                index.insert(meta.key, slot);
            }
        }
        self.full_index = Some(index);
    }

    /// Return an occupied slot for key, inserting or replacing if needed.
    pub fn slot_for_update(&mut self, key: u64) -> usize {
        if !self.probe_valid || self.probe_key != key {
            self.probe(key);
        }
        if self.probe_slot >= 0 {
            return self.probe_slot as usize;
        }

        let slot = self.probe_insert;
        if self.probe_replace {
            self.overflow[slot] = None;
            if let Some(index) = &mut self.full_index {
                index.remove(&self.meta[slot].key);
                index.insert(key, slot);
            }
        } else {
            self.occupied += 1;
            if let Some(index) = &mut self.full_index {
                index.insert(key, slot);
            }
        }
        self.meta[slot].key = key;
        self.meta[slot].used = 1;
        self.total[slot] = 0;
        self.nentry[slot] = 0;
        if let Some(positions) = &mut self.positions {
            positions[slot] = 0;
        }
        if let Some(confirmations) = &mut self.confirmations {
            confirmations[slot] = 0;
        }
        if self.occupied == self.slots {
            self.build_full_index();
        }
        self.probe_slot = slot as isize;
        self.probe_replace = false;
        slot
    }

    #[inline]
    pub fn total(&self, slot: usize) -> u32 {
        self.total[slot]
    }

    #[inline]
    pub fn nentry(&self, slot: usize) -> usize {
        self.nentry[slot] as usize
    }

    #[inline]
    pub fn inline_entry(&self, slot: usize, index: usize) -> (u8, u8) {
        let base = slot * self.cap;
        (self.ebytes[base + index], self.ecount[base + index])
    }

    #[inline]
    pub fn overflow_entries(&self, slot: usize) -> Option<&[(u8, u32)]> {
        self.overflow[slot].as_ref().map(|v| v.as_slice())
    }

    #[inline]
    pub fn position(&self, slot: usize) -> u64 {
        self.positions.as_ref().map_or(0, |p| p[slot])
    }

    #[inline]
    pub fn confirmations(&self, slot: usize) -> u8 {
        self.confirmations.as_ref().map_or(0, |c| c[slot])
    }

    #[inline]
    pub fn set_match_metadata(&mut self, slot: usize, position: u64, confirmations: u8) {
        if let Some(positions) = &mut self.positions {
            positions[slot] = position;
        }
        if let Some(confirm) = &mut self.confirmations {
            confirm[slot] = confirmations;
        }
    }

    pub fn entry_count(&self, slot: usize, byte: u8) -> u32 {
        let m = self.nentry[slot] as usize;
        let base = slot * self.cap;
        for r in 0..m {
            if self.ebytes[base + r] == byte {
                return self.ecount[base + r] as u32;
            }
        }
        if let Some(over) = self.overflow[slot].as_ref() {
            for &(b, c) in over.iter() {
                if b == byte {
                    return c;
                }
            }
        }
        0
    }

    /// Halve all counts in one context, dropping zero-count entries while
    /// preserving deterministic inline and overflow insertion order.
    fn rescale(&mut self, slot: usize) {
        let m = self.nentry[slot] as usize;
        let base = slot * self.cap;
        let mut write = 0usize;
        let mut newtotal = 0u32;
        for r in 0..m {
            let c = self.ecount[base + r] >> 1;
            if c != 0 {
                if write != r {
                    self.ebytes[base + write] = self.ebytes[base + r];
                }
                self.ecount[base + write] = c;
                newtotal += c as u32;
                write += 1;
            }
        }
        self.nentry[slot] = write as u8;

        let mut remove_overflow = false;
        if let Some(over) = self.overflow[slot].as_mut() {
            let mut write = 0usize;
            for read in 0..over.len() {
                let (b, old) = over[read];
                let c = old >> 1;
                if c != 0 {
                    over[write] = (b, c);
                    newtotal += c;
                    write += 1;
                }
            }
            over.truncate(write);
            remove_overflow = over.is_empty();
        }
        if remove_overflow {
            self.overflow[slot] = None;
        }

        // A rescale is triggered by a 255 inline count, so newtotal cannot be zero.
        self.total[slot] = newtotal;
    }

    /// Add one observation of `byte` in an already occupied slot.
    pub fn increment(&mut self, slot: usize, byte: u8) {
        let m = self.nentry[slot] as usize;
        let base = slot * self.cap;
        for r in 0..m {
            if self.ebytes[base + r] == byte {
                if self.ecount[base + r] == COUNT_MAX {
                    self.rescale(slot);
                    self.increment(slot, byte);
                    return;
                }
                self.ecount[base + r] += 1;
                self.total[slot] = self.total[slot].wrapping_add(1);
                return;
            }
        }

        if let Some(over) = self.overflow[slot].as_mut() {
            let mut found = false;
            for entry in over.iter_mut() {
                if entry.0 == byte {
                    // Python's overflow dictionary has unbounded integer counts;
                    // unlike inline counts there is no 255-triggered rescale here.
                    entry.1 = entry.1.wrapping_add(1);
                    found = true;
                    break;
                }
            }
            if found {
                self.total[slot] = self.total[slot].wrapping_add(1);
                return;
            }
        }

        if m < self.cap {
            self.ebytes[base + m] = byte;
            self.ecount[base + m] = 1;
            self.nentry[slot] = (m + 1) as u8;
        } else {
            if self.overflow[slot].is_none() {
                self.overflow[slot] = Some(Box::new(Vec::new()));
            }
            self.overflow[slot].as_mut().unwrap().push((byte, 1));
        }
        self.total[slot] = self.total[slot].wrapping_add(1);
    }
}

/// Prepared state for one exact-match expert.
#[allow(dead_code)]
pub struct ExactMatchExpert {
    pub order: usize,
    logit_per_hit: f64,
    order_logit: f64,
    pub valid: bool,
    pub key: u64,
    pub slot: isize,
    pub base_coeff: f64,
    pub spike_mass: f64,
    pub pred_byte: i32,
    q_table: [f64; 256],
}

impl ExactMatchExpert {
    pub fn new(order: usize) -> Self {
        assert!(matches!(order, 4 | 8 | 16 | 32));
        let order_logit = (order as f64 / 3.0).ln();
        let logit_per_hit = 0.85;
        let mut q_table = [0.0f64; 256];
        for (hits, slot) in q_table.iter_mut().enumerate() {
            // Compute each entry with exactly the scalar operation sequence used
            // by matcher.py; table lookup then reuses the identical f64 bits.
            let logit = order_logit + logit_per_hit * (hits as f64).ln_1p();
            let mut q = 1.0 / (1.0 + (-logit).exp());
            if q > 0.995 {
                q = 0.995;
            }
            *slot = q;
        }
        Self {
            order,
            logit_per_hit,
            order_logit,
            valid: false,
            key: 0,
            slot: -1,
            base_coeff: 1.0,
            spike_mass: 0.0,
            pred_byte: -1,
            q_table,
        }
    }

    pub fn prepare(&mut self, key: u64, pos: usize, history: &[u8], table: &mut SparseCountTable) {
        self.valid = pos >= self.order;
        self.key = key;
        self.base_coeff = 1.0;
        self.spike_mass = 0.0;
        self.pred_byte = -1;
        self.slot = -1;
        if !self.valid {
            return;
        }

        let slot = table.probe(key);
        if slot < 0 {
            return;
        }
        self.slot = slot;
        let slotu = slot as usize;
        let stored_position = table.position(slotu);
        // positions are stored one-based; zero represents Python's start=-1.
        if stored_position == 0 {
            return;
        }
        let start = (stored_position - 1) as usize;
        let following = start + self.order;
        if following >= pos {
            return;
        }

        let pred = history[following] as i32;
        let hits = table.confirmations(slotu);
        let q = self.q_table[hits as usize];
        self.pred_byte = pred;
        self.spike_mass = q;
        self.base_coeff = 1.0 - q;
    }

    #[inline]
    pub fn add_mix(&self, out: &mut [f64; 256], weight: f64) {
        if self.pred_byte >= 0 {
            out[self.pred_byte as usize] += weight * self.spike_mass;
        }
    }

    #[inline]
    pub fn prob_byte(&self, byte: u8, q0: &[f64; 256]) -> f64 {
        let mut p = self.base_coeff * q0[byte as usize];
        if byte as i32 == self.pred_byte {
            p += self.spike_mass;
        }
        p
    }
}

/// Prepared state for one sparse continuation-count expert.
pub struct SparseNGramExpert {
    pub order: usize,
    pub alpha: f64,
    pub valid: bool,
    pub key: u64,
    pub slot: isize,
    pub n: u32,
    pub base_coeff: f64,
    pub den: f64,
}

impl SparseNGramExpert {
    pub fn new(order: usize) -> Self {
        assert!(matches!(order, 2 | 4 | 8 | 16));
        Self {
            order,
            alpha: SPARSE_ALPHA,
            valid: false,
            key: 0,
            slot: -1,
            n: 0,
            base_coeff: 1.0,
            den: 256.0 * SPARSE_ALPHA,
        }
    }

    #[inline]
    fn reset(&mut self, key: u64, pos: usize) {
        self.valid = pos >= self.order;
        self.key = key;
        self.slot = -1;
        self.n = 0;
        self.base_coeff = 1.0;
        self.den = 256.0 * self.alpha;
    }

    pub fn prepare_dense2(&mut self, key: u64, pos: usize, dense: &DenseOrder2Counts) {
        self.reset(key, pos);
        if !self.valid {
            return;
        }
        let ctx = key as usize;
        self.n = dense.total[ctx];
        let pseudototal = 256.0 * self.alpha;
        self.den = self.n as f64 + pseudototal;
        self.base_coeff = pseudototal / self.den;
        self.slot = if self.n != 0 { ctx as isize } else { -1 };
    }

    pub fn prepare_sparse(&mut self, key: u64, pos: usize, table: &mut SparseCountTable) {
        self.reset(key, pos);
        if !self.valid {
            return;
        }
        let slot = table.probe(key);
        if slot < 0 {
            return;
        }
        self.slot = slot;
        self.n = table.total(slot as usize);
        let pseudototal = 256.0 * self.alpha;
        self.den = self.n as f64 + pseudototal;
        self.base_coeff = pseudototal / self.den;
    }

    pub fn add_mix_dense2(
        &self,
        out: &mut [f64; 256],
        weight: f64,
        scratch: &mut [f64; 256],
        dense: &DenseOrder2Counts,
    ) {
        if self.slot < 0 {
            return;
        }
        let row = dense.row_slice(self.key as usize);
        let scale = weight / self.den;
        // The scratch temporary in NumPy is elementwise-only; performing the
        // same rounded multiply followed by the same rounded add directly is
        // bit-identical and avoids two extra memory passes.
        let _ = scratch;
        crate::simd::add_u8_row_scaled(out, row, scale);
    }

    pub fn add_mix_sparse(&self, out: &mut [f64; 256], weight: f64, table: &SparseCountTable) {
        if self.slot < 0 {
            return;
        }
        let slot = self.slot as usize;
        let scale = weight / self.den;
        for r in 0..table.nentry(slot) {
            let (b, c) = table.inline_entry(slot, r);
            out[b as usize] += scale * c as f64;
        }
        if let Some(over) = table.overflow_entries(slot) {
            for &(b, c) in over {
                out[b as usize] += scale * c as f64;
            }
        }
    }

    pub fn prob_byte_dense2(&self, byte: u8, q0: &[f64; 256], dense: &DenseOrder2Counts) -> f64 {
        let mut p = self.base_coeff * q0[byte as usize];
        if self.slot >= 0 {
            let c = dense.row_slice(self.key as usize)[byte as usize];
            if c != 0 {
                p += c as f64 / self.den;
            }
        }
        p
    }

    pub fn prob_byte_sparse(&self, byte: u8, q0: &[f64; 256], table: &SparseCountTable) -> f64 {
        let mut p = self.base_coeff * q0[byte as usize];
        if self.slot < 0 {
            return p;
        }
        let c = table.entry_count(self.slot as usize, byte);
        if c != 0 {
            p += c as f64 / self.den;
        }
        p
    }
}

/// Jelinek-Mercer interpolated backoff expert for orders 1..4.  The order-2 and
/// order-4 tables are shared with other experts and are supplied at use time;
/// order-1 rows and the order-3 table are owned here.
pub struct BackoffNGramExpert {
    count1: Vec<u8>,
    n1: Vec<u32>,
    pub table3: SparseCountTable,
    pub k1: usize,
    pub k2: usize,
    pub k3: u64,
    pub k4: u64,
    pub slot3: isize,
    pub slot4: isize,
    pub n: [u32; 5],
    pub coef: [f64; 5],
    pub mlecoef: [f64; 5],
    pub base_coeff: f64,
}

impl BackoffNGramExpert {
    pub fn new(sparse_slots: usize) -> Self {
        Self {
            count1: vec![0u8; 256 * 256],
            n1: vec![0u32; 256],
            table3: SparseCountTable::new(sparse_slots, 2, false),
            k1: 0,
            k2: 0,
            k3: 0,
            k4: 0,
            slot3: -1,
            slot4: -1,
            n: [0; 5],
            coef: [0.0; 5],
            mlecoef: [0.0; 5],
            base_coeff: 1.0,
        }
    }

    pub fn prepare(
        &mut self,
        contexts: (u64, u64, u64, u64),
        pos: usize,
        dense2: &DenseOrder2Counts,
        table4: &mut SparseCountTable,
    ) {
        self.k1 = contexts.0 as usize;
        self.k2 = contexts.1 as usize;
        self.k3 = contexts.2;
        self.k4 = contexts.3;

        let n1 = if pos >= 1 { self.n1[self.k1] } else { 0 };
        let n2 = if pos >= 2 { dense2.total[self.k2] } else { 0 };
        self.slot3 = if pos >= 3 {
            self.table3.probe(self.k3)
        } else {
            -1
        };
        self.slot4 = if pos >= 4 { table4.probe(self.k4) } else { -1 };
        let n3 = if self.slot3 >= 0 {
            self.table3.total(self.slot3 as usize)
        } else {
            0
        };
        let n4 = if self.slot4 >= 0 {
            table4.total(self.slot4 as usize)
        } else {
            0
        };
        self.n = [0, n1, n2, n3, n4];

        // Expand recursive interpolation in the same descending order and with
        // the same rounding sequence as matcher.py.
        let mut rem = 1.0;
        let mut coef = [0.0f64; 5];
        for k in [4usize, 3, 2, 1] {
            let nk = self.n[k];
            let lam = if nk != 0 {
                nk as f64 / (nk as f64 + 5.0)
            } else {
                0.0
            };
            coef[k] = rem * lam;
            rem *= 1.0 - lam;
        }
        self.coef = coef;
        self.base_coeff = rem;
        let mut mlecoef = [0.0f64; 5];
        for k in 1..=4 {
            mlecoef[k] = if self.n[k] != 0 {
                coef[k] / self.n[k] as f64
            } else {
                0.0
            };
        }
        self.mlecoef = mlecoef;
    }

    pub fn add_mix(
        &self,
        out: &mut [f64; 256],
        weight: f64,
        scratch: &mut [f64; 256],
        dense2: &DenseOrder2Counts,
        table4: &SparseCountTable,
    ) {
        let c1 = self.mlecoef[1] * weight;
        let c2 = self.mlecoef[2] * weight;
        let _ = scratch;
        if c1 != 0.0 && c2 != 0.0 {
            let base = self.k1 << 8;
            crate::simd::add_two_u8_rows_scaled(
                out,
                &self.count1[base..base + 256],
                c1,
                dense2.row_slice(self.k2),
                c2,
            );
        } else {
            if c1 != 0.0 {
                let base = self.k1 << 8;
                crate::simd::add_u8_row_scaled(out, &self.count1[base..base + 256], c1);
            }
            if c2 != 0.0 {
                crate::simd::add_u8_row_scaled(out, dense2.row_slice(self.k2), c2);
            }
        }

        let mut c = self.mlecoef[3] * weight;
        if c != 0.0 && self.slot3 >= 0 {
            let slot = self.slot3 as usize;
            for r in 0..self.table3.nentry(slot) {
                let (b, cnt) = self.table3.inline_entry(slot, r);
                out[b as usize] += c * cnt as f64;
            }
            if let Some(over) = self.table3.overflow_entries(slot) {
                for &(b, cnt) in over {
                    out[b as usize] += c * cnt as f64;
                }
            }
        }

        c = self.mlecoef[4] * weight;
        if c != 0.0 && self.slot4 >= 0 {
            let slot = self.slot4 as usize;
            for r in 0..table4.nentry(slot) {
                let (b, cnt) = table4.inline_entry(slot, r);
                out[b as usize] += c * cnt as f64;
            }
            if let Some(over) = table4.overflow_entries(slot) {
                for &(b, cnt) in over {
                    out[b as usize] += c * cnt as f64;
                }
            }
        }
    }

    pub fn prob_byte(
        &self,
        byte: u8,
        q0: &[f64; 256],
        dense2: &DenseOrder2Counts,
        table4: &SparseCountTable,
    ) -> f64 {
        let b = byte as usize;
        let mut p = self.base_coeff * q0[b];
        if self.mlecoef[1] != 0.0 {
            p += self.mlecoef[1] * self.count1[(self.k1 << 8) + b] as f64;
        }
        if self.mlecoef[2] != 0.0 {
            p += self.mlecoef[2] * dense2.row_slice(self.k2)[b] as f64;
        }
        if self.mlecoef[3] != 0.0 && self.slot3 >= 0 {
            let c3 = self.table3.entry_count(self.slot3 as usize, byte);
            if c3 != 0 {
                p += self.mlecoef[3] * c3 as f64;
            }
        }
        if self.mlecoef[4] != 0.0 && self.slot4 >= 0 {
            let c4 = table4.entry_count(self.slot4 as usize, byte);
            if c4 != 0 {
                p += self.mlecoef[4] * c4 as f64;
            }
        }
        p
    }

    fn bump_count1(&mut self, context: usize, byte: u8) {
        let base = context << 8;
        let idx = base + byte as usize;
        if self.count1[idx] == COUNT_MAX {
            let mut sum = 0u32;
            for x in &mut self.count1[base..base + 256] {
                *x >>= 1;
                sum += *x as u32;
            }
            self.n1[context] = sum;
        }
        self.count1[idx] = self.count1[idx].wrapping_add(1);
        self.n1[context] = self.n1[context].wrapping_add(1);
    }

    /// Update the statistics owned exclusively by the backoff expert.  Shared
    /// order-2/order-4 counts are deliberately updated centrally by Mixer.
    pub fn update_local(&mut self, byte: u8, pos: usize) {
        if pos >= 1 {
            self.bump_count1(self.k1, byte);
        }
        if pos >= 3 {
            let slot = self.table3.slot_for_update(self.k3);
            self.table3.increment(slot, byte);
        }
    }
}
