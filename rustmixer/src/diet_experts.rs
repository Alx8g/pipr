//! Online context-count and exact-match experts ported from matcher.py.
//!
//! The integer table behavior is part of the compressed format.  In particular,
//! open-addressed probing, collision replacement, uint8 count rescaling, sparse
//! inline continuation order, and overflow insertion order all mirror the Python
//! implementation exactly.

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

/// Exact continuation counts for two-byte contexts, stored as lazily allocated
/// contiguous dense rows.  The visible model is identical to a dense
/// [65536][256] table — unseen rows read as zero — but real text uses only a
/// few thousand rows, avoiding a 16 MiB per-stream allocation.
pub struct DenseOrder2Counts {
    count_max: u8,
    // Perfect-index row pointer for each two-byte context; u16::MAX means the
    // row is still all zero and has not been materialized.  Sixteen bits are
    // exact because the row arena is capped far below 65535 rows in every
    // configuration; this is purely a narrower index into identical storage.
    row_index: Vec<u16>,
    // Contiguous row arena, row-major [materialized_rows][256].
    rows: Vec<u8>,
    row_total: Vec<u16>,
    // Exact nonzero continuation-bin count per materialized row.  Derived
    // metadata maintained at increment/rescale/victim-clear time.
    row_nonzero: Vec<u16>,
    // Bounded circular replacement metadata.  Owner contexts fit in u16
    // because the perfect-index order-2 context itself is sixteen bits.
    row_owner: Vec<u16>,
    row_limit: usize,
    next_victim: usize,
}

const ZERO_ROW: [u8; 256] = [0u8; 256];
const NO_ROW: u16 = u16::MAX;

impl DenseOrder2Counts {
    pub fn new() -> Self {
        Self::with_count_max(COUNT_MAX)
    }

    pub fn with_count_max(count_max: u8) -> Self {
        Self::with_options(count_max, 4096)
    }

    pub fn with_options(count_max: u8, row_limit: usize) -> Self {
        assert!(count_max > 0);
        // u16 row indices exact-address at most 65535 rows; the NO_ROW
        // sentinel must stay distinct from every materialized row id.
        assert!((1..=65535).contains(&row_limit));
        Self {
            count_max,
            row_index: vec![NO_ROW; 65536],
            rows: Vec::new(),
            row_total: Vec::new(),
            row_nonzero: Vec::new(),
            row_owner: Vec::new(),
            row_limit,
            next_victim: 0,
        }
    }

    #[inline]
    pub fn row_slice(&self, context: usize) -> &[u8] {
        let row = self.row_index[context];
        if row == NO_ROW {
            &ZERO_ROW
        } else {
            let base = (row as usize) << 8;
            &self.rows[base..base + 256]
        }
    }

    #[inline]
    pub fn total(&self, context: usize) -> u32 {
        let row = self.row_index[context];
        if row == NO_ROW {
            0
        } else {
            self.row_total[row as usize] as u32
        }
    }

    #[inline]
    pub fn distinct(&self, context: usize) -> u32 {
        let row = self.row_index[context];
        if row == NO_ROW {
            0
        } else {
            self.row_nonzero[row as usize] as u32
        }
    }

    #[inline]
    pub fn allocated_rows(&self) -> usize {
        self.row_total.len()
    }

    /// Logical bytes in the lazy perfect-index table (excluding Vec capacity
    /// over-allocation and allocator metadata).
    pub fn memory_bytes(&self) -> usize {
        self.row_index.len() * 2
            + self.rows.len()
            + self.row_total.len() * 2
            + self.row_nonzero.len() * 2
            + self.row_owner.len() * 2
    }

    pub fn increment(&mut self, context: usize, byte: u8) {
        debug_assert!(context < 65536);
        let mut row = self.row_index[context];
        if row == NO_ROW {
            if self.row_total.len() < self.row_limit {
                row = self.row_total.len() as u16;
                self.row_index[context] = row;
                self.rows.resize(self.rows.len() + 256, 0);
                self.row_total.push(0);
                self.row_nonzero.push(0);
                self.row_owner.push(context as u16);
            } else {
                // Deterministic circular replacement.  The victim row storage
                // is reused, its old owner becomes an unseen zero row, and the
                // new context starts from an empty row.  This policy is part
                // of the evolved bounded-memory format and is exercised only
                // after row_limit distinct order-2 contexts have appeared.
                let victim = self.next_victim;
                let old_context = self.row_owner[victim] as usize;
                self.row_index[old_context] = NO_ROW;
                let base = victim << 8;
                self.rows[base..base + 256].fill(0);
                self.row_total[victim] = 0;
                self.row_nonzero[victim] = 0;
                self.row_owner[victim] = context as u16;
                self.row_index[context] = victim as u16;
                self.next_victim = (self.next_victim + 1) % self.row_limit;
                row = victim as u16;
            }
        }
        let rowi = row as usize;
        let base = rowi << 8;
        let idx = base + byte as usize;
        if self.rows[idx] == self.count_max {
            let mut sum = 0u32;
            let mut nonzero = 0u16;
            for x in &mut self.rows[base..base + 256] {
                *x >>= 1;
                sum += *x as u32;
                if *x != 0 {
                    nonzero += 1;
                }
            }
            self.row_total[rowi] = sum as u16;
            self.row_nonzero[rowi] = nonzero;
        }
        if self.rows[idx] == 0 {
            self.row_nonzero[rowi] += 1;
        }
        self.rows[idx] = self.rows[idx].wrapping_add(1);
        self.row_total[rowi] = self.row_total[rowi].wrapping_add(1);
    }
}

/// Fixed-memory open-addressed context table with sparse continuations.
///
/// The dieted layout removes the original implementation's padding and
/// per-slot overflow pointer.  Occupancy is represented by `total != 0`; the
/// mixer increments continuation counts even for exact-match-only tables, so
/// this is invariant after every complete update.  Totals are u16 and exact
/// positions u32.  Those width reductions are part of the evolved format for
/// adversarially huge counts/positions, but are value-identical for ordinary
/// streams below those bounds.
/// Compact exact inverse index used once an open-addressed context table is
/// completely occupied.  The table itself remains the source of truth: index
/// cells store only candidate table slots, and every candidate is verified
/// against the full key stored in that table slot.  Consequently no key bits
/// are duplicated here.  At two cells per table slot the index costs four
/// bytes per slot (eight per table slot including both cells) instead of the
/// much larger std::HashMap key/value/control overhead.
struct FullIndex {
    // u32::MAX is empty; other values are table slot numbers.  Linear probing
    // resolves collisions between keys that share this inverse-index probe
    // sequence.  Lookup verifies full keys in the primary table, so these
    // collisions affect only performance, never correctness.
    refs: Vec<u32>,
    mask: usize,
    len: usize,
    // Reused deletion-cluster scratch.  Keeping this allocation across
    // replacements removes allocator traffic from the encode loop without
    // changing the externally visible open-addressed table semantics.
    scratch: Vec<(u64, usize)>,
}

const FULL_INDEX_EMPTY: u32 = u32::MAX;

impl FullIndex {
    fn new(slots: usize) -> Self {
        let mut cap = 1usize;
        while cap < slots * 2 {
            cap <<= 1;
        }
        Self {
            refs: vec![FULL_INDEX_EMPTY; cap],
            mask: cap - 1,
            len: 0,
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn home(&self, key: u64) -> usize {
        // Re-mixing with a constant avoids reusing exactly the primary table's
        // low-bit probe sequence for the inverse index.
        (mix64(key ^ 0x9E3779B97F4A7C15) as usize) & self.mask
    }

    #[inline]
    fn insert(&mut self, key: u64, slot: usize) {
        debug_assert!(slot <= u32::MAX as usize);
        let mut i = self.home(key);
        while self.refs[i] != FULL_INDEX_EMPTY {
            i = (i + 1) & self.mask;
        }
        self.refs[i] = slot as u32;
        self.len += 1;
    }

    #[inline]
    fn get_with<F: Fn(usize) -> u64>(&self, key: u64, key_at: F) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        let mut i = self.home(key);
        loop {
            let r = self.refs[i];
            if r == FULL_INDEX_EMPTY {
                return None;
            }
            let slot = r as usize;
            if key_at(slot) == key {
                return Some(slot);
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Remove one exact key mapping.  Because empty cells terminate probes,
    /// the contiguous suffix cluster is reinserted after clearing it.  At the
    /// design load factor of one half these clusters are short; correctness is
    /// independent of cluster length.
    fn remove_with<F: Fn(usize) -> u64 + Copy>(&mut self, key: u64, key_at: F) {
        let mut i = self.home(key);
        let pos = loop {
            let r = self.refs[i];
            if r == FULL_INDEX_EMPTY {
                return;
            }
            if key_at(r as usize) == key {
                break i;
            }
            i = (i + 1) & self.mask;
        };

        let mut items = std::mem::take(&mut self.scratch);
        let mut j = (pos + 1) & self.mask;
        while self.refs[j] != FULL_INDEX_EMPTY {
            let slot = self.refs[j] as usize;
            items.push((key_at(slot), slot));
            self.refs[j] = FULL_INDEX_EMPTY;
            self.len -= 1;
            j = (j + 1) & self.mask;
        }
        self.refs[pos] = FULL_INDEX_EMPTY;
        self.len -= 1;
        for (k, slot) in items.drain(..) {
            self.insert(k, slot);
        }
        self.scratch = items;
    }

    fn memory_bytes(&self) -> usize {
        self.refs.len() * 4
    }
}

/// Compact insertion-ordered overflow storage for sparse continuations.
///
/// The original representation used one `Vec` per overflowing slot.  That is
/// simple but costs a Vec object, a hash-table entry, a separate allocation and
/// allocator metadata for every overflowing context.  This store keeps the same
/// visible semantics — one FIFO list of `(byte, count)` entries per slot — in
/// two compact structures:
///
/// * an open-addressed slot-to-head index, allocated only for overflowing
///   slots; and
/// * a node arena of singly linked entries, with a free list for nodes dropped
///   by rescaling or slot replacement.
///
/// Iteration follows the links in original insertion order.  This ordering is
/// part of the compressed format because IEEE addition is non-associative, so
/// the implementation deliberately does not reorder entries for convenience.
struct OverflowStore {
    // Parallel arrays for a linear-probed index from slot to head node.
    // EMPTY_KEY marks an empty head-table cell.  Deletion reinserts the suffix
    // cluster, so no tombstones are needed.
    head_keys: Vec<u32>,
    head_nodes: Vec<u32>,
    head_mask: usize,
    head_used: usize,
    // Reused linear-probing deletion-cluster scratch; avoids a fresh Vec
    // allocation whenever an empty overflow list is removed.
    head_scratch: Vec<(u32, u32)>,

    // Parallel node arrays avoid padding.  node_next uses NIL for list end.
    node_byte: Vec<u8>,
    node_count: Vec<u32>,
    node_next: Vec<u32>,
    free_nodes: Vec<u32>,
    live_entries: usize,
}

const OVERFLOW_EMPTY_KEY: u32 = u32::MAX;
const OVERFLOW_NIL: u32 = u32::MAX;

impl OverflowStore {
    fn new() -> Self {
        let cap = 64usize;
        Self {
            head_keys: vec![OVERFLOW_EMPTY_KEY; cap],
            head_nodes: vec![OVERFLOW_NIL; cap],
            head_mask: cap - 1,
            head_used: 0,
            head_scratch: Vec::new(),
            node_byte: Vec::new(),
            node_count: Vec::new(),
            node_next: Vec::new(),
            free_nodes: Vec::new(),
            live_entries: 0,
        }
    }

    #[inline]
    fn home(&self, slot: usize) -> usize {
        (mix64(slot as u64) as usize) & self.head_mask
    }

    fn lookup_head_pos(&self, slot: usize) -> Option<usize> {
        if self.head_used == 0 {
            return None;
        }
        let key = slot as u32;
        let mut i = self.home(slot);
        loop {
            let k = self.head_keys[i];
            if k == OVERFLOW_EMPTY_KEY {
                return None;
            }
            if k == key {
                return Some(i);
            }
            i = (i + 1) & self.head_mask;
        }
    }

    fn insert_head_existing(&mut self, slot_key: u32, head: u32) {
        let mut i = (mix64(slot_key as u64) as usize) & self.head_mask;
        while self.head_keys[i] != OVERFLOW_EMPTY_KEY {
            i = (i + 1) & self.head_mask;
        }
        self.head_keys[i] = slot_key;
        self.head_nodes[i] = head;
        self.head_used += 1;
    }

    fn grow_heads(&mut self) {
        let newcap = self.head_keys.len() * 2;
        let old_keys = std::mem::replace(&mut self.head_keys, vec![OVERFLOW_EMPTY_KEY; newcap]);
        let old_heads = std::mem::replace(&mut self.head_nodes, vec![OVERFLOW_NIL; newcap]);
        self.head_mask = newcap - 1;
        self.head_used = 0;
        for (key, head) in old_keys.into_iter().zip(old_heads) {
            if key != OVERFLOW_EMPTY_KEY {
                self.insert_head_existing(key, head);
            }
        }
    }

    fn ensure_head_pos(&mut self, slot: usize) -> usize {
        if (self.head_used + 1) * 4 > self.head_keys.len() * 3 {
            self.grow_heads();
        }
        let key = slot as u32;
        let mut i = self.home(slot);
        loop {
            let k = self.head_keys[i];
            if k == key {
                return i;
            }
            if k == OVERFLOW_EMPTY_KEY {
                self.head_keys[i] = key;
                self.head_nodes[i] = OVERFLOW_NIL;
                self.head_used += 1;
                return i;
            }
            i = (i + 1) & self.head_mask;
        }
    }

    /// Remove a head-table entry.  The linear-probing suffix cluster is cleared
    /// and reinserted, avoiding tombstones and preserving all other mappings.
    fn remove_head_pos(&mut self, pos: usize) {
        debug_assert!(self.head_keys[pos] != OVERFLOW_EMPTY_KEY);
        let mut items = std::mem::take(&mut self.head_scratch);
        let mut j = (pos + 1) & self.head_mask;
        while self.head_keys[j] != OVERFLOW_EMPTY_KEY {
            items.push((self.head_keys[j], self.head_nodes[j]));
            self.head_keys[j] = OVERFLOW_EMPTY_KEY;
            self.head_nodes[j] = OVERFLOW_NIL;
            self.head_used -= 1;
            j = (j + 1) & self.head_mask;
        }
        self.head_keys[pos] = OVERFLOW_EMPTY_KEY;
        self.head_nodes[pos] = OVERFLOW_NIL;
        self.head_used -= 1;
        for (key, head) in items.drain(..) {
            self.insert_head_existing(key, head);
        }
        self.head_scratch = items;
    }

    fn alloc_node(&mut self, byte: u8, count: u32) -> u32 {
        if let Some(node) = self.free_nodes.pop() {
            let idx = node as usize;
            self.node_byte[idx] = byte;
            self.node_count[idx] = count;
            self.node_next[idx] = OVERFLOW_NIL;
            self.live_entries += 1;
            return node;
        }
        debug_assert!(self.node_byte.len() < u32::MAX as usize);
        let node = self.node_byte.len() as u32;
        self.node_byte.push(byte);
        self.node_count.push(count);
        self.node_next.push(OVERFLOW_NIL);
        self.live_entries += 1;
        node
    }

    fn free_node(&mut self, node: u32) {
        let idx = node as usize;
        self.node_byte[idx] = 0;
        self.node_count[idx] = 0;
        self.node_next[idx] = OVERFLOW_NIL;
        self.free_nodes.push(node);
        self.live_entries -= 1;
    }

    /// Increment an existing overflow continuation.  Returns false when the
    /// byte is absent, leaving all ordering unchanged.
    fn increment_existing(&mut self, slot: usize, byte: u8) -> bool {
        let Some(head_pos) = self.lookup_head_pos(slot) else {
            return false;
        };
        let mut node = self.head_nodes[head_pos];
        while node != OVERFLOW_NIL {
            let idx = node as usize;
            if self.node_byte[idx] == byte {
                self.node_count[idx] = self.node_count[idx].wrapping_add(1);
                return true;
            }
            node = self.node_next[idx];
        }
        false
    }

    /// Append a new continuation at the end of its slot's insertion-ordered
    /// list.  The scan is O(list length), the same complexity as the previous
    /// Vec-backed representation.
    fn append_new(&mut self, slot: usize, byte: u8) {
        let head_pos = self.ensure_head_pos(slot);
        let new_node = self.alloc_node(byte, 1);
        let head = self.head_nodes[head_pos];
        if head == OVERFLOW_NIL {
            self.head_nodes[head_pos] = new_node;
            return;
        }
        let mut node = head;
        loop {
            let idx = node as usize;
            let next = self.node_next[idx];
            if next == OVERFLOW_NIL {
                self.node_next[idx] = new_node;
                return;
            }
            node = next;
        }
    }

    #[inline]
    fn head(&self, slot: usize) -> u32 {
        self.lookup_head_pos(slot)
            .map_or(OVERFLOW_NIL, |pos| self.head_nodes[pos])
    }

    fn entry_count(&self, slot: usize, byte: u8) -> u32 {
        let mut node = self.head(slot);
        while node != OVERFLOW_NIL {
            let idx = node as usize;
            if self.node_byte[idx] == byte {
                return self.node_count[idx];
            }
            node = self.node_next[idx];
        }
        0
    }

    /// Visit entries in exact insertion order.
    #[inline]
    fn for_each<F: FnMut(u8, u32)>(&self, slot: usize, mut f: F) {
        let mut node = self.head(slot);
        while node != OVERFLOW_NIL {
            let idx = node as usize;
            let byte = self.node_byte[idx];
            let count = self.node_count[idx];
            f(byte, count);
            node = self.node_next[idx];
        }
    }

    /// Halve counts, dropping zero entries while preserving the order of all
    /// survivors.  Returns the post-rescale sum of overflow counts.
    fn rescale(&mut self, slot: usize) -> u32 {
        let Some(head_pos) = self.lookup_head_pos(slot) else {
            return 0;
        };
        let mut node = self.head_nodes[head_pos];
        let mut prev = OVERFLOW_NIL;
        let mut sum = 0u32;
        while node != OVERFLOW_NIL {
            let idx = node as usize;
            let next = self.node_next[idx];
            let c = self.node_count[idx] >> 1;
            if c == 0 {
                if prev == OVERFLOW_NIL {
                    self.head_nodes[head_pos] = next;
                } else {
                    self.node_next[prev as usize] = next;
                }
                self.free_node(node);
            } else {
                self.node_count[idx] = c;
                sum += c;
                prev = node;
            }
            node = next;
        }
        if self.head_nodes[head_pos] == OVERFLOW_NIL {
            self.remove_head_pos(head_pos);
        }
        sum
    }

    /// Drop all entries for a replaced context slot and recycle their nodes.
    fn clear_slot(&mut self, slot: usize) {
        let Some(head_pos) = self.lookup_head_pos(slot) else {
            return;
        };
        let mut node = self.head_nodes[head_pos];
        while node != OVERFLOW_NIL {
            let idx = node as usize;
            let next = self.node_next[idx];
            self.free_node(node);
            node = next;
        }
        self.remove_head_pos(head_pos);
    }

    fn live_entries(&self) -> usize {
        self.live_entries
    }

    fn max_count(&self) -> u32 {
        // Freed nodes are zeroed, so scanning the arena is sufficient even
        // when some nodes are waiting on the free list for reuse.
        self.node_count.iter().copied().max().unwrap_or(0)
    }

    /// Logically allocated bytes in the compact dynamic store.  This excludes
    /// Vec capacity rounding but includes the head-index backing arrays and the
    /// node arena (including recycled nodes, which remain available to the
    /// stream rather than being returned to the allocator).
    fn memory_bytes(&self) -> usize {
        self.head_keys.len() * 8
            + self.node_byte.len()
            + self.node_count.len() * 4
            + self.node_next.len() * 4
            + self.free_nodes.len() * 4
    }
}

pub struct SparseCountTable {
    pub slots: usize,
    mask: usize,
    cap: usize,
    count_max: u8,
    key_mask: u64,
    // Packed per-slot rows.  Layout is internal-only and therefore not part of
    // the compressed format: key bytes first, then total/nentry, optional match
    // metadata, and byte/count continuation pairs.  Rows are deliberately
    // unpadded for cache capacity; scalar field accesses use unaligned reads
    // and writes.  `cells` is a u64 arena merely to provide naturally aligned
    // backing storage; all logical addressing is in bytes.
    key_bytes: usize,
    match_metadata: bool,
    cell_stride: usize,
    cell_entries: usize,
    cell_len: usize,
    cells: Vec<u64>,
    // Per-slot continuation entries in insertion order, stored only for slots
    // that actually overflow their inline cap.  Removing the original
    // Vec<Option<Box<_>>> saves eight bytes in every slot.
    overflow: OverflowStore,

    occupied: usize,
    // Once the open-addressed table is completely occupied this side index
    // preserves exact probe/replacement semantics without scanning millions of
    // candidates merely to prove that a key is absent.  It is only an index;
    // all visible table state remains in the open-addressed arrays.
    full_index: Option<FullIndex>,
    // True only when the side index represents a mathematically full primary
    // table.  The order-32 table can otherwise use the same index plus an
    // occupancy bitset as a probe accelerator while preserving the primary
    // open-addressed insertion semantics exactly.
    full_index_complete: bool,
    occupied_bits: Option<Vec<u64>>,
    probe_valid: bool,
    probe_key: u64,
    probe_slot: isize,
    probe_insert: usize,
    probe_replace: bool,
}

impl SparseCountTable {
    pub fn new(slots: usize, cap: usize, match_metadata: bool) -> Self {
        Self::with_key_bits(slots, cap, match_metadata, 64, COUNT_MAX)
    }

    pub fn with_key_bits(
        slots: usize,
        cap: usize,
        match_metadata: bool,
        key_bits: u8,
        count_max: u8,
    ) -> Self {
        assert!(slots >= 16 && slots.is_power_of_two());
        assert!((1..=32).contains(&cap));
        assert!(key_bits <= 64);
        assert!(count_max > 0);
        let key_mask = if key_bits == 64 {
            u64::MAX
        } else {
            (1u64 << key_bits) - 1
        };
        let key_bytes = if key_bits <= 32 { 4usize } else { 8usize };
        // Fixed-field layout within one packed row:
        //   key (key_bytes), total u16, nentry u8,
        //   optional confirmations/next/position, then cap byte/count pairs.
        // The continuation pair order is byte,count for each logical inline
        // entry; insertion order is a logical property and is unchanged.  The
        // stride is deliberately unpadded: sparse tables are large enough that
        // cache capacity matters more than natural field alignment, while one
        // small row still almost always lies in one cache line (occasionally
        // two).  AArch64/x86 handle the resulting unaligned scalar accesses in
        // hardware; layout remains completely internal to the codec.
        let cell_entries = key_bytes + if match_metadata { 9usize } else { 3usize };
        let raw_stride = cell_entries + 2 * cap;
        let cell_stride = raw_stride;
        let cell_len = slots * cell_stride;
        let cells = vec![0u64; cell_len.div_ceil(8)];
        Self {
            slots,
            mask: slots - 1,
            cap,
            count_max,
            key_mask,
            key_bytes,
            match_metadata,
            cell_stride,
            cell_entries,
            cell_len,
            cells,
            overflow: OverflowStore::new(),
            occupied: 0,
            full_index: None,
            full_index_complete: false,
            occupied_bits: None,
            probe_valid: false,
            probe_key: 0,
            probe_slot: -1,
            probe_insert: 0,
            probe_replace: false,
        }
    }

    #[inline]
    fn cell_base(&self, slot: usize) -> usize {
        debug_assert!(slot < self.slots);
        slot * self.cell_stride
    }

    #[inline]
    fn cell_ptr(&self, byte_index: usize) -> *const u8 {
        debug_assert!(byte_index < self.cell_len);
        unsafe { (self.cells.as_ptr() as *const u8).add(byte_index) }
    }

    #[inline]
    fn cell_ptr_mut(&mut self, byte_index: usize) -> *mut u8 {
        debug_assert!(byte_index < self.cell_len);
        unsafe { (self.cells.as_mut_ptr() as *mut u8).add(byte_index) }
    }

    #[inline]
    fn key(&self, slot: usize) -> u64 {
        let base = self.cell_base(slot);
        unsafe {
            let p = self.cell_ptr(base);
            if self.key_bytes == 4 {
                (p as *const u32).read_unaligned() as u64
            } else {
                (p as *const u64).read_unaligned()
            }
        }
    }

    #[inline]
    fn set_key(&mut self, slot: usize, key: u64) {
        let base = self.cell_base(slot);
        unsafe {
            let p = self.cell_ptr_mut(base);
            if self.key_bytes == 4 {
                (p as *mut u32).write_unaligned(key as u32);
            } else {
                (p as *mut u64).write_unaligned(key);
            }
        }
    }

    #[inline]
    fn read_u16_cell(&self, byte_index: usize) -> u16 {
        unsafe {
            let p = self.cell_ptr(byte_index);
            (p as *const u16).read_unaligned()
        }
    }

    #[inline]
    fn write_u16_cell(&mut self, byte_index: usize, value: u16) {
        unsafe {
            let p = self.cell_ptr_mut(byte_index);
            (p as *mut u16).write_unaligned(value);
        }
    }

    #[inline]
    fn read_u32_cell_unaligned(&self, byte_index: usize) -> u32 {
        unsafe { (self.cell_ptr(byte_index) as *const u32).read_unaligned() }
    }

    #[inline]
    fn write_u32_cell_unaligned(&mut self, byte_index: usize, value: u32) {
        unsafe {
            (self.cell_ptr_mut(byte_index) as *mut u32).write_unaligned(value);
        }
    }

    #[inline]
    fn u8_cell(&self, byte_index: usize) -> u8 {
        unsafe { *self.cell_ptr(byte_index) }
    }

    #[inline]
    fn set_u8_cell(&mut self, byte_index: usize, value: u8) {
        unsafe {
            *self.cell_ptr_mut(byte_index) = value;
        }
    }

    #[inline]
    fn total_index(&self, slot: usize) -> usize {
        self.cell_base(slot) + self.key_bytes
    }

    #[inline]
    fn nentry_index(&self, slot: usize) -> usize {
        self.cell_base(slot) + self.key_bytes + 2
    }

    #[inline]
    fn entry_byte_index(&self, slot: usize, index: usize) -> usize {
        debug_assert!(index < self.cap);
        self.cell_base(slot) + self.cell_entries + 2 * index
    }

    #[inline]
    fn write_total(&mut self, slot: usize, value: u16) {
        let idx = self.total_index(slot);
        self.write_u16_cell(idx, value);
    }

    #[inline]
    fn write_nentry(&mut self, slot: usize, value: u8) {
        let idx = self.nentry_index(slot);
        self.set_u8_cell(idx, value);
    }

    /// Logical fixed-array bytes, excluding dynamic overflow and the full-table
    /// side index.  The unpadded packed rows occupy exactly the same logical
    /// fixed bytes as the previous parallel arrays; allocator overhead is not
    /// included.
    pub fn fixed_memory_bytes(&self) -> usize {
        self.cell_len
    }

    pub fn overflow_entry_count(&self) -> usize {
        self.overflow.live_entries()
    }

    pub fn overflow_memory_bytes(&self) -> usize {
        self.overflow.memory_bytes()
    }

    pub fn full_index_memory_bytes(&self) -> usize {
        self.full_index.as_ref().map_or(0, FullIndex::memory_bytes)
    }

    pub fn max_overflow_count(&self) -> u32 {
        self.overflow.max_count()
    }

    /// Table occupancy normally means a nonzero continuation-count total.
    /// Information-mass updates may deliberately create metadata-only exact
    /// match entries whose continuation mass is zero.  Those entries are still
    /// occupied structural state: exact-match position/confirmation metadata is
    /// independent of the sparse continuation histogram.  Tables without match
    /// metadata have no positions array, so this reduces exactly to the legacy
    /// `total != 0` test there.
    #[inline]
    fn cell_occupied(&self, slot: usize) -> bool {
        if self.total(slot) != 0 {
            return true;
        }
        if !self.match_metadata {
            return false;
        }
        let posidx = self.cell_base(slot) + self.key_bytes + 5;
        self.read_u32_cell_unaligned(posidx) != 0
    }

    /// Enable an exact inverse probe index and occupancy bitset from table
    /// construction time.  These structures are accelerators only: every
    /// candidate key is still verified against the primary table and insertion
    /// still uses the first vacant slot in the primary linear-probe order.
    pub fn enable_probe_acceleration(&mut self) {
        if self.full_index.is_none() {
            let mut index = FullIndex::new(self.slots);
            for slot in 0..self.slots {
                if self.cell_occupied(slot) {
                    index.insert(self.key(slot), slot);
                }
            }
            self.full_index = Some(index);
        }
        if self.occupied_bits.is_none() {
            let mut bits = vec![0u64; self.slots.div_ceil(64)];
            for slot in 0..self.slots {
                if self.cell_occupied(slot) {
                    bits[slot >> 6] |= 1u64 << (slot & 63);
                }
            }
            self.occupied_bits = Some(bits);
        }
    }

    #[inline]
    fn mark_occupied(&mut self, slot: usize) {
        if let Some(bits) = &mut self.occupied_bits {
            bits[slot >> 6] |= 1u64 << (slot & 63);
        }
    }

    fn first_vacant_in_range(&self, mut pos: usize, end: usize) -> Option<usize> {
        let bits = self.occupied_bits.as_ref()?;
        while pos < end {
            let word = pos >> 6;
            let shift = pos & 63;
            let chunk_end = end.min((word + 1) << 6);
            let width = chunk_end - pos;
            let lane_mask = if width == 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            let vacant = !bits[word] & (lane_mask << shift);
            if vacant != 0 {
                return Some((word << 6) + vacant.trailing_zeros() as usize);
            }
            pos = chunk_end;
        }
        None
    }

    #[inline]
    fn first_vacant_from(&self, start: usize) -> Option<usize> {
        self.first_vacant_in_range(start, self.slots)
            .or_else(|| self.first_vacant_in_range(0, start))
    }

    /// Return the occupied slot for `key`, or -1.  Insertion information is
    /// cached exactly as in the Python implementation.
    pub fn probe(&mut self, key: u64) -> isize {
        let key = key & self.key_mask;
        if self.probe_valid && key == self.probe_key {
            return self.probe_slot;
        }
        let i0 = (mix64(key) as usize) & self.mask;
        if self.full_index.is_some() && self.full_index_complete {
            // In a mathematically full table the scan can end only at a
            // matching key or, for an absent key, after wrapping all the way
            // around and choosing deterministic replacement at i0.  The
            // compact inverse index returns only verified exact-key slots.
            let index = self.full_index.as_ref().unwrap();
            if let Some(slot) = index.get_with(key, |s| self.key(s)) {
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

        if self.full_index.is_some() && !self.full_index_complete {
            // Accelerated incomplete-table probe.  The inverse index settles
            // key presence at roughly one-half load instead of walking a long
            // primary collision cluster.  For an absent key, the occupancy
            // bitset finds exactly the same first empty primary slot that the
            // scalar scan below would find.
            let index = self.full_index.as_ref().unwrap();
            if let Some(slot) = index.get_with(key, |s| self.key(s)) {
                self.probe_valid = true;
                self.probe_key = key;
                self.probe_slot = slot as isize;
                self.probe_insert = slot;
                self.probe_replace = false;
                return slot as isize;
            }
            if let Some(insert) = self.first_vacant_from(i0) {
                self.probe_valid = true;
                self.probe_key = key;
                self.probe_slot = -1;
                self.probe_insert = insert;
                self.probe_replace = false;
                return -1;
            }
            self.full_index_complete = true;
            self.occupied_bits = None;
            self.probe_valid = true;
            self.probe_key = key;
            self.probe_slot = -1;
            self.probe_insert = i0;
            self.probe_replace = true;
            return -1;
        }

        let mut i = i0;
        loop {
            // i is always masked into the fixed table extent.
            if !self.cell_occupied(i) {
                self.probe_valid = true;
                self.probe_key = key;
                self.probe_slot = -1;
                self.probe_insert = i;
                self.probe_replace = false;
                return -1;
            }
            if self.key(i) == key {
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
            self.full_index_complete = true;
            self.occupied_bits = None;
            return;
        }
        let mut index = FullIndex::new(self.slots);
        for slot in 0..self.slots {
            if self.cell_occupied(slot) {
                let key = self.key(slot);
                index.insert(key, slot);
            }
        }
        self.full_index = Some(index);
        self.full_index_complete = true;
        self.occupied_bits = None;
    }

    /// Return an occupied slot for key, inserting or replacing if needed.
    pub fn slot_for_update(&mut self, key: u64) -> usize {
        let key = key & self.key_mask;
        if !self.probe_valid || self.probe_key != key {
            self.probe(key);
        }
        if self.probe_slot >= 0 {
            return self.probe_slot as usize;
        }

        let slot = self.probe_insert;
        if self.probe_replace {
            self.overflow.clear_slot(slot);
            if self.full_index.is_some() {
                let old_key = self.key(slot);
                // Take the side index while updating it so the key-verification
                // closure can immutably read the disjoint packed row arena.
                // The index is restored before any other table operation.
                let mut index = self.full_index.take().unwrap();
                index.remove_with(old_key, |s| self.key(s));
                index.insert(key, slot);
                self.full_index = Some(index);
            }
        } else {
            self.occupied += 1;
            self.mark_occupied(slot);
            if self.full_index.is_some() {
                let index = self.full_index.as_mut().unwrap();
                index.insert(key, slot);
            }
        }
        self.set_key(slot, key);
        self.write_total(slot, 0);
        self.write_nentry(slot, 0);
        if self.match_metadata {
            let base = self.cell_base(slot);
            self.write_u32_cell_unaligned(base + self.key_bytes + 5, 0);
            self.set_u8_cell(base + self.key_bytes + 3, 0);
            self.set_u8_cell(base + self.key_bytes + 4, 0);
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
        let idx = self.total_index(slot);
        self.read_u16_cell(idx) as u32
    }

    #[inline]
    pub fn nentry(&self, slot: usize) -> usize {
        let idx = self.nentry_index(slot);
        self.u8_cell(idx) as usize
    }

    #[inline]
    pub fn inline_entry(&self, slot: usize, index: usize) -> (u8, u8) {
        let idx = self.entry_byte_index(slot, index);
        (self.u8_cell(idx), self.u8_cell(idx + 1))
    }

    #[inline]
    pub fn for_each_overflow<F: FnMut(u8, u32)>(&self, slot: usize, f: F) {
        self.overflow.for_each(slot, f);
    }

    #[inline]
    pub fn position(&self, slot: usize) -> u64 {
        if !self.match_metadata {
            return 0;
        }
        let idx = self.cell_base(slot) + self.key_bytes + 5;
        self.read_u32_cell_unaligned(idx) as u64
    }

    #[inline]
    pub fn confirmations(&self, slot: usize) -> u8 {
        if !self.match_metadata {
            return 0;
        }
        let idx = self.cell_base(slot) + self.key_bytes + 3;
        self.u8_cell(idx)
    }

    #[inline]
    pub fn next_byte(&self, slot: usize) -> u8 {
        if !self.match_metadata {
            return 0;
        }
        let idx = self.cell_base(slot) + self.key_bytes + 4;
        self.u8_cell(idx)
    }

    #[inline]
    pub fn set_match_metadata(
        &mut self,
        slot: usize,
        position: u64,
        confirmations: u8,
        next_byte: u8,
    ) {
        if self.match_metadata {
            let base = self.cell_base(slot);
            self.write_u32_cell_unaligned(base + self.key_bytes + 5, position as u32);
            self.set_u8_cell(base + self.key_bytes + 3, confirmations);
            self.set_u8_cell(base + self.key_bytes + 4, next_byte);
        }
    }

    pub fn entry_count(&self, slot: usize, byte: u8) -> u32 {
        let m = self.nentry(slot);
        for r in 0..m {
            let idx = self.entry_byte_index(slot, r);
            if self.u8_cell(idx) == byte {
                return self.u8_cell(idx + 1) as u32;
            }
        }
        self.overflow.entry_count(slot, byte)
    }

    /// Halve all counts in one context, dropping zero-count entries while
    /// preserving deterministic inline and overflow insertion order.
    fn rescale(&mut self, slot: usize) {
        let m = self.nentry(slot);
        let mut write = 0usize;
        let mut newtotal = 0u32;
        for r in 0..m {
            let readidx = self.entry_byte_index(slot, r);
            let c = self.u8_cell(readidx + 1) >> 1;
            if c != 0 {
                let writeidx = self.entry_byte_index(slot, write);
                if write != r {
                    let b = self.u8_cell(readidx);
                    self.set_u8_cell(writeidx, b);
                }
                self.set_u8_cell(writeidx + 1, c);
                newtotal += c as u32;
                write += 1;
            }
        }
        self.write_nentry(slot, write as u8);

        newtotal += self.overflow.rescale(slot);

        // A rescale is triggered by a maximum inline count, so newtotal cannot
        // be zero.  u16 wrapping is part of the evolved bounded-counter format.
        self.write_total(slot, newtotal as u16);
    }

    /// Add one observation of `byte` in an already occupied slot.
    pub fn increment(&mut self, slot: usize, byte: u8) {
        let m = self.nentry(slot);
        for r in 0..m {
            let idx = self.entry_byte_index(slot, r);
            if self.u8_cell(idx) == byte {
                if self.u8_cell(idx + 1) == self.count_max {
                    self.rescale(slot);
                    self.increment(slot, byte);
                    return;
                }
                let c = self.u8_cell(idx + 1).wrapping_add(1);
                self.set_u8_cell(idx + 1, c);
                let total = self.total(slot).wrapping_add(1) as u16;
                self.write_total(slot, total);
                return;
            }
        }

        if self.overflow.increment_existing(slot, byte) {
            let total = self.total(slot).wrapping_add(1) as u16;
            self.write_total(slot, total);
            return;
        }

        if m < self.cap {
            let idx = self.entry_byte_index(slot, m);
            self.set_u8_cell(idx, byte);
            self.set_u8_cell(idx + 1, 1);
            self.write_nentry(slot, (m + 1) as u8);
        } else {
            self.overflow.append_new(slot, byte);
        }
        let total = self.total(slot).wrapping_add(1) as u16;
        self.write_total(slot, total);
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

    pub fn prepare(&mut self, key: u64, pos: usize, _history: &[u8], table: &mut SparseCountTable) {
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

        let pred = table.next_byte(slotu) as i32;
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
        self.n = dense.total(ctx);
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
        table.for_each_overflow(slot, |b, c| {
            out[b as usize] += scale * c as f64;
        });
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

/// Power-of-two count-evidence weight used by the zoo's sparse32qs expert.
///
/// Counts are bucketed to the largest power of two not exceeding the count.
/// The underlying table still stores exact saturating counts; only the
/// evidential weight is quantized.  Overflow entries can exceed u8 in the
/// memory-diet table implementation, so the weight is defined for u32.
#[inline]
pub fn pow2_count_weight(count: u32) -> f64 {
    if count == 0 {
        0.0
    } else {
        (1u32 << (31 - count.leading_zeros())) as f64
    }
}

/// Prepared state for the sleeping, power-of-two-quantized order-32 sparse
/// continuation expert (`sparse32qs` in the p5 zoo).
///
/// A first-time context trains its counts but does not participate in the
/// mixture.  In the fixed-point logit mixer this is represented by a zero
/// input, which is exactly neutral and untrained in paq's linear logit dot
/// product.  Once the context exists, the expert uses the same Dirichlet
/// decomposition as the other sparse experts except that both continuation
/// numerators and the normalization total use power-of-two count weights.
pub struct Sparse32QSExpert {
    pub alpha: f64,
    pub valid: bool,
    pub participating: bool,
    pub key: u64,
    pub slot: isize,
    pub n: u32,
    pub qtotal: f64,
    pub base_coeff: f64,
    pub den: f64,
}

impl Sparse32QSExpert {
    pub fn new() -> Self {
        Self {
            alpha: SPARSE_ALPHA,
            valid: false,
            participating: false,
            key: 0,
            slot: -1,
            n: 0,
            qtotal: 0.0,
            base_coeff: 1.0,
            den: 256.0 * SPARSE_ALPHA,
        }
    }

    pub fn prepare(&mut self, key: u64, pos: usize, table: &mut SparseCountTable) {
        self.valid = pos >= 32;
        self.participating = false;
        self.key = key;
        self.slot = -1;
        self.n = 0;
        self.qtotal = 0.0;
        self.base_coeff = 1.0;
        self.den = 256.0 * self.alpha;
        if !self.valid {
            return;
        }
        let slot = table.probe(key);
        if slot < 0 {
            // Sleeping rule: first-time contexts update counts after the byte
            // is revealed but contribute no duplicate smooth-prior mass now.
            return;
        }
        self.slot = slot;
        let slotu = slot as usize;
        self.n = table.total(slotu);
        let mut qtotal = 0.0f64;
        for r in 0..table.nentry(slotu) {
            let (_b, c) = table.inline_entry(slotu, r);
            qtotal += pow2_count_weight(c as u32);
        }
        table.for_each_overflow(slotu, |_b, c| {
            qtotal += pow2_count_weight(c);
        });
        self.qtotal = qtotal;
        let pseudototal = 256.0 * self.alpha;
        self.den = qtotal + pseudototal;
        self.base_coeff = pseudototal / self.den;
        self.participating = true;
    }
}

/// Jelinek-Mercer interpolated backoff expert for orders 1..4.  The order-2 and
/// order-4 tables are shared with other experts and are supplied at use time;
/// order-1 rows and the order-3 table are owned here.
pub struct BackoffNGramExpert {
    count_max: u8,
    max_order: usize,
    pub(crate) count1: Vec<u8>,
    n1: Vec<u32>,
    // Exact nonzero-bin count for each order-1 row.
    d1: Vec<u16>,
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
        Self::with_count_max(sparse_slots, COUNT_MAX)
    }

    pub fn with_count_max(sparse_slots: usize, count_max: u8) -> Self {
        Self::with_options(sparse_slots, 2, count_max)
    }

    pub fn with_options(sparse_slots: usize, sparse_cap: usize, count_max: u8) -> Self {
        Self::with_options_max_order(sparse_slots, sparse_cap, count_max, 4)
    }

    /// Bounded-order variant used by speed-tiered fixeddirect streams.
    ///
    /// Orders above `max_order` are not probed or updated.  Their counts are
    /// exactly zero in the recursive interpolation, so encoder and decoder
    /// still share one deterministic coefficient recurrence while paying no
    /// sparse-table work for the disabled orders.
    pub fn with_options_max_order(
        sparse_slots: usize,
        sparse_cap: usize,
        count_max: u8,
        max_order: usize,
    ) -> Self {
        assert!((2..=4).contains(&max_order));
        Self {
            count_max,
            max_order,
            count1: vec![0u8; 256 * 256],
            n1: vec![0u32; 256],
            d1: vec![0u16; 256],
            table3: SparseCountTable::with_key_bits(sparse_slots, sparse_cap, false, 24, count_max),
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
        let n2 = if pos >= 2 { dense2.total(self.k2) } else { 0 };
        self.slot3 = if pos >= 3 && self.max_order >= 3 {
            self.table3.probe(self.k3)
        } else {
            -1
        };
        self.slot4 = if pos >= 4 && self.max_order >= 4 {
            table4.probe(self.k4)
        } else {
            -1
        };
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
            self.table3.for_each_overflow(slot, |b, cnt| {
                out[b as usize] += c * cnt as f64;
            });
        }

        c = self.mlecoef[4] * weight;
        if c != 0.0 && self.slot4 >= 0 {
            let slot = self.slot4 as usize;
            for r in 0..table4.nentry(slot) {
                let (b, cnt) = table4.inline_entry(slot, r);
                out[b as usize] += c * cnt as f64;
            }
            table4.for_each_overflow(slot, |b, cnt| {
                out[b as usize] += c * cnt as f64;
            });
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

    #[inline]
    pub fn order1_total(&self, context: usize) -> u32 {
        self.n1[context]
    }

    #[inline]
    pub fn order1_distinct(&self, context: usize) -> u32 {
        self.d1[context] as u32
    }

    fn bump_count1(&mut self, context: usize, byte: u8) {
        let base = context << 8;
        let idx = base + byte as usize;
        if self.count1[idx] == self.count_max {
            let mut sum = 0u32;
            let mut nonzero = 0u16;
            for x in &mut self.count1[base..base + 256] {
                *x >>= 1;
                sum += *x as u32;
                if *x != 0 {
                    nonzero += 1;
                }
            }
            self.n1[context] = sum;
            self.d1[context] = nonzero;
        }
        if self.count1[idx] == 0 {
            self.d1[context] += 1;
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
        if pos >= 3 && self.max_order >= 3 {
            let slot = self.table3.slot_for_update(self.k3);
            self.table3.increment(slot, byte);
        }
    }

    /// Confidence-skipping variant: retain the dense order-1 count update but
    /// drop the sparse order-3 open-addressed table update for this byte.
    /// The rule is part of the compressed format and is replayed identically
    /// by encoder and decoder.
    pub fn update_local_skip_sparse(&mut self, byte: u8, pos: usize) {
        if pos >= 1 {
            self.bump_count1(self.k1, byte);
        }
    }

    /// Integer-multiplicity update used by the canonical information-mass
    /// passenger.  Repeating the ordinary increment is deliberate: rescale
    /// boundaries and insertion order are exactly those of the same number of
    /// successive identical observations.
    pub fn update_local_weighted(&mut self, byte: u8, pos: usize, low_mass: u8, sparse_mass: u8) {
        if pos >= 1 {
            for _ in 0..low_mass {
                self.bump_count1(self.k1, byte);
            }
        }
        if pos >= 3 && sparse_mass != 0 && self.max_order >= 3 {
            let slot = self.table3.slot_for_update(self.k3);
            for _ in 0..sparse_mass {
                self.table3.increment(slot, byte);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SparseCountTable;

    #[test]
    fn sparse_count_table_preserves_counts_order_metadata_and_memory_extent() {
        let mut table = SparseCountTable::with_key_bits(16, 2, true, 32, 5);
        assert_eq!(table.fixed_memory_bytes(), 16 * (4 + 9 + 2 * 2));

        let key = 0x1234_5678u64;
        let slot = table.slot_for_update(key);
        assert_eq!(table.probe(key), slot as isize);
        table.set_match_metadata(slot, 1234, 2, 0x41);

        for byte in [3u8, 7, 3, 11, 3, 3, 3] {
            table.increment(slot, byte);
        }
        assert_eq!(table.total(slot), 7);
        assert_eq!(table.nentry(slot), 2);
        assert_eq!(table.inline_entry(slot, 0), (3, 5));
        assert_eq!(table.inline_entry(slot, 1), (7, 1));
        assert_eq!(table.entry_count(slot, 11), 1);
        assert_eq!(table.position(slot), 1234);
        assert_eq!(table.confirmations(slot), 2);
        assert_eq!(table.next_byte(slot), 0x41);

        // The next increment hits count_max=5.  Rescaling halves counts,
        // drops zero-count entries in both inline and overflow order, and then
        // retries the increment exactly as before the layout change.
        table.increment(slot, 3);
        assert_eq!(table.total(slot), 3);
        assert_eq!(table.nentry(slot), 1);
        assert_eq!(table.inline_entry(slot, 0), (3, 3));
        assert_eq!(table.entry_count(slot, 7), 0);
        assert_eq!(table.entry_count(slot, 11), 0);
        assert_eq!(table.position(slot), 1234);
        assert_eq!(table.confirmations(slot), 2);
        assert_eq!(table.next_byte(slot), 0x41);

        table.increment(slot, 7);
        assert_eq!(table.inline_entry(slot, 0), (3, 3));
        assert_eq!(table.inline_entry(slot, 1), (7, 1));
    }

    #[test]
    fn sparse_overflow_lists_preserve_insertion_order_across_rescale_and_reuse() {
        let mut table = SparseCountTable::with_key_bits(16, 1, false, 32, 31);
        let slot = table.slot_for_update(77);
        for byte in [10u8, 20, 30, 10, 20, 40, 10] {
            table.increment(slot, byte);
        }
        let mut entries = Vec::new();
        table.for_each_overflow(slot, |byte, count| entries.push((byte, count)));
        assert_eq!(entries, vec![(20, 2), (30, 1), (40, 1)]);

        // Bring the inline count to the rescale threshold, then cross it.  The
        // count-1 overflow entries drop in order, the count-2 entry survives
        // with count one, and the retry increments the inline entry.
        for _ in 0..28 {
            table.increment(slot, 10);
        }
        table.increment(slot, 10);
        assert_eq!(table.inline_entry(slot, 0), (10, 16));
        entries.clear();
        table.for_each_overflow(slot, |byte, count| entries.push((byte, count)));
        assert_eq!(entries, vec![(20, 1)]);
        assert_eq!(table.entry_count(slot, 30), 0);
        assert_eq!(table.entry_count(slot, 40), 0);

        // Reusing recycled nodes must still append at the logical FIFO tail.
        table.increment(slot, 30);
        entries.clear();
        table.for_each_overflow(slot, |byte, count| entries.push((byte, count)));
        assert_eq!(entries, vec![(20, 1), (30, 1)]);
    }

    #[test]
    fn sparse_count_table_unpadded_extent_matches_logical_parallel_bytes() {
        let plain32 = SparseCountTable::with_key_bits(16, 1, false, 32, 31);
        assert_eq!(plain32.fixed_memory_bytes(), 16 * (4 + 3 + 2));
        let plain64 = SparseCountTable::with_key_bits(16, 2, false, 64, 31);
        assert_eq!(plain64.fixed_memory_bytes(), 16 * (8 + 3 + 4));
        let meta64 = SparseCountTable::with_key_bits(16, 1, true, 64, 31);
        assert_eq!(meta64.fixed_memory_bytes(), 16 * (8 + 9 + 2));
    }
}
