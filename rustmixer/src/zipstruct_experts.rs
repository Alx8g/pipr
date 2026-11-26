//! p149 ZIPSTRUCT zip/jar local-container structural experts.
//!
//! The target is the small causal oracle mass in zip *local* container state:
//! repeated local-header signatures, low-entropy version/flags/method/date
//! bytes, high bytes of compressed/uncompressed sizes, filename lengths,
//! extra-field tags, and cross-entry filename structure.  Compressed payload
//! bytes are not chased as a payload model; the payload hook below is only a
//! bounded post-header phase/early-position discriminator.  Central-directory
//! records are deliberately outside the state machine's active phases.
//!
//! All lane tables are exact-key `BinaryContextTable` bit-node tables in the
//! established sleeping-first-use style.  The vertical filename lane also has
//! one direct byte-valued replication input in the NUMCOL lineage; it is hard
//! zero unless the causal same-position continuation statistics are mature and
//! the current filename prefix still equals the previous entry's filename.
//!
//! Detection is intentionally strict and structural.  An isolated `PK\x03\x04`
//! is only a candidate.  The parser must reconstruct a plausible little-endian
//! local header, skip exactly its compressed payload, and then validate a
//! second local signature at the exact expected byte boundary before `awake`
//! latches.  Before that latch every mixer input is exactly zero.  Once awake,
//! invalid/central/scanning phases also contribute exact zero.

use crate::text_experts::BinaryContextTable;

pub const ZIPSTRUCT_OFF: u8 = 0;
pub const ZIPSTRUCT_FIXED: u8 = 1;
pub const ZIPSTRUCT_NAME_HORIZ: u8 = 2;
pub const ZIPSTRUCT_NAME_VERT: u8 = 4;
pub const ZIPSTRUCT_EXTRA_PAYLOAD: u8 = 8;
pub const ZIPSTRUCT_ALL: u8 =
    ZIPSTRUCT_FIXED | ZIPSTRUCT_NAME_HORIZ | ZIPSTRUCT_NAME_VERT | ZIPSTRUCT_EXTRA_PAYLOAD;

const LOCAL_SIG: [u8; 4] = [0x50, 0x4b, 0x03, 0x04];
const MAX_NAME: usize = 96;
const VERT_MIN_TOTAL: u32 = 8;

#[inline]
fn bit_of(byte: u8, bitpos: usize) -> u8 {
    debug_assert!(bitpos < 8);
    (byte >> (7 - bitpos)) & 1
}

#[inline]
fn prefix_matches(prediction: u8, bitpos: usize, partial: u8) -> bool {
    debug_assert!(bitpos < 8);
    bitpos == 0 || partial == (prediction >> (8 - bitpos))
}

#[inline]
fn pos_class(pos: usize) -> u64 {
    if pos < 16 {
        pos as u64
    } else if pos < 24 {
        16
    } else if pos < 32 {
        17
    } else if pos < 48 {
        18
    } else {
        19
    }
}

#[inline]
fn remaining_class(remaining: usize) -> u64 {
    if remaining <= 8 {
        remaining as u64
    } else if remaining <= 16 {
        9
    } else if remaining <= 32 {
        10
    } else {
        11
    }
}

#[inline]
fn fixed_key(ns: u64, off: usize) -> u64 {
    (ns << 56) | (off as u64)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ZipPhase {
    Scanning,
    Fixed,
    Name,
    Extra,
    Payload,
    ExpectSig,
}

/// Causal zip-local-container parser and sleeping expert family.  The parser
/// consumes bytes only after they are completely revealed; `prepare` therefore
/// exposes state derived exclusively from positions `< pos`.
pub struct ZipStructExperts {
    phase: ZipPhase,
    mask: u8,
    awake: bool,
    wake_pos: usize,
    chain_len: u32,
    entries_seen: u64,
    sig_shift: u32,
    sig_bytes: u8,
    expect_index: usize,
    last_byte: u8,

    field_pos: usize,
    version: u16,
    flags: u16,
    method: u16,
    compressed_size: u32,
    uncompressed_size: u32,
    name_len: usize,
    extra_len: usize,
    name_pos: usize,
    extra_pos: usize,
    payload_pos: usize,
    payload_remaining: u32,

    current_name: [u8; MAX_NAME],
    current_name_len: usize,
    prev_name: [u8; MAX_NAME],
    prev_name_len: usize,
    have_prev_name: bool,
    current_vertical_prefix: bool,
    vert_total: [u32; MAX_NAME],
    vert_hits: [u32; MAX_NAME],

    vertical_active: bool,
    vertical_prediction: u8,
    vertical_hits: u32,
    vertical_total: u32,

    sig_table: BinaryContextTable,
    meta_table: BinaryContextTable,
    size_table: BinaryContextTable,
    len_table: BinaryContextTable,
    name_table: BinaryContextTable,
    vert_table: BinaryContextTable,
    extra_table: BinaryContextTable,

    stat_bytes: u64,
    stat_awake_bytes: u64,
    stat_fixed_bytes: u64,
    stat_name_bytes: u64,
    stat_extra_bytes: u64,
    stat_payload_bytes: u64,
    stat_vertical_active: u64,
    stat_vertical_exact: u64,
}

impl ZipStructExperts {
    pub fn new(mask: u8) -> Self {
        assert_eq!(mask & !ZIPSTRUCT_ALL, 0);
        Self {
            phase: ZipPhase::Scanning,
            mask,
            awake: false,
            wake_pos: 0,
            chain_len: 0,
            entries_seen: 0,
            sig_shift: 0,
            sig_bytes: 0,
            expect_index: 0,
            last_byte: 0,
            field_pos: 0,
            version: 0,
            flags: 0,
            method: 0,
            compressed_size: 0,
            uncompressed_size: 0,
            name_len: 0,
            extra_len: 0,
            name_pos: 0,
            extra_pos: 0,
            payload_pos: 0,
            payload_remaining: 0,
            current_name: [0; MAX_NAME],
            current_name_len: 0,
            prev_name: [0; MAX_NAME],
            prev_name_len: 0,
            have_prev_name: false,
            current_vertical_prefix: false,
            vert_total: [0; MAX_NAME],
            vert_hits: [0; MAX_NAME],
            vertical_active: false,
            vertical_prediction: 0,
            vertical_hits: 0,
            vertical_total: 0,
            // Low-cardinality exact-key tables.  Name contexts are wider and
            // receive larger associative tables; fixed container bytes are
            // compact exact-position contexts.
            sig_table: BinaryContextTable::new(1 << 13, 2),
            meta_table: BinaryContextTable::new(1 << 13, 2),
            size_table: BinaryContextTable::new(1 << 13, 2),
            len_table: BinaryContextTable::new(1 << 13, 2),
            name_table: BinaryContextTable::new(1 << 14, 2),
            vert_table: BinaryContextTable::new(1 << 14, 2),
            extra_table: BinaryContextTable::new(1 << 13, 2),
            stat_bytes: 0,
            stat_awake_bytes: 0,
            stat_fixed_bytes: 0,
            stat_name_bytes: 0,
            stat_extra_bytes: 0,
            stat_payload_bytes: 0,
            stat_vertical_active: 0,
            stat_vertical_exact: 0,
        }
    }

    fn reset_entry_fields(&mut self) {
        self.field_pos = 4;
        self.version = 0;
        self.flags = 0;
        self.method = 0;
        self.compressed_size = 0;
        self.uncompressed_size = 0;
        self.name_len = 0;
        self.extra_len = 0;
        self.name_pos = 0;
        self.extra_pos = 0;
        self.payload_pos = 0;
        self.payload_remaining = 0;
        self.current_name_len = 0;
        self.current_vertical_prefix = self.have_prev_name;
        self.vertical_active = false;
    }

    fn start_entry(&mut self, chained: bool) {
        if chained {
            self.chain_len = self.chain_len.saturating_add(1);
        } else {
            self.chain_len = 1;
        }
        self.entries_seen = self.entries_seen.saturating_add(1);
        self.reset_entry_fields();
        self.phase = ZipPhase::Fixed;
        if !self.awake && self.chain_len >= 2 {
            // The exact chained second signature is the density latch.  Its
            // first four bytes remain unmodelled because causality does not
            // know they are a chained signature until they have arrived.
            self.awake = true;
            // Filled by update_byte at the signature-completion position.
            self.wake_pos = 0;
        }
    }

    fn plausible_header(&self) -> bool {
        // Strictness is intentional.  General zip files can use data
        // descriptors, large extras, or empty names, but admitting those forms
        // would materially weaken the density detector on arbitrary binary
        // input.  The mozilla jar/zip target uses methods 0/8, nonzero short
        // names, small extras, and no descriptor flag.
        (10..=63).contains(&self.version)
            && self.flags & 0x0008 == 0
            && matches!(self.method, 0 | 8)
            && self.name_len > 0
            && self.name_len <= 255
            && self.extra_len <= 256
            && self.compressed_size < (1 << 31)
            && self.uncompressed_size < (1 << 31)
    }

    fn finish_name(&mut self) {
        // Conditional same-position continuation statistics: position k is
        // trained only while every preceding filename byte also matched the
        // previous entry.  This is exactly the vertical reliability needed for
        // the next byte, not the much weaker unconditional equality rate.
        if self.have_prev_name {
            let n = self.current_name_len.min(self.prev_name_len).min(MAX_NAME);
            let mut prefix = true;
            for i in 0..n {
                if prefix {
                    self.vert_total[i] = self.vert_total[i].saturating_add(1);
                    if self.current_name[i] == self.prev_name[i] {
                        self.vert_hits[i] = self.vert_hits[i].saturating_add(1);
                    } else {
                        prefix = false;
                    }
                }
            }
        }
        self.prev_name = self.current_name;
        self.prev_name_len = self.current_name_len.min(MAX_NAME);
        self.have_prev_name = true;
    }

    /// Byte-boundary preparation.  No state that depends on the byte at `pos`
    /// is visible here; parser transitions caused by that byte happen only in
    /// `update_byte` after all eight bits have been coded.
    pub fn prepare(&mut self, _pos: usize) {
        self.vertical_active = false;
        if !self.awake {
            return;
        }
        self.stat_awake_bytes += 1;
        match self.phase {
            ZipPhase::Fixed | ZipPhase::ExpectSig => self.stat_fixed_bytes += 1,
            ZipPhase::Name => {
                self.stat_name_bytes += 1;
                if self.current_vertical_prefix && self.name_pos < self.prev_name_len {
                    let i = self.name_pos.min(MAX_NAME - 1);
                    let total = self.vert_total[i];
                    let hits = self.vert_hits[i];
                    if total >= VERT_MIN_TOTAL && hits * 5 >= total * 3 {
                        self.vertical_active = true;
                        self.vertical_prediction = self.prev_name[i];
                        self.vertical_hits = hits;
                        self.vertical_total = total;
                        self.stat_vertical_active += 1;
                    }
                }
            }
            ZipPhase::Extra => self.stat_extra_bytes += 1,
            ZipPhase::Payload => self.stat_payload_bytes += 1,
            ZipPhase::Scanning => {}
        }
    }

    #[inline]
    fn fixed_offset(&self) -> Option<usize> {
        if !self.awake {
            return None;
        }
        match self.phase {
            ZipPhase::ExpectSig => Some(self.expect_index),
            ZipPhase::Fixed => Some(self.field_pos),
            _ => None,
        }
    }

    #[inline]
    fn fixed_input(
        table: &mut BinaryContextTable,
        active: bool,
        ns: u64,
        off: usize,
        bitctx: u8,
    ) -> Option<u16> {
        if !active {
            table.mark_inactive();
            return None;
        }
        table.prepare(fixed_key(ns, off), true, bitctx);
        table.prediction_q12()
    }

    /// Local signature field lane, active only for causal expected/observed
    /// local-header offsets 0..3.
    pub fn sig_input(&mut self, bitctx: u8) -> Option<u16> {
        let active = self.mask & ZIPSTRUCT_FIXED != 0 && self.fixed_offset().is_some_and(|o| o < 4);
        let off = self.fixed_offset().unwrap_or(0);
        Self::fixed_input(&mut self.sig_table, active, 1, off, bitctx)
    }

    /// Version/flags/method/time-date lane.  The noisy low time byte 10 and
    /// the CRC bytes 14..17 are deliberately inactive: their oracle mass is at
    /// the entropy floor or oracle-negative.
    pub fn meta_input(&mut self, bitctx: u8) -> Option<u16> {
        let active = self.mask & ZIPSTRUCT_FIXED != 0
            && self
                .fixed_offset()
                .is_some_and(|o| (4..=9).contains(&o) || (11..=13).contains(&o));
        let off = self.fixed_offset().unwrap_or(0);
        Self::fixed_input(&mut self.meta_table, active, 2, off, bitctx)
    }

    /// Size high/significant byte lane.  Low compressed/uncompressed size
    /// bytes 18/22 are entropy-floor and deliberately inactive.
    pub fn size_input(&mut self, bitctx: u8) -> Option<u16> {
        let active = self.mask & ZIPSTRUCT_FIXED != 0
            && self
                .fixed_offset()
                .is_some_and(|o| (19..=21).contains(&o) || (23..=25).contains(&o));
        let off = self.fixed_offset().unwrap_or(0);
        Self::fixed_input(&mut self.size_table, active, 3, off, bitctx)
    }

    /// Filename/extra-field length lane, exact local-header positions 26..29.
    pub fn len_input(&mut self, bitctx: u8) -> Option<u16> {
        let active = self.mask & ZIPSTRUCT_FIXED != 0
            && self.fixed_offset().is_some_and(|o| (26..=29).contains(&o));
        let off = self.fixed_offset().unwrap_or(0);
        Self::fixed_input(&mut self.len_table, active, 4, off, bitctx)
    }

    /// Filename horizontal/lexical exact-key lane.  The key is byte-boundary
    /// causal: name position class, exact already coded previous byte, and a
    /// bounded distance-to-end class made available by the already decoded
    /// local-header name-length field.  The end class is important because
    /// extensions are suffix-aligned rather than start-aligned.
    pub fn name_input(&mut self, bitctx: u8) -> Option<u16> {
        let active =
            self.mask & ZIPSTRUCT_NAME_HORIZ != 0 && self.awake && self.phase == ZipPhase::Name;
        if !active {
            self.name_table.mark_inactive();
            return None;
        }
        let rem = self.name_len.saturating_sub(self.name_pos);
        let key = (5u64 << 56)
            | (pos_class(self.name_pos) << 44)
            | (remaining_class(rem) << 36)
            | ((self.last_byte as u64) << 8);
        self.name_table.prepare(key, true, bitctx);
        self.name_table.prediction_q12()
    }

    /// Exact-key vertical filename-continuation lane.  Key fields are the
    /// conditional same-position maturity/hit-rate class, vertical prediction
    /// bit, and whether the current byte prefix still agrees with that byte.
    pub fn vert_input(&mut self, bitpos: usize, partial: u8, bitctx: u8) -> Option<u16> {
        let active = self.mask & ZIPSTRUCT_NAME_VERT != 0
            && self.vertical_active
            && self.current_vertical_prefix;
        if !active {
            self.vert_table.mark_inactive();
            return None;
        }
        let total = self.vertical_total.max(1);
        let rate8 = ((self.vertical_hits.saturating_mul(8)) / total).min(8) as u64;
        let mature = (self.vertical_total >= VERT_MIN_TOTAL) as u64;
        let vb = bit_of(self.vertical_prediction, bitpos) as u64;
        let pm = prefix_matches(self.vertical_prediction, bitpos, partial) as u64;
        let rem = self.name_len.saturating_sub(self.name_pos);
        let key = (6u64 << 56)
            | (pos_class(self.name_pos) << 48)
            | (remaining_class(rem) << 44)
            | (mature << 40)
            | (rate8 << 32)
            | (vb << 8)
            | pm;
        self.vert_table.prepare(key, true, bitctx);
        self.vert_table.prediction_q12()
    }

    /// Direct byte-valued vertical replication evidence.  Unlike the exact-key
    /// bit table this generalizes immediately across byte values.  Confidence
    /// is shaped by the excess of causal conditional hits over the 1/2 boundary
    /// and is exactly zero after either a prior-name prefix contradiction or a
    /// current-byte partial-prefix contradiction.
    pub fn vert_direct_input(&self, bitpos: usize, partial: u8, stretch: &[i16; 4096]) -> i16 {
        if self.mask & ZIPSTRUCT_NAME_VERT == 0
            || !self.vertical_active
            || !self.current_vertical_prefix
            || !prefix_matches(self.vertical_prediction, bitpos, partial)
        {
            return 0;
        }
        let total = self.vertical_total as u64;
        let hits = self.vertical_hits as u64;
        if total < VERT_MIN_TOTAL as u64 || hits * 2 <= total {
            return 0;
        }
        let excess = hits.saturating_mul(2).saturating_sub(total);
        let lift = ((2047u64 * excess) / (total + 8)).min(2047);
        if lift == 0 {
            return 0;
        }
        let q = (2048 + lift).min(4095) as usize;
        let mag = stretch[q] as i32;
        if mag == 0 {
            0
        } else if bit_of(self.vertical_prediction, bitpos) == 1 {
            mag as i16
        } else {
            (-mag) as i16
        }
    }

    /// Extra-field and bounded post-header payload phase lane.  Extra keys use
    /// exact positions 0..20 in the mozilla `UT`/`ux` block shape.  Payload
    /// keys are intentionally restricted to the first eight bytes after the
    /// header and include the already decoded method; this is a phase/early
    /// discriminator rather than an attempt to model the entropy-floor bulk.
    pub fn extra_payload_input(&mut self, bitctx: u8) -> Option<u16> {
        if self.mask & ZIPSTRUCT_EXTRA_PAYLOAD == 0 || !self.awake {
            self.extra_table.mark_inactive();
            return None;
        }
        let (phase, off) = match self.phase {
            ZipPhase::Extra => (1u64, self.extra_pos as u64),
            ZipPhase::Payload if self.payload_pos < 8 => (
                2u64,
                self.payload_pos as u64 | ((self.method as u64 & 0xff) << 8),
            ),
            _ => {
                self.extra_table.mark_inactive();
                return None;
            }
        };
        let key = (7u64 << 56) | (phase << 48) | off;
        self.extra_table.prepare(key, true, bitctx);
        self.extra_table.prediction_q12()
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        self.sig_table.update(bit);
        self.meta_table.update(bit);
        self.size_table.update(bit);
        self.len_table.update(bit);
        self.name_table.update(bit);
        self.vert_table.update(bit);
        self.extra_table.update(bit);
    }

    fn scanning_update(&mut self) {
        if self.sig_bytes >= 4 && self.sig_shift == u32::from_be_bytes(LOCAL_SIG) {
            self.start_entry(false);
        }
    }

    fn invalidate_to_scanning(&mut self) {
        self.phase = ZipPhase::Scanning;
        self.chain_len = 0;
        // Retain sig_shift/sig_bytes: overlapping bytes already consumed are
        // still legitimate causal scanning context.
    }

    fn finish_entry(&mut self) {
        self.phase = ZipPhase::ExpectSig;
        self.expect_index = 0;
    }

    fn consume_fixed(&mut self, byte: u8) {
        let pos = self.field_pos;
        let b = byte as u32;
        match pos {
            4 => self.version = (self.version & 0xff00) | byte as u16,
            5 => self.version = (self.version & 0x00ff) | ((byte as u16) << 8),
            6 => self.flags = (self.flags & 0xff00) | byte as u16,
            7 => self.flags = (self.flags & 0x00ff) | ((byte as u16) << 8),
            8 => self.method = (self.method & 0xff00) | byte as u16,
            9 => self.method = (self.method & 0x00ff) | ((byte as u16) << 8),
            18..=21 => {
                self.compressed_size |= b << ((pos - 18) * 8);
            }
            22..=25 => {
                self.uncompressed_size |= b << ((pos - 22) * 8);
            }
            26 => self.name_len = (self.name_len & 0xff00) | byte as usize,
            27 => self.name_len = (self.name_len & 0x00ff) | ((byte as usize) << 8),
            28 => self.extra_len = (self.extra_len & 0xff00) | byte as usize,
            29 => self.extra_len = (self.extra_len & 0x00ff) | ((byte as usize) << 8),
            _ => {}
        }
        if pos < 29 {
            self.field_pos = pos + 1;
            return;
        }
        if !self.plausible_header() {
            self.invalidate_to_scanning();
        } else if self.name_len > 0 {
            self.phase = ZipPhase::Name;
            self.name_pos = 0;
            self.current_name_len = 0;
        } else if self.extra_len > 0 {
            self.phase = ZipPhase::Extra;
            self.extra_pos = 0;
        } else {
            self.phase = ZipPhase::Payload;
            self.payload_pos = 0;
            self.payload_remaining = self.compressed_size;
            if self.payload_remaining == 0 {
                self.finish_entry();
            }
        }
    }

    /// Reveal one complete byte at absolute position `pos`.  This first uses
    /// the prepare-time vertical state for post-reveal diagnostics, then
    /// advances exactly the same causal state machine on encoder and decoder.
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        if self.vertical_active && byte == self.vertical_prediction {
            self.stat_vertical_exact += 1;
        }

        self.sig_shift = (self.sig_shift << 8) | byte as u32;
        self.sig_bytes = self.sig_bytes.saturating_add(1);

        match self.phase {
            ZipPhase::Scanning => self.scanning_update(),
            ZipPhase::Fixed => self.consume_fixed(byte),
            ZipPhase::Name => {
                if self.name_pos < MAX_NAME {
                    self.current_name[self.name_pos] = byte;
                }
                if self.current_vertical_prefix && self.name_pos < self.prev_name_len {
                    let i = self.name_pos.min(MAX_NAME - 1);
                    if byte != self.prev_name[i] {
                        self.current_vertical_prefix = false;
                    }
                }
                self.name_pos += 1;
                self.current_name_len = self.current_name_len.saturating_add(1);
                if self.name_pos >= self.name_len {
                    self.finish_name();
                    if self.extra_len > 0 {
                        self.phase = ZipPhase::Extra;
                        self.extra_pos = 0;
                    } else {
                        self.phase = ZipPhase::Payload;
                        self.payload_pos = 0;
                        self.payload_remaining = self.compressed_size;
                        if self.payload_remaining == 0 {
                            self.finish_entry();
                        }
                    }
                }
            }
            ZipPhase::Extra => {
                self.extra_pos += 1;
                if self.extra_pos >= self.extra_len {
                    self.phase = ZipPhase::Payload;
                    self.payload_pos = 0;
                    self.payload_remaining = self.compressed_size;
                    if self.payload_remaining == 0 {
                        self.finish_entry();
                    }
                }
            }
            ZipPhase::Payload => {
                self.payload_pos += 1;
                if self.payload_remaining > 0 {
                    self.payload_remaining -= 1;
                }
                if self.payload_remaining == 0 {
                    self.finish_entry();
                }
            }
            ZipPhase::ExpectSig => {
                let idx = self.expect_index;
                if byte != LOCAL_SIG[idx] {
                    self.invalidate_to_scanning();
                    // The just-consumed bytes may themselves contain or end a
                    // different local signature; scanning keeps the rolling window.
                    self.scanning_update();
                } else {
                    self.expect_index += 1;
                    if self.expect_index == 4 {
                        let was_awake = self.awake;
                        self.start_entry(true);
                        if !was_awake && self.awake {
                            self.wake_pos = pos;
                        }
                    }
                }
            }
        }

        self.last_byte = byte;
        self.stat_bytes += 1;
    }

    pub fn awake(&self) -> bool {
        self.awake
    }

    pub fn memory_bytes(&self) -> usize {
        self.sig_table.memory_bytes()
            + self.meta_table.memory_bytes()
            + self.size_table.memory_bytes()
            + self.len_table.memory_bytes()
            + self.name_table.memory_bytes()
            + self.vert_table.memory_bytes()
            + self.extra_table.memory_bytes()
            + 2 * MAX_NAME
            + 2 * MAX_NAME * 4
    }

    pub fn report(&self) -> String {
        format!(
            "zipstructmem={}B awake={} wakepos={} chain={} entries={} bytes={} active={} fixed={} name={} extra={} payload={} vert={} vexact={} mask=0x{:02x}",
            self.memory_bytes(),
            self.awake,
            self.wake_pos,
            self.chain_len,
            self.entries_seen,
            self.stat_bytes,
            self.stat_awake_bytes,
            self.stat_fixed_bytes,
            self.stat_name_bytes,
            self.stat_extra_bytes,
            self.stat_payload_bytes,
            self.stat_vertical_active,
            self.stat_vertical_exact,
            self.mask,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le16(out: &mut Vec<u8>, x: u16) {
        out.extend_from_slice(&x.to_le_bytes());
    }
    fn le32(out: &mut Vec<u8>, x: u32) {
        out.extend_from_slice(&x.to_le_bytes());
    }

    fn entry(name: &[u8], payload: &[u8], method: u16) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&LOCAL_SIG);
        le16(&mut out, 20);
        le16(&mut out, 0);
        le16(&mut out, method);
        le16(&mut out, 0x1234);
        le16(&mut out, 0x2c89);
        le32(&mut out, 0x11223344);
        le32(&mut out, payload.len() as u32);
        le32(&mut out, payload.len() as u32);
        le16(&mut out, name.len() as u16);
        le16(&mut out, 0);
        out.extend_from_slice(name);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn detector_wakes_only_after_exact_chained_second_header() {
        let mut data = Vec::new();
        data.extend_from_slice(&entry(b"locale/en-US/a.properties", b"abcde", 8));
        let first_len = data.len();
        data.extend_from_slice(&entry(b"locale/en-US/ab.properties", b"fghijkl", 8));
        let second_sig_start = first_len;
        let mut x = ZipStructExperts::new(ZIPSTRUCT_ALL);
        let mut wake_seen = None;
        for (pos, &b) in data.iter().enumerate() {
            x.prepare(pos);
            for bitpos in 0..8 {
                let bit = bit_of(b, bitpos);
                x.update_bit(bit);
            }
            x.update_byte(b, pos);
            if x.awake() && wake_seen.is_none() {
                wake_seen = Some(pos);
            }
        }
        assert_eq!(wake_seen, Some(second_sig_start + 3));
        assert!(x.awake());
    }

    #[test]
    fn isolated_or_random_signatures_do_not_wake() {
        let mut x = ZipStructExperts::new(ZIPSTRUCT_ALL);
        let mut data = Vec::new();
        data.extend_from_slice(&LOCAL_SIG);
        data.extend_from_slice(&[0; 128]);
        let mut v = 3u8;
        for _ in 0..8192 {
            v = v.wrapping_mul(157).wrapping_add(31);
            data.push(v);
        }
        for (pos, &b) in data.iter().enumerate() {
            x.prepare(pos);
            x.update_byte(b, pos);
        }
        assert!(!x.awake());
    }

    #[test]
    fn msb_prefix_helpers_match_codec_tree() {
        let b = 0b1011_0101;
        assert_eq!(bit_of(b, 0), 1);
        assert_eq!(bit_of(b, 3), 1);
        assert_eq!(bit_of(b, 7), 1);
        assert!(prefix_matches(b, 0, 0));
        assert!(prefix_matches(b, 4, 0b1011));
        assert!(!prefix_matches(b, 4, 0b1010));
    }
}
