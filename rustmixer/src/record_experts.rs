//! p56 binary-structure experts: reduced ports of paq8px v217's RecordModel
//! and SparseMatchModel mechanisms into pipr's sleeping-expert bit-tree
//! architecture.  These are mechanism reimplementations, not source ports;
//! every family is documented with its paq8px origin in RECORD_RESULTS.md.
//!
//! # Record model lineage (paq8px v217 `model/RecordModel.cpp`)
//!
//! paq8px detects fixed-length record structure online: for each byte value
//! it keeps the last four occurrence positions, and when the spacing between
//! consecutive occurrences repeats identically three times (four positions;
//! twice for spacing above 32) the spacing becomes a candidate record length.
//! Two candidate lengths carry confirmation counters; a candidate whose
//! counter exceeds `max(0, 12 - ilog2(len))` is promoted to the active record
//! length, with a small-multiple rejection heuristic for immediate doubling
//! of large established lengths.  pipr's reduced port keeps the detector
//! almost exactly, with these documented reductions:
//!
//! * candidate spacings are restricted to 4..=1024 (mission range; pipr's
//!   align4/align16 experts already cover periods 4/16, and bounding the
//!   range bounds the column quantization);
//! * the initial active record length is 0 (sleeping) rather than paq's 2:
//!   pipr's experts contribute exactly zero mixer input until a period is
//!   confirmed, instead of spending cold-start budget on a default period;
//! * the padding-run transition model, the image-24bpp special case, the
//!   word-position contexts, and the linear-extrapolation stationary maps
//!   are all out of scope for this reduced round.
//!
//! The two implemented context families are columnar bit-history experts in
//! the mission-specified form:
//!
//! * RECORD_COL: keyed by `(col = pos % R quantized, byte-at-R-back high
//!   bits)`.  Column quantization is paq's `mxCtx` rule: exact column when
//!   R <= 128, otherwise `min(0x7F, col / (R / 128))`.  The vertical byte N
//!   contributes its top five bits.
//! * RECORD_VERT: keyed by `(R-class, vertical byte pairs)` — a hash of the
//!   active record length with the two vertical neighbours N = byte(pos-R)
//!   and NN = byte(pos-2R), exactly the family of paq's `cp` context
//!   `hash(rLength[0] | N << 10 | NN << 18)`.
//!
//! Both are per-bit binary-count experts over the paq-style sentinel bit
//! context (bit position plus revealed prefix), reusing pipr's bounded
//! BinaryContextTable, sleeping exactly when their bit-context has no
//! evidence.
//!
//! # Sparse match lineage (paq8px v217 `model/SparseMatchModel.cpp`)
//!
//! paq8px keeps approximate-match hashes: the last minLen bytes masked
//! per-configuration (0xDF case-insensitive, 0x0F low-nibble among others)
//! index a hash->position table.  A hit is verified byte-by-byte under the
//! mask, the match is then followed forward byte by byte, and while the
//! masked comparison holds the expected source byte's bits are fed to the
//! mixer with length-scaled confidence.  pipr's lite port implements the two
//! mission configurations `{offset 0, stride 1, deletions 0, minLen 5,
//! mask 0xDF}` and `{0, 1, 0, 5, 0x0F}` as two independent experts rather
//! than paq's single MTF-arbitrated model: in pipr's mixture architecture
//! each mask family is a separate logistic input so the mixer learns their
//! reliabilities independently (documented deviation).  The per-bit input is
//! the sum of paq's three additive confidence terms — direct logit-domain
//! evidence `sign * ((min(len-1,64)<<4) + ((1<<min(len-2,3))*min(len-1,8)<<4)
//! + 512)` — which the single-input mixer weight rescales freely.
//!
//! paq's masked-bit kill rule is replicated exactly, including its edge
//! semantics: a mismatching bit position is only tested while it is part of
//! the revealed prefix of later bits in the same byte, so the final bit of a
//! byte never kills the match (paq checks the prefix before each bit of the
//! same byte; bit 7 is never in any prefix).  Bits outside the mask never
//! kill.
//!
//! Everything here is deterministic integer arithmetic replayed in the same
//! order by encoder and decoder.  Tables are bounded; positions are u32 with
//! the same <4 GiB stream-position caveat as pipr's other match substrates.

use crate::diet_experts::mix64;
use crate::history::ByteHistoryStorage;
use crate::text_experts::BinaryContextTable;

#[inline]
fn ilog2(x: u32) -> u32 {
    debug_assert!(x != 0);
    31 - x.leading_zeros()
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
// Online fixed-record-length detector (paq8px RecordModel lineage, reduced)
// ---------------------------------------------------------------------------

/// Maximum byte lookback the detector/contexts ever need: the small-period
/// verification reads `6 * r` back for r up to 1024.
const RECORD_RING: usize = 8192;
const RECORD_MIN: u32 = 4;
const RECORD_MAX: u32 = 1024;

pub struct RecordDetector {
    /// Last four occurrence positions per byte value, most recent first,
    /// packed as [byte * 4 + age].  Zero-initialized exactly like paq's
    /// arrays; position zero is a real position, so the initial zeros act as
    /// a harmless phantom occurrence at the stream start (paq has the same
    /// property).
    cpos: Vec<u32>,
    /// rlength[0] is the active record length (0 = none, experts sleep);
    /// rlength[1..3] are the two candidates with counters rcount[0..2].
    rlength: [u32; 3],
    rcount: [u32; 2],
    ring: Vec<u8>,
    pub stat_promotions: u32,
}

impl RecordDetector {
    pub fn new() -> Self {
        Self {
            cpos: vec![0; 256 * 4],
            rlength: [0, 0, 0],
            rcount: [0, 0],
            ring: vec![0; RECORD_RING],
            stat_promotions: 0,
        }
    }

    /// Byte `back` positions before absolute position `pos`, or zero when
    /// outside the causal/bounded window.  Callers only ever ask about
    /// positions before `pos`, which the ring still holds because the maximum
    /// lookback (6144) is below the ring size.
    #[inline]
    pub fn byte_at(&self, pos: usize, back: usize) -> u8 {
        if back == 0 || back > pos || back >= RECORD_RING {
            0
        } else {
            self.ring[(pos - back) & (RECORD_RING - 1)]
        }
    }

    #[inline]
    pub fn active_length(&self) -> u32 {
        self.rlength[0]
    }

    /// Bounded table sizes used by downstream numeric-model memory accounting.
    #[inline]
    pub fn cpos_len(&self) -> usize {
        self.cpos.len()
    }

    #[inline]
    pub fn ring_len(&self) -> usize {
        self.ring.len()
    }

    /// Reveal byte `v` at exact stream position `p`.  Runs the spacing
    /// detection for this occurrence, then records the occurrence and the
    /// byte.  Encoder and decoder replay exactly this ordering.
    pub fn update_byte(&mut self, v: u8, p: usize) {
        let c = v as usize;
        let base = c * 4;
        let p1 = self.cpos[base];
        let p2 = self.cpos[base + 1];
        let p3 = self.cpos[base + 2];
        let p4 = self.cpos[base + 3];
        let pu = p as u32;
        let r = pu.wrapping_sub(p1);
        if (RECORD_MIN..=RECORD_MAX).contains(&r)
            && r == p1.wrapping_sub(p2)
            && r == p2.wrapping_sub(p3)
            && (r > 32 || r == p3.wrapping_sub(p4))
            && (r > 10
                || (self.byte_at(p, 5 * r as usize) == v && self.byte_at(p, 6 * r as usize) == v))
        {
            // Identical spacing repeated: candidate confirmation, paq's exact
            // two-candidate replacement rule.
            if r == self.rlength[1] {
                self.rcount[0] = self.rcount[0].wrapping_add(1);
            } else if r == self.rlength[2] {
                self.rcount[1] = self.rcount[1].wrapping_add(1);
            } else if self.rcount[0] > self.rcount[1] {
                self.rlength[2] = r;
                self.rcount[1] = 1;
            } else {
                self.rlength[1] = r;
                self.rcount[0] = 1;
            }
        }

        // Candidate promotion, paq's exact threshold and doubling rejection.
        for i in 0..2 {
            let cand = self.rlength[i + 1];
            if cand == 0 {
                continue;
            }
            let thresh = (12i32 - ilog2(cand) as i32).max(0);
            if (self.rcount[i] as i32) > thresh {
                if self.rlength[0] != cand {
                    if cand > self.rlength[0]
                        && self.rlength[0] != 0
                        && cand % self.rlength[0] == 0
                        && self.rlength[0] > 32
                        && cand == self.rlength[0] * 2
                    {
                        // Probably an immediate multiple of the real record
                        // size; keep looking (paq halves both counters).
                        self.rcount[0] >>= 1;
                        self.rcount[1] >>= 1;
                        continue;
                    }
                    self.rlength[0] = cand;
                    self.rcount[i] = 0;
                    self.stat_promotions += 1;
                } else {
                    // Same length reconfirmed: small positive reinforcement.
                    self.rcount[i] >>= 2;
                }
                if cand << 4 > self.rlength[1 + (i ^ 1)] {
                    self.rcount[i ^ 1] = 0;
                }
            }
        }

        self.cpos[base + 3] = p3;
        self.cpos[base + 2] = p2;
        self.cpos[base + 1] = p1;
        self.cpos[base] = pu;
        self.ring[p & (RECORD_RING - 1)] = v;
    }
}

// ---------------------------------------------------------------------------
// Reduced record model: detector plus two columnar bit-history experts
// ---------------------------------------------------------------------------

const COL_NS: u64 = 0x5EC0_5EC0_5EC0_5EC0;
const VERT_NS: u64 = 0x5EC1_5EC1_5EC1_5EC1;

/// The two-family reduced record model.  Byte-boundary contexts are computed
/// in `prepare` strictly from bytes before the position being coded; the
/// per-bit tables are consulted exactly once per bit through `col_input` /
/// `vert_input` and trained exactly once per bit through `update_bit`,
/// mirroring the p26/crown2 indirect-expert discipline.
pub struct RecordModelLite {
    det: RecordDetector,
    col_table: BinaryContextTable,
    vert_table: BinaryContextTable,
    col_base: u64,
    col_active: bool,
    vert_base: u64,
    vert_active: bool,
}

impl RecordModelLite {
    pub fn new() -> Self {
        Self {
            det: RecordDetector::new(),
            col_table: BinaryContextTable::new(1 << 16, 2),
            vert_table: BinaryContextTable::new(1 << 16, 2),
            col_base: 0,
            col_active: false,
            vert_base: 0,
            vert_active: false,
        }
    }

    /// Byte-boundary preparation for absolute position `pos`.  Only detector
    /// state describing bytes before `pos` is used.
    pub fn prepare(&mut self, pos: usize) {
        let r = self.det.active_length() as usize;
        if r == 0 {
            self.col_active = false;
            self.vert_active = false;
            return;
        }
        let col = pos % r;
        // paq's mxCtx column quantization: exact below 129, scaled into
        // 128 bins otherwise.
        let colq = if r > 128 {
            (col / (r / 128).max(1)).min(0x7F)
        } else {
            col
        };
        let n = self.det.byte_at(pos, r);
        let nn = self.det.byte_at(pos, 2 * r);
        self.col_base = combine2(colq as u64, (n >> 3) as u64, COL_NS);
        self.vert_base = combine3(r as u64, n as u64, nn as u64, VERT_NS);
        self.col_active = true;
        self.vert_active = true;
    }

    /// Quantized P(next bit = 1) for the columnar context at this bit-tree
    /// node, or None when the exact context has no evidence (sleeping zero).
    #[inline]
    pub fn col_input(&mut self, bitctx: u8) -> Option<u16> {
        self.col_table
            .prepare(self.col_base, self.col_active, bitctx);
        self.col_table.prediction_q12()
    }

    #[inline]
    pub fn vert_input(&mut self, bitctx: u8) -> Option<u16> {
        self.vert_table
            .prepare(self.vert_base, self.vert_active, bitctx);
        self.vert_table.prediction_q12()
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        self.col_table.update(bit);
        self.vert_table.update(bit);
    }

    /// Reveal the completed byte at position `pos` into the detector.
    #[inline]
    pub fn update_byte(&mut self, byte: u8, pos: usize) {
        self.det.update_byte(byte, pos);
    }

    pub fn memory_bytes(&self) -> usize {
        self.det.cpos.len() * 4
            + self.det.ring.len()
            + self.col_table.memory_bytes()
            + self.vert_table.memory_bytes()
    }

    pub fn report(&self) -> String {
        format!(
            "recordmem={}B rlen={} promotions={}",
            self.memory_bytes(),
            self.det.active_length(),
            self.det.stat_promotions,
        )
    }
}

// ---------------------------------------------------------------------------
// Sparse approximate-match expert (paq8px SparseMatchModel lineage, lite)
// ---------------------------------------------------------------------------

const SPARSE_MAXLEN: u32 = 0xFFFF;

/// One masked approximate-match configuration.  paq runs a single model with
/// an MTF-arbitrated config list; pipr's lite port instantiates independent
/// experts so the mixer weights each mask family directly.
pub struct SparseMatchExpert {
    bit_mask: u8,
    min_len: usize,
    table: Vec<u32>,
    hash_mask: usize,
    length: u32,
    index: u32,
    expected_byte: u8,
    valid: bool,
    pub stat_active_bytes: u64,
    pub stat_correct_bits: u64,
    pub stat_predicted_bits: u64,
}

impl SparseMatchExpert {
    pub fn new(bit_mask: u8, min_len: usize, table_bits: usize) -> Self {
        assert!(table_bits >= 8 && table_bits <= 20);
        let size = 1usize << table_bits;
        Self {
            bit_mask,
            min_len,
            table: vec![0; size],
            hash_mask: size - 1,
            length: 0,
            index: 0,
            expected_byte: 0,
            valid: false,
            stat_active_bytes: 0,
            stat_correct_bits: 0,
            stat_predicted_bits: 0,
        }
    }

    /// Masked rolling hash of the last `min_len` bytes before position `pos`
    /// in paq's coverage order (buf(1) first).  Missing pre-zero bytes read
    /// as zero, matching paq's zero-filled ring start-up.
    #[inline]
    fn hash_of<H: ByteHistoryStorage>(&self, pos: usize, history: &H) -> usize {
        let mut h: u64 = 0x243F6A8885A308D3 ^ (self.bit_mask as u64);
        for j in 0..self.min_len {
            let k = j + 1;
            let b = if pos >= k {
                history.get(pos - k).unwrap_or(0) & self.bit_mask
            } else {
                0
            };
            h = h
                .wrapping_mul(0x100000001B3)
                .wrapping_add(b as u64)
                .wrapping_add(1);
        }
        (mix64(h) as usize) & self.hash_mask
    }

    /// Byte-boundary preparation for position `pos`.  `history` represents
    /// exactly the causal bytes at positions `< pos` (or a strict suffix in
    /// raw windowed experiments, whose evicted positions read as zero in both
    /// encoder and decoder).  Order is paq's: extend a live match or search
    /// for a new one against the stale table, then insert the current position.
    pub fn prepare<H: ByteHistoryStorage>(&mut self, pos: usize, history: &H) {
        let hash = self.hash_of(pos, history);
        if self.length != 0 {
            self.index = self.index.wrapping_add(1);
            if self.length < SPARSE_MAXLEN {
                self.length += 1;
            }
            self.stat_active_bytes += 1;
        } else {
            let idx = self.table[hash];
            let mut accepted = false;
            if idx != 0 {
                let idxu = idx as usize;
                // Verify the anchor bytes pairwise under the mask, paq's
                // exact backward scan buf(1), buf(2), ... while len < minLen.
                let mut len = 0usize;
                let mut off = 1usize;
                while len < self.min_len {
                    let a = if pos >= off {
                        history.get(pos - off).unwrap_or(0)
                    } else {
                        0
                    };
                    let b = if idxu >= off {
                        history.get(idxu - off).unwrap_or(0)
                    } else {
                        0
                    };
                    if (a ^ b) & self.bit_mask == 0 {
                        len += 1;
                        off += 1;
                    } else {
                        break;
                    }
                }
                if len >= self.min_len {
                    // paq rebases: length one at the first continuation byte.
                    self.length = (len - (self.min_len - 1)) as u32;
                    self.index = idx;
                    accepted = true;
                    self.stat_active_bytes += 1;
                }
            }
            if !accepted {
                self.length = 0;
                self.index = 0;
            }
        }
        self.table[hash] = pos as u32;
        self.expected_byte = if self.length != 0 {
            history.get(self.index as usize).unwrap_or(0)
        } else {
            0
        };
        self.valid = self.length > 1;
    }

    /// Direct logit-domain evidence for this bit: paq's three additive
    /// confidence terms summed into one input.  Exactly zero while sleeping,
    /// while the match is too young, or while this bit position is outside
    /// the configuration's bit mask.
    #[inline]
    pub fn input(&self, bitpos: usize) -> i16 {
        if self.valid && self.length > 1 && bitpos < 8 && (self.bit_mask >> (7 - bitpos)) & 1 == 1 {
            let ebit = (self.expected_byte >> (7 - bitpos)) & 1;
            let sign: i32 = 2 * ebit as i32 - 1;
            let l = self.length as i32;
            let t1 = (l - 1).min(64) << 4;
            let t2 = ((1i32 << (l - 2).min(3)) * (l - 1).min(8)) << 4;
            let t3 = 512;
            (sign * (t1 + t2 + t3)) as i16
        } else {
            0
        }
    }

    /// Reveal one bit at bit position `bitpos` (0 = MSB).  A bit constrained
    /// by the mask that contradicts the expected byte kills the match.
    /// Replicates paq's edge semantics: bit 7 is never tested because it is
    /// not part of any same-byte revealed prefix.
    #[inline]
    pub fn update_bit(&mut self, bit: u8, bitpos: usize) {
        if self.length != 0 && bitpos < 7 {
            let shift = 7 - bitpos;
            if (self.bit_mask >> shift) & 1 == 1 {
                let eb = (self.expected_byte >> shift) & 1;
                self.stat_predicted_bits += 1;
                if eb == bit {
                    self.stat_correct_bits += 1;
                } else {
                    self.length = 0;
                }
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.table.len() * 4
    }

    pub fn report(&self) -> String {
        format!(
            "sparsemem={}B activebytes={} correctbits={}/{}",
            self.memory_bytes(),
            self.stat_active_bytes,
            self.stat_correct_bits,
            self.stat_predicted_bits,
        )
    }
}
