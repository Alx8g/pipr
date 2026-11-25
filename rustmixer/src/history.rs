//! Causal plaintext-byte history storage for copy-style experts.
//!
//! Canonical pipr streams have no maximum copy distance, so the canonical
//! storage is simply the complete causal plaintext vector.  A bounded ring is
//! also provided for explicitly raw, non-self-describing research streams; it
//! is never a canonical container mode.

use std::collections::VecDeque;

/// Causal plaintext byte storage used by the match-copy substrates.  This is
/// static-dispatch trait rather than a runtime enum: canonical compression is
/// the hot path and compiles down to direct vector indexing, while bounded-
/// window experiments may use the ring implementation without imposing a mode
/// test on every canonical history lookup.
#[doc(hidden)]
pub trait ByteHistoryStorage {
    /// Total bytes ever appended.  This is the absolute causal position count,
    /// not merely the number of bytes still addressable in a window.
    fn len(&self) -> usize;
    fn push(&mut self, byte: u8);
    fn reserve(&mut self, additional: usize);
    /// Fetch an absolute plaintext position if it is still represented.
    fn get(&self, pos: usize) -> Option<u8>;

    #[inline]
    fn bytes_eq(&self, a: usize, b: usize) -> bool {
        match (self.get(a), self.get(b)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        }
    }
}

/// Canonical unbounded causal plaintext history.  Copy distances are not
/// format-limited, so this is exactly the historical growable vector.
#[doc(hidden)]
pub struct FullByteHistory {
    bytes: Vec<u8>,
}

impl FullByteHistory {
    pub fn new() -> Self {
        Self { bytes: Vec::new() }
    }
}

impl ByteHistoryStorage for FullByteHistory {
    #[inline(always)]
    fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline(always)]
    fn push(&mut self, byte: u8) {
        self.bytes.push(byte);
    }

    #[inline]
    fn reserve(&mut self, additional: usize) {
        self.bytes.reserve(additional);
    }

    #[inline(always)]
    fn get(&self, pos: usize) -> Option<u8> {
        self.bytes.get(pos).copied()
    }
}

/// Experimental bounded causal plaintext history.  Evicted bytes are treated
/// as unavailable rather than manufacturing incorrect data.  This deliberately
/// changes the model and is restricted to explicitly raw streams.
#[doc(hidden)]
pub struct WindowByteHistory {
    ring: VecDeque<u8>,
    base: usize,
    total: usize,
    capacity: usize,
}

impl WindowByteHistory {
    pub fn new(capacity: usize) -> Self {
        Self {
            ring: VecDeque::with_capacity(capacity),
            base: 0,
            total: 0,
            capacity,
        }
    }
}

impl ByteHistoryStorage for WindowByteHistory {
    #[inline]
    fn len(&self) -> usize {
        self.total
    }

    #[inline]
    fn push(&mut self, byte: u8) {
        if self.capacity != 0 {
            if self.ring.len() == self.capacity {
                self.ring.pop_front();
                self.base += 1;
            }
            self.ring.push_back(byte);
        } else {
            self.base += 1;
        }
        self.total += 1;
    }

    #[inline]
    fn reserve(&mut self, _additional: usize) {}

    #[inline]
    fn get(&self, pos: usize) -> Option<u8> {
        if pos < self.base {
            return None;
        }
        self.ring.get(pos - self.base).copied()
    }
}
