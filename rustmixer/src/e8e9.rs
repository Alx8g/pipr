//! Exact reversible x86 E8/E9 branch/call/jump preprocessing.
//!
//! x86 `CALL rel32` (`0xE8`) and near `JMP rel32` (`0xE9`) encode a displacement
//! relative to the end of the five-byte instruction.  The forward transform scans
//! forward and rewrites that displacement to the corresponding absolute byte
//! position modulo 2^32:
//!
//! ```text
//! absolute = displacement + (instruction_start + 5)     (mod 2^32)
//! displacement = absolute - (instruction_start + 5)     (mod 2^32)
//! ```
//!
//! The scan is deliberately byte-oriented rather than a disassembler.  Exactness
//! is nevertheless guaranteed for arbitrary binary input because both directions
//! use the same forward scan and the same skip rule: after any complete five-byte
//! E8/E9 candidate, scanning resumes five bytes later.  Bytes inside a rewritten
//! displacement can therefore never be reinterpreted as nested instruction
//! candidates in only one direction.  Candidates with fewer than four following
//! bytes are literal tails and are not transformed.
//!
//! This is the reversible core of the classic BCJ-x86/E8E9 filter.  It has no
//! hidden block type, executable heuristic, base address, or side stream.

use std::collections::VecDeque;
use std::io::{self, Read, Write};

pub const CALL_OPCODE: u8 = 0xe8;
pub const JMP_OPCODE: u8 = 0xe9;
pub const INSTRUCTION_LEN: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Relative little-endian displacement to absolute position.
    Forward,
    /// Absolute position back to relative little-endian displacement.
    Inverse,
}

impl Direction {
    #[inline]
    fn map(self, value: u32, instruction_start: u64) -> u32 {
        // Positions are deliberately reduced modulo 2^32.  The addition and
        // subtraction are therefore exact inverses even for wrapping rel32
        // values and for stream positions beyond 4 GiB.
        let endpoint = (instruction_start as u32).wrapping_add(INSTRUCTION_LEN as u32);
        match self {
            Direction::Forward => value.wrapping_add(endpoint),
            Direction::Inverse => value.wrapping_sub(endpoint),
        }
    }
}

#[inline]
fn is_branch_opcode(byte: u8) -> bool {
    byte == CALL_OPCODE || byte == JMP_OPCODE
}

#[inline]
fn read_le32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline]
fn write_le32(bytes: &mut [u8], value: u32) {
    bytes.copy_from_slice(&value.to_le_bytes());
}

/// Apply the complete-buffer transform in place.  This is the reference
/// implementation for the streaming adapter below.
pub fn transform_in_place(data: &mut [u8], direction: Direction) {
    let mut pos = 0usize;
    while pos + INSTRUCTION_LEN <= data.len() {
        if is_branch_opcode(data[pos]) {
            let value = read_le32(&data[pos + 1..pos + INSTRUCTION_LEN]);
            let mapped = direction.map(value, pos as u64);
            write_le32(&mut data[pos + 1..pos + INSTRUCTION_LEN], mapped);
            pos += INSTRUCTION_LEN;
        } else {
            pos += 1;
        }
    }
}

pub fn forward_in_place(data: &mut [u8]) {
    transform_in_place(data, Direction::Forward);
}

pub fn inverse_in_place(data: &mut [u8]) {
    transform_in_place(data, Direction::Inverse);
}

pub fn transformed_copy(data: &[u8], direction: Direction) -> Vec<u8> {
    let mut out = data.to_vec();
    transform_in_place(&mut out, direction);
    out
}

/// Bounded-memory incremental form of the same scan.  At most four bytes are
/// held back: an opcode cannot be classified as a complete candidate until its
/// four displacement bytes have either arrived or end-of-input is known.
pub struct StreamTransform {
    direction: Direction,
    pending: VecDeque<u8>,
    position: u64,
}

impl StreamTransform {
    pub fn new(direction: Direction) -> Self {
        Self {
            direction,
            pending: VecDeque::with_capacity(2 * INSTRUCTION_LEN),
            position: 0,
        }
    }

    /// Feed one input chunk and append all presently decidable output bytes to
    /// `out`.  The final one-to-four-byte incomplete tail remains pending until
    /// [`StreamTransform::finish`].
    pub fn process(&mut self, input: &[u8], out: &mut Vec<u8>) {
        self.pending.extend(input.iter().copied());
        self.process_complete_candidates(out);
    }

    /// Append the untransformed incomplete tail, if any.  End-of-input means
    /// that there can never be enough displacement bytes to transform it.
    pub fn finish(&mut self, out: &mut Vec<u8>) {
        self.process_complete_candidates(out);
        let tail_len = self.pending.len() as u64;
        out.extend(self.pending.drain(..));
        self.position = self.position.wrapping_add(tail_len);
    }

    fn process_complete_candidates(&mut self, out: &mut Vec<u8>) {
        while self.pending.len() >= INSTRUCTION_LEN {
            let opcode = self.pending[0];
            if is_branch_opcode(opcode) {
                let displacement = [
                    self.pending[1],
                    self.pending[2],
                    self.pending[3],
                    self.pending[4],
                ];
                let mapped = self.direction.map(read_le32(&displacement), self.position);
                out.push(opcode);
                out.extend_from_slice(&mapped.to_le_bytes());
                self.pending.drain(..INSTRUCTION_LEN);
                self.position = self.position.wrapping_add(INSTRUCTION_LEN as u64);
            } else {
                out.push(
                    self.pending
                        .pop_front()
                        .expect("pending nonempty while processing"),
                );
                self.position = self.position.wrapping_add(1);
            }
        }
    }
}

/// `Write` adapter that incrementally forward/inverse transforms plaintext.
/// `flush` cannot emit the incomplete tail because more bytes may legally
/// follow; call [`TransformWriter::finish`] exactly once at end-of-stream.
pub struct TransformWriter<W: Write> {
    inner: W,
    transform: StreamTransform,
    scratch: Vec<u8>,
}

impl<W: Write> TransformWriter<W> {
    pub fn new(inner: W, direction: Direction) -> Self {
        Self {
            inner,
            transform: StreamTransform::new(direction),
            scratch: Vec::with_capacity(16 * 1024),
        }
    }

    /// Emit the incomplete literal tail, flush the wrapped writer, and return
    /// it.  This must be called for the output to be complete.
    pub fn finish(mut self) -> io::Result<W> {
        self.scratch.clear();
        self.transform.finish(&mut self.scratch);
        self.inner.write_all(&self.scratch)?;
        self.inner.flush()?;
        Ok(self.inner)
    }
}

impl<W: Write> Write for TransformWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.scratch.clear();
        self.transform.process(buf, &mut self.scratch);
        self.inner.write_all(&self.scratch)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Copy a byte stream through the transform with bounded transform memory.
/// Returns the number of input bytes copied, which equals the output length.
pub fn copy_transformed<R: Read, W: Write>(
    mut input: R,
    output: W,
    direction: Direction,
) -> io::Result<u64> {
    let mut writer = TransformWriter::new(output, direction);
    let copied = io::copy(&mut input, &mut writer)?;
    writer.finish()?;
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(data: &[u8]) {
        let mut encoded = data.to_vec();
        forward_in_place(&mut encoded);
        let mut decoded = encoded.clone();
        inverse_in_place(&mut decoded);
        assert_eq!(decoded, data, "in-memory roundtrip failed");

        for chunk in [1usize, 2, 3, 4, 5, 7, 16, 4096] {
            let mut stream = StreamTransform::new(Direction::Forward);
            let mut streamed = Vec::new();
            for piece in data.chunks(chunk) {
                stream.process(piece, &mut streamed);
            }
            stream.finish(&mut streamed);
            assert_eq!(streamed, encoded, "forward chunk size {chunk}");

            let mut inverse = StreamTransform::new(Direction::Inverse);
            let mut restored = Vec::new();
            for piece in encoded.chunks(chunk) {
                inverse.process(piece, &mut restored);
            }
            inverse.finish(&mut restored);
            assert_eq!(restored, data, "inverse chunk size {chunk}");
        }
    }

    #[test]
    fn empty_and_short_inputs_are_literal() {
        for len in 0..INSTRUCTION_LEN {
            let mut data = vec![0u8; len];
            if len != 0 {
                data[0] = CALL_OPCODE;
            }
            let encoded = transformed_copy(&data, Direction::Forward);
            assert_eq!(encoded, data, "incomplete tail must not transform");
            roundtrip(&data);
        }
    }

    #[test]
    fn exact_conversion_and_wrapping_are_position_relative() {
        // At position 2 the x86 instruction end is 7.  A displacement of
        // u32::MAX therefore wraps to absolute target 6 modulo 2^32.
        let data = [0x90, 0x90, CALL_OPCODE, 0xff, 0xff, 0xff, 0xff, 0x90, 0x90];
        let encoded = transformed_copy(&data, Direction::Forward);
        assert_eq!(&encoded[2..7], &[CALL_OPCODE, 6, 0, 0, 0]);
        roundtrip(&data);

        let data = [JMP_OPCODE, 0x78, 0x56, 0x34, 0x12, CALL_OPCODE, 1, 0, 0, 0];
        let encoded = transformed_copy(&data, Direction::Forward);
        assert_eq!(&encoded[0..5], &[JMP_OPCODE, 0x7d, 0x56, 0x34, 0x12]);
        assert_eq!(&encoded[5..10], &[CALL_OPCODE, 11, 0, 0, 0]);
        roundtrip(&data);
    }

    #[test]
    fn candidates_exactly_at_end_and_past_end_boundary() {
        let exact_end = [0x90, CALL_OPCODE, 1, 0, 0, 0];
        let encoded = transformed_copy(&exact_end, Direction::Forward);
        assert_ne!(encoded, exact_end);
        roundtrip(&exact_end);

        let one_short = [0x90, CALL_OPCODE, 1, 0, 0];
        let encoded = transformed_copy(&one_short, Direction::Forward);
        assert_eq!(encoded, one_short);
        roundtrip(&one_short);
    }

    #[test]
    fn overlapping_candidates_are_skipped_identically_in_both_directions() {
        // The E8 at byte 1 is inside the first displacement.  It is not a
        // candidate in either direction because the complete candidate at byte
        // zero advances the scan by five bytes.  Byte 5 is independently tested.
        let data = [
            CALL_OPCODE,
            CALL_OPCODE,
            0,
            0,
            0,
            JMP_OPCODE,
            1,
            0,
            0,
            0,
            0x90,
        ];
        let encoded = transformed_copy(&data, Direction::Forward);
        assert_eq!(
            encoded[1], 0xed,
            "nested opcode byte belongs to the rewritten displacement"
        );
        assert_eq!(encoded[5], JMP_OPCODE);
        roundtrip(&data);

        let dense = [
            CALL_OPCODE,
            JMP_OPCODE,
            CALL_OPCODE,
            JMP_OPCODE,
            CALL_OPCODE,
            0xff,
        ];
        roundtrip(&dense);
    }

    #[test]
    fn deterministic_opcode_biased_adversarial_roundtrips() {
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 31, 32, 33, 64, 257, 1024, 8191,
        ] {
            let mut data = Vec::with_capacity(len);
            for pos in 0..len {
                let r = next();
                let byte = match r % 7 {
                    0 => CALL_OPCODE,
                    1 => JMP_OPCODE,
                    2 => [0x00, 0xff, 0x80, 0x7f][(pos + r as usize) % 4],
                    _ => r as u8,
                };
                data.push(byte);
            }
            roundtrip(&data);
        }
    }

    #[test]
    fn writer_copy_matches_reference_and_roundtrips() {
        let mut data = b"prefix".to_vec();
        for target in [0x20u32, 0x80, 0x200, 0xffff_ff00, 0x12345678] {
            data.push(CALL_OPCODE);
            data.extend_from_slice(&target.to_le_bytes());
            data.extend_from_slice(b"data");
            data.push(JMP_OPCODE);
            data.extend_from_slice(&target.to_le_bytes());
        }
        data.extend_from_slice(&[CALL_OPCODE, 1, 2]); // incomplete literal tail

        let mut expected = data.clone();
        forward_in_place(&mut expected);
        let mut encoded = Vec::new();
        let copied = copy_transformed(data.as_slice(), &mut encoded, Direction::Forward)
            .expect("forward copy");
        assert_eq!(copied as usize, data.len());
        assert_eq!(encoded, expected);

        let mut restored = Vec::new();
        let copied = copy_transformed(encoded.as_slice(), &mut restored, Direction::Inverse)
            .expect("inverse copy");
        assert_eq!(copied as usize, encoded.len());
        assert_eq!(restored, data);
    }
}
