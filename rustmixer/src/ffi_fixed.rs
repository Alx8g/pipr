//! C ABI for the fixed-point memory-diet mixer with an external byte expert.
//!
//! Python owns neural-network evaluation and arithmetic-coder ordering.  Rows
//! are independent mixer streams; batching them in one FFI object is only an
//! implementation convenience and does not share state.  The protocol for each
//! row/byte is:
//!
//! 1. `pipr_fixed_mixer_set_externals` with that byte's neural distribution;
//! 2. for each of eight MSB-first bits, `pipr_fixed_mixer_bit_probs` followed
//!    by `pipr_fixed_mixer_update_bits` with the revealed bits.
//!
//! Encode and decode replay exactly the same sequence.

use crate::fixed::DirectFixedPointByteMixer;

pub struct FixedMixerBatch {
    models: Vec<DirectFixedPointByteMixer>,
}

impl FixedMixerBatch {
    fn rows(&self) -> usize {
        self.models.len()
    }
}

unsafe fn batch_mut<'a>(ptr: *mut FixedMixerBatch) -> Option<&'a mut FixedMixerBatch> {
    if ptr.is_null() {
        None
    } else {
        Some(&mut *ptr)
    }
}

/// Create `rows` independent fixed-point mixers.  The external expert is
/// mandatory for objects created through this ABI; standalone files do not
/// require it.  `zoo32 != 0` enables sleeping sparse32qs.
#[no_mangle]
pub extern "C" fn pipr_fixed_mixer_new(rows: usize, zoo32: i32) -> *mut FixedMixerBatch {
    if rows == 0 || rows > 1_000_000 {
        return std::ptr::null_mut();
    }
    let models = (0..rows)
        .map(|_| DirectFixedPointByteMixer::with_options(zoo32 != 0, true))
        .collect();
    Box::into_raw(Box::new(FixedMixerBatch { models }))
}

#[no_mangle]
pub extern "C" fn pipr_fixed_mixer_free(ptr: *mut FixedMixerBatch) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr) });
    }
}

#[no_mangle]
pub extern "C" fn pipr_fixed_mixer_rows(ptr: *const FixedMixerBatch) -> usize {
    if ptr.is_null() {
        0
    } else {
        unsafe { &*ptr }.rows()
    }
}

/// Copy row-major float64 `[rows,256]` external byte distributions into the
/// mixers for the next aligned byte position.
#[no_mangle]
pub unsafe extern "C" fn pipr_fixed_mixer_set_externals(
    ptr: *mut FixedMixerBatch,
    externals: *const f64,
    rows: usize,
) -> i32 {
    let batch = match batch_mut(ptr) {
        Some(x) => x,
        None => return -1,
    };
    if externals.is_null() || rows != batch.rows() {
        return -2;
    }
    for row in 0..rows {
        let ext = &*(externals.add(row * 256) as *const [f64; 256]);
        if batch.models[row].set_external(ext).is_err() {
            return 1000 + row as i32;
        }
    }
    0
}

/// Compute P(next bit=1), clamped to the positive binary-coding frequencies,
/// for all rows at their current bit positions.  `out_p1` is `rows` int32s.
#[no_mangle]
pub unsafe extern "C" fn pipr_fixed_mixer_bit_probs(
    ptr: *mut FixedMixerBatch,
    out_p1: *mut i32,
    rows: usize,
) -> i32 {
    let batch = match batch_mut(ptr) {
        Some(x) => x,
        None => return -1,
    };
    if out_p1.is_null() || rows != batch.rows() {
        return -2;
    }
    for row in 0..rows {
        *out_p1.add(row) = batch.models[row].bit_prob().clamp(1, 4094);
    }
    0
}

/// Reveal one bit per row.  `bits` is `rows` bytes, each 0 or 1.
#[no_mangle]
pub unsafe extern "C" fn pipr_fixed_mixer_update_bits(
    ptr: *mut FixedMixerBatch,
    bits: *const u8,
    rows: usize,
) -> i32 {
    let batch = match batch_mut(ptr) {
        Some(x) => x,
        None => return -1,
    };
    if bits.is_null() || rows != batch.rows() {
        return -2;
    }
    for row in 0..rows {
        let bit = *bits.add(row);
        if bit > 1 {
            return 2000 + row as i32;
        }
        batch.models[row].update_bit(bit);
    }
    0
}
