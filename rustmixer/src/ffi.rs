//! Small C ABI used by pipr.py's hybrid mode.
//!
//! The Python side owns arithmetic-coder ordering.  Rows inside one position are
//! independent mixer streams, so computing their tables together and then coding
//! them position-major is exactly the same model sequence as interleaving the
//! table computations with the arithmetic writes.

use crate::mixer::Mixer;
use crate::quant::Quantizer;

pub struct HybridMixerBatch {
    mixers: Vec<Mixer>,
    quantizer: Quantizer,
}

impl HybridMixerBatch {
    fn rows(&self) -> usize {
        self.mixers.len()
    }
}

unsafe fn batch_mut<'a>(ptr: *mut HybridMixerBatch) -> Option<&'a mut HybridMixerBatch> {
    if ptr.is_null() {
        None
    } else {
        Some(&mut *ptr)
    }
}

/// Create `rows` independent external-expert mixers.
#[no_mangle]
pub extern "C" fn pipr_hyb_mixer_new(rows: usize) -> *mut HybridMixerBatch {
    if rows == 0 || rows > 1_000_000 {
        return std::ptr::null_mut();
    }
    let mixers = (0..rows).map(|_| Mixer::new_external()).collect();
    Box::into_raw(Box::new(HybridMixerBatch {
        mixers,
        quantizer: Quantizer::new(),
    }))
}

#[no_mangle]
pub extern "C" fn pipr_hyb_mixer_free(ptr: *mut HybridMixerBatch) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr) });
    }
}

#[no_mangle]
pub extern "C" fn pipr_hyb_mixer_rows(ptr: *const HybridMixerBatch) -> usize {
    if ptr.is_null() {
        0
    } else {
        unsafe { &*ptr }.rows()
    }
}

/// Compute all rows' mixed probability vectors for one aligned position.
///
/// `externals` and `out_probs` are row-major `[rows, 256]` contiguous float64
/// buffers.  This does not update the mixers; use `pipr_hyb_mixer_update` after
/// the symbols are known (the decode path), or use the combined encode helper.
#[no_mangle]
pub unsafe extern "C" fn pipr_hyb_mixer_probs_external(
    ptr: *mut HybridMixerBatch,
    externals: *const f64,
    out_probs: *mut f64,
    rows: usize,
) -> i32 {
    let batch = match batch_mut(ptr) {
        Some(x) => x,
        None => return -1,
    };
    if externals.is_null() || out_probs.is_null() || rows != batch.rows() {
        return -2;
    }
    for row in 0..rows {
        let ext_ptr = externals.add(row * 256) as *const [f64; 256];
        let ext = &*ext_ptr;
        let prob = batch.mixers[row].prob_external(Some(ext));
        let out = std::slice::from_raw_parts_mut(out_probs.add(row * 256), 256);
        out.copy_from_slice(prob);
    }
    0
}

/// Compute all rows' quantization tables and reveal their input bytes.
///
/// `externals` is row-major float64 `[rows, 256]`; `symbols` is `rows` bytes;
/// `out_cum` is row-major uint32 `[rows, 256]` in the inclusive cumulative
/// layout consumed by codec.py.  Mixer updates are independent per row, so
/// performing them before Python's shared arithmetic encoder consumes the
/// tables does not alter any model state or output bit.
#[no_mangle]
pub unsafe extern "C" fn pipr_hyb_mixer_tables_update_external(
    ptr: *mut HybridMixerBatch,
    externals: *const f64,
    symbols: *const u8,
    out_cum: *mut u32,
    rows: usize,
    total: u32,
) -> i32 {
    let batch = match batch_mut(ptr) {
        Some(x) => x,
        None => return -1,
    };
    if externals.is_null() || symbols.is_null() || out_cum.is_null() || rows != batch.rows() {
        return -2;
    }
    for row in 0..rows {
        let ext = &*(externals.add(row * 256) as *const [f64; 256]);
        {
            let prob = batch.mixers[row].prob_external(Some(ext));
            let cumulative = batch.quantizer.cumulative(prob, total);
            let out = std::slice::from_raw_parts_mut(out_cum.add(row * 256), 256);
            out.copy_from_slice(cumulative);
        }
        batch.mixers[row].update(*symbols.add(row));
    }
    0
}

/// Compute all rows' quantization tables without revealing symbols.  This is
/// the decode half of the streaming protocol.
#[no_mangle]
pub unsafe extern "C" fn pipr_hyb_mixer_tables_external(
    ptr: *mut HybridMixerBatch,
    externals: *const f64,
    out_cum: *mut u32,
    rows: usize,
    total: u32,
) -> i32 {
    let batch = match batch_mut(ptr) {
        Some(x) => x,
        None => return -1,
    };
    if externals.is_null() || out_cum.is_null() || rows != batch.rows() {
        return -2;
    }
    for row in 0..rows {
        let ext = &*(externals.add(row * 256) as *const [f64; 256]);
        let prob = batch.mixers[row].prob_external(Some(ext));
        let cumulative = batch.quantizer.cumulative(prob, total);
        let out = std::slice::from_raw_parts_mut(out_cum.add(row * 256), 256);
        out.copy_from_slice(cumulative);
    }
    0
}

/// Reveal one byte per row after `pipr_hyb_mixer_tables_external`.
#[no_mangle]
pub unsafe extern "C" fn pipr_hyb_mixer_update(
    ptr: *mut HybridMixerBatch,
    symbols: *const u8,
    rows: usize,
) -> i32 {
    let batch = match batch_mut(ptr) {
        Some(x) => x,
        None => return -1,
    };
    if symbols.is_null() || rows != batch.rows() {
        return -2;
    }
    for row in 0..rows {
        batch.mixers[row].update(*symbols.add(row));
    }
    0
}
