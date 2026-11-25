//! Small AArch64 NEON helpers used for bit-exact elementwise arithmetic.
//!
//! These helpers never reassociate floating-point operations.  Each lane performs
//! precisely the same rounded multiply/add sequence as the scalar reference; using
//! two lanes only performs independent per-element operations in parallel.  Scalar
//! fallbacks are kept for non-AArch64 targets.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[inline]
pub fn mul_scalar_assign(dst: &mut [f64; 256], src: &[f64; 256], scale: f64) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let s = vdupq_n_f64(scale);
        for i in (0..256).step_by(2) {
            let x = vld1q_f64(src.as_ptr().add(i));
            let y = vmulq_f64(x, s);
            vst1q_f64(dst.as_mut_ptr().add(i), y);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..256 {
        dst[i] = src[i] * scale;
    }
}

#[inline]
pub fn mul_scalar_inplace(dst: &mut [f64; 256], scale: f64) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let s = vdupq_n_f64(scale);
        for i in (0..256).step_by(2) {
            let x = vld1q_f64(dst.as_ptr().add(i));
            vst1q_f64(dst.as_mut_ptr().add(i), vmulq_f64(x, s));
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for x in dst {
        *x *= scale;
    }
}

#[inline]
pub fn zero_order_prior(dst: &mut [f64; 256], counts: &[u32; 256], alpha: f64, inv: f64) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let av = vdupq_n_f64(alpha);
        let iv = vdupq_n_f64(inv);
        for i in (0..256).step_by(2) {
            let c32 = vld1_u32(counts.as_ptr().add(i));
            let c64 = vmovl_u32(c32);
            let cf = vcvtq_f64_u64(c64);
            // Keep the addition and multiplication as separately rounded NEON
            // operations, exactly like the two NumPy ufunc passes.
            let plus = vaddq_f64(cf, av);
            vst1q_f64(dst.as_mut_ptr().add(i), vmulq_f64(plus, iv));
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..256 {
        dst[i] = (counts[i] as f64 + alpha) * inv;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn load8_u8_as_f64x4(ptr: *const u8) -> [float64x2_t; 4] {
    let x8 = vld1_u8(ptr);
    let x16 = vmovl_u8(x8);
    let lo32 = vmovl_u16(vget_low_u16(x16));
    let hi32 = vmovl_u16(vget_high_u16(x16));
    [
        vcvtq_f64_u64(vmovl_u32(vget_low_u32(lo32))),
        vcvtq_f64_u64(vmovl_u32(vget_high_u32(lo32))),
        vcvtq_f64_u64(vmovl_u32(vget_low_u32(hi32))),
        vcvtq_f64_u64(vmovl_u32(vget_high_u32(hi32))),
    ]
}

/// Add `row[i] as f64 * scale` to `out[i]` for all i, preserving the separate
/// rounding of the multiplication and addition in the NumPy reference.  The
/// scratch array in the Python implementation has no semantic effect because it
/// is written before use and carries no cross-element dependency.
#[inline]
pub fn add_u8_row_scaled(out: &mut [f64; 256], row: &[u8], scale: f64) {
    debug_assert!(row.len() >= 256);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let s = vdupq_n_f64(scale);
        for i in (0..256).step_by(8) {
            let vals = load8_u8_as_f64x4(row.as_ptr().add(i));
            for lane in 0..4 {
                let j = i + lane * 2;
                let product = vmulq_f64(vals[lane], s);
                let current = vld1q_f64(out.as_ptr().add(j));
                vst1q_f64(out.as_mut_ptr().add(j), vaddq_f64(current, product));
            }
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..256 {
        out[i] += row[i] as f64 * scale;
    }
}

/// Fused form of the two dense backoff additions.  For each element the order
/// remains exactly `out += row1*c1` followed by `out += row2*c2`; only
/// independent elements are interleaved, which cannot affect IEEE results.
#[inline]
pub fn add_two_u8_rows_scaled(
    out: &mut [f64; 256],
    row1: &[u8],
    scale1: f64,
    row2: &[u8],
    scale2: f64,
) {
    debug_assert!(row1.len() >= 256 && row2.len() >= 256);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let s1 = vdupq_n_f64(scale1);
        let s2 = vdupq_n_f64(scale2);
        for i in (0..256).step_by(8) {
            let v1 = load8_u8_as_f64x4(row1.as_ptr().add(i));
            let v2 = load8_u8_as_f64x4(row2.as_ptr().add(i));
            for lane in 0..4 {
                let j = i + lane * 2;
                let mut current = vld1q_f64(out.as_ptr().add(j));
                let product1 = vmulq_f64(v1[lane], s1);
                current = vaddq_f64(current, product1);
                let product2 = vmulq_f64(v2[lane], s2);
                current = vaddq_f64(current, product2);
                vst1q_f64(out.as_mut_ptr().add(j), current);
            }
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..256 {
        out[i] += row1[i] as f64 * scale1;
        out[i] += row2[i] as f64 * scale2;
    }
}

/// NumPy-order pairwise sum of one 128-element block.  The eight accumulator
/// lanes are advanced in exactly the same sequence as NumPy's scalar pairwise
/// implementation; pairing independent accumulators in NEON lanes does not
/// change any rounding.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn pairwise_block128(a: &[f64]) -> f64 {
    debug_assert!(a.len() >= 128);
    let p = a.as_ptr();
    let mut acc0 = vld1q_f64(p); // r0,r1
    let mut acc1 = vld1q_f64(p.add(2)); // r2,r3
    let mut acc2 = vld1q_f64(p.add(4)); // r4,r5
    let mut acc3 = vld1q_f64(p.add(6)); // r6,r7
    let mut i = 8usize;
    while i < 128 {
        acc0 = vaddq_f64(acc0, vld1q_f64(p.add(i)));
        acc1 = vaddq_f64(acc1, vld1q_f64(p.add(i + 2)));
        acc2 = vaddq_f64(acc2, vld1q_f64(p.add(i + 4)));
        acc3 = vaddq_f64(acc3, vld1q_f64(p.add(i + 6)));
        i += 8;
    }
    let r0 = vgetq_lane_f64::<0>(acc0);
    let r1 = vgetq_lane_f64::<1>(acc0);
    let r2 = vgetq_lane_f64::<0>(acc1);
    let r3 = vgetq_lane_f64::<1>(acc1);
    let r4 = vgetq_lane_f64::<0>(acc2);
    let r5 = vgetq_lane_f64::<1>(acc2);
    let r6 = vgetq_lane_f64::<0>(acc3);
    let r7 = vgetq_lane_f64::<1>(acc3);
    ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
}

/// Exact pairwise sum for the common 256-element distribution.  NumPy splits
/// 256 into two 128-element blocks and adds the two block sums.
#[inline]
pub fn pairwise_sum256(a: &[f64; 256]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return pairwise_block128(&a[..128]) + pairwise_block128(&a[128..]);
    }
    #[cfg(not(target_arch = "aarch64"))]
    crate::quant::pairwise_sum(a)
}
