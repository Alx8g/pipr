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

/// Exact paq mixer dot product for an even or odd number of lanes.  Each pair
/// of adjacent lanes forms `(t0*w0 + t1*w1) >> 8` before accumulation, exactly
/// like the scalar reference; a final odd lane is paired with zero exactly as
/// the scalar loop does.  Lane-parallel execution does not change integer
/// arithmetic; modulo-i32 addition is associative even in unreachable overflow
/// cases.  grand-v10 widened the canonical rows from 48 to 68 lanes, so this
/// helper is runtime-length rather than a fixed-48 specialization.
#[inline]
pub fn dot_pairs_i16_q8(inputs: &[i16], weights: &[i16]) -> i32 {
    assert_eq!(inputs.len(), weights.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let len = inputs.len();
        let vec_len = len & !7;
        let mut acc = vdupq_n_s32(0);
        for i in (0..vec_len).step_by(8) {
            let t = vld1q_s16(inputs.as_ptr().add(i));
            let w = vld1q_s16(weights.as_ptr().add(i));
            let lo = vmull_s16(vget_low_s16(t), vget_low_s16(w));
            let hi = vmull_s16(vget_high_s16(t), vget_high_s16(w));
            // AArch64 pairwise addition yields [lo0+lo1, lo2+lo3,
            // hi0+hi1, hi2+hi3], precisely the four adjacent input pairs.
            let pairs = vpaddq_s32(lo, hi);
            acc = vaddq_s32(acc, vshrq_n_s32::<8>(pairs));
        }
        let mut sum = vaddvq_s32(acc);
        let mut i = vec_len;
        while i < len {
            let t0 = inputs[i] as i32;
            let w0 = weights[i] as i32;
            let (t1, w1) = if i + 1 < len {
                (inputs[i + 1] as i32, weights[i + 1] as i32)
            } else {
                (0, 0)
            };
            sum += (t0 * w0 + t1 * w1) >> 8;
            i += 2;
        }
        return sum;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sum = 0i32;
        let mut i = 0usize;
        while i < inputs.len() {
            let t0 = inputs[i] as i32;
            let w0 = weights[i] as i32;
            let (t1, w1) = if i + 1 < inputs.len() {
                (inputs[i + 1] as i32, weights[i + 1] as i32)
            } else {
                (0, 0)
            };
            sum += (t0 * w0 + t1 * w1) >> 8;
            i += 2;
        }
        sum
    }
}

/// Add `m * (row[i] as f64 / den)` to every distribution element.  Each lane
/// performs exactly the same IEEE division, multiplication, and addition as
/// the scalar cascade loop.  Zero-count lanes mathematically contribute +0.0;
/// evaluating them uniformly is bit-invisible because PPMD distributions are
/// nonnegative and never contain negative zero.
#[inline]
pub fn add_u8_row_ratio_scaled(out: &mut [f64; 256], row: &[u8], m: f64, den: f64) {
    debug_assert!(row.len() >= 256);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mv = vdupq_n_f64(m);
        let dv = vdupq_n_f64(den);
        for i in (0..256).step_by(8) {
            let vals = load8_u8_as_f64x4(row.as_ptr().add(i));
            for lane in 0..4 {
                let j = i + lane * 2;
                let frac = vdivq_f64(vals[lane], dv);
                let product = vmulq_f64(mv, frac);
                let current = vld1q_f64(out.as_ptr().add(j));
                vst1q_f64(out.as_mut_ptr().add(j), vaddq_f64(current, product));
            }
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..256 {
        if row[i] != 0 {
            out[i] += m * (row[i] as f64 / den);
        }
    }
}

/// u32-count form of `add_u8_row_ratio_scaled`, with the same per-element
/// IEEE operation sequence as the scalar order-zero cascade loop.
#[inline]
pub fn add_u32_row_ratio_scaled(out: &mut [f64; 256], row: &[u32; 256], m: f64, den: f64) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mv = vdupq_n_f64(m);
        let dv = vdupq_n_f64(den);
        for i in (0..256).step_by(2) {
            let c32 = vld1_u32(row.as_ptr().add(i));
            let cf = vcvtq_f64_u64(vmovl_u32(c32));
            let frac = vdivq_f64(cf, dv);
            let product = vmulq_f64(mv, frac);
            let current = vld1q_f64(out.as_ptr().add(i));
            vst1q_f64(out.as_mut_ptr().add(i), vaddq_f64(current, product));
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..256 {
        if row[i] != 0 {
            out[i] += m * (row[i] as f64 / den);
        }
    }
}

/// First three exact IEEE operations of the bit-input quantizer,
/// `(one/parent)*4095 + 0.5`, evaluated independently for every lane.  The
/// floor/clamp/integer conversion remains scalar at the call site.  Calling
/// this for lanes whose parent is zero may produce an IEEE NaN or infinity in
/// that lane alone; callers discard those lanes exactly as the scalar guard
/// did.  No operation is reassociated and no fused multiply-add is used.  The
/// runtime-length form covers grand-v10's 68-lane input vector (and any legacy
/// research width) without changing lane arithmetic.
#[inline]
pub fn ratio_terms_4095_half(dst: &mut [f64], one: &[f64], parent: &[f64]) {
    assert_eq!(dst.len(), one.len());
    assert_eq!(dst.len(), parent.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let scale = vdupq_n_f64(4095.0);
        let half = vdupq_n_f64(0.5);
        let len = dst.len();
        let vec_len = len & !1;
        for i in (0..vec_len).step_by(2) {
            let o = vld1q_f64(one.as_ptr().add(i));
            let p = vld1q_f64(parent.as_ptr().add(i));
            let r = vdivq_f64(o, p);
            let scaled = vmulq_f64(r, scale);
            vst1q_f64(dst.as_mut_ptr().add(i), vaddq_f64(scaled, half));
        }
        if vec_len != len {
            let i = vec_len;
            dst[i] = one[i] / parent[i] * 4095.0 + 0.5;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..dst.len() {
        dst[i] = one[i] / parent[i] * 4095.0 + 0.5;
    }
}

/// Simultaneously sum two dense u8 count rows and the u32 zero-order row over
/// one byte interval.  Integer addition is associative, so lane-parallel and
/// pairwise reduction are exactly the scalar totals.  Fusing the three scans
/// removes duplicated interval-loop, bounds, and cache-touch work without
/// changing any value consumed by the format.
#[inline]
pub fn sum_dense_node_ranges(
    row1: &[u8],
    row2: &[u8],
    rowz: &[u32],
    lo: usize,
    hi: usize,
) -> (u32, u32, u32) {
    debug_assert!(lo <= hi && hi <= row1.len() && hi <= row2.len() && hi <= rowz.len());
    let len = hi - lo;
    if len < 16 {
        let mut a = 0u32;
        let mut b = 0u32;
        let mut z = 0u32;
        for i in lo..hi {
            a += row1[i] as u32;
            b += row2[i] as u32;
            z += rowz[i];
        }
        return (a, b, z);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mut p1 = row1.as_ptr().add(lo);
        let mut p2 = row2.as_ptr().add(lo);
        let mut pz = rowz.as_ptr().add(lo);
        let mut remaining = len;
        let mut acc1 = vdupq_n_u16(0);
        let mut acc2 = vdupq_n_u16(0);
        let mut accz = vdupq_n_u32(0);
        while remaining >= 16 {
            acc1 = vaddq_u16(acc1, vpaddlq_u8(vld1q_u8(p1)));
            acc2 = vaddq_u16(acc2, vpaddlq_u8(vld1q_u8(p2)));
            accz = vaddq_u32(accz, vld1q_u32(pz));
            accz = vaddq_u32(accz, vld1q_u32(pz.add(4)));
            accz = vaddq_u32(accz, vld1q_u32(pz.add(8)));
            accz = vaddq_u32(accz, vld1q_u32(pz.add(12)));
            p1 = p1.add(16);
            p2 = p2.add(16);
            pz = pz.add(16);
            remaining -= 16;
        }
        let wide1 = vpaddlq_u32(vpaddlq_u16(acc1));
        let wide2 = vpaddlq_u32(vpaddlq_u16(acc2));
        let mut sum1 = (vgetq_lane_u64::<0>(wide1) + vgetq_lane_u64::<1>(wide1)) as u32;
        let mut sum2 = (vgetq_lane_u64::<0>(wide2) + vgetq_lane_u64::<1>(wide2)) as u32;
        let mut sumz = vaddvq_u32(accz);
        for i in 0..remaining {
            sum1 += *p1.add(i) as u32;
            sum2 += *p2.add(i) as u32;
            sumz += *pz.add(i);
        }
        return (sum1, sum2, sumz);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut a = 0u32;
        let mut b = 0u32;
        let mut z = 0u32;
        for i in lo..hi {
            a += row1[i] as u32;
            b += row2[i] as u32;
            z += rowz[i];
        }
        (a, b, z)
    }
}
