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

/// Exact paq input-driven weight-training loop.  Each lane computes
/// `w = clamp(w + (((t*err*2)>>16)+1)>>1, -32768, 32767)`.  Integer lane
/// parallelism cannot change the result; the scalar tail handles non-multiple-
/// of-eight research mixer widths exactly.
#[inline]
pub fn train_update_i16(weights: &mut [i16], inputs: &[i16], err: i32) {
    assert_eq!(weights.len(), inputs.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        #[inline]
        unsafe fn train8(w: int16x8_t, t: int16x8_t, err2: int32x4_t) -> int16x8_t {
            let tlo = vmovl_s16(vget_low_s16(t));
            let thi = vmovl_s16(vget_high_s16(t));
            let one = vdupq_n_s32(1);
            let dlo = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<16>(vmulq_s32(tlo, err2)), one));
            let dhi = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<16>(vmulq_s32(thi, err2)), one));
            let wlo = vmovl_s16(vget_low_s16(w));
            let whi = vmovl_s16(vget_high_s16(w));
            let minv = vdupq_n_s32(-32768);
            let maxv = vdupq_n_s32(32767);
            let clo = vminq_s32(vmaxq_s32(vaddq_s32(wlo, dlo), minv), maxv);
            let chi = vminq_s32(vmaxq_s32(vaddq_s32(whi, dhi), minv), maxv);
            vcombine_s16(vmovn_s32(clo), vmovn_s32(chi))
        }

        let len = weights.len();
        let vec_len = len & !7;
        let err2 = vdupq_n_s32(err.wrapping_mul(2));
        for i in (0..vec_len).step_by(8) {
            let t = vld1q_s16(inputs.as_ptr().add(i));
            let w = vld1q_s16(weights.as_ptr().add(i));
            vst1q_s16(weights.as_mut_ptr().add(i), train8(w, t, err2));
        }
        for i in vec_len..len {
            let wt = weights[i] as i32 + ((((inputs[i] as i32 * err * 2) >> 16) + 1) >> 1);
            weights[i] = wt.clamp(-32768, 32767) as i16;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..weights.len() {
        let wt = weights[i] as i32 + ((((inputs[i] as i32 * err * 2) >> 16) + 1) >> 1);
        weights[i] = wt.clamp(-32768, 32767) as i16;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn precond_power_next4(power: uint32x4_t, t: int32x4_t) -> uint32x4_t {
    // Canonical beta is 32735/32768, so the exact recurrence is algebraically
    // p + ((33*(t^2-p)+16384)>>15).  Mixer stretch inputs are in ±2047, and
    // power starts at zero; therefore power never exceeds 2047^2 and every
    // intermediate here is exact in signed 32-bit arithmetic.
    let tsq = vmulq_s32(t, t);
    let diff = vsubq_s32(tsq, vreinterpretq_s32_u32(power));
    let inc = vmulq_s32(diff, vdupq_n_s32(33));
    let delta = vshrq_n_s32::<15>(vaddq_s32(inc, vdupq_n_s32(16384)));
    vaddq_u32(power, vreinterpretq_u32_s32(delta))
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn precond_rsqrt_parts4(power: uint32x4_t) -> (uint32x4_t, int32x4_t) {
    // power+eps lies in [2^14, 2^23), so the scalar even exponent is one of
    // 14/16/18/20/22.  NEON lane clz and variable shifts are exact integer ops.
    let v = vaddq_u32(power, vdupq_n_u32(128 * 128));
    let clz = vclzq_u32(v);
    let floor_log2 = vsubq_u32(vdupq_n_u32(31), clz);
    let even_exp = vandq_u32(floor_log2, vdupq_n_u32(!1u32));
    let norm_shift = vsubq_s32(vdupq_n_s32(8), vreinterpretq_s32_u32(even_exp));
    let norm = vshlq_u32(v, norm_shift);
    let idx = vsubq_u32(norm, vdupq_n_u32(crate::precond::RSQRT_LUT_BASE as u32));
    let half_exp = vshrq_n_u32::<1>(even_exp);
    let right = vsubq_s32(vreinterpretq_s32_u32(half_exp), vdupq_n_s32(7));
    (idx, right)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn gather_rsqrt_lut4(idx: uint32x4_t) -> uint32x4_t {
    let mut lanes = [0u32; 4];
    vst1q_u32(lanes.as_mut_ptr(), idx);
    let base = crate::precond::RSQRT_LUT.as_ptr();
    let mut out = vdupq_n_u32(0);
    out = vld1q_lane_u32::<0>(base.add(lanes[0] as usize), out);
    out = vld1q_lane_u32::<1>(base.add(lanes[1] as usize), out);
    out = vld1q_lane_u32::<2>(base.add(lanes[2] as usize), out);
    out = vld1q_lane_u32::<3>(base.add(lanes[3] as usize), out);
    out
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn precond_rsqrt_inv4(power: uint32x4_t) -> uint32x4_t {
    let (idx, right) = precond_rsqrt_parts4(power);
    let base = gather_rsqrt_lut4(idx);
    // `(1<<right)>>1` is exactly the scalar rounding addend for right=1..4
    // and is zero for right=0, matching the scalar no-shift branch.
    let one_shifted = vshlq_u32(vdupq_n_u32(1), right);
    let round = vshrq_n_u32::<1>(one_shifted);
    vshlq_u32(vaddq_u32(base, round), vnegq_s32(right))
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn precond_effective4(t: int32x4_t, inv: uint32x4_t) -> int32x4_t {
    // Bounds make all products exact in i32: |t|<=2047 and inv<=2^20, so the
    // product stays just below 2^31.  For the canonical reference magnitude 256
    // the scalar nested rounding chain collapses exactly to sign-symmetric
    // `(abs(t*inv)+16512)>>15`; the negative-lane bias correction is one less,
    // exactly as in round_shift_signed.  This is integer algebra, not an
    // approximation, and removes one complete rounding/rescale stage per lane.
    let prod = vmulq_s32(t, vreinterpretq_s32_u32(inv));
    // The collapsed offset is 128 larger than an exact half, so unlike the
    // ordinary round_shift_signed case it cannot be represented by one biased
    // arithmetic shift for negative lanes.  Evaluate the sign-symmetric form
    // explicitly: abs, positive rounding shift, then reapply the sign.  The
    // product cannot be i32::MIN in the canonical invariant range.
    let sign = vshrq_n_s32::<31>(prod);
    let abs = vsubq_s32(veorq_s32(prod, sign), sign);
    let mag = vshrq_n_u32::<15>(vaddq_u32(vreinterpretq_u32_s32(abs), vdupq_n_u32(16_512)));
    let mag_signed = vreinterpretq_s32_u32(mag);
    vsubq_s32(veorq_s32(mag_signed, sign), sign)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn train_effective8(
    w: int16x8_t,
    efflo: int32x4_t,
    effhi: int32x4_t,
    err2: int32x4_t,
) -> int16x8_t {
    let one = vdupq_n_s32(1);
    let dlo = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<16>(vmulq_s32(efflo, err2)), one));
    let dhi = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<16>(vmulq_s32(effhi, err2)), one));
    let wlo = vmovl_s16(vget_low_s16(w));
    let whi = vmovl_s16(vget_high_s16(w));
    let minv = vdupq_n_s32(-32768);
    let maxv = vdupq_n_s32(32767);
    let clo = vminq_s32(vmaxq_s32(vaddq_s32(wlo, dlo), minv), maxv);
    let chi = vminq_s32(vmaxq_s32(vaddq_s32(whi, dhi), minv), maxv);
    vcombine_s16(vmovn_s32(clo), vmovn_s32(chi))
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn canonical_precond_params() -> crate::precond::PrecondParams {
    crate::precond::PrecondParams {
        rule: crate::precond::PrecondRule::RmsProp {
            beta_q15: crate::precond::BETA_0_999_Q15,
        },
        ref_input_q8: 256,
        eps_input_q8: 128,
        denominator_mode: crate::precond::DenominatorMode::RsqrtLutVarianceFloor,
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn train_one_effective_scalar(weight: &mut i16, effective_input: i32, err: i32) {
    let delta = (((effective_input * err * 2) >> 16) + 1) >> 1;
    let wt = *weight as i32 + delta;
    *weight = wt.clamp(-32768, 32767) as i16;
}

/// Exact canonical H2/RMSProp preconditioned mixer update for runtime-length
/// rows.  The power recurrence, exponent normalization, sign-symmetric rounding,
/// training delta, clamp, and store are lane-parallel integer operations for
/// complete eight-lane chunks.  The 3KiB reciprocal-square-root LUT is gathered
/// by scalar lane insertion because AArch64 NEON has no vector gather; every
/// gathered value is exactly the scalar table value.  rows use runtime length; complete eight-lane chunks are vectorized
/// and any final tail lanes use the identical scalar recurrence instead of
/// padding the format-visible mixer width.  Zero-input chunks with all power in
/// the proven fixed-point range are skipped exactly.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn train_update_precond_canonical_i16_u32(
    weights: &mut [i16],
    power: &mut [u32],
    inputs: &[i16],
    err: i32,
) {
    assert_eq!(weights.len(), inputs.len());
    assert_eq!(power.len(), inputs.len());
    let vec_len = inputs.len() & !7;
    unsafe {
        let err2 = vdupq_n_s32(err.wrapping_mul(2));
        for i in (0..vec_len).step_by(8) {
            let t8 = vld1q_s16(inputs.as_ptr().add(i));
            // A chunk with eight exactly-zero inputs can affect only the power
            // recurrence.  If all eight power values have already decayed to the
            // proven integer fixed-point range (<=496), the recurrence is an
            // exact no-op and the entire chunk can be skipped.  If some power is
            // live, update power without doing reciprocal/training work.  This
            // chunk-level form preserves vector throughput and avoids the scalar
            // lane-walk overhead of fine-grained skipping.
            let has_input = vmaxvq_s16(t8) != 0 || vminvq_s16(t8) != 0;
            let tlo = vmovl_s16(vget_low_s16(t8));
            let thi = vmovl_s16(vget_high_s16(t8));
            let pp = power.as_mut_ptr().add(i);
            let plo = vld1q_u32(pp);
            let phi = vld1q_u32(pp.add(4));
            if !has_input {
                let pmax = vmaxvq_u32(vmaxq_u32(plo, phi));
                if pmax <= 496 {
                    continue;
                }
                let nplo = precond_power_next4(plo, tlo);
                let nphi = precond_power_next4(phi, thi);
                vst1q_u32(pp, nplo);
                vst1q_u32(pp.add(4), nphi);
                continue;
            }
            let nplo = precond_power_next4(plo, tlo);
            let nphi = precond_power_next4(phi, thi);
            vst1q_u32(pp, nplo);
            vst1q_u32(pp.add(4), nphi);
            let invlo = precond_rsqrt_inv4(nplo);
            let invhi = precond_rsqrt_inv4(nphi);
            let efflo = precond_effective4(tlo, invlo);
            let effhi = precond_effective4(thi, invhi);
            let wp = weights.as_mut_ptr().add(i);
            let w = vld1q_s16(wp);
            vst1q_s16(wp, train_effective8(w, efflo, effhi, err2));
        }
    }
    if vec_len != inputs.len() {
        let params = canonical_precond_params();
        for i in vec_len..inputs.len() {
            let input = inputs[i] as i32;
            crate::precond::update_power_state(&params, &mut power[i], input);
            if input != 0 {
                let inv = crate::precond::inverse_denominator_for_params(&params, power[i]);
                let effective =
                    crate::precond::normalized_input_with_inv(&params, input, inv as i64);
                train_one_effective_scalar(&mut weights[i], effective, err);
            }
        }
    }
}

/// Exact reduced-frequency preconditioned training used by the raw stride
/// research modes.  On a refresh visit this performs the canonical power/rsqrt
/// recurrence and additionally stores the exact inverse denominators.  On a
/// non-refresh visit power state is untouched and the cached inverse is used.
/// Fully zero-input chunks are exact no-ops on non-refresh visits.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn train_update_precond_stride_i16_u32(
    weights: &mut [i16],
    power: &mut [u32],
    inv_cache: &mut [u32],
    inputs: &[i16],
    err: i32,
    refresh: bool,
) {
    assert_eq!(weights.len(), inputs.len());
    assert_eq!(power.len(), inputs.len());
    assert_eq!(inv_cache.len(), inputs.len());
    let vec_len = inputs.len() & !7;
    unsafe {
        let err2 = vdupq_n_s32(err.wrapping_mul(2));
        for i in (0..vec_len).step_by(8) {
            let t8 = vld1q_s16(inputs.as_ptr().add(i));
            let has_input = vmaxvq_s16(t8) != 0 || vminvq_s16(t8) != 0;
            if !refresh && !has_input {
                continue;
            }
            let tlo = vmovl_s16(vget_low_s16(t8));
            let thi = vmovl_s16(vget_high_s16(t8));
            let wp = weights.as_mut_ptr().add(i);
            if !refresh {
                let ip = inv_cache.as_ptr().add(i);
                let invlo = vld1q_u32(ip);
                let invhi = vld1q_u32(ip.add(4));
                let efflo = precond_effective4(tlo, invlo);
                let effhi = precond_effective4(thi, invhi);
                let w = vld1q_s16(wp);
                vst1q_s16(wp, train_effective8(w, efflo, effhi, err2));
                continue;
            }
            let pp = power.as_mut_ptr().add(i);
            let plo = vld1q_u32(pp);
            let phi = vld1q_u32(pp.add(4));
            if !has_input {
                let pmax = vmaxvq_u32(vmaxq_u32(plo, phi));
                if pmax <= 496 {
                    continue;
                }
                let nplo = precond_power_next4(plo, tlo);
                let nphi = precond_power_next4(phi, thi);
                vst1q_u32(pp, nplo);
                vst1q_u32(pp.add(4), nphi);
                let invlo = precond_rsqrt_inv4(nplo);
                let invhi = precond_rsqrt_inv4(nphi);
                let cp = inv_cache.as_mut_ptr().add(i);
                vst1q_u32(cp, invlo);
                vst1q_u32(cp.add(4), invhi);
                continue;
            }
            let nplo = precond_power_next4(plo, tlo);
            let nphi = precond_power_next4(phi, thi);
            vst1q_u32(pp, nplo);
            vst1q_u32(pp.add(4), nphi);
            let invlo = precond_rsqrt_inv4(nplo);
            let invhi = precond_rsqrt_inv4(nphi);
            let cp = inv_cache.as_mut_ptr().add(i);
            vst1q_u32(cp, invlo);
            vst1q_u32(cp.add(4), invhi);
            let efflo = precond_effective4(tlo, invlo);
            let effhi = precond_effective4(thi, invhi);
            let w = vld1q_s16(wp);
            vst1q_s16(wp, train_effective8(w, efflo, effhi, err2));
        }
    }
    if vec_len != inputs.len() {
        let params = canonical_precond_params();
        for i in vec_len..inputs.len() {
            let input = inputs[i] as i32;
            let inv = if refresh {
                crate::precond::update_power_state(&params, &mut power[i], input);
                let inv = crate::precond::inverse_denominator_for_params(&params, power[i]);
                inv_cache[i] = inv;
                inv
            } else {
                if input == 0 {
                    continue;
                }
                inv_cache[i]
            };
            if input != 0 {
                let effective =
                    crate::precond::normalized_input_with_inv(&params, input, inv as i64);
                train_one_effective_scalar(&mut weights[i], effective, err);
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::train_delta_for_test;
    use crate::precond::{
        preconditioned_effective_input, DenominatorMode, PrecondParams, PrecondRule, BETA_0_999_Q15,
    };

    fn next_rng(x: &mut u32) -> u32 {
        *x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        *x >> 8
    }

    fn scalar_train(weights: &mut [i16], inputs: &[i16], err: i32) {
        for i in 0..weights.len() {
            let wt = weights[i] as i32 + train_delta_for_test(inputs[i] as i32, err);
            weights[i] = wt.clamp(-32768, 32767) as i16;
        }
    }

    fn canonical_params() -> PrecondParams {
        PrecondParams {
            rule: PrecondRule::RmsProp {
                beta_q15: BETA_0_999_Q15,
            },
            ref_input_q8: 256,
            eps_input_q8: 128,
            denominator_mode: DenominatorMode::RsqrtLutVarianceFloor,
        }
    }

    fn scalar_precond(weights: &mut [i16], power: &mut [u32], inputs: &[i16], err: i32) {
        let params = canonical_params();
        for i in 0..weights.len() {
            let eff = preconditioned_effective_input(&params, &mut power[i], inputs[i] as i32);
            let wt = weights[i] as i32 + train_delta_for_test(eff, err);
            weights[i] = wt.clamp(-32768, 32767) as i16;
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn scalar_stride_precond(
        weights: &mut [i16],
        power: &mut [u32],
        inv_cache: &mut [u32],
        inputs: &[i16],
        err: i32,
        refresh: bool,
    ) {
        let params = canonical_params();
        for i in 0..weights.len() {
            let input = inputs[i] as i32;
            let inv = if refresh {
                crate::precond::update_power_state(&params, &mut power[i], input);
                let inv = crate::precond::inverse_denominator_for_params(&params, power[i]);
                inv_cache[i] = inv;
                inv
            } else {
                if input == 0 {
                    continue;
                }
                inv_cache[i]
            };
            if input != 0 {
                let eff = crate::precond::normalized_input_with_inv(&params, input, inv as i64);
                let wt = weights[i] as i32 + train_delta_for_test(eff, err);
                weights[i] = wt.clamp(-32768, 32767) as i16;
            }
        }
    }

    #[test]
    fn dot_pairs_matches_scalar_randomized() {
        let mut rng = 0x13579bdf;
        for case in 0..512 {
            let mut inputs = [0i16; 96];
            let mut weights = [0i16; 96];
            for i in 0..96 {
                inputs[i] = ((next_rng(&mut rng) % 4095) as i32 - 2047) as i16;
                weights[i] = ((next_rng(&mut rng) % 65_535) as i32 - 32767) as i16;
            }
            let mut reference = 0i32;
            for i in (0..96).step_by(2) {
                reference = reference.wrapping_add(
                    (inputs[i] as i32 * weights[i] as i32
                        + inputs[i + 1] as i32 * weights[i + 1] as i32)
                        >> 8,
                );
            }
            assert_eq!(
                reference,
                dot_pairs_i16_q8(&inputs, &weights),
                "case {case}"
            );
        }
    }

    #[test]
    fn train_update_matches_scalar_randomized() {
        let mut rng = 0x12345678;
        for case in 0..256 {
            let n = if case % 3 == 0 { 96 } else { 8 + (case % 11) };
            let mut inputs = vec![0i16; n];
            let mut w0 = vec![0i16; n];
            for i in 0..n {
                inputs[i] = ((next_rng(&mut rng) % 4095) as i32 - 2047) as i16;
                if (case + i) % 7 == 0 {
                    inputs[i] = 0;
                }
                w0[i] = ((next_rng(&mut rng) % 65535) as i32 - 32767) as i16;
            }
            let err = (next_rng(&mut rng) % 57345) as i32 - 28672;
            let mut ws = w0.clone();
            let mut wv = w0;
            scalar_train(&mut ws, &inputs, err);
            train_update_i16(&mut wv, &inputs, err);
            assert_eq!(ws, wv, "train mismatch case {case}");
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn canonical_precond_zero_input_chunks_match_scalar_decay() {
        let inputs = [0i16; 160];
        let mut w0 = [0i16; 160];
        let mut p0 = [0u32; 160];
        let mut rng = 0x243f6a88;
        for i in 0..160 {
            w0[i] = ((next_rng(&mut rng) % 65535) as i32 - 32767) as i16;
            p0[i] = (next_rng(&mut rng) % 4_194_304) as u32;
        }
        // Force some chunks wholly into the exact fixed-point no-op range.
        for i in 0..16 {
            p0[i] = (next_rng(&mut rng) % 497) as u32;
        }
        let err = 23221;
        let mut ws = w0;
        let mut ps = p0;
        let mut wv = w0;
        let mut pv = p0;
        scalar_precond(&mut ws, &mut ps, &inputs, err);
        train_update_precond_canonical_i16_u32(&mut wv, &mut pv, &inputs, err);
        assert_eq!(ws, wv);
        assert_eq!(ps, pv);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn canonical_precond_update_matches_scalar_randomized() {
        let mut rng = 0x9e3779b9;
        for case in 0..512 {
            let mut inputs = [0i16; 160];
            let mut w0 = [0i16; 160];
            let mut p0 = [0u32; 160];
            for i in 0..160 {
                inputs[i] = ((next_rng(&mut rng) % 4095) as i32 - 2047) as i16;
                if (case + i) % 7 == 0 {
                    inputs[i] = 0;
                }
                w0[i] = ((next_rng(&mut rng) % 65535) as i32 - 32767) as i16;
                // Valid invariant range: power is an input-energy EMA whose
                // inputs are stretch outputs bounded by 2047^2.
                p0[i] = next_rng(&mut rng) % 4_190_210;
            }
            let err = (next_rng(&mut rng) % 57345) as i32 - 28672;
            let mut ws = w0;
            let mut wv = w0;
            let mut ps = p0;
            let mut pv = p0;
            scalar_precond(&mut ws, &mut ps, &inputs, err);
            train_update_precond_canonical_i16_u32(&mut wv, &mut pv, &inputs, err);
            assert_eq!(ws, wv, "precond weights mismatch case {case}");
            assert_eq!(ps, pv, "precond power mismatch case {case}");
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn stride_precond_update_matches_scalar_randomized_160_lanes() {
        let params = canonical_params();
        let mut rng = 0x6d2b79f5;
        for case in 0..256 {
            let mut inputs = [0i16; 160];
            let mut w0 = [0i16; 160];
            let mut p0 = [0u32; 160];
            let mut inv0 = [0u32; 160];
            for i in 0..160 {
                inputs[i] = ((next_rng(&mut rng) % 4095) as i32 - 2047) as i16;
                if (case + i) % 5 == 0 {
                    inputs[i] = 0;
                }
                w0[i] = ((next_rng(&mut rng) % 65535) as i32 - 32767) as i16;
                p0[i] = if i % 9 == 0 {
                    next_rng(&mut rng) % 497
                } else {
                    next_rng(&mut rng) % 4_190_210
                };
                // Tests deliberately start from a coherent cache, exactly like
                // production rows whose cache is initialized/refreshed with the
                // corresponding power state.
                inv0[i] = crate::precond::inverse_denominator_for_params(&params, p0[i]);
            }
            let err = (next_rng(&mut rng) % 57345) as i32 - 28672;
            let refresh = case % 2 == 0;
            let mut ws = w0;
            let mut wv = w0;
            let mut ps = p0;
            let mut pv = p0;
            let mut is = inv0;
            let mut iv = inv0;
            scalar_stride_precond(&mut ws, &mut ps, &mut is, &inputs, err, refresh);
            train_update_precond_stride_i16_u32(&mut wv, &mut pv, &mut iv, &inputs, err, refresh);
            assert_eq!(ws, wv, "stride weights mismatch case {case}");
            assert_eq!(ps, pv, "stride power mismatch case {case}");
            assert_eq!(is, iv, "stride inverse-cache mismatch case {case}");
        }
    }
}
