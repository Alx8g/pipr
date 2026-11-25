//! Deterministic fixed-point RMSProp preconditioning for the integer mixer.
//!
//! This is the production subset of p45-precond.  The reciprocal-square-root
//! implementation is table-driven integer arithmetic: no floating point,
//! division instruction, or host-specific transcendental operation enters the
//! codec path.

pub const Q15_ONE: i64 = 32768;

/// Q15 approximations required by the measured H2 rule.  32735/32768 is the
/// nearest representation of beta=0.999.
pub const BETA_0_999_Q15: i64 = 32735;

pub(crate) const RSQRT_LUT_BASE: usize = 256;
pub(crate) const RSQRT_LUT_LEN: usize = 768;

const fn isqrt_u64_const(x: u64) -> u64 {
    // Const inputs are n << 40 for n < 1024, whose square root is below 2^25.
    let mut lo = 0u64;
    let mut hi = 1u64 << 25;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if mid * mid <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

const fn make_rsqrt_lut() -> [u32; RSQRT_LUT_LEN] {
    let mut out = [0u32; RSQRT_LUT_LEN];
    let mut i = 0usize;
    while i < RSQRT_LUT_LEN {
        let n = (RSQRT_LUT_BASE + i) as u64;
        // Approximately 2^20/sqrt(n), but using the real square root of the
        // Q8 significand rather than isqrt(n).  See p45 PRECOND_RESULTS.md:
        // the naive isqrt(n) form is several percent high between powers of two.
        let root_scaled = isqrt_u64_const(n << 40);
        out[i] = (((1u64 << 40) + root_scaled / 2) / root_scaled) as u32;
        i += 1;
    }
    out
}

pub(crate) static RSQRT_LUT: [u32; RSQRT_LUT_LEN] = make_rsqrt_lut();

/// Fixed-point reciprocal square root for a variance stored in Q16 units.
///
/// Mixer inputs `t` are Q8 logits, so their squares are Q16 variances.  The
/// return value approximates `(256/sqrt(v))` in Q15.  For example, when
/// `v=256^2`, the exact return value is 32768.
#[inline]
pub fn rsqrt_inverse_q15(v: u64) -> u32 {
    if v == 0 {
        return u32::MAX;
    }
    let floor_log2 = 63 - v.leading_zeros();
    let even_exp = floor_log2 & !1;
    let norm = if even_exp >= 8 {
        v >> (even_exp - 8)
    } else {
        v << (8 - even_exp)
    } as usize;
    debug_assert!((RSQRT_LUT_BASE..RSQRT_LUT_BASE + RSQRT_LUT_LEN).contains(&norm));
    let base = RSQRT_LUT[norm - RSQRT_LUT_BASE];
    let half_exp = even_exp / 2;
    let shift = 7i32 - half_exp as i32;
    if shift >= 0 {
        base.checked_shl(shift as u32).unwrap_or(u32::MAX)
    } else {
        let right = (-shift) as u32;
        if right >= 32 {
            0
        } else {
            (base + (1u32 << (right - 1))) >> right
        }
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn round_shift_signed(value: i64, shift: u32) -> i64 {
    debug_assert!(shift > 0);
    let half = 1i64 << (shift - 1);
    if value >= 0 {
        (value + half) >> shift
    } else {
        -((-value + half) >> shift)
    }
}

/// RMSProp family selector.  Sgd is the exact paq update and is not normally
/// installed in the production preconditioner slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrecondRule {
    Sgd,
    RmsProp { beta_q15: i64 },
}

/// Whether the normalized-input denominator is the implementable LUT form.
/// p45 measured an exact-square-root diagnostic as well; it is intentionally
/// not part of the production codec because exact division/square roots are
/// not the accepted hot-path rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenominatorMode {
    RsqrtLutVarianceFloor,
}

#[derive(Clone, Copy, Debug)]
pub struct PrecondParams {
    pub rule: PrecondRule,
    /// Reference input magnitude in Q8 units.  A perfectly normalized input
    /// receives the same effective magnitude as a baseline input of this size.
    pub ref_input_q8: i32,
    /// Epsilon amplitude in Q8 input units, squared into a variance floor.
    pub eps_input_q8: i32,
    pub denominator_mode: DenominatorMode,
}

#[inline]
pub(crate) fn normalized_input_with_inv(params: &PrecondParams, t: i32, inv: i64) -> i32 {
    let product = t as i64 * inv;
    if params.ref_input_q8 == 256 {
        // Exact nested-rounding collapse for the canonical reference magnitude.
        // For positive x=t*inv,
        //
        //   floor((floor((x+128)/256) + 64)/128)
        //   = floor((x+128+64*256)/(256*128))
        //   = floor((x+16512)/32768)
        //
        // because the inner-floor fractional part is always <1 and therefore
        // cannot cross an outer multiple of 128.  The negative side is
        // sign-symmetric in both forms.  This removes one rounded scaling stage
        // without changing any output value.
        let magnitude = if product >= 0 { product } else { -product };
        let collapsed = (magnitude + 16_512) >> 15;
        return (if product < 0 { -collapsed } else { collapsed }) as i32;
    }
    // Generic reference form: inv is (256/sqrt(v+eps^2)) in Q15.  First form
    // the dimensionless input ratio in Q15, then rescale it to the reference
    // magnitude.
    let ratio_q15 = round_shift_signed(product, 8);
    round_shift_signed(params.ref_input_q8 as i64 * ratio_q15, 15) as i32
}

#[inline]
fn rsqrt_inverse_q15_eps128(power: u32) -> u32 {
    // Canonical epsilon supplies a variance floor of 128^2=2^14.  Therefore v
    // is never zero, its even exponent is at least 14, significand normalization
    // is always a right shift, and the output correction is always a right shift
    // by zero or more.  These are exact consequences of the integer floor, not
    // approximations.  `(1<<right)>>1` is zero when right=0 and otherwise exactly
    // the scalar rounding addend.
    let v = power as u64 + 128u64 * 128;
    debug_assert!(v >= 16_384);
    let floor_log2 = 63 - v.leading_zeros();
    let even_exp = floor_log2 & !1;
    debug_assert!(even_exp >= 14);
    let norm = (v >> (even_exp - 8)) as usize;
    debug_assert!((RSQRT_LUT_BASE..RSQRT_LUT_BASE + RSQRT_LUT_LEN).contains(&norm));
    let base = RSQRT_LUT[norm - RSQRT_LUT_BASE];
    let right = even_exp / 2 - 7;
    let rounding = (1u32 << right) >> 1;
    (base + rounding) >> right
}

#[inline]
pub(crate) fn inverse_denominator_for_params(params: &PrecondParams, power: u32) -> u32 {
    let eps = params.eps_input_q8.max(0) as i64;
    match params.denominator_mode {
        DenominatorMode::RsqrtLutVarianceFloor => {
            if eps == 128 {
                rsqrt_inverse_q15_eps128(power)
            } else {
                let eps_var = (eps * eps) as u64;
                rsqrt_inverse_q15((power as u64).saturating_add(eps_var))
            }
        }
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn normalized_input_for_params(params: &PrecondParams, t: i32, power: u32) -> i32 {
    if t == 0 {
        return 0;
    }
    let inv = inverse_denominator_for_params(params, power) as i64;
    normalized_input_with_inv(params, t, inv)
}

/// Whether a zero-valued input leaves the RMSProp power state bit-identical.
///
/// With inc=0 the recurrence is exactly
/// `p + floor((Q/2 - (Q-beta)*p) / Q)`.  The correction term is zero whenever
/// `0 <= Q/2 - (Q-beta)*p < Q`.  For nonnegative power and canonical beta
/// 32735/32768 this is exactly `p <= floor(16384/33) = 496`.  This is a proof
/// about the integer recurrence, not a numerical approximation.
#[inline]
#[allow(dead_code)]
pub(crate) fn zero_input_power_is_fixed(params: &PrecondParams, power: u32) -> bool {
    match params.rule {
        PrecondRule::RmsProp { beta_q15 } => {
            let one_minus = Q15_ONE - beta_q15;
            if one_minus == 0 {
                return true;
            }
            if one_minus < 0 {
                return false;
            }
            (power as u64) <= ((Q15_ONE / 2) as u64) / (one_minus as u64)
        }
        PrecondRule::Sgd => true,
    }
}

/// Advance the RMSProp input-power recurrence by one sample.  Returns whether
/// the integer state changed.  The zero-input/zero-power exit is exactly
/// equivalent to a dense decay step because zero remains zero.
#[inline]
pub(crate) fn update_power_state(params: &PrecondParams, power_state: &mut u32, t: i32) -> bool {
    if t == 0 && *power_state == 0 {
        return false;
    }
    match params.rule {
        PrecondRule::RmsProp { beta_q15 } => {
            let old = *power_state;
            let inc = (t as i64 * t as i64) as u64;
            let one_minus = Q15_ONE - beta_q15;
            // beta = Q15 - one_minus, so
            //
            //   (beta*p + one_minus*inc + Q15/2) >> 15
            //   = p + ((one_minus*(inc-p) + Q15/2) >> 15)
            //
            // exactly in integer floor arithmetic.  The rewritten form avoids
            // the wide beta*p multiplication; for canonical beta the remaining
            // constant multiply is by 33.  Arithmetic shift is required because
            // the correction is negative whenever inc<p.
            let correction = (one_minus * (inc as i64 - old as i64) + (Q15_ONE / 2)) >> 15;
            *power_state = (old as i64 + correction) as u32;
            *power_state != old
        }
        PrecondRule::Sgd => false,
    }
}

/// Update one coordinate's input-power state and return the effective input
/// used in the paq training delta.
#[inline]
#[allow(dead_code)]
pub(crate) fn preconditioned_effective_input(
    params: &PrecondParams,
    power_state: &mut u32,
    t: i32,
) -> i32 {
    match params.rule {
        PrecondRule::RmsProp { .. } => {
            update_power_state(params, power_state, t);
            if t != 0 {
                normalized_input_for_params(params, t, *power_state)
            } else {
                0
            }
        }
        PrecondRule::Sgd => t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rsqrt_lut_exact_power_of_two_variances() {
        assert_eq!(rsqrt_inverse_q15(256u64 * 256), 32768);
        assert_eq!(rsqrt_inverse_q15(512u64 * 512), 16384);
        assert_eq!(rsqrt_inverse_q15(2048u64 * 2048), 4096);
    }

    #[test]
    fn rsqrt_lut_uses_real_significand_roots() {
        assert_eq!(rsqrt_inverse_q15(81_920), 29_309);
        assert_eq!(rsqrt_inverse_q15(1_000_000), 8_391);
        assert_eq!(rsqrt_inverse_q15(1_183_738), 7_724);
    }

    #[test]
    fn signed_round_shift_is_symmetric() {
        assert_eq!(round_shift_signed(127, 8), 0);
        assert_eq!(round_shift_signed(128, 8), 1);
        assert_eq!(round_shift_signed(-127, 8), 0);
        assert_eq!(round_shift_signed(-128, 8), -1);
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

    #[test]
    fn canonical_nested_rounding_collapse_matches_reference() {
        let params = canonical_params();
        let reference = |product: i64| {
            let ratio = round_shift_signed(product, 8);
            round_shift_signed(256 * ratio, 15) as i32
        };
        // Dense boundary scan around the merged decision lattice.
        for k in -2048..=2048 {
            for d in -260..=260 {
                let x = k * 32768 + d;
                let collapsed = {
                    let mag = if x >= 0 { x } else { -x };
                    let v = (mag + 16_512) >> 15;
                    if x < 0 {
                        -v
                    } else {
                        v
                    }
                };
                assert_eq!(collapsed as i32, reference(x), "x {x}");
            }
        }
        // Random canonical-domain products: |t|<=2047 and the eps-floored
        // reciprocal denominator keep products well inside this range.
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..100_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((state as i64) >> 17) % (1i64 << 31);
            for inv in [1i64, 8_391, 32_768, 65_536] {
                let t = (x / inv).clamp(-2048, 2048) as i32;
                let product = t as i64 * inv;
                assert_eq!(
                    normalized_input_with_inv(&params, t, inv),
                    reference(product),
                    "product {product}"
                );
            }
        }
    }

    #[test]
    fn eps128_rsqrt_specialization_matches_generic() {
        for power in [
            0u32,
            1,
            496,
            4096,
            65_536,
            1_000_000,
            2047u32 * 2047,
            u32::MAX - (128 * 128) - 1,
        ] {
            assert_eq!(
                rsqrt_inverse_q15_eps128(power),
                rsqrt_inverse_q15(power as u64 + 128 * 128),
                "power {power}"
            );
        }
        let mut state = 0x243f_6a88_85a3_08d3u64;
        for _ in 0..100_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Dense coverage of the canonical small-power regime plus sparse
            // high-exponent cases.
            let power = if state & 1 == 0 {
                ((state >> 13) % (8 << 20)) as u32
            } else {
                (state >> 32) as u32
            };
            assert_eq!(
                rsqrt_inverse_q15_eps128(power),
                rsqrt_inverse_q15(power as u64 + 128 * 128),
                "power {power}"
            );
        }
    }

    #[test]
    fn power_recurrence_rewrite_matches_reference_two_product_form() {
        let params = canonical_params();
        let beta = BETA_0_999_Q15;
        let one_minus = Q15_ONE - beta;
        let mut xorshift = 0x9e3779b97f4a7c15u64;
        for _ in 0..100_000 {
            xorshift ^= xorshift << 13;
            xorshift ^= xorshift >> 7;
            xorshift ^= xorshift << 17;
            let t = ((xorshift % 4096) as i32) - 2048;
            let mut power = ((xorshift >> 16) % (2047 * 2047 + 1)) as u32;
            let old = power;
            let inc = (t as i64 * t as i64) as u64;
            let reference =
                ((beta * old as i64 + one_minus * inc as i64 + (Q15_ONE / 2)) >> 15) as u32;
            update_power_state(&params, &mut power, t);
            assert_eq!(power, reference, "old {old} input {t}");
        }
    }

    #[test]
    fn zero_input_fixed_point_bound_is_exact() {
        let params = canonical_params();
        assert!(zero_input_power_is_fixed(&params, 496));
        assert!(!zero_input_power_is_fixed(&params, 497));
        for power in [0u32, 1, 495, 496, 497, 4096, 2047 * 2047] {
            let mut p = power;
            update_power_state(&params, &mut p, 0);
            if power <= 496 {
                assert_eq!(p, power);
            } else {
                assert!(p < power);
            }
        }
    }
}
