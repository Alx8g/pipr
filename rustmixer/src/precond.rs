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
#[allow(dead_code)]
pub(crate) fn normalized_input_for_params(params: &PrecondParams, t: i32, power: u64) -> i32 {
    if t == 0 {
        return 0;
    }
    let eps = params.eps_input_q8.max(0) as i64;
    match params.denominator_mode {
        DenominatorMode::RsqrtLutVarianceFloor => {
            let eps_var = (eps * eps) as u64;
            let inv = rsqrt_inverse_q15(power.saturating_add(eps_var)) as i64;
            // inv is (256/sqrt(v+eps^2)) in Q15.  First form the dimensionless
            // input ratio in Q15, then rescale it to the reference magnitude.
            let ratio_q15 = round_shift_signed(t as i64 * inv, 8);
            round_shift_signed(params.ref_input_q8 as i64 * ratio_q15, 15) as i32
        }
    }
}

/// Update one coordinate's input-power state and return the effective input
/// used in the paq training delta.  The early zero-power exit is exactly
/// equivalent to a dense RMSProp decay step because zero remains zero.
#[inline]
#[allow(dead_code)]
pub(crate) fn preconditioned_effective_input(
    params: &PrecondParams,
    power_state: &mut u32,
    t: i32,
) -> i32 {
    if t == 0 && *power_state == 0 {
        return 0;
    }
    match params.rule {
        PrecondRule::RmsProp { beta_q15 } => {
            let inc = (t as i64 * t as i64) as u64;
            let one_minus = Q15_ONE - beta_q15;
            *power_state =
                ((beta_q15 * (*power_state) as i64 + one_minus * inc as i64 + (Q15_ONE / 2)) >> 15)
                    as u32;
            if t != 0 {
                normalized_input_for_params(params, t, *power_state as u64)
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
}
