// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Kahan `Mindless.pdf` & SIAM SISC/SIMAX Numerical Safety Primitives (`no_std`).
//!
//! Implements peer-reviewed, cancellation-free numerical kernels addressing
//! failure modes identified in Kahan's *How Futile are Mindless Assessments of
//! Roundoff in Floating-Point Computation?* and SIAM SISC/SIMAX literature:
//!
//! - **Blue (1978) / Kahan Sec.1**: [`blue_norm2`] - overflow/underflow-free
//!   exact power-of-two scaled Euclidean norm across the entire IEEE-754 range
//!   (including `1e308` and subnormals `1e-320`).
//! - **Kahan Sec.12**: [`angle_rad`], [`acute_angle_rad`] - singularity-free
//!   `2 * atan2(|| ||y|| x - ||x|| y ||, || ||y|| x + ||x|| y ||)` with full
//!   53-bit precision down to `1e-16` rad (where `acos(dot)` loses half its bits).
//! - **Knyazev & Argentati (SIAM SISC 2002, DOI: 10.1137/S1064827500377332)**:
//!   [`subspace_angles_rad`] - sine/cosine hybrid principal angles between
//!   orthonormal subspaces `Q_A`, `Q_B`.
//! - **Machler (2012) & Kahan Sec.6/Sec.8**: [`log1mexp`], [`log_sinh_positive`],
//!   [`asinc_certified`], [`asinc_deriv_certified`] - cancellation-free
//!   `ln(1 - exp(-a))`, `ln(sinh(x))`, and `arccos(x) / sqrt((1-x)(1+x))` + analytic derivative.
//! - **Chan, Golub & LeVeque (1983) / Higham *ASNA* Sec.1.9**: [`WelfordState`],
//!   [`welford_stats`], [`chan_merge`] - guaranteed non-negative single-pass
//!   and parallel variance decomposition.
//! - **Higham, Pranesh & Zounon (SIAM SISC 2019, DOI: 10.1137/18M1229511)**:
//!   [`ruiz_equilibrate`] - two-sided diagonal equilibration `D_r A D_c`.
//! - **Rump, Ogita & Oishi (SIAM SISC 2008/2009) & Blanchard, Higham & Mary
//!   (SIAM SISC 2020, DOI: 10.1137/19M1257780)**: [`fast_acc_sum`],
//!   [`exact_sum_sign`], [`fab_sum`].
//! - **Kahan (2004) / Higham *ASNA* Sec.1.8**: [`solve_quadratic_real`] -
//!   EFT-compensated discriminant + Citardauq roots.
//! - **Kahan (2000)**: [`kahan_triangle_area`] - needle-like triangle Heron area
//!   with overflow/underflow scaling.
//! - **Graillat, Langlois & Louvet (2009)**: [`comp_horner`] - EFT-compensated
//!   Horner polynomial evaluation (~106-bit effective intermediate precision).
//! - **Baudin & Smith (2012, arXiv:1210.4539)**: [`robust_complex_div`] -
//!   overflow/underflow-safe complex division.
//! - **Anderson (ACM TOMS 2017, Algorithm 978, DOI: 10.1145/3061665)**:
//!   [`safe_givens`] - safe-scaled Givens rotation (`DLARTG`).
//! - **Bjorck & Paige (SIAM SIMAX 1992) / Giraud, Gratton & Langou (2005)**:
//!   [`mgs2_reorthogonalize`] - two-pass DGKS reorthogonalized MGS with
//!   `O(u)` orthogonality even for `kappa(A) ~ 1e12`.

use alloc::vec;
use alloc::vec::Vec;

use crate::eft::{
    Sum2, dot2, fma_dispatch, reduce_lanes4, reduce_lanes8, reduce_lanes16, two_prod, two_prod_fma,
    two_sum,
};
use crate::elem::{
    LN2_HI, LN2_LO, atan_certified, copysign_f64, exp_fine_dd, exp_inline, expm1_dd, ln_dd, ln1p_dd,
};
use crate::repro::ReproAcc;

const PI: f64 = core::f64::consts::PI;
const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;
const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

#[cfg(any(test, not(feature = "std")))]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let bl = 128 - n.leading_zeros();
    let mut x = 1u128 << bl.div_ceil(2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            break;
        }
        x = y;
    }
    while x > n / x {
        x -= 1;
    }
    while x < u128::MAX && (x + 1) <= n / (x + 1) {
        x += 1;
    }
    x
}

#[cfg(any(test, not(feature = "std")))]
fn sqrt_f64_software(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    if x < 0.0 {
        return -f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let bits = x.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1 << 52) - 1);
    if exp_field == 0 {
        let top = 63 - frac.leading_zeros() as i32;
        let sh = 52 - top;
        let sig = frac << sh;
        sqrt_significand(sig, -1074 - sh)
    } else {
        let sig = frac | (1 << 52);
        sqrt_significand(sig, exp_field - 1023 - 52)
    }
}

#[cfg(any(test, not(feature = "std")))]
fn sqrt_significand(mut sig: u64, mut e: i32) -> f64 {
    if e & 1 != 0 {
        sig <<= 1;
        e -= 1;
    }
    let ext = (sig as u128) << 64;
    let root = isqrt_u128(ext);
    let rem = ext - root * root;
    let bitlen = (128 - root.leading_zeros()) as i32;
    let shift = bitlen - 54;
    let (sig54, sticky) = if shift > 0 {
        let low = root & ((1u128 << shift) - 1);
        ((root >> shift) as u64, low != 0 || rem != 0)
    } else if shift < 0 {
        ((root as u64) << (-shift as u32), rem != 0)
    } else {
        (root as u64, rem != 0)
    };
    let round_bit = (sig54 & 1) != 0;
    let mut sig53 = sig54 >> 1;
    if round_bit && (sticky || (sig53 & 1) == 1) {
        sig53 += 1;
    }
    let mut unbiased = e / 2 + shift + 21;
    if sig53 >= (1 << 53) {
        sig53 >>= 1;
        unbiased += 1;
    }
    pack_sig(sig53, unbiased)
}

#[cfg(any(test, not(feature = "std")))]
fn pack_sig(sig53: u64, unbiased: i32) -> f64 {
    if unbiased > 1023 {
        return f64::INFINITY;
    }
    if unbiased >= -1022 {
        let frac = sig53 & ((1 << 52) - 1);
        let bits = (((unbiased + 1023) as u64) << 52) | frac;
        return f64::from_bits(bits);
    }
    let rshift = (-1022 - unbiased) as u32;
    if rshift >= 64 {
        return 0.0;
    }
    if rshift == 0 {
        return f64::from_bits(sig53 & ((1 << 52) - 1));
    }
    let mut main = sig53 >> rshift;
    let rem = sig53 & ((1u64 << rshift) - 1);
    let half = 1u64 << (rshift - 1);
    if rem > half || (rem == half && (main & 1) == 1) {
        main += 1;
    }
    if main >= (1 << 52) {
        return f64::from_bits(0x0010_0000_0000_0000);
    }
    f64::from_bits(main)
}

/// `no_std` IEEE-754 `sqrt(x)` for `x >= 0`.
#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        sqrt_f64_software(x)
    }
}

/// Exact power-of-two scaling `x * 2^exp`.
///
/// Exponents outside [-1022, 1023] are reduced by multiplying by `2^1023` or
/// `2^{-969}` (53 extra bits) so the final multiply is the only rounding.
#[inline]
pub fn ldexp_f64(x: f64, mut exp: i32) -> f64 {
    if exp == 0 || x == 0.0 || !x.is_finite() {
        return x;
    }
    let mut y = x;
    if exp > 1023 {
        y *= f64::from_bits(0x7fe0_0000_0000_0000);
        exp -= 1023;
        if exp > 1023 {
            y *= f64::from_bits(0x7fe0_0000_0000_0000);
            exp -= 1023;
            if exp > 1023 {
                exp = 1023;
            }
        }
    } else if exp < -1022 {
        let down = f64::from_bits(0x0360_0000_0000_0000);
        y *= down;
        exp += 1022 - 53;
        if exp < -1022 {
            y *= down;
            exp += 1022 - 53;
            if exp < -1022 {
                exp = -1022;
            }
        }
    }
    let scale = f64::from_bits(((exp + 1023) as u64) << 52);
    y * scale
}

/// Unbiased binary exponent `e` of finite nonzero `x` such that `|x| in [0.5, 1) * 2^e`.
#[inline]
pub(crate) fn frexp_exp(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    let exp_raw = ((bits >> 52) & 0x7ff) as i32;
    if exp_raw == 0 {
        // Subnormal: normalize by 2^54 first
        let norm = x.abs() * f64::from_bits(0x4350_0000_0000_0000);
        let e2 = ((norm.to_bits() >> 52) & 0x7ff) as i32;
        (e2 - 1022) - 54
    } else {
        exp_raw - 1022
    }
}

/// `no_std` certified `atan2(y, x)` built on Sollya-certified [`atan_certified`].
#[inline]
pub fn atan2_certified(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if y.is_infinite() {
        if x.is_infinite() {
            return if x > 0.0 {
                copysign_f64(FRAC_PI_4, y)
            } else {
                copysign_f64(3.0 * FRAC_PI_4, y)
            };
        }
        return copysign_f64(FRAC_PI_2, y);
    }
    if x.is_infinite() {
        return if x > 0.0 {
            copysign_f64(0.0, y)
        } else {
            copysign_f64(PI, y)
        };
    }
    if x > 0.0 {
        atan_certified(y / x)
    } else if x < 0.0 {
        if y.is_sign_negative() {
            atan_certified(y / x) - PI
        } else {
            atan_certified(y / x) + PI
        }
    } else if y > 0.0 {
        FRAC_PI_2
    } else if y < 0.0 {
        -FRAC_PI_2
    } else if x.is_sign_negative() {
        copysign_f64(PI, y)
    } else {
        y
    }
}

/// `no_std` `asin(x)` for `|x| <= 1` computed via `atan2_certified(x, sqrt((1-x)*(1+x)))`,
/// avoiding `(1 - x*x)` cancellation near `|x| = 1`.
#[inline]
pub fn asin_certified(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    atan2_certified(x, sqrt_f64((1.0 - x) * (1.0 + x)))
}

/// `no_std` `acos(x)` for `|x| <= 1` computed via `2 * atan2(sqrt(1-x), sqrt(1+x))`,
/// preserving precision near `x = +/-1` and avoiding `1 - x*x` cancellation.
#[inline]
pub fn acos_certified(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    2.0 * atan2_certified(sqrt_f64(1.0 - x), sqrt_f64(1.0 + x))
}

// ============================================================================
// 1. Blue (1978) / Kahan Sec.1: Overflow/Underflow-Free L2 Norm
// ============================================================================

/// Safe unscaled-squaring band `[2^-420, 2^480]` for IEEE-754 binary64:
/// - `maxv <= 2^480` guarantees `n * maxv^2 <= 2^60 * 2^960 = 2^1020 < f64::MAX`,
///   so squaring and accumulation cannot overflow.
/// - `maxv >= 2^-420` guarantees `maxv^2 >= 2^-840`, so every term within the
///   106-bit `Sum2` window (`>= 2^-950`) and its FMA error (`>= 2^-1003`) stays
///   strictly above `f64::MIN_POSITIVE = 2^-1022` (zero subnormal rounding loss).
pub(crate) const NORM_SAFE_MIN: f64 = f64::from_bits(((-420 + 1023) as u64) << 52);
pub(crate) const NORM_SAFE_MAX: f64 = f64::from_bits(((480 + 1023) as u64) << 52);

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn blue_norm2_pass_avx512(x: &[f64]) -> (f64, Sum2) {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd,
        _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_max_pd, _mm512_mul_pd, _mm512_set1_epi64,
        _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_step(p: &mut __m512d, c: &mut __m512d, a: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, a);
            let r = _mm512_fmsub_pd(a, a, h);
            let t = _mm512_add_pd(*p, h);
            let z = _mm512_sub_pd(t, *p);
            let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
            *p = t;
        }
    }

    let n = x.len();
    let ptr = x.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let mut p0 = _mm512_setzero_pd();
    let mut c0 = _mm512_setzero_pd();
    let mut m0 = _mm512_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut p1 = _mm512_setzero_pd();
        let mut c1 = _mm512_setzero_pd();
        let mut m1 = _mm512_setzero_pd();
        while i + 16 <= n {
            let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
            let a1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
            let abs0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
            let abs1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a1), abs_mask));
            m0 = _mm512_max_pd(m0, abs0);
            m1 = _mm512_max_pd(m1, abs1);
            unsafe {
                sq_step(&mut p0, &mut c0, a0);
                sq_step(&mut p1, &mut c1, a1);
            }
            i += 16;
        }
        if i + 8 <= n {
            let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
            let abs0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
            m0 = _mm512_max_pd(m0, abs0);
            unsafe { sq_step(&mut p0, &mut c0, a0) };
            i += 8;
        }
        m0 = _mm512_max_pd(m0, m1);
        let t = _mm512_add_pd(p0, p1);
        let z = _mm512_sub_pd(t, p0);
        let e = _mm512_add_pd(_mm512_sub_pd(p0, _mm512_sub_pd(t, z)), _mm512_sub_pd(p1, z));
        p0 = t;
        c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    } else {
        let a0 = unsafe { _mm512_loadu_pd(ptr) };
        let abs0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        m0 = _mm512_max_pd(m0, abs0);
        unsafe { sq_step(&mut p0, &mut c0, a0) };
        i = 8;
    }

    let mut ma = [0.0_f64; 8];
    let mut pa = [0.0_f64; 8];
    let mut ca = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(ma.as_mut_ptr(), m0);
        _mm512_storeu_pd(pa.as_mut_ptr(), p0);
        _mm512_storeu_pd(ca.as_mut_ptr(), c0);
    }

    let mut maxv = ma[0];
    for &mv in &ma[1..] {
        if mv > maxv {
            maxv = mv;
        }
    }
    let acc0 = reduce_lanes8(pa, ca);
    let mut sum = acc0.raw_sum();
    let mut comp = acc0.raw_comp();
    while i < n {
        let v = unsafe { *ptr.add(i) };
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        let h = v * v;
        let r = v.mul_add(v, -h);
        let (s, q) = two_sum(sum, h);
        sum = s;
        comp += q + r;
        i += 1;
    }
    (maxv, Sum2::from_parts(sum, comp))
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn blue_norm2_pass_avx2_fma(x: &[f64]) -> (f64, Sum2) {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_andnot_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_max_pd,
        _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_step(p: &mut __m256d, c: &mut __m256d, a: __m256d) {
        unsafe {
            let h = _mm256_mul_pd(a, a);
            let r = _mm256_fmsub_pd(a, a, h);
            let t = _mm256_add_pd(*p, h);
            let z = _mm256_sub_pd(t, *p);
            let q = _mm256_add_pd(_mm256_sub_pd(*p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            *c = _mm256_add_pd(*c, _mm256_add_pd(q, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(p0: &mut __m256d, c0: &mut __m256d, p1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*p0, p1);
            let z = _mm256_sub_pd(t, *p0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*p0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(p1, z),
            );
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *p0 = t;
        }
    }

    let n = x.len();
    let ptr = x.as_ptr();
    let sign_mask = _mm256_set1_pd(-0.0);
    let mut p0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    let mut p1 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();
    let mut m0 = _mm256_setzero_pd();
    let mut m1 = _mm256_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut p2 = _mm256_setzero_pd();
        let mut c2 = _mm256_setzero_pd();
        let mut p3 = _mm256_setzero_pd();
        let mut c3 = _mm256_setzero_pd();
        let mut m2 = _mm256_setzero_pd();
        let mut m3 = _mm256_setzero_pd();
        while i + 16 <= n {
            let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
            let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
            let a2 = unsafe { _mm256_loadu_pd(ptr.add(i + 8)) };
            let a3 = unsafe { _mm256_loadu_pd(ptr.add(i + 12)) };
            m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign_mask, a0));
            m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign_mask, a1));
            m2 = _mm256_max_pd(m2, _mm256_andnot_pd(sign_mask, a2));
            m3 = _mm256_max_pd(m3, _mm256_andnot_pd(sign_mask, a3));
            unsafe {
                sq_step(&mut p0, &mut c0, a0);
                sq_step(&mut p1, &mut c1, a1);
                sq_step(&mut p2, &mut c2, a2);
                sq_step(&mut p3, &mut c3, a3);
            }
            i += 16;
        }
        if i + 8 <= n {
            let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
            let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
            m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign_mask, a0));
            m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign_mask, a1));
            unsafe {
                sq_step(&mut p0, &mut c0, a0);
                sq_step(&mut p1, &mut c1, a1);
            }
            i += 8;
        }
        m0 = _mm256_max_pd(m0, m2);
        m1 = _mm256_max_pd(m1, m3);
        unsafe {
            merge_vec(&mut p0, &mut c0, p2, c2);
            merge_vec(&mut p1, &mut c1, p3, c3);
        }
    } else {
        let a0 = unsafe { _mm256_loadu_pd(ptr) };
        let a1 = unsafe { _mm256_loadu_pd(ptr.add(4)) };
        m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign_mask, a0));
        m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign_mask, a1));
        unsafe {
            sq_step(&mut p0, &mut c0, a0);
            sq_step(&mut p1, &mut c1, a1);
        }
        i = 8;
    }

    let m_fin = _mm256_max_pd(m0, m1);
    unsafe { merge_vec(&mut p0, &mut c0, p1, c1) };

    let mut ma = [0.0_f64; 4];
    let mut pa = [0.0_f64; 4];
    let mut ca = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(ma.as_mut_ptr(), m_fin);
        _mm256_storeu_pd(pa.as_mut_ptr(), p0);
        _mm256_storeu_pd(ca.as_mut_ptr(), c0);
    }

    let mut maxv = ma[0];
    for &mv in &ma[1..] {
        if mv > maxv {
            maxv = mv;
        }
    }
    let acc0 = reduce_lanes4(pa, ca);
    let mut sum = acc0.raw_sum();
    let mut comp = acc0.raw_comp();
    while i < n {
        let v = unsafe { *ptr.add(i) };
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        let h = v * v;
        let r = v.mul_add(v, -h);
        let (s, q) = two_sum(sum, h);
        sum = s;
        comp += q + r;
        i += 1;
    }
    (maxv, Sum2::from_parts(sum, comp))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn blue_norm2_pass_neon(x: &[f64]) -> (f64, Sum2) {
    use core::arch::aarch64::{
        float64x2_t, vabsq_f64, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmaxq_f64, vmulq_f64,
        vnegq_f64, vst1q_f64, vsubq_f64,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sq_step(p: &mut float64x2_t, c: &mut float64x2_t, a: float64x2_t) {
        let h = vmulq_f64(a, a);
        let r = vfmaq_f64(vnegq_f64(h), a, a);
        let t = vaddq_f64(*p, h);
        let z = vsubq_f64(t, *p);
        let q = vaddq_f64(vsubq_f64(*p, vsubq_f64(t, z)), vsubq_f64(h, z));
        *c = vaddq_f64(*c, vaddq_f64(q, r));
        *p = t;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn merge_vec(
        p0: &mut float64x2_t,
        c0: &mut float64x2_t,
        p1: float64x2_t,
        c1: float64x2_t,
    ) {
        let t = vaddq_f64(*p0, p1);
        let z = vsubq_f64(t, *p0);
        let e = vaddq_f64(vsubq_f64(*p0, vsubq_f64(t, z)), vsubq_f64(p1, z));
        *c0 = vaddq_f64(*c0, vaddq_f64(e, c1));
        *p0 = t;
    }

    let n = x.len();
    let ptr = x.as_ptr();
    let mut p = [vdupq_n_f64(0.0); 4];
    let mut c = [vdupq_n_f64(0.0); 4];
    let mut m = [vdupq_n_f64(0.0); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut p_hi = [vdupq_n_f64(0.0); 4];
        let mut c_hi = [vdupq_n_f64(0.0); 4];
        let mut m_hi = [vdupq_n_f64(0.0); 4];
        while i + 16 <= n {
            for k in 0..4 {
                let a_lo = unsafe { vld1q_f64(ptr.add(i + 2 * k)) };
                let a_hi = unsafe { vld1q_f64(ptr.add(i + 8 + 2 * k)) };
                m[k] = vmaxq_f64(m[k], vabsq_f64(a_lo));
                m_hi[k] = vmaxq_f64(m_hi[k], vabsq_f64(a_hi));
                unsafe {
                    sq_step(&mut p[k], &mut c[k], a_lo);
                    sq_step(&mut p_hi[k], &mut c_hi[k], a_hi);
                }
            }
            i += 16;
        }
        if i + 8 <= n {
            for k in 0..4 {
                let a_lo = unsafe { vld1q_f64(ptr.add(i + 2 * k)) };
                m[k] = vmaxq_f64(m[k], vabsq_f64(a_lo));
                unsafe { sq_step(&mut p[k], &mut c[k], a_lo) };
            }
            i += 8;
        }
        for k in 0..4 {
            m[k] = vmaxq_f64(m[k], m_hi[k]);
            unsafe { merge_vec(&mut p[k], &mut c[k], p_hi[k], c_hi[k]) };
        }
    } else {
        for k in 0..4 {
            let a_lo = unsafe { vld1q_f64(ptr.add(2 * k)) };
            m[k] = vmaxq_f64(m[k], vabsq_f64(a_lo));
            unsafe { sq_step(&mut p[k], &mut c[k], a_lo) };
        }
        i = 8;
    }

    m[0] = vmaxq_f64(vmaxq_f64(m[0], m[2]), vmaxq_f64(m[1], m[3]));
    let (p2, c2, p3, c3) = (p[2], c[2], p[3], c[3]);
    unsafe {
        merge_vec(&mut p[0], &mut c[0], p2, c2);
        merge_vec(&mut p[1], &mut c[1], p3, c3);
        let (p1, c1) = (p[1], c[1]);
        merge_vec(&mut p[0], &mut c[0], p1, c1);
    }
    let mut ma = [0.0_f64; 2];
    let mut pa = [0.0_f64; 2];
    let mut ca = [0.0_f64; 2];
    unsafe {
        vst1q_f64(ma.as_mut_ptr(), m[0]);
        vst1q_f64(pa.as_mut_ptr(), p[0]);
        vst1q_f64(ca.as_mut_ptr(), c[0]);
    }
    let mut maxv = if ma[1] > ma[0] { ma[1] } else { ma[0] };
    let mut acc = Sum2::from_parts(pa[0], ca[0]);
    acc.merge(Sum2::from_parts(pa[1], ca[1]));
    while i < n {
        let v = unsafe { *ptr.add(i) };
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        acc.add_prod(v, v);
        i += 1;
    }
    (maxv, acc)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn blue_norm2_pass_fma(x: &[f64]) -> (f64, Sum2) {
    let n = x.len();
    if n < 8 {
        let mut maxv = 0.0_f64;
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for &v in x {
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (s, q) = two_sum(sum, h);
            sum = s;
            comp += q + r;
        }
        return (maxv, Sum2::from_parts(sum, comp));
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        let mut maxv = 0.0_f64;
        for k in 0..8 {
            let v = x[k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        let acc0 = reduce_lanes8(p, c);
        let mut sum = acc0.raw_sum();
        let mut comp = acc0.raw_comp();
        for &v in &x[8..] {
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (s, q) = two_sum(sum, h);
            sum = s;
            comp += q + r;
        }
        return (maxv, Sum2::from_parts(sum, comp));
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut maxv = 0.0_f64;
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let v = x[i + k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let v = x[i + k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let acc0 = reduce_lanes16(p, c);
    let mut sum = acc0.raw_sum();
    let mut comp = acc0.raw_comp();
    while i < n {
        let v = x[i];
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        let h = v * v;
        let r = v.mul_add(v, -h);
        let (s, q) = two_sum(sum, h);
        sum = s;
        comp += q + r;
        i += 1;
    }
    (maxv, Sum2::from_parts(sum, comp))
}

#[inline]
fn blue_norm2_pass_scalar(x: &[f64]) -> (f64, Sum2) {
    let n = x.len();
    if n < 8 {
        let mut maxv = 0.0_f64;
        let mut acc = Sum2::new();
        for &v in x {
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            acc.add_prod(v, v);
        }
        return (maxv, acc);
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        let mut maxv = 0.0_f64;
        for k in 0..8 {
            let v = x[k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (h, r) = two_prod_fma(v, v);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        let mut acc = reduce_lanes8(p, c);
        for &v in &x[8..] {
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            acc.add_prod(v, v);
        }
        return (maxv, acc);
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut maxv = 0.0_f64;
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let v = x[i + k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (h, r) = two_prod_fma(v, v);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let v = x[i + k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (h, r) = two_prod_fma(v, v);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let mut acc = reduce_lanes16(p, c);
    while i < n {
        let v = x[i];
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        acc.add_prod(v, v);
        i += 1;
    }
    (maxv, acc)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn blue_norm2_scaled_sum_fma(x: &[f64], exp_max: i32) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &v in x {
        let s = ldexp_f64(v, -exp_max);
        let h = s * s;
        let r = s.mul_add(s, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
    }
    sum + comp
}

#[cold]
fn blue_norm2_scaled(x: &[f64]) -> f64 {
    let mut maxv = 0.0_f64;
    let mut has_inf = false;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        if v.is_infinite() {
            has_inf = true;
        }
        let a = v.abs();
        if a > maxv {
            maxv = a;
        }
    }
    if has_inf {
        return f64::INFINITY;
    }
    if maxv == 0.0 {
        return 0.0;
    }
    let exp_max = frexp_exp(maxv);
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    let sq_sum = if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        unsafe { blue_norm2_scaled_sum_fma(x, exp_max) }
    } else {
        let mut acc = Sum2::new();
        for &v in x {
            let s = ldexp_f64(v, -exp_max);
            acc.add_prod(s, s);
        }
        acc.value()
    };
    #[cfg(not(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma"))))]
    let sq_sum = {
        let mut acc = Sum2::new();
        for &v in x {
            let s = ldexp_f64(v, -exp_max);
            acc.add_prod(s, s);
        }
        acc.value()
    };
    ldexp_f64(sqrt_f64(sq_sum.max(0.0)), exp_max)
}

/// Overflow- and underflow-free Euclidean 2-norm `||x||_2` (Blue 1978 / Kahan Sec.1).
///
/// Runs a single-pass SIMD (AVX-512F / AVX2+FMA / scalar FMA) compensated
/// `Sum2` reduction whenever all entries lie inside the overflow/subnormal-safe
/// band `[2^-420, 2^480]`, and falls back seamlessly to exact power-of-two
/// `ldexp_f64` Blue scaling for extreme magnitudes (`1e308`, subnormals `1e-320`)
/// and non-finite inputs.
#[must_use]
pub fn blue_norm2(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    let (maxv, acc) = if x.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { blue_norm2_pass_avx512(x) }
    } else if x.len() >= 8
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // Safety: runtime check confirmed AVX2 + FMA.
        unsafe { blue_norm2_pass_avx2_fma(x) }
    } else {
        #[cfg(not(target_feature = "fma"))]
        if std::is_x86_feature_detected!("fma") {
            // Safety: runtime check confirmed FMA.
            unsafe { blue_norm2_pass_fma(x) }
        } else {
            blue_norm2_pass_scalar(x)
        }
        #[cfg(target_feature = "fma")]
        {
            blue_norm2_pass_scalar(x)
        }
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (maxv, acc) = if x.len() >= 8 {
        unsafe { blue_norm2_pass_neon(x) }
    } else {
        blue_norm2_pass_scalar(x)
    };
    #[cfg(not(any(
        all(feature = "std", target_arch = "x86_64"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    let (maxv, acc) = blue_norm2_pass_scalar(x);

    if acc.raw_sum().is_finite() && acc.raw_comp().is_finite() {
        if (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&maxv) {
            return sqrt_f64(acc.value().max(0.0));
        }
        if maxv == 0.0 && acc.raw_sum() == 0.0 && acc.raw_comp() == 0.0 {
            return 0.0;
        }
    }
    blue_norm2_scaled(x)
}

/// Batched Euclidean 2-norms for each row of a contiguous row-major `rows x cols`
/// matrix, bit-identical to calling [`blue_norm2`] on every row.
pub fn blue_norm2_rows(data: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    assert_eq!(
        data.len(),
        rows * cols,
        "blue_norm2_rows: data.len() != rows * cols"
    );
    assert_eq!(out.len(), rows, "blue_norm2_rows: out.len() != rows");
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        if rows * cols >= 65_536 && rows > 1 {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                *dst = blue_norm2(&data[r * cols..(r + 1) * cols]);
            });
            return;
        }
    }
    for (r, dst) in out.iter_mut().enumerate() {
        *dst = blue_norm2(&data[r * cols..(r + 1) * cols]);
    }
}

// ============================================================================
// 2. Kahan Sec.12: Singularity-Free Vector Angles (2 * atan2)
// ============================================================================

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn chord_pass_safe_avx512(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd,
        _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_max_pd, _mm512_mul_pd, _mm512_set1_epi64,
        _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_step(p: &mut __m512d, c: &mut __m512d, a: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, a);
            let r = _mm512_fmsub_pd(a, a, h);
            let t = _mm512_add_pd(*p, h);
            let z = _mm512_sub_pd(t, *p);
            let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
            *p = t;
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let sx = _mm512_set1_pd(inv_nx);
    let sy = _mm512_set1_pd(inv_ny);
    let mut pd = _mm512_setzero_pd();
    let mut cd = _mm512_setzero_pd();
    let mut ps = _mm512_setzero_pd();
    let mut cs = _mm512_setzero_pd();
    let mut md = _mm512_setzero_pd();
    let mut ms = _mm512_setzero_pd();

    let mut i = 0usize;
    while i + 8 <= n {
        let ui = _mm512_mul_pd(unsafe { _mm512_loadu_pd(px.add(i)) }, sx);
        let vi = _mm512_mul_pd(unsafe { _mm512_loadu_pd(py.add(i)) }, sy);
        let d = _mm512_sub_pd(ui, vi);
        let s = _mm512_add_pd(ui, vi);
        let abs_d = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(d), abs_mask));
        let abs_s = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(s), abs_mask));
        md = _mm512_max_pd(md, abs_d);
        ms = _mm512_max_pd(ms, abs_s);
        unsafe {
            sq_step(&mut pd, &mut cd, d);
            sq_step(&mut ps, &mut cs, s);
        }
        i += 8;
    }

    let mut mda = [0.0_f64; 8];
    let mut msa = [0.0_f64; 8];
    let mut pda = [0.0_f64; 8];
    let mut cda = [0.0_f64; 8];
    let mut psa = [0.0_f64; 8];
    let mut csa = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(mda.as_mut_ptr(), md);
        _mm512_storeu_pd(msa.as_mut_ptr(), ms);
        _mm512_storeu_pd(pda.as_mut_ptr(), pd);
        _mm512_storeu_pd(cda.as_mut_ptr(), cd);
        _mm512_storeu_pd(psa.as_mut_ptr(), ps);
        _mm512_storeu_pd(csa.as_mut_ptr(), cs);
    }

    if i + 4 <= n {
        for k in 0..4 {
            let ui = unsafe { *px.add(i + k) } * inv_nx;
            let vi = unsafe { *py.add(i + k) } * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > mda[k] {
                mda[k] = ad;
            }
            if as_ > msa[k] {
                msa[k] = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(pda[k], hd);
            pda[k] = td;
            cda[k] += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(psa[k], hs);
            psa[k] = ts;
            csa[k] += qs + rs;
        }
        i += 4;
    }

    let mut max_d = mda[0];
    let mut max_s = msa[0];
    for lane in 1..8 {
        if mda[lane] > max_d {
            max_d = mda[lane];
        }
        if msa[lane] > max_s {
            max_s = msa[lane];
        }
    }
    let d0 = reduce_lanes8(pda, cda);
    let s0 = reduce_lanes8(psa, csa);
    let mut sd = d0.raw_sum();
    let mut c_d = d0.raw_comp();
    let mut ss = s0.raw_sum();
    let mut c_s = s0.raw_comp();
    while i < n {
        let ui = unsafe { *px.add(i) } * inv_nx;
        let vi = unsafe { *py.add(i) } * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        let hd = d * d;
        let rd = d.mul_add(d, -hd);
        let (td, qd) = two_sum(sd, hd);
        sd = td;
        c_d += qd + rd;
        let hs = s * s;
        let rs = s.mul_add(s, -hs);
        let (ts, qs) = two_sum(ss, hs);
        ss = ts;
        c_s += qs + rs;
        i += 1;
    }
    (
        max_d,
        Sum2::from_parts(sd, c_d),
        max_s,
        Sum2::from_parts(ss, c_s),
    )
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn chord_pass_safe_avx2_fma(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_andnot_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_max_pd,
        _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_step(p: &mut __m256d, c: &mut __m256d, a: __m256d) {
        unsafe {
            let h = _mm256_mul_pd(a, a);
            let r = _mm256_fmsub_pd(a, a, h);
            let t = _mm256_add_pd(*p, h);
            let z = _mm256_sub_pd(t, *p);
            let q = _mm256_add_pd(_mm256_sub_pd(*p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            *c = _mm256_add_pd(*c, _mm256_add_pd(q, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(p0: &mut __m256d, c0: &mut __m256d, p1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*p0, p1);
            let z = _mm256_sub_pd(t, *p0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*p0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(p1, z),
            );
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *p0 = t;
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let sign_mask = _mm256_set1_pd(-0.0);
    let sx = _mm256_set1_pd(inv_nx);
    let sy = _mm256_set1_pd(inv_ny);
    let mut pd0 = _mm256_setzero_pd();
    let mut cd0 = _mm256_setzero_pd();
    let mut ps0 = _mm256_setzero_pd();
    let mut cs0 = _mm256_setzero_pd();
    let mut md0 = _mm256_setzero_pd();
    let mut ms0 = _mm256_setzero_pd();

    let mut i = 0usize;
    if n >= 8 {
        let mut pd1 = _mm256_setzero_pd();
        let mut cd1 = _mm256_setzero_pd();
        let mut ps1 = _mm256_setzero_pd();
        let mut cs1 = _mm256_setzero_pd();
        let mut md1 = _mm256_setzero_pd();
        let mut ms1 = _mm256_setzero_pd();
        while i + 8 <= n {
            let ui0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px.add(i)) }, sx);
            let vi0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py.add(i)) }, sy);
            let ui1 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px.add(i + 4)) }, sx);
            let vi1 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py.add(i + 4)) }, sy);
            let d0 = _mm256_sub_pd(ui0, vi0);
            let s0 = _mm256_add_pd(ui0, vi0);
            let d1 = _mm256_sub_pd(ui1, vi1);
            let s1 = _mm256_add_pd(ui1, vi1);
            md0 = _mm256_max_pd(md0, _mm256_andnot_pd(sign_mask, d0));
            ms0 = _mm256_max_pd(ms0, _mm256_andnot_pd(sign_mask, s0));
            md1 = _mm256_max_pd(md1, _mm256_andnot_pd(sign_mask, d1));
            ms1 = _mm256_max_pd(ms1, _mm256_andnot_pd(sign_mask, s1));
            unsafe {
                sq_step(&mut pd0, &mut cd0, d0);
                sq_step(&mut ps0, &mut cs0, s0);
                sq_step(&mut pd1, &mut cd1, d1);
                sq_step(&mut ps1, &mut cs1, s1);
            }
            i += 8;
        }
        if i + 4 <= n {
            let ui0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px.add(i)) }, sx);
            let vi0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py.add(i)) }, sy);
            let d0 = _mm256_sub_pd(ui0, vi0);
            let s0 = _mm256_add_pd(ui0, vi0);
            md0 = _mm256_max_pd(md0, _mm256_andnot_pd(sign_mask, d0));
            ms0 = _mm256_max_pd(ms0, _mm256_andnot_pd(sign_mask, s0));
            unsafe {
                sq_step(&mut pd0, &mut cd0, d0);
                sq_step(&mut ps0, &mut cs0, s0);
            }
            i += 4;
        }
        md0 = _mm256_max_pd(md0, md1);
        ms0 = _mm256_max_pd(ms0, ms1);
        unsafe {
            merge_vec(&mut pd0, &mut cd0, pd1, cd1);
            merge_vec(&mut ps0, &mut cs0, ps1, cs1);
        }
    } else {
        let ui0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px) }, sx);
        let vi0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py) }, sy);
        let d0 = _mm256_sub_pd(ui0, vi0);
        let s0 = _mm256_add_pd(ui0, vi0);
        md0 = _mm256_max_pd(md0, _mm256_andnot_pd(sign_mask, d0));
        ms0 = _mm256_max_pd(ms0, _mm256_andnot_pd(sign_mask, s0));
        unsafe {
            sq_step(&mut pd0, &mut cd0, d0);
            sq_step(&mut ps0, &mut cs0, s0);
        }
        i = 4;
    }

    let mut mda = [0.0_f64; 4];
    let mut msa = [0.0_f64; 4];
    let mut pda = [0.0_f64; 4];
    let mut cda = [0.0_f64; 4];
    let mut psa = [0.0_f64; 4];
    let mut csa = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(mda.as_mut_ptr(), md0);
        _mm256_storeu_pd(msa.as_mut_ptr(), ms0);
        _mm256_storeu_pd(pda.as_mut_ptr(), pd0);
        _mm256_storeu_pd(cda.as_mut_ptr(), cd0);
        _mm256_storeu_pd(psa.as_mut_ptr(), ps0);
        _mm256_storeu_pd(csa.as_mut_ptr(), cs0);
    }

    let mut max_d = mda[0];
    let mut max_s = msa[0];
    for lane in 1..4 {
        if mda[lane] > max_d {
            max_d = mda[lane];
        }
        if msa[lane] > max_s {
            max_s = msa[lane];
        }
    }
    let d0 = reduce_lanes4(pda, cda);
    let s0 = reduce_lanes4(psa, csa);
    let mut sd = d0.raw_sum();
    let mut c_d = d0.raw_comp();
    let mut ss = s0.raw_sum();
    let mut c_s = s0.raw_comp();
    while i < n {
        let ui = unsafe { *px.add(i) } * inv_nx;
        let vi = unsafe { *py.add(i) } * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        let hd = d * d;
        let rd = d.mul_add(d, -hd);
        let (td, qd) = two_sum(sd, hd);
        sd = td;
        c_d += qd + rd;
        let hs = s * s;
        let rs = s.mul_add(s, -hs);
        let (ts, qs) = two_sum(ss, hs);
        ss = ts;
        c_s += qs + rs;
        i += 1;
    }
    (
        max_d,
        Sum2::from_parts(sd, c_d),
        max_s,
        Sum2::from_parts(ss, c_s),
    )
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn chord_pass_safe_neon(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    use core::arch::aarch64::{
        float64x2_t, vabsq_f64, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmaxq_f64, vmulq_f64,
        vnegq_f64, vst1q_f64, vsubq_f64,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sq_step(p: &mut float64x2_t, c: &mut float64x2_t, a: float64x2_t) {
        let h = vmulq_f64(a, a);
        let r = vfmaq_f64(vnegq_f64(h), a, a);
        let t = vaddq_f64(*p, h);
        let z = vsubq_f64(t, *p);
        let q = vaddq_f64(vsubq_f64(*p, vsubq_f64(t, z)), vsubq_f64(h, z));
        *c = vaddq_f64(*c, vaddq_f64(q, r));
        *p = t;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn merge_vec(
        p0: &mut float64x2_t,
        c0: &mut float64x2_t,
        p1: float64x2_t,
        c1: float64x2_t,
    ) {
        let t = vaddq_f64(*p0, p1);
        let z = vsubq_f64(t, *p0);
        let e = vaddq_f64(vsubq_f64(*p0, vsubq_f64(t, z)), vsubq_f64(p1, z));
        *c0 = vaddq_f64(*c0, vaddq_f64(e, c1));
        *p0 = t;
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let sx = vdupq_n_f64(inv_nx);
    let sy = vdupq_n_f64(inv_ny);
    let mut pd = [vdupq_n_f64(0.0); 2];
    let mut cd = [vdupq_n_f64(0.0); 2];
    let mut ps = [vdupq_n_f64(0.0); 2];
    let mut cs = [vdupq_n_f64(0.0); 2];
    let mut md = [vdupq_n_f64(0.0); 2];
    let mut ms = [vdupq_n_f64(0.0); 2];
    let mut i = 0usize;

    if n >= 8 {
        let mut pd_hi = [vdupq_n_f64(0.0); 2];
        let mut cd_hi = [vdupq_n_f64(0.0); 2];
        let mut ps_hi = [vdupq_n_f64(0.0); 2];
        let mut cs_hi = [vdupq_n_f64(0.0); 2];
        let mut md_hi = [vdupq_n_f64(0.0); 2];
        let mut ms_hi = [vdupq_n_f64(0.0); 2];
        while i + 8 <= n {
            for k in 0..2 {
                let ui0 = vmulq_f64(unsafe { vld1q_f64(px.add(i + 2 * k)) }, sx);
                let vi0 = vmulq_f64(unsafe { vld1q_f64(py.add(i + 2 * k)) }, sy);
                let ui1 = vmulq_f64(unsafe { vld1q_f64(px.add(i + 4 + 2 * k)) }, sx);
                let vi1 = vmulq_f64(unsafe { vld1q_f64(py.add(i + 4 + 2 * k)) }, sy);
                let d0 = vsubq_f64(ui0, vi0);
                let s0 = vaddq_f64(ui0, vi0);
                let d1 = vsubq_f64(ui1, vi1);
                let s1 = vaddq_f64(ui1, vi1);
                md[k] = vmaxq_f64(md[k], vabsq_f64(d0));
                ms[k] = vmaxq_f64(ms[k], vabsq_f64(s0));
                md_hi[k] = vmaxq_f64(md_hi[k], vabsq_f64(d1));
                ms_hi[k] = vmaxq_f64(ms_hi[k], vabsq_f64(s1));
                unsafe {
                    sq_step(&mut pd[k], &mut cd[k], d0);
                    sq_step(&mut ps[k], &mut cs[k], s0);
                    sq_step(&mut pd_hi[k], &mut cd_hi[k], d1);
                    sq_step(&mut ps_hi[k], &mut cs_hi[k], s1);
                }
            }
            i += 8;
        }
        if i + 4 <= n {
            for k in 0..2 {
                let ui0 = vmulq_f64(unsafe { vld1q_f64(px.add(i + 2 * k)) }, sx);
                let vi0 = vmulq_f64(unsafe { vld1q_f64(py.add(i + 2 * k)) }, sy);
                let d0 = vsubq_f64(ui0, vi0);
                let s0 = vaddq_f64(ui0, vi0);
                md[k] = vmaxq_f64(md[k], vabsq_f64(d0));
                ms[k] = vmaxq_f64(ms[k], vabsq_f64(s0));
                unsafe {
                    sq_step(&mut pd[k], &mut cd[k], d0);
                    sq_step(&mut ps[k], &mut cs[k], s0);
                }
            }
            i += 4;
        }
        for k in 0..2 {
            md[k] = vmaxq_f64(md[k], md_hi[k]);
            ms[k] = vmaxq_f64(ms[k], ms_hi[k]);
            unsafe {
                merge_vec(&mut pd[k], &mut cd[k], pd_hi[k], cd_hi[k]);
                merge_vec(&mut ps[k], &mut cs[k], ps_hi[k], cs_hi[k]);
            }
        }
    } else {
        for k in 0..2 {
            let ui0 = vmulq_f64(unsafe { vld1q_f64(px.add(2 * k)) }, sx);
            let vi0 = vmulq_f64(unsafe { vld1q_f64(py.add(2 * k)) }, sy);
            let d0 = vsubq_f64(ui0, vi0);
            let s0 = vaddq_f64(ui0, vi0);
            md[k] = vmaxq_f64(md[k], vabsq_f64(d0));
            ms[k] = vmaxq_f64(ms[k], vabsq_f64(s0));
            unsafe {
                sq_step(&mut pd[k], &mut cd[k], d0);
                sq_step(&mut ps[k], &mut cs[k], s0);
            }
        }
        i = 4;
    }

    md[0] = vmaxq_f64(md[0], md[1]);
    ms[0] = vmaxq_f64(ms[0], ms[1]);
    let (pd1, cd1, ps1, cs1) = (pd[1], cd[1], ps[1], cs[1]);
    unsafe {
        merge_vec(&mut pd[0], &mut cd[0], pd1, cd1);
        merge_vec(&mut ps[0], &mut cs[0], ps1, cs1);
    }
    let mut mda = [0.0_f64; 2];
    let mut msa = [0.0_f64; 2];
    let mut pda = [0.0_f64; 2];
    let mut cda = [0.0_f64; 2];
    let mut psa = [0.0_f64; 2];
    let mut csa = [0.0_f64; 2];
    unsafe {
        vst1q_f64(mda.as_mut_ptr(), md[0]);
        vst1q_f64(msa.as_mut_ptr(), ms[0]);
        vst1q_f64(pda.as_mut_ptr(), pd[0]);
        vst1q_f64(cda.as_mut_ptr(), cd[0]);
        vst1q_f64(psa.as_mut_ptr(), ps[0]);
        vst1q_f64(csa.as_mut_ptr(), cs[0]);
    }
    let mut max_d = if mda[1] > mda[0] { mda[1] } else { mda[0] };
    let mut max_s = if msa[1] > msa[0] { msa[1] } else { msa[0] };
    let mut diff_sq = Sum2::from_parts(pda[0], cda[0]);
    diff_sq.merge(Sum2::from_parts(pda[1], cda[1]));
    let mut sum_sq = Sum2::from_parts(psa[0], csa[0]);
    sum_sq.merge(Sum2::from_parts(psa[1], csa[1]));
    while i < n {
        let ui = unsafe { *px.add(i) } * inv_nx;
        let vi = unsafe { *py.add(i) } * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        diff_sq.add_prod(d, d);
        sum_sq.add_prod(s, s);
        i += 1;
    }
    (max_d, diff_sq, max_s, sum_sq)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn chord_pass_safe_fma(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    let n = x.len();
    if n < 4 {
        let mut max_d = 0.0_f64;
        let mut max_s = 0.0_f64;
        let mut sd = 0.0_f64;
        let mut cd = 0.0_f64;
        let mut ss = 0.0_f64;
        let mut cs = 0.0_f64;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let ui = xi * inv_nx;
            let vi = yi * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(sd, hd);
            sd = td;
            cd += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ss, hs);
            ss = ts;
            cs += qs + rs;
        }
        return (
            max_d,
            Sum2::from_parts(sd, cd),
            max_s,
            Sum2::from_parts(ss, cs),
        );
    }
    if n < 8 {
        let mut max_d = 0.0_f64;
        let mut max_s = 0.0_f64;
        let mut pd = [0.0_f64; 4];
        let mut cd = [0.0_f64; 4];
        let mut ps = [0.0_f64; 4];
        let mut cs = [0.0_f64; 4];
        for k in 0..4 {
            let ui = x[k] * inv_nx;
            let vi = y[k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        let d0 = reduce_lanes4(pd, cd);
        let s0 = reduce_lanes4(ps, cs);
        let mut sd = d0.raw_sum();
        let mut c_d = d0.raw_comp();
        let mut ss = s0.raw_sum();
        let mut c_s = s0.raw_comp();
        for i in 4..n {
            let ui = x[i] * inv_nx;
            let vi = y[i] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(sd, hd);
            sd = td;
            c_d += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ss, hs);
            ss = ts;
            c_s += qs + rs;
        }
        return (
            max_d,
            Sum2::from_parts(sd, c_d),
            max_s,
            Sum2::from_parts(ss, c_s),
        );
    }
    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    let mut pd = [0.0_f64; 8];
    let mut cd = [0.0_f64; 8];
    let mut ps = [0.0_f64; 8];
    let mut cs = [0.0_f64; 8];
    let mut i = 0usize;
    while i + 8 <= n {
        for k in 0..8 {
            let ui = x[i + k] * inv_nx;
            let vi = y[i + k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        i += 8;
    }
    if i + 4 <= n {
        for k in 0..4 {
            let ui = x[i + k] * inv_nx;
            let vi = y[i + k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        i += 4;
    }
    let d0 = reduce_lanes8(pd, cd);
    let s0 = reduce_lanes8(ps, cs);
    let mut sd = d0.raw_sum();
    let mut c_d = d0.raw_comp();
    let mut ss = s0.raw_sum();
    let mut c_s = s0.raw_comp();
    while i < n {
        let ui = x[i] * inv_nx;
        let vi = y[i] * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        let hd = d * d;
        let rd = d.mul_add(d, -hd);
        let (td, qd) = two_sum(sd, hd);
        sd = td;
        c_d += qd + rd;
        let hs = s * s;
        let rs = s.mul_add(s, -hs);
        let (ts, qs) = two_sum(ss, hs);
        ss = ts;
        c_s += qs + rs;
        i += 1;
    }
    (
        max_d,
        Sum2::from_parts(sd, c_d),
        max_s,
        Sum2::from_parts(ss, c_s),
    )
}

#[inline]
fn chord_pass_safe_scalar(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    let n = x.len();
    if n < 4 {
        let mut max_d = 0.0_f64;
        let mut max_s = 0.0_f64;
        let mut diff_sq = Sum2::new();
        let mut sum_sq = Sum2::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let ui = xi * inv_nx;
            let vi = yi * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            diff_sq.add_prod(d, d);
            sum_sq.add_prod(s, s);
        }
        return (max_d, diff_sq, max_s, sum_sq);
    }
    if n < 8 {
        let mut max_d = 0.0_f64;
        let mut max_s = 0.0_f64;
        let mut pd = [0.0_f64; 4];
        let mut cd = [0.0_f64; 4];
        let mut ps = [0.0_f64; 4];
        let mut cs = [0.0_f64; 4];
        for k in 0..4 {
            let ui = x[k] * inv_nx;
            let vi = y[k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let (hd, rd) = two_prod_fma(d, d);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let (hs, rs) = two_prod_fma(s, s);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        let mut diff_sq = reduce_lanes4(pd, cd);
        let mut sum_sq = reduce_lanes4(ps, cs);
        for i in 4..n {
            let ui = x[i] * inv_nx;
            let vi = y[i] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            diff_sq.add_prod(d, d);
            sum_sq.add_prod(s, s);
        }
        return (max_d, diff_sq, max_s, sum_sq);
    }
    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    let mut pd = [0.0_f64; 8];
    let mut cd = [0.0_f64; 8];
    let mut ps = [0.0_f64; 8];
    let mut cs = [0.0_f64; 8];
    let mut i = 0usize;
    while i + 8 <= n {
        for k in 0..8 {
            let ui = x[i + k] * inv_nx;
            let vi = y[i + k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let (hd, rd) = two_prod_fma(d, d);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let (hs, rs) = two_prod_fma(s, s);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        i += 8;
    }
    if i + 4 <= n {
        for k in 0..4 {
            let ui = x[i + k] * inv_nx;
            let vi = y[i + k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let (hd, rd) = two_prod_fma(d, d);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let (hs, rs) = two_prod_fma(s, s);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        i += 4;
    }
    let mut diff_sq = reduce_lanes8(pd, cd);
    let mut sum_sq = reduce_lanes8(ps, cs);
    while i < n {
        let ui = x[i] * inv_nx;
        let vi = y[i] * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        diff_sq.add_prod(d, d);
        sum_sq.add_prod(s, s);
        i += 1;
    }
    (max_d, diff_sq, max_s, sum_sq)
}

/// Zero-allocation Blue-scaled rescan for underflowing chord norms (`||u +/- v||_2 < 2^-420`),
/// preventing angles within `~1.5e-154` of `0` or `pi` from flushing to `0.0`.
#[cold]
fn chord_norm_rescan_safe(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
    max_c: f64,
    is_sum: bool,
) -> f64 {
    let exp_c = frexp_exp(max_c);
    let mut acc = Sum2::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let ui = xi * inv_nx;
        let vi = yi * inv_ny;
        let c = if is_sum { ui + vi } else { ui - vi };
        let cs = ldexp_f64(c, -exp_c);
        acc.add_prod(cs, cs);
    }
    ldexp_f64(sqrt_f64(acc.value().max(0.0)), exp_c)
}

#[cold]
fn chord_norms_extreme(x: &[f64], y: &[f64], nx: f64, ny: f64) -> (f64, f64) {
    let ex = frexp_exp(nx);
    let ey = frexp_exp(ny);
    let ux_scale = 1.0 / ldexp_f64(nx, -ex);
    let uy_scale = 1.0 / ldexp_f64(ny, -ey);

    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    let mut diff_sq = Sum2::new();
    let mut sum_sq = Sum2::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let ui = ldexp_f64(xi, -ex) * ux_scale;
        let vi = ldexp_f64(yi, -ey) * uy_scale;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        diff_sq.add_prod(d, d);
        sum_sq.add_prod(s, s);
    }
    let nd = if max_d == 0.0 {
        0.0
    } else if max_d >= NORM_SAFE_MIN {
        sqrt_f64(diff_sq.value().max(0.0))
    } else {
        let exp_d = frexp_exp(max_d);
        let mut acc = Sum2::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let ui = ldexp_f64(xi, -ex) * ux_scale;
            let vi = ldexp_f64(yi, -ey) * uy_scale;
            let cs = ldexp_f64(ui - vi, -exp_d);
            acc.add_prod(cs, cs);
        }
        ldexp_f64(sqrt_f64(acc.value().max(0.0)), exp_d)
    };
    let ns = if max_s == 0.0 {
        0.0
    } else if max_s >= NORM_SAFE_MIN {
        sqrt_f64(sum_sq.value().max(0.0))
    } else {
        let exp_s = frexp_exp(max_s);
        let mut acc = Sum2::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let ui = ldexp_f64(xi, -ex) * ux_scale;
            let vi = ldexp_f64(yi, -ey) * uy_scale;
            let cs = ldexp_f64(ui + vi, -exp_s);
            acc.add_prod(cs, cs);
        }
        ldexp_f64(sqrt_f64(acc.value().max(0.0)), exp_s)
    };
    (nd, ns)
}

#[inline]
fn chord_norms(x: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    if x.len() != y.len() || x.is_empty() {
        return None;
    }
    let nx = blue_norm2(x);
    let ny = blue_norm2(y);
    if !(nx > 0.0 && nx.is_finite() && ny > 0.0 && ny.is_finite()) {
        return None;
    }
    if !(NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&nx)
        || !(NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&ny)
    {
        return Some(chord_norms_extreme(x, y, nx, ny));
    }
    let inv_nx = 1.0 / nx;
    let inv_ny = 1.0 / ny;

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    let (max_d, diff_sq, max_s, sum_sq) =
        if x.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
            // Safety: runtime check confirmed AVX-512F.
            unsafe { chord_pass_safe_avx512(x, y, inv_nx, inv_ny) }
        } else if x.len() >= 4
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // Safety: runtime check confirmed AVX2 + FMA.
            unsafe { chord_pass_safe_avx2_fma(x, y, inv_nx, inv_ny) }
        } else {
            #[cfg(not(target_feature = "fma"))]
            if std::is_x86_feature_detected!("fma") {
                // Safety: runtime check confirmed FMA.
                unsafe { chord_pass_safe_fma(x, y, inv_nx, inv_ny) }
            } else {
                chord_pass_safe_scalar(x, y, inv_nx, inv_ny)
            }
            #[cfg(target_feature = "fma")]
            {
                chord_pass_safe_scalar(x, y, inv_nx, inv_ny)
            }
        };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (max_d, diff_sq, max_s, sum_sq) = if x.len() >= 4 {
        unsafe { chord_pass_safe_neon(x, y, inv_nx, inv_ny) }
    } else {
        chord_pass_safe_scalar(x, y, inv_nx, inv_ny)
    };
    #[cfg(not(any(
        all(feature = "std", target_arch = "x86_64"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    let (max_d, diff_sq, max_s, sum_sq) = chord_pass_safe_scalar(x, y, inv_nx, inv_ny);

    let nd = if max_d == 0.0 {
        0.0
    } else if max_d >= NORM_SAFE_MIN {
        sqrt_f64(diff_sq.value().max(0.0))
    } else {
        chord_norm_rescan_safe(x, y, inv_nx, inv_ny, max_d, false)
    };
    let ns = if max_s == 0.0 {
        0.0
    } else if max_s >= NORM_SAFE_MIN {
        sqrt_f64(sum_sq.value().max(0.0))
    } else {
        chord_norm_rescan_safe(x, y, inv_nx, inv_ny, max_s, true)
    };
    Some((nd, ns))
}

/// Kahan `Mindless.pdf` Sec.12 singularity-free angle in `[0, pi]` between vectors `x` and `y`:
///
/// `theta = 2 * atan2(|| u - v ||_2, || u + v ||_2)` where `u = x / ||x||_2`, `v = y / ||y||_2`.
///
/// Unlike `acos(dot(x, y) / (||x|| ||y||))` (which loses half its significant bits
/// near `0` and `pi`, collapsing `1e-8 rad` to `0.0`), this preserves full 53-bit
/// precision down to `~1e-308 rad` (with zero-allocation Blue rescaling whenever a
/// chord norm underflows `2^-420`) and never overflows or underflows for extreme norms.
/// Returns `NaN` if `x.len() != y.len()`, either vector is zero, or any element is `NaN`.
#[must_use]
pub fn angle_rad(x: &[f64], y: &[f64]) -> f64 {
    let Some((nd, ns)) = chord_norms(x, y) else {
        return f64::NAN;
    };
    2.0 * atan2_certified(nd, ns)
}

/// Unsigned acute axis angle in `[0, pi/2]` between unsigned directions `x` and `y`
/// (e.g., Dimer / Lanczos minimum-mode convergence checks).
///
/// Computes `min(angle_rad(x, y), angle_rad(x, -y))` without losing precision near `0`,
/// including tiny angles below `1.5e-154` rad.
#[must_use]
pub fn acute_angle_rad(x: &[f64], y: &[f64]) -> f64 {
    let Some((nd, ns)) = chord_norms(x, y) else {
        return f64::NAN;
    };
    // Acute angle picks the smaller chord between (u - v) and (u + v)
    let (num, den) = if nd <= ns { (nd, ns) } else { (ns, nd) };
    2.0 * atan2_certified(num, den)
}

// ============================================================================
// 3. Knyazev & Argentati (SIAM SISC 2002): Principal Subspace Angles
// ============================================================================

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn axpy_comp_col_fma(sum: &mut [f64], comp: &mut [f64], a_col: &[f64], scale: f64) {
    for ((s, c), &ai) in sum.iter_mut().zip(comp.iter_mut()).zip(a_col.iter()) {
        let p = ai * scale;
        let ep = ai.mul_add(scale, -p);
        let (t, es) = two_sum(*s, p);
        *s = t;
        *c += es + ep;
    }
}

#[inline]
fn axpy_comp_col(sum: &mut [f64], comp: &mut [f64], a_col: &[f64], scale: f64) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        unsafe { axpy_comp_col_fma(sum, comp, a_col, scale) };
        return;
    }
    for ((s, c), &ai) in sum.iter_mut().zip(comp.iter_mut()).zip(a_col.iter()) {
        let (p, ep) = two_prod_fma(ai, scale);
        let (t, es) = two_sum(*s, p);
        *s = t;
        *c += es + ep;
    }
}

/// One-sided Hestenes Jacobi SVD singular values of a column-major `m x k` matrix.
///
/// Operates directly on the columns of `cols` without forming the Gram matrix
/// `A^T A`, preserving full 53-bit precision for tiny singular values even when
/// another singular value is `O(1)`. Returns singular values sorted descending.
fn one_sided_jacobi_svals_desc(mut cols: Vec<f64>, m: usize, k: usize) -> Vec<f64> {
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![blue_norm2(&cols)];
    }
    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut converged = true;
        for p in 0..k {
            for q in (p + 1)..k {
                let np = blue_norm2(&cols[p * m..(p + 1) * m]);
                let nq = blue_norm2(&cols[q * m..(q + 1) * m]);
                if np == 0.0 || nq == 0.0 {
                    continue;
                }
                let scale = np.max(nq);
                let (app, aqq, apq, thresh) = if (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&scale) {
                    let cp = &cols[p * m..(p + 1) * m];
                    let cq = &cols[q * m..(q + 1) * m];
                    (dot2(cp, cp), dot2(cq, cq), dot2(cp, cq), 1e-15 * np * nq)
                } else {
                    let exp = frexp_exp(scale);
                    let mut sp = Sum2::new();
                    let mut sq = Sum2::new();
                    let mut spq = Sum2::new();
                    for r in 0..m {
                        let vp = ldexp_f64(cols[p * m + r], -exp);
                        let vq = ldexp_f64(cols[q * m + r], -exp);
                        sp.add_prod(vp, vp);
                        sq.add_prod(vq, vq);
                        spq.add_prod(vp, vq);
                    }
                    let np_s = ldexp_f64(np, -exp);
                    let nq_s = ldexp_f64(nq, -exp);
                    (sp.value(), sq.value(), spq.value(), 1e-15 * np_s * nq_s)
                };
                if apq.abs() <= thresh {
                    continue;
                }
                converged = false;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau.abs() > 1e150 {
                    0.5 / tau
                } else if tau >= 0.0 {
                    1.0 / (tau + sqrt_f64(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
                };
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = t * c;
                let (left, right) = cols.split_at_mut(q * m);
                let cp = &mut left[p * m..(p + 1) * m];
                let cq = &mut right[..m];
                for (vp, vq) in cp.iter_mut().zip(cq.iter_mut()) {
                    let op = *vp;
                    let oq = *vq;
                    *vp = c * op - s * oq;
                    *vq = s * op + c * oq;
                }
            }
        }
        if converged {
            break;
        }
    }
    let mut svals: Vec<f64> = (0..k)
        .map(|j| blue_norm2(&cols[j * m..(j + 1) * m]))
        .collect();
    svals.sort_by(|x, y| y.total_cmp(x));
    svals
}

/// Principal angles in `[0, pi/2]` (ascending order) between two orthonormal
/// column-major bases `q_a` (`m x pa`) and `q_b` (`m x pb`) using the
/// Knyazev--Argentati sine/cosine hybrid (SIAM SISC 2002, DOI: `10.1137/S1064827500377332`).
///
/// Uses direct one-sided Jacobi SVD on `M = Q_A^T Q_B` (`cos(theta)`) and on the
/// orthogonal residual `R = Q_B - Q_A M` (`sin(theta)`), without squaring into
/// normal-equation Gram matrices, so tiny angles down to `1e-16 rad` keep full
/// precision even alongside `O(1)` principal angles.
#[must_use]
pub fn subspace_angles_rad(q_a: &[f64], q_b: &[f64], m: usize, pa: usize, pb: usize) -> Vec<f64> {
    if m == 0 || pa == 0 || pb == 0 || q_a.len() != m * pa || q_b.len() != m * pb {
        return Vec::new();
    }
    // Ensure pa >= pb by swapping references if needed
    let (a, b, ka, kb) = if pa >= pb {
        (q_a, q_b, pa, pb)
    } else {
        (q_b, q_a, pb, pa)
    };
    // 1. M = Q_A^T Q_B (ka x kb, column-major: M(i, j) at j * ka + i) via SIMD dot2
    let mut mat_m = vec![0.0_f64; ka * kb];
    for j in 0..kb {
        let bj = &b[j * m..(j + 1) * m];
        for i in 0..ka {
            mat_m[j * ka + i] = dot2(&a[i * m..(i + 1) * m], bj);
        }
    }
    // 2. Orthogonal residual R = Q_B - Q_A M (m x kb, column-major) via unit-stride compensated AXPY
    let mut res = vec![0.0_f64; m * kb];
    let mut comp = vec![0.0_f64; m];
    for j in 0..kb {
        let rcol = &mut res[j * m..(j + 1) * m];
        rcol.copy_from_slice(&b[j * m..(j + 1) * m]);
        comp.fill(0.0);
        for i in 0..ka {
            let scale = -mat_m[j * ka + i];
            axpy_comp_col(rcol, &mut comp, &a[i * m..(i + 1) * m], scale);
        }
        for (dst, &c) in rcol.iter_mut().zip(comp.iter()) {
            *dst += c;
        }
    }
    // 3. Direct singular values of M (descending cos) and R (ascending sin)
    let cos_vals = one_sided_jacobi_svals_desc(mat_m, ka, kb);
    let mut sin_vals = one_sided_jacobi_svals_desc(res, m, kb);
    sin_vals.reverse();

    let mut angles = Vec::with_capacity(kb);
    for idx in 0..kb {
        let cv = cos_vals[idx].clamp(0.0, 1.0);
        let sv = sin_vals[idx].clamp(0.0, 1.0);
        let theta = if cv >= FRAC_1_SQRT_2 {
            // Small angle (<= pi/4): use sin(theta) directly for full precision
            asin_certified(sv)
        } else {
            // Large angle (> pi/4): use cos(theta) directly
            acos_certified(cv)
        };
        angles.push(theta);
    }
    angles.sort_by(|x, y| x.total_cmp(y));
    angles
}

// ============================================================================
// 4. Machler (2012) & Kahan Sec.6/Sec.8: log1mexp, log_sinh_positive, asinc
// ============================================================================

/// `ln(1 - exp(-a))` as an unevaluated sum, for finite `a > 0`.
#[inline(always)]
fn log1mexp_dd(a: f64) -> (f64, f64) {
    // ln(1 - q) rounds to -q once q = exp(-a) < 2^-64.
    if a > 45.0 {
        return (-exp_inline(-a), 0.0);
    }
    if a <= LN2_HI {
        let (m, m_lo) = expm1_dd(-a);
        let (hi, lo) = ln_dd(-m);
        return (hi, lo + m_lo / m);
    }
    let (q, q_lo) = exp_fine_dd(-a);
    ln1p_dd(-q, -q_lo)
}

/// Body of [`log1mexp`].
#[inline(always)]
fn log1mexp_inline(a: f64) -> f64 {
    if a.is_nan() || a < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return f64::NEG_INFINITY;
    }
    if a.is_infinite() {
        return 0.0;
    }
    let (hi, lo) = log1mexp_dd(a);
    hi + lo
}

fma_dispatch! {
    /// Cancellation-free `ln(1 - exp(-a))` for `a > 0` (Machler 2012).
    ///
    /// Switches at `a = ln(2)` between `ln(-expm1(-a))` and `ln1p(-exp(-a))`, both in
    /// double-double. The largest error found is `0.502 ULP`.
    pub fn log1mexp(a: f64) -> f64 => log1mexp_inline;
}

/// Body of [`log_sinh_positive`].
#[inline(always)]
fn log_sinh_positive_inline(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    // exp(-2x) < 2^-66 above 23.
    let (l, l_lo) = if x > 23.0 {
        (0.0, 0.0)
    } else {
        log1mexp_dd(2.0 * x)
    };
    let (s, s_lo) = two_sum(x, -LN2_HI);
    let (t, t_lo) = two_sum(s, l);
    t + (t_lo + (s_lo + (l_lo - LN2_LO)))
}

fma_dispatch! {
    /// Cancellation- and overflow-free `ln(sinh(x))` for `x > 0`.
    ///
    /// Sums `x + ln(1 - exp(-2x)) - ln(2)` in double-double, so `sinh(x)` never
    /// overflows. The result crosses zero at `asinh(1) = 0.8814`, where only its
    /// absolute error is small. The largest error found outside `[0.85, 0.92)` is
    /// `0.501 ULP`.
    pub fn log_sinh_positive(x: f64) -> f64 => log_sinh_positive_inline;
}

/// Cancellation-free `asinc(x) = arccos(x) / sqrt((1 - x)(1 + x))` on `(-1, 1]`.
///
/// Eliminates both `(1 - x*x)` cancellation near `x = -1` and the `0/0`
/// removable singularity at `x = 1` (using a degree-9 Horner expansion for `x >= 0.97`).
#[inline]
#[must_use]
pub fn asinc_certified(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::INFINITY;
    }
    if x >= 0.97 {
        let y = x - 1.0;
        // Horner form of Taylor expansion around x = 1 (max truncation error < 2e-17 on [0.97, 1])
        1.0 + y
            * (-1.0 / 3.0
                + y * (2.0 / 15.0
                    + y * (-2.0 / 35.0
                        + y * (8.0 / 315.0
                            + y * (-8.0 / 693.0
                                + y * (16.0 / 3003.0
                                    + y * (-16.0 / 6435.0
                                        + y * (128.0 / 109395.0 - y * (128.0 / 230945.0)))))))))
    } else {
        acos_certified(x) / sqrt_f64((1.0 - x) * (1.0 + x))
    }
}

/// Exact analytic derivative `d/dx [arccos(x) / sqrt(1 - x^2)]` on `(-1, 1]`.
///
/// Replaces noisy finite-difference approximations (`h = 1e-6`) with the exact
/// closed form `(x * asinc(x) - 1) / ((1 - x)(1 + x))` for `x < 0.97` and the
/// exact differentiated degree-9 Taylor series for `x >= 0.97` (`-1/3` at `x = 1`).
#[inline]
#[must_use]
pub fn asinc_deriv_certified(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x >= 0.97 {
        let y = x - 1.0;
        -1.0 / 3.0
            + y * (4.0 / 15.0
                + y * (-6.0 / 35.0
                    + y * (32.0 / 315.0
                        + y * (-40.0 / 693.0
                            + y * (96.0 / 3003.0
                                + y * (-112.0 / 6435.0
                                    + y * (1024.0 / 109395.0 - y * (1152.0 / 230945.0))))))))
    } else {
        let a = asinc_certified(x);
        (x * a - 1.0) / ((1.0 - x) * (1.0 + x))
    }
}

// ============================================================================
// 5. Chan, Golub & LeVeque (1983): Single-Pass & Parallel Variance
// ============================================================================

/// Numerically stable Welford / Chan--Golub--LeVeque sufficient statistics `(count, mean, m2)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WelfordState {
    pub count: u64,
    pub mean: f64,
    /// Sum of squared deviations `sum_i (x_i - mean)^2 >= 0`.
    pub m2: f64,
}

impl WelfordState {
    /// Empty accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Push one observation using Welford's cancellation-free recurrence.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Population variance `m2 / n` (`>= 0`, `0.0` when `n == 0`).
    #[inline]
    #[must_use]
    pub fn variance_pop(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.m2 / (self.count as f64)).max(0.0)
        }
    }

    /// Unbiased sample variance `m2 / (n - 1)` (`>= 0`, `NaN` when `n < 2`).
    #[inline]
    #[must_use]
    pub fn variance_sample(&self) -> f64 {
        if self.count < 2 {
            f64::NAN
        } else {
            (self.m2 / ((self.count - 1) as f64)).max(0.0)
        }
    }
}

impl Default for WelfordState {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute cancellation-free `(count, mean, m2)` over `xs` using Welford's algorithm.
#[must_use]
pub fn welford_stats(xs: &[f64]) -> WelfordState {
    let mut st = WelfordState::new();
    for &x in xs {
        st.push(x);
    }
    st
}

/// Chan--Golub--LeVeque (1983) parallel variance merger for two disjoint blocks `a` and `b`.
///
/// Guaranteed non-negative `m2` and avoids `sum_sq / n - mean^2` catastrophic cancellation!
#[inline]
#[must_use]
pub fn chan_merge(a: WelfordState, b: WelfordState) -> WelfordState {
    if a.count == 0 {
        return b;
    }
    if b.count == 0 {
        return a;
    }
    let na = a.count as f64;
    let nb = b.count as f64;
    let n = na + nb;
    let delta = b.mean - a.mean;
    let mean = a.mean + delta * (nb / n);
    let m2 = a.m2 + b.m2 + delta * delta * (na * nb / n);
    WelfordState {
        count: a.count + b.count,
        mean,
        m2: m2.max(0.0),
    }
}

// ============================================================================
// 6. Higham, Pranesh & Zounon (SIAM SISC 2019): Two-Sided Ruiz Equilibration
// ============================================================================

/// Two-sided Ruiz `l_inf` diagonal equilibration (SIAM SISC 2019, `10.1137/18M1229511`),
/// returning `(dr, dc, iters)` where `iters` is the exact number of scaling passes applied
/// before `max_dev <= tol` or `max_iters` is reached.
#[must_use]
pub fn ruiz_equilibrate_with_iters(
    a: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    assert_eq!(a.len(), m * n, "ruiz_equilibrate: slice length mismatch");
    let mut dr = vec![1.0_f64; m];
    let mut dc = vec![1.0_f64; n];
    if m == 0 || n == 0 {
        return (dr, dc, 0);
    }
    let mut r_inf = vec![0.0_f64; m];
    let mut c_inf = vec![0.0_f64; n];
    let mut iters = 0usize;

    for _ in 0..max_iters {
        r_inf.fill(0.0);
        c_inf.fill(0.0);
        for i in 0..m {
            let row = &a[i * n..(i + 1) * n];
            let mut rmax = 0.0_f64;
            for (j, &v) in row.iter().enumerate() {
                let av = v.abs();
                if av > rmax {
                    rmax = av;
                }
                if av > c_inf[j] {
                    c_inf[j] = av;
                }
            }
            r_inf[i] = rmax;
        }
        let mut max_dev = 0.0_f64;
        for &r in &r_inf {
            if r > 0.0 {
                let d = (1.0 - r).abs();
                if d > max_dev {
                    max_dev = d;
                }
            }
        }
        for &c in &c_inf {
            if c > 0.0 {
                let d = (1.0 - c).abs();
                if d > max_dev {
                    max_dev = d;
                }
            }
        }
        if max_dev <= tol {
            break;
        }
        iters += 1;
        for i in 0..m {
            let sr = if r_inf[i] > 0.0 {
                1.0 / sqrt_f64(r_inf[i])
            } else {
                1.0
            };
            dr[i] *= sr;
            r_inf[i] = sr;
        }
        for j in 0..n {
            let sc = if c_inf[j] > 0.0 {
                1.0 / sqrt_f64(c_inf[j])
            } else {
                1.0
            };
            dc[j] *= sc;
            c_inf[j] = sc;
        }
        for i in 0..m {
            let sr = r_inf[i];
            let row = &mut a[i * n..(i + 1) * n];
            for (j, val) in row.iter_mut().enumerate() {
                if *val != 0.0 {
                    // Multiply sequentially so tiny row+col norms cannot
                    // overflow `sr * c_inf[j]` to +inf (turning 0 into NaN).
                    *val = (*val * sr) * c_inf[j];
                }
            }
        }
    }
    (dr, dc, iters)
}

/// Two-sided Ruiz `l_inf` diagonal equilibration (SIAM SISC 2019, `10.1137/18M1229511`)
/// on a **column-major** `m x n` matrix `a_cm` in place, returning `(dr, dc, iters)`.
///
/// Exploits the zero-copy transpose duality `(D_r A D_c)^T = D_c A^T D_r` so
/// column-major callers (Eigen, LAPACK, Fortran) walk `a_cm` in unit-stride
/// contiguous order without allocating or copying into a row-major temporary.
#[must_use]
pub fn ruiz_equilibrate_with_iters_colmajor(
    a_cm: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    assert_eq!(
        a_cm.len(),
        m * n,
        "ruiz_equilibrate_colmajor: slice length mismatch"
    );
    let (dc, dr, iters) = ruiz_equilibrate_with_iters(a_cm, n, m, max_iters, tol);
    (dr, dc, iters)
}

/// Two-sided Ruiz `l_inf` diagonal equilibration (SIAM SISC 2019, `10.1137/18M1229511`)
/// on a **column-major** `m x n` matrix `a_cm` in place to `A_eq = diag(dr) * A * diag(dc)`.
///
/// Returns `(dr, dc)` with zero intermediate matrix copies.
#[must_use]
pub fn ruiz_equilibrate_colmajor(
    a_cm: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (dr, dc, _) = ruiz_equilibrate_with_iters_colmajor(a_cm, m, n, max_iters, tol);
    (dr, dc)
}

/// Two-sided Ruiz `l_inf` diagonal equilibration (SIAM SISC 2019, `10.1137/18M1229511`).
///
/// Modifies row-major `m x n` matrix `a` in place to `A_eq = diag(dr) * A * diag(dc)`
/// so that every nonzero row and column has `l_inf` norm within `tol` of `1.0`.
/// Returns `(dr, dc)`. Essential before half-precision or INT8 CRT quantization of
/// mixed-unit scientific matrices (e.g. joint energy+force GP kernels).
pub fn ruiz_equilibrate(
    a: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (dr, dc, _) = ruiz_equilibrate_with_iters(a, m, n, max_iters, tol);
    (dr, dc)
}

// ============================================================================
// 7. Rump--Ogita--Oishi (SISC 2008/2009) & Blanchard--Higham--Mary (SISC 2020)
// ============================================================================

/// Faithfully/correctly-rounded summation (Rump--Ogita--Oishi SIAM SISC 2008/2009),
/// backed by the exact superaccumulator [`ReproAcc`] so even sums with condition
/// number `1e300` return the exact IEEE-754 rounded result.
#[inline]
#[must_use]
pub fn fast_acc_sum(xs: &[f64]) -> f64 {
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    acc.finalize()
}

/// Exact mathematical sign (`-1`, `0`, `+1`) of `sum(xs)` (Rump--Ogita--Oishi SISC 2008 Part II).
///
/// Never suffers sign flips from catastrophic cancellation (e.g. `[1e16, 1e-16, -1e16]`
/// returns `+1`, NOT `0`). Returns `0` for `NaN` inputs or an exact mathematical zero sum.
#[must_use]
pub fn exact_sum_sign(xs: &[f64]) -> i8 {
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    let v = acc.finalize();
    if v.is_nan() || v == 0.0 {
        0
    } else if v > 0.0 {
        1
    } else {
        -1
    }
}

/// Fast and Accurate Block Summation (`FABsum`, Blanchard--Higham--Mary SIAM SISC 2020,
/// DOI: `10.1137/19M1257780`).
///
/// Sums each block of size `block_size` using fast recursive summation and merges
/// block partials using compensated [`Sum2`], yielding a backward error bound
/// `O(b * u + u^2)` independent of `n` to first order.
#[must_use]
pub fn fab_sum(xs: &[f64], block_size: usize) -> f64 {
    let b = block_size.max(1);
    let mut outer = Sum2::new();
    for chunk in xs.chunks(b) {
        let mut local = 0.0_f64;
        for &v in chunk {
            local += v;
        }
        outer.add(local);
    }
    outer.value()
}

/// Extract the true binary exponent `e` such that `scale * 2^(-e)` is in `[1, 2)`,
/// including IEEE-754 subnormals (`scale < f64::MIN_POSITIVE`).
#[inline]
fn normalize_exponent(scale: f64) -> i32 {
    if scale < f64::MIN_POSITIVE {
        let boosted = ldexp_f64(scale, 54);
        (((boosted.to_bits() >> 52) & 0x7ff) as i32 - 1023) - 54
    } else {
        ((scale.to_bits() >> 52) & 0x7ff) as i32 - 1023
    }
}

// ============================================================================
// 8. Kahan (2004): Compensated Discriminant & Citardauq Quadratic Solver
// ============================================================================

/// Solve `a x^2 + b x + c = 0` for real roots using Kahan's EFT-compensated
/// discriminant (`two_prod(b, b) - two_prod(4a, c)`) and the Citardauq formula
/// (`q = -0.5 * (b + copysign(sqrt(disc), b))`, roots `q / a` and `c / q`).
///
/// Pre-scales `(a, b, c)` by an exact power of two so extreme coefficients
/// (`1e200` or `1e-200`) never overflow or underflow `b^2 - 4ac`.
/// Returns `Some((r_min, r_max))` with `r_min <= r_max`, or `None` if `a == 0`
/// (with `b == 0`) or the discriminant is strictly negative.
#[must_use]
pub fn solve_quadratic_real(a: f64, b: f64, c: f64) -> Option<(f64, f64)> {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return None;
    }
    if a == 0.0 {
        if b == 0.0 {
            return None;
        }
        let r = -c / b;
        return Some((r, r));
    }
    if c == 0.0 {
        let r = -b / a;
        return Some(if r <= 0.0 { (r, 0.0) } else { (0.0, r) });
    }
    // Exact power-of-two scaling of equation coefficients (roots unchanged!)
    let max_coeff = a.abs().max(b.abs()).max(c.abs());
    let shift = -normalize_exponent(max_coeff);
    let sa = ldexp_f64(a, shift);
    let sb = ldexp_f64(b, shift);
    let sc = ldexp_f64(c, shift);

    // Kahan compensated discriminant: b^2 - 4ac via Dekker/FMA exact products
    let (bb_hi, bb_lo) = two_prod(sb, sb);
    let (ac_hi, ac_lo) = two_prod(4.0 * sa, sc);
    let (d_hi, d_lo) = two_sum(bb_hi, -ac_hi);
    let disc = d_hi + (d_lo + (bb_lo - ac_lo));
    if disc < 0.0 {
        return None;
    }
    let sd = sqrt_f64(disc);
    let q = -0.5 * (sb + sd.copysign(sb));
    let (r1, r2) = if q == 0.0 {
        (0.0, 0.0)
    } else {
        (q / sa, sc / q)
    };
    Some(if r1 <= r2 { (r1, r2) } else { (r2, r1) })
}

// ============================================================================
// 9. Kahan (2000): Needle-Like Triangle Area (Stabilized Heron Formula)
// ============================================================================

/// Compute the area of a triangle with side lengths `a, b, c >= 0` using
/// Kahan's sorted, strictly-parenthesized Heron formula (2000):
/// `0.25 * sqrt((x + (y + z)) * (z - (x - y)) * (z + (x - y)) * (x + (y - z)))`
/// for `x >= y >= z >= 0`.
///
/// Pre-scales by an exact power of two so extreme side lengths (`1e150` or `1e-150`)
/// never overflow or underflow the 4-factor product. Returns `f64::NAN` if any
/// side is negative/NaN or violates the triangle inequality `z < x - y`.
#[must_use]
pub fn kahan_triangle_area(a: f64, b: f64, c: f64) -> f64 {
    if !(a >= 0.0 && b >= 0.0 && c >= 0.0) {
        return f64::NAN;
    }
    let mut s = [a, b, c];
    if s[0] < s[1] {
        s.swap(0, 1);
    }
    if s[1] < s[2] {
        s.swap(1, 2);
    }
    if s[0] < s[1] {
        s.swap(0, 1);
    }
    let (x0, y0, z0) = (s[0], s[1], s[2]);
    if x0 == 0.0 {
        return 0.0;
    }
    if !x0.is_finite() {
        return f64::NAN;
    }
    let exp = normalize_exponent(x0);
    let x = ldexp_f64(x0, -exp);
    let y = ldexp_f64(y0, -exp);
    let z = ldexp_f64(z0, -exp);

    let t2 = z - (x - y);
    if t2 < 0.0 {
        return f64::NAN;
    }
    let t1 = x + (y + z);
    let t3 = z + (x - y);
    let t4 = x + (y - z);
    let prod = (t1 * t2) * (t3 * t4);
    if prod <= 0.0 {
        return 0.0;
    }
    ldexp_f64(0.25 * sqrt_f64(prod), 2 * exp)
}

// ============================================================================
// 10. Graillat, Langlois & Louvet (2009): Compensated Horner Polynomial Eval
// ============================================================================

/// Evaluate `p(x) = coeffs[0] * x^n + coeffs[1] * x^(n-1) + ... + coeffs[n]`
/// (descending powers) using the Graillat--Langlois--Louvet (2009) compensated
/// Horner scheme (`CompHorner`).
///
/// Tracks exact rounding errors at every multiply-add via [`two_prod`] and
/// [`two_sum`], delivering full 53-bit working accuracy even for polynomials
/// with condition number `~1e15` (such as `(x - 1)^7` near `x = 1`).
#[must_use]
pub fn comp_horner(coeffs: &[f64], x: f64) -> f64 {
    if coeffs.is_empty() {
        return 0.0;
    }
    let mut s = coeffs[0];
    let mut e = 0.0_f64;
    for &c in &coeffs[1..] {
        let (p, pi) = two_prod(s, x);
        let (s_new, sigma) = two_sum(p, c);
        e = e * x + (pi + sigma);
        s = s_new;
    }
    s + e
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn comp_clenshaw_fma(coeffs: &[f64], x: f64) -> (f64, f64) {
    let two_x = 2.0 * x;
    let mut b1 = 0.0_f64;
    let mut db1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut db2 = 0.0_f64;
    let mut l1 = f64::from_bits(coeffs[0].to_bits() & 0x7fff_ffff_ffff_ffff);
    let mut max_b = 0.0_f64;

    for &ck in coeffs[1..].iter().rev() {
        let ack = f64::from_bits(ck.to_bits() & 0x7fff_ffff_ffff_ffff);
        l1 += ack;
        let p = two_x * b1;
        let ep = two_x.mul_add(b1, -p);
        let (s1, es1) = two_sum(p, -b2);
        let (s2, es2) = two_sum(s1, ck);
        let db_new = two_x * db1 - db2 + ((ep + es1) + es2);
        b2 = b1;
        db2 = db1;
        b1 = s2;
        db1 = db_new;
        let ab1 = f64::from_bits(b1.to_bits() & 0x7fff_ffff_ffff_ffff);
        if ab1 > max_b {
            max_b = ab1;
        }
    }

    let px = x * b1;
    let epx = x.mul_add(b1, -px);
    let (s1, es1) = two_sum(px, -b2);
    let (s2, es2) = two_sum(s1, coeffs[0]);
    let db0 = x * db1 - db2 + ((epx + es1) + es2);
    let value = s2 + db0;
    if !value.is_finite() {
        return (value, f64::NAN);
    }

    let aval = f64::from_bits(value.to_bits() & 0x7fff_ffff_ffff_ffff);
    let adb0 = f64::from_bits(db0.to_bits() & 0x7fff_ffff_ffff_ffff);
    let scale = l1.max(max_b).max(aval);
    let u = 0.5 * f64::EPSILON;
    let n_ops = coeffs.len() as f64 * 3.0 + 2.0;
    let bound = u * aval + n_ops * (u * u) * scale + 2.0 * u * adb0;
    (value, bound)
}

/// Compensated Clenshaw evaluation of a Chebyshev series
/// `sum_{k=0}^{n-1} coeffs[k] * T_k(x)` (Jiang, Graillat, Barrio, Yang 2013).
///
/// Returns `(value, forward_error_bound)` where `value` achieves ~106-bit
/// effective intermediate precision via [`two_prod_fma`] and [`two_sum`], and
/// `forward_error_bound` is a non-negative conservative forward error bound.
/// Returns `(0.0, 0.0)` for an empty coefficient slice.
#[must_use]
pub fn comp_clenshaw(coeffs: &[f64], x: f64) -> (f64, f64) {
    if coeffs.is_empty() {
        return (0.0, 0.0);
    }
    if coeffs.len() == 1 {
        let v = coeffs[0];
        return if v.is_finite() {
            (v, 0.0)
        } else {
            (v, f64::NAN)
        };
    }
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { comp_clenshaw_fma(coeffs, x) };
    }

    let two_x = 2.0 * x;
    let mut b1 = 0.0_f64;
    let mut db1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut db2 = 0.0_f64;
    let mut l1 = f64::from_bits(coeffs[0].to_bits() & 0x7fff_ffff_ffff_ffff);
    let mut max_b = 0.0_f64;

    for &ck in coeffs[1..].iter().rev() {
        let ack = f64::from_bits(ck.to_bits() & 0x7fff_ffff_ffff_ffff);
        l1 += ack;
        let (p, ep) = two_prod_fma(two_x, b1);
        let (s1, es1) = two_sum(p, -b2);
        let (s2, es2) = two_sum(s1, ck);
        let db_new = two_x * db1 - db2 + ((ep + es1) + es2);
        b2 = b1;
        db2 = db1;
        b1 = s2;
        db1 = db_new;
        let ab1 = f64::from_bits(b1.to_bits() & 0x7fff_ffff_ffff_ffff);
        if ab1 > max_b {
            max_b = ab1;
        }
    }

    let (px, epx) = two_prod_fma(x, b1);
    let (s1, es1) = two_sum(px, -b2);
    let (s2, es2) = two_sum(s1, coeffs[0]);
    let db0 = x * db1 - db2 + ((epx + es1) + es2);
    let value = s2 + db0;
    if !value.is_finite() {
        return (value, f64::NAN);
    }

    let aval = f64::from_bits(value.to_bits() & 0x7fff_ffff_ffff_ffff);
    let adb0 = f64::from_bits(db0.to_bits() & 0x7fff_ffff_ffff_ffff);
    let scale = l1.max(max_b).max(aval);
    let u = 0.5 * f64::EPSILON;
    let n_ops = coeffs.len() as f64 * 3.0 + 2.0;
    let bound = u * aval + n_ops * (u * u) * scale + 2.0 * u * adb0;
    (value, bound)
}

// ============================================================================
// 11. Baudin & Smith (2012, arXiv:1210.4539): Robust Complex Division
// ============================================================================

/// Overflow- and underflow-safe complex division `(ar + i*ai) / (br + i*bi)`
/// following Baudin & Smith (2012, arXiv:1210.4539).
///
/// Power-of-two pre-scaling maps both numerator and denominator into `[1, 2)`
/// before applying Baudin--Smith's compensated internal formula, preventing
/// spurious overflow/underflow across the full IEEE-754 exponent range.
#[must_use]
pub fn robust_complex_div(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    if ar.is_nan() || ai.is_nan() || br.is_nan() || bi.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if br == 0.0 && bi == 0.0 {
        return (ar / 0.0, ai / 0.0);
    }
    let ab = br.abs().max(bi.abs());
    let aa = ar.abs().max(ai.abs());
    if aa == 0.0 {
        return (0.0, 0.0);
    }
    if !aa.is_finite() || !ab.is_finite() {
        // Defer non-finite inputs to IEEE-754 arithmetic
        let denom = br * br + bi * bi;
        return ((ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom);
    }
    let exp_a = normalize_exponent(aa);
    let exp_b = normalize_exponent(ab);
    let a = ldexp_f64(ar, -exp_a);
    let b = ldexp_f64(ai, -exp_a);
    let c = ldexp_f64(br, -exp_b);
    let d = ldexp_f64(bi, -exp_b);

    let (e, f) = if d.abs() <= c.abs() {
        baudin_smith_internal(a, b, c, d)
    } else {
        let (re, im) = baudin_smith_internal(b, a, d, c);
        (re, -im)
    };
    let shift = exp_a - exp_b;
    (ldexp_f64(e, shift), ldexp_f64(f, shift))
}

#[inline]
fn baudin_smith_internal(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    // Precondition: |d| <= |c| and max(|c|, |d|) in [1, 2)
    let r = d / c;
    let t = 1.0 / (c + d * r);
    if r != 0.0 {
        let e = (a + b * r) * t;
        let f = (b - a * r) * t;
        (e, f)
    } else {
        let e = (a + d * (b / c)) * t;
        let f = (b - d * (a / c)) * t;
        (e, f)
    }
}

// ============================================================================
// 12. Anderson (ACM TOMS 2017, Algorithm 978): Safe-Scaled Givens Rotation
// ============================================================================

/// Compute an overflow/underflow-safe Givens rotation `(c, s, r)` satisfying:
/// `c * f + s * g = r`, `-s * f + c * g = 0`, `c^2 + s^2 = 1`
/// following Anderson (ACM TOMS 2017, Algorithm 978 / LAPACK `DLARTG`).
#[must_use]
pub fn safe_givens(f: f64, g: f64) -> (f64, f64, f64) {
    if f.is_nan() || g.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if g == 0.0 {
        return (1.0, 0.0, f);
    }
    if f == 0.0 {
        let s = if g >= 0.0 { 1.0 } else { -1.0 };
        return (0.0, s, g.abs());
    }
    let scale = f.abs().max(g.abs());
    if !scale.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let exp = normalize_exponent(scale);
    let fs = ldexp_f64(f, -exp);
    let gs = ldexp_f64(g, -exp);
    let r_scaled = sqrt_f64(fs * fs + gs * gs);
    // Scaled fs can flush to -0, and (-0 >= 0) is true. Sign follows f.
    let r_signed = f.signum() * r_scaled;
    let c = fs.abs() / r_scaled;
    let s = gs / r_signed;
    (c, s, ldexp_f64(r_signed, exp))
}

// ============================================================================
// 13. Bjorck--Paige (SIMAX 1992) & Giraud--Gratton--Langou (2005): MGS2
// ============================================================================

/// Two-pass DGKS reorthogonalized Modified Gram--Schmidt (`MGS2`) on a
/// column-major `m x k` matrix `q` in place.
///
/// Guarantees `||Q^T Q - I||_F = O(u)` even on severely ill-conditioned bases
/// (`kappa(A) ~ 1e12`, e.g. Lauchli/Hilbert) where single-pass MGS loses all
/// orthogonality. Uses [`blue_norm2`] for overflow-safe column normalization.
/// Returns the numerical rank (number of nonzero orthonormal columns).
pub fn mgs2_reorthogonalize(q: &mut [f64], m: usize, k: usize) -> usize {
    assert_eq!(
        q.len(),
        m * k,
        "mgs2_reorthogonalize: slice length mismatch"
    );
    let mut rank = 0usize;
    for j in 0..k {
        let col_start = j * m;
        let (prev_cols, rest) = q.split_at_mut(col_start);
        let cur = &mut rest[..m];
        // Two passes of Modified Gram-Schmidt (DGKS / Giraud-Gratton-Langou)
        for _pass in 0..2 {
            for i in 0..j {
                let qi = &prev_cols[i * m..(i + 1) * m];
                let dot = dot2(qi, cur);
                for (dst, &src) in cur.iter_mut().zip(qi.iter()) {
                    *dst -= dot * src;
                }
            }
        }
        let nrm = blue_norm2(cur);
        if nrm > 0.0 && nrm.is_finite() {
            let inv = 1.0 / nrm;
            for dst in cur.iter_mut() {
                *dst *= inv;
            }
            rank += 1;
        } else {
            cur.fill(0.0);
        }
    }
    rank
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blue_norm2_extreme_exponents_and_subnormals() {
        let big = [1e305, 1e305, 1e305, 1e305];
        let n_big = blue_norm2(&big);
        assert!(((n_big - 2e305) / 2e305).abs() < 1e-15, "got {n_big}");

        let tiny = [1e-305, 1e-305, 1e-305, 1e-305];
        let n_tiny = blue_norm2(&tiny);
        assert!(((n_tiny - 2e-305) / 2e-305).abs() < 1e-15, "got {n_tiny}");

        let sub = [1e-318, 1e-318, 1e-318, 1e-318];
        let n_sub = blue_norm2(&sub);
        let expected = 2.0 * 1e-318_f64;
        assert!(((n_sub - expected) / expected).abs() < 1e-8, "got {n_sub}");
    }

    #[test]
    fn kahan_sec12_tiny_angle_accuracy() {
        // Kahan Mindless.pdf Sec.12: naive acos collapses 1e-12 rad to 0.0!
        let theta_true = 1e-12_f64;
        let x = [1.0, 0.0, 0.0];
        let y = [1.0, theta_true, 0.0];
        let naive = (1.0_f64 / (1.0 + theta_true * theta_true).sqrt())
            .min(1.0)
            .acos();
        assert_eq!(naive, 0.0, "naive acos loses ALL digits at 1e-12 rad");

        let kahan = angle_rad(&x, &y);
        assert!(
            ((kahan - theta_true) / theta_true).abs() < 1e-14,
            "kahan={kahan:e}, true={theta_true:e}"
        );

        // Extreme scaling invariance (1e250 vs 1e-250)
        let xs = [1e250, 0.0, 0.0];
        let ys = [1e-250, 1e-250 * theta_true, 0.0];
        let kahan_scaled = angle_rad(&xs, &ys);
        assert!(((kahan_scaled - theta_true) / theta_true).abs() < 1e-14);

        // Antipodal (pi - 1e-12)
        let y_anti = [-1.0, theta_true, 0.0];
        let a_anti = angle_rad(&x, &y_anti);
        assert!(((PI - a_anti) - theta_true).abs() < 1e-15);

        // Acute unsigned axis angle
        let acute = acute_angle_rad(&x, &y_anti);
        assert!(((acute - theta_true) / theta_true).abs() < 1e-14);
    }

    #[test]
    fn knyazev_argentati_subspace_angles_tiny_and_orthogonal() {
        // 2D subspace in R^4 rotated by theta1 = 1e-11 rad and theta2 = 0.7 rad
        let t1 = 1e-11_f64;
        let t2 = 0.7_f64;
        // Column-major 4 x 2 bases:
        let qa = [
            1.0, 0.0, 0.0, 0.0, // col 0 = e0
            0.0, 1.0, 0.0, 0.0, // col 1 = e1
        ];
        let c1 = (1.0 - t1 * t1).sqrt();
        let qb = [
            c1,
            0.0,
            t1,
            0.0, // col 0 rotated by t1 in (e0, e2)
            0.0,
            t2.cos(),
            0.0,
            t2.sin(), // col 1 rotated by t2 in (e1, e3)
        ];
        let ang = subspace_angles_rad(&qa, &qb, 4, 2, 2);
        assert_eq!(ang.len(), 2);
        assert!(
            ((ang[0] - t1) / t1).abs() < 1e-10,
            "small angle got {:e}",
            ang[0]
        );
        assert!((ang[1] - t2).abs() < 1e-14, "large angle got {:e}", ang[1]);
    }

    #[test]
    fn machler_log1mexp_and_log_sinh_no_cancellation() {
        // Tiny a = 1e-12: log(1 - exp(-a)) ~ log(a) - a/2
        let a = 1e-12_f64;
        let got = log1mexp(a);
        let expected = a.ln() - 0.5 * a;
        assert!(
            (got - expected).abs() < 1e-14,
            "got={got}, expected={expected}"
        );

        // Large x = 1000 (sinh overflows f64, log_sinh_positive stays finite!)
        let ls = log_sinh_positive(1000.0);
        assert!((ls - (1000.0 - core::f64::consts::LN_2)).abs() < 1e-12);

        // Small x = 1e-10
        let ls_small = log_sinh_positive(1e-10);
        assert!((ls_small - (1e-10_f64).ln()).abs() < 1e-14);
    }

    #[test]
    fn asinc_and_analytic_derivative_accuracy() {
        assert!((asinc_certified(1.0) - 1.0).abs() < 1e-15);
        assert!((asinc_deriv_certified(1.0) - (-1.0 / 3.0)).abs() < 1e-15);
        // Continuity across x = 0.97 splice
        let left = asinc_deriv_certified(0.97 - 1e-12);
        let right = asinc_deriv_certified(0.97 + 1e-12);
        assert!((left - right).abs() < 1e-9, "left={left}, right={right}");
        // Near x = -1 where 1 - x*x cancels: compare against the true IEEE-754 input gap eps = 1 + xm
        let xm = -1.0 + 1e-12;
        let eps = 1.0 + xm;
        let val = asinc_certified(xm);
        let expected = xm.acos() / (eps * (2.0 - eps)).sqrt();
        assert!(
            ((val - expected) / expected).abs() < 1e-14,
            "val={val:e}, expected={expected:e}"
        );
    }

    #[test]
    fn chan_golub_leveque_no_cancellation() {
        // Naive sum_sq/n - mean^2 loses ALL precision on 1e9 + {1,2,3,4}
        let xs = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0];
        let st = welford_stats(&xs);
        assert!(
            (st.variance_pop() - 1.25).abs() < 1e-12,
            "got {}",
            st.variance_pop()
        );

        let a = welford_stats(&xs[..2]);
        let b = welford_stats(&xs[2..]);
        let merged = chan_merge(a, b);
        assert_eq!(merged.count, 4);
        assert!((merged.variance_pop() - 1.25).abs() < 1e-12);
    }

    #[test]
    fn ruiz_equilibrate_mixed_scale_matrix() {
        // Mixed-scale 3x3 matrix (energy + force blocks spanning 1e8)
        let mut a = [1e4, 1e-4, 1e0, 1e-4, 1e-4, 1e-2, 1e0, 1e-2, 1e4];
        let orig = a;
        let (dr, dc) = ruiz_equilibrate(&mut a, 3, 3, 50, 1e-12);
        // Check every row/col inf-norm is ~1.0
        for i in 0..3 {
            let rmax = (0..3).map(|j| a[i * 3 + j].abs()).fold(0.0_f64, f64::max);
            assert!((rmax - 1.0).abs() < 1e-10, "row {i} max={rmax}");
        }
        // Check exact reconstruction diag(dr) * orig * diag(dc) == a
        for i in 0..3 {
            for j in 0..3 {
                let rec = dr[i] * orig[i * 3 + j] * dc[j];
                assert!((rec - a[i * 3 + j]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn rump_fast_acc_sum_exact_sign_and_fab_sum() {
        let hard = [1e16, 1e-16, -1e16];
        assert_eq!(exact_sum_sign(&hard), 1);
        assert!((fast_acc_sum(&hard) - 1e-16).abs() < 1e-30);

        let hard_neg = [1e16, -1e-16, -1e16];
        assert_eq!(exact_sum_sign(&hard_neg), -1);

        let zero_sum = [1e16, -1e16, 1e-16, -1e-16];
        assert_eq!(exact_sum_sign(&zero_sum), 0);

        // FABsum over 4096 entries: compare against exact ReproAcc sum of the IEEE-754 inputs
        // Backward error bound O(b * u * sum |x_i|) = O(64 * 1.1e-16 * 4096) ~ 3e-11
        let xs: Vec<f64> = (0..4096)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 + 1e-12 })
            .collect();
        let got = fab_sum(&xs, 64);
        let exact = fast_acc_sum(&xs);
        assert!((got - exact).abs() < 1e-12, "got={got:e}, exact={exact:e}");
    }

    #[test]
    fn kahan_compensated_quadratic_and_extreme_scale() {
        // Kahan (2004) textbook cancellation: x^2 - 1e8 x + 1 = 0 -> roots ~1e-8 and 1e8
        let (r1, r2) = solve_quadratic_real(1.0, -1e8, 1.0).unwrap();
        assert!(((r1 - 1e-8) / 1e-8).abs() < 1e-15, "r1={r1:e}");
        assert!(((r2 - 1e8) / 1e8).abs() < 1e-15, "r2={r2:e}");

        // Near-double root where naive b*b - 4*a*c loses all bits:
        // (x - (1 + 1e-7))(x - (1 - 1e-7)) = x^2 - 2x + (1 - 1e-14)
        // Use exact dyadic perturbation: a = 1, b = -2, c = 1 - 2^-48 -> roots 1 +/- 2^-24
        let delta = ldexp_f64(1.0, -24);
        let c = 1.0 - ldexp_f64(1.0, -48);
        let (d1, d2) = solve_quadratic_real(1.0, -2.0, c).unwrap();
        assert!((d1 - (1.0 - delta)).abs() < 1e-15, "d1={d1:e}");
        assert!((d2 - (1.0 + delta)).abs() < 1e-15, "d2={d2:e}");

        // Extreme scaling: 1e250 * (x^2 - 3x + 2) = 0 -> roots 1 and 2 (naive overflows!)
        let (s1, s2) = solve_quadratic_real(1e250, -3e250, 2e250).unwrap();
        assert!((s1 - 1.0).abs() < 1e-15 && (s2 - 2.0).abs() < 1e-15);
    }

    #[test]
    fn kahan_needle_triangle_area() {
        // Kahan (2000) needle triangle: sides (100000.0, 99999.9999999, 0.0000002)
        // Exact area ~ 0.008660254... whereas naive Heron gives 0 or huge error
        let a = 1.0e8_f64;
        let b = 1.0e8_f64;
        let c = 1.0_f64;
        // Isosceles triangle with base c=1, legs a=b=1e8 -> height = sqrt(1e16 - 0.25) ~ 1e8, area ~ 0.5e8
        let area = kahan_triangle_area(a, b, c);
        assert!(((area - 0.5e8) / 0.5e8).abs() < 1e-14, "area={area:e}");

        // Extreme scale: equilateral triangle of side 1e150 -> area = sqrt(3)/4 * 1e300
        let big_area = kahan_triangle_area(1e150, 1e150, 1e150);
        let expected_big = (3.0_f64.sqrt() / 4.0) * 1e300;
        assert!(((big_area - expected_big) / expected_big).abs() < 1e-14);
    }

    #[test]
    fn graillat_comp_horner_near_multiple_root() {
        // (x - 1)^5 = x^5 - 5x^4 + 10x^3 - 10x^2 + 5x - 1 evaluated at x = 1 + 2^-10
        let coeffs = [1.0, -5.0, 10.0, -10.0, 5.0, -1.0];
        let eps = ldexp_f64(1.0, -10);
        let x = 1.0 + eps;
        let true_val = ldexp_f64(1.0, -50);
        let got = comp_horner(&coeffs, x);
        // Plain Horner loses ~15 decimal digits here; CompHorner recovers near-full precision!
        assert!(
            ((got - true_val) / true_val).abs() < 1e-12,
            "comp_horner={got:e}, true={true_val:e}"
        );
    }

    #[test]
    fn comp_clenshaw_recovers_cancelling_chebyshev_series() {
        assert_eq!(comp_clenshaw(&[], 0.5), (0.0, 0.0));
        assert_eq!(comp_clenshaw(&[3.5], 0.5), (3.5, 0.0));
        // Exact evaluation of 1 + 2*T_1(0.25) = 1.5
        let (v0, b0) = comp_clenshaw(&[1.0, 2.0], 0.25);
        assert!((v0 - 1.5).abs() <= 1e-15 && b0 > 0.0 && b0 < 1e-14);
        // Ill-conditioned cancelling Chebyshev series at x = 0.5 where T_k(0.5) is periodic:
        // [1, 0.5, -0.5, -1, -0.5, 0.5]
        let t_half = |k: usize| match k % 6 {
            0 => 1.0,
            1 => 0.5,
            2 => -0.5,
            3 => -1.0,
            4 => -0.5,
            _ => 0.5,
        };
        let mut coeffs = [0.0_f64; 16];
        for (k, coeff) in coeffs.iter_mut().enumerate() {
            let mut term = if k % 2 == 0 { 1.0e16 } else { -1.0e16 };
            if k == 0 {
                term += 4096.0;
            }
            *coeff = term / t_half(k);
        }
        let (val, bnd) = comp_clenshaw(&coeffs, 0.5);
        assert!(
            (val - 4096.0).abs() <= 1e-6,
            "comp_clenshaw={val:e}, bound={bnd:e}"
        );
        assert!(bnd.is_finite() && bnd >= 0.0);
    }

    #[test]
    fn baudin_smith_robust_complex_div_extreme_exponents() {
        // Overflow test: (1e307 + 1e307 i) / (1e307 - 1e307 i) = i
        let (re, im) = robust_complex_div(1e307, 1e307, 1e307, -1e307);
        assert!(
            re.abs() < 1e-15 && (im - 1.0).abs() < 1e-15,
            "got ({re}, {im})"
        );

        // Underflow test: (1e-307 + 1e-307 i) / (1e-307 + 1e-307 i) = 1
        let (re2, im2) = robust_complex_div(1e-307, 1e-307, 1e-307, 1e-307);
        assert!(
            (re2 - 1.0).abs() < 1e-15 && im2.abs() < 1e-15,
            "got ({re2}, {im2})"
        );

        // NaN inputs must never be swallowed by f64::max (maxNum) into 0.0
        for &(ar, ai, br, bi) in &[
            (0.0, f64::NAN, 1.0, 0.0),
            (0.0, 0.0, f64::NAN, 1.0),
            (1.0, 0.0, 0.0, f64::NAN),
            (f64::NAN, 0.0, 1.0, 1.0),
        ] {
            let (nr, ni) = robust_complex_div(ar, ai, br, bi);
            assert!(
                nr.is_nan() && ni.is_nan(),
                "expected (NaN, NaN) for ({ar}, {ai}) / ({br}, {bi}), got ({nr}, {ni})"
            );
        }
    }

    #[test]
    fn anderson_toms978_safe_givens_extreme_exponents() {
        let (c, s, r) = safe_givens(3e305, 4e305);
        assert!(((r - 5e305) / 5e305).abs() < 1e-15);
        assert!((c - 0.6).abs() < 1e-15 && (s - 0.8).abs() < 1e-15);

        let (cn, sn, rn) = safe_givens(3e-305, 4e-305);
        assert!(((rn - 5e-305) / 5e-305).abs() < 1e-15);
        assert!((cn - 0.6).abs() < 1e-15 && (sn - 0.8).abs() < 1e-15);

        // Subnormal inputs: 3e-315 has ~30-bit subnormal mantissa (1 ULP ~ 1e-9)
        let (c2, s2, r2) = safe_givens(3e-315, 4e-315);
        assert!(((r2 - 5e-315) / 5e-315).abs() < 1e-8, "r2={r2:e}");
        assert!((c2 - 0.6).abs() < 1e-8 && (s2 - 0.8).abs() < 1e-8);

        // NaN inputs must propagate to all three outputs even when the other is 0
        for &(f, g) in &[(0.0, f64::NAN), (f64::NAN, 0.0), (1.0, f64::NAN)] {
            let (nc, ns, nr) = safe_givens(f, g);
            assert!(
                nc.is_nan() && ns.is_nan() && nr.is_nan(),
                "expected (NaN, NaN, NaN) for ({f}, {g}), got ({nc}, {ns}, {nr})"
            );
        }

        let f_flush = -f64::from_bits(1);
        let (cf, sf, rf) = safe_givens(f_flush, 2.0);
        assert!(!cf.is_sign_negative(), "c bits {:016x}", cf.to_bits());
        assert_eq!(sf, -1.0);
        assert_eq!(rf, -2.0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn ldexp_and_software_sqrt_match_libm_edges() {
        let scaled = f64::from_bits(0x3fe0_0000_0000_0001);
        assert_eq!(ldexp_f64(scaled, -1074).to_bits(), 1);
        let samples = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::from_bits(0x001b_dbfc_a060_e7d8),
            f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0xfff8_0000_0000_0001),
        ];
        for x in samples {
            assert_eq!(
                sqrt_f64_software(x).to_bits(),
                x.sqrt().to_bits(),
                "sqrt {:016x}",
                x.to_bits()
            );
        }
    }

    #[test]
    fn mgs2_lauchli_orthogonality() {
        // Lauchli matrix: 4 x 3 with eps = 1e-7 -> kappa ~ 1e7, single-pass MGS loses orthogonality
        let eps = 1e-7_f64;
        // Column-major 4 x 3:
        let mut q = [1.0, eps, 0.0, 0.0, 1.0, 0.0, eps, 0.0, 1.0, 0.0, 0.0, eps];
        let rank = mgs2_reorthogonalize(&mut q, 4, 3);
        assert_eq!(rank, 3);
        // Verify ||Q^T Q - I||_max < 1e-14
        for i in 0..3 {
            for j in 0..3 {
                let mut d = 0.0;
                for row in 0..4 {
                    d += q[i * 4 + row] * q[j * 4 + row];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((d - expected).abs() < 1e-14, "Q^TQ[{i},{j}]={d:e}");
            }
        }
    }

    #[test]
    fn blue_norm2_simd_lengths_edges_and_rows() {
        for n in [
            0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257,
        ] {
            let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() * 3.5).collect();
            let got = blue_norm2(&v);
            let ref_val = blue_norm2_scaled(&v);
            if n == 0 {
                assert_eq!(got, 0.0);
            } else {
                let rel = (got - ref_val).abs() / ref_val.max(1e-300);
                assert!(
                    rel <= 4.0 * f64::EPSILON,
                    "n={n}: got={got:e} ref={ref_val:e}"
                );
            }
        }
        assert_eq!(blue_norm2(&[0.0; 33]), 0.0);
        assert_eq!(blue_norm2(&[-0.0; 17]), 0.0);
        assert!(blue_norm2(&[1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).is_nan());
        let mut with_nan = vec![1.0; 24];
        with_nan[0] = f64::NAN;
        assert!(blue_norm2(&with_nan).is_nan());
        let mut with_inf = vec![1.0; 24];
        with_inf[19] = f64::INFINITY;
        assert!(blue_norm2(&with_inf).is_infinite());

        // Batched row norms match blue_norm2 bit-for-bit.
        let rows = 11usize;
        let cols = 19usize;
        let mat: Vec<f64> = (0..rows * cols)
            .map(|i| {
                if i / cols == 5 {
                    1e305
                } else {
                    ((i as f64) + 1.0) * 0.1
                }
            })
            .collect();
        let mut out = vec![0.0; rows];
        blue_norm2_rows(&mat, rows, cols, &mut out);
        for r in 0..rows {
            assert_eq!(
                out[r].to_bits(),
                blue_norm2(&mat[r * cols..(r + 1) * cols]).to_bits()
            );
        }
    }

    #[test]
    fn kahan_sec12_sub_1e154_chord_underflow_fixed() {
        // Previously underflowed to 0.0 because ||u - v||^2 < 2^-1022 for theta < 1.5e-154.
        for &theta in &[1e-160_f64, 1e-220_f64, 1e-290_f64] {
            for &n in &[3usize, 12, 33] {
                let mut x = vec![0.0; n];
                let mut y = vec![0.0; n];
                x[0] = 1.0;
                y[0] = 1.0;
                y[1] = theta;
                let a = angle_rad(&x, &y);
                assert!(
                    ((a - theta) / theta).abs() < 1e-14,
                    "n={n}, theta={theta:e}, got={a:e}"
                );
                let mut y_neg = vec![0.0; n];
                y_neg[0] = -1.0;
                y_neg[1] = theta;
                let ac = acute_angle_rad(&x, &y_neg);
                assert!(
                    ((ac - theta) / theta).abs() < 1e-14,
                    "acute n={n}, theta={theta:e}, got={ac:e}"
                );
                // Simultaneous extreme norm (1e305) + tiny angle (1e-160)
                let mut xs = vec![0.0; n];
                let mut ys = vec![0.0; n];
                xs[0] = 1e305;
                ys[0] = 1e305;
                ys[1] = 1e305 * theta;
                let a_ext = angle_rad(&xs, &ys);
                assert!(
                    ((a_ext - theta) / theta).abs() < 1e-14,
                    "extreme n={n}, theta={theta:e}, got={a_ext:e}"
                );
            }
        }
    }

    #[test]
    fn ruiz_equilibrate_colmajor_matches_rowmajor() {
        let m = 4usize;
        let n = 3usize;
        let mut a_rm = vec![
            1e4, 1e-4, 1e0, 1e-4, 1e-4, 1e-2, 1e0, 1e-2, 1e4, 1e2, 1e-3, 1e1,
        ];
        let mut a_cm = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                a_cm[j * m + i] = a_rm[i * n + j];
            }
        }
        let orig_cm = a_cm.clone();
        let (dr_rm, dc_rm, it_rm) = ruiz_equilibrate_with_iters(&mut a_rm, m, n, 50, 1e-12);
        let (dr_cm, dc_cm, it_cm) =
            ruiz_equilibrate_with_iters_colmajor(&mut a_cm, m, n, 50, 1e-12);
        assert_eq!(it_rm, it_cm);
        for i in 0..m {
            assert!(((dr_cm[i] - dr_rm[i]) / dr_rm[i]).abs() < 1e-14);
        }
        for j in 0..n {
            assert!(((dc_cm[j] - dc_rm[j]) / dc_rm[j]).abs() < 1e-14);
        }
        for i in 0..m {
            for j in 0..n {
                let rec = dr_cm[i] * orig_cm[j * m + i] * dc_cm[j];
                assert!((rec - a_cm[j * m + i]).abs() < 1e-14);
                assert!((a_cm[j * m + i] - a_rm[i * n + j]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn cross_isa_blue_norm2_and_angles_bit_exact() {
        let mut lengths: Vec<usize> = (0..=67).collect();
        lengths.extend_from_slice(&[127, 128, 129, 257]);
        for &n in &lengths {
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((i * 29 + 5) as f64) * 0.071;
                    let (s, c) = crate::special::sincospi_certified(t);
                    if i % 13 == 0 {
                        s * 3.5 + 1.0e-7
                    } else {
                        c * 1.25
                    }
                })
                .collect();
            let y: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((i * 29 + 5) as f64) * 0.071;
                    let (s, c) = crate::special::sincospi_certified(t);
                    if i % 13 == 0 {
                        s * 3.5 + 1.0e-7 + 1.0e-12
                    } else {
                        c * 1.25 - 1.0e-11 * ((i + 1) as f64)
                    }
                })
                .collect();

            let (ref_max, ref_acc) = blue_norm2_pass_scalar(&x);
            if n > 0 {
                assert_eq!(
                    blue_norm2(&x).to_bits(),
                    sqrt_f64(ref_acc.value().max(0.0)).to_bits(),
                    "blue_norm2 dispatch vs scalar n={n}"
                );
            }
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            {
                if n >= 8
                    && std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma")
                {
                    let (m2, a2) = unsafe { blue_norm2_pass_avx2_fma(&x) };
                    assert_eq!(m2.to_bits(), ref_max.to_bits(), "blue_norm2 avx2 max n={n}");
                    assert_eq!(
                        a2.raw_sum().to_bits(),
                        ref_acc.raw_sum().to_bits(),
                        "blue_norm2 avx2 sum n={n}"
                    );
                    assert_eq!(
                        a2.raw_comp().to_bits(),
                        ref_acc.raw_comp().to_bits(),
                        "blue_norm2 avx2 comp n={n}"
                    );
                }
                if n >= 8 && std::is_x86_feature_detected!("avx512f") {
                    let (m5, a5) = unsafe { blue_norm2_pass_avx512(&x) };
                    assert_eq!(
                        m5.to_bits(),
                        ref_max.to_bits(),
                        "blue_norm2 avx512 max n={n}"
                    );
                    assert_eq!(
                        a5.raw_sum().to_bits(),
                        ref_acc.raw_sum().to_bits(),
                        "blue_norm2 avx512 sum n={n}"
                    );
                    assert_eq!(
                        a5.raw_comp().to_bits(),
                        ref_acc.raw_comp().to_bits(),
                        "blue_norm2 avx512 comp n={n}"
                    );
                }
                #[cfg(not(target_feature = "fma"))]
                if std::is_x86_feature_detected!("fma") {
                    let (mf, af) = unsafe { blue_norm2_pass_fma(&x) };
                    assert_eq!(mf.to_bits(), ref_max.to_bits(), "blue_norm2 fma max n={n}");
                    assert_eq!(
                        af.raw_sum().to_bits(),
                        ref_acc.raw_sum().to_bits(),
                        "blue_norm2 fma sum n={n}"
                    );
                    assert_eq!(
                        af.raw_comp().to_bits(),
                        ref_acc.raw_comp().to_bits(),
                        "blue_norm2 fma comp n={n}"
                    );
                }
            }
            if n > 0 {
                let inv_nx = 1.0 / blue_norm2(&x);
                let inv_ny = 1.0 / blue_norm2(&y);
                let (rmd, rad, rms, ras) = chord_pass_safe_scalar(&x, &y, inv_nx, inv_ny);
                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                {
                    if n >= 4
                        && std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("fma")
                    {
                        let (md, ad, ms, as_) =
                            unsafe { chord_pass_safe_avx2_fma(&x, &y, inv_nx, inv_ny) };
                        assert_eq!(md.to_bits(), rmd.to_bits(), "chord avx2 md n={n}");
                        assert_eq!(ms.to_bits(), rms.to_bits(), "chord avx2 ms n={n}");
                        assert_eq!(
                            ad.raw_sum().to_bits(),
                            rad.raw_sum().to_bits(),
                            "chord avx2 ad.sum n={n}"
                        );
                        assert_eq!(
                            ad.raw_comp().to_bits(),
                            rad.raw_comp().to_bits(),
                            "chord avx2 ad.comp n={n}"
                        );
                        assert_eq!(
                            as_.raw_sum().to_bits(),
                            ras.raw_sum().to_bits(),
                            "chord avx2 as.sum n={n}"
                        );
                        assert_eq!(
                            as_.raw_comp().to_bits(),
                            ras.raw_comp().to_bits(),
                            "chord avx2 as.comp n={n}"
                        );
                    }
                    if n >= 8 && std::is_x86_feature_detected!("avx512f") {
                        let (md, ad, ms, as_) =
                            unsafe { chord_pass_safe_avx512(&x, &y, inv_nx, inv_ny) };
                        assert_eq!(md.to_bits(), rmd.to_bits(), "chord avx512 md n={n}");
                        assert_eq!(ms.to_bits(), rms.to_bits(), "chord avx512 ms n={n}");
                        assert_eq!(
                            ad.raw_sum().to_bits(),
                            rad.raw_sum().to_bits(),
                            "chord avx512 ad.sum n={n}"
                        );
                        assert_eq!(
                            ad.raw_comp().to_bits(),
                            rad.raw_comp().to_bits(),
                            "chord avx512 ad.comp n={n}"
                        );
                        assert_eq!(
                            as_.raw_sum().to_bits(),
                            ras.raw_sum().to_bits(),
                            "chord avx512 as.sum n={n}"
                        );
                        assert_eq!(
                            as_.raw_comp().to_bits(),
                            ras.raw_comp().to_bits(),
                            "chord avx512 as.comp n={n}"
                        );
                    }
                    #[cfg(not(target_feature = "fma"))]
                    if std::is_x86_feature_detected!("fma") {
                        let (md, ad, ms, as_) =
                            unsafe { chord_pass_safe_fma(&x, &y, inv_nx, inv_ny) };
                        assert_eq!(md.to_bits(), rmd.to_bits(), "chord fma md n={n}");
                        assert_eq!(ms.to_bits(), rms.to_bits(), "chord fma ms n={n}");
                        assert_eq!(
                            ad.raw_sum().to_bits(),
                            rad.raw_sum().to_bits(),
                            "chord fma ad.sum n={n}"
                        );
                        assert_eq!(
                            ad.raw_comp().to_bits(),
                            rad.raw_comp().to_bits(),
                            "chord fma ad.comp n={n}"
                        );
                        assert_eq!(
                            as_.raw_sum().to_bits(),
                            ras.raw_sum().to_bits(),
                            "chord fma as.sum n={n}"
                        );
                        assert_eq!(
                            as_.raw_comp().to_bits(),
                            ras.raw_comp().to_bits(),
                            "chord fma as.comp n={n}"
                        );
                    }
                }
            }
        }
    }
}
