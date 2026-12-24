// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Special functions on double-double arithmetic (`no_std`, no `libm` dependency).
//!
//! - [`erfcx_certified`]: one pole-free Mobius `(11, 11)` rational on
//!   `t = (x - 3) / (x + 3)` for all `x >= 0` (`exact_rel <= 1.09e-18`,
//!   `min Q(t) = 0.9014`)
//! - [`erfcx_deriv`]: its derivative, for automatic-differentiation rules
//! - [`erfc_certified`] and [`erf_certified`]: exact split of `x^2` with `exp` and
//!   `erfcx` in double-double, which avoids the ~200-ULP rounding cliff of
//!   `exp(-x^2)`, and a series on `|x| <= 0.5`
//! - [`lambert_w0_certified`] and [`lambert_wm1_certified`]: branch-point Puiseux series
//!   around `-1/e` (Corless et al. 1996) and Halley steps with a double-double residual
//! - [`phi1_certified`] and [`phi2_certified`]: Kassam--Trefethen (2005)
//!   exponential-integrator functions `(exp(x) - 1)/x` and `(exp(x) - 1 - x)/x^2`
//! - [`sinpi_certified`] and [`cospi_certified`]: IEEE 754-2019 recommended functions
//!   with exact zeros at integers and half-integers
//! - [`sinhc_pair_certified`]: `sinh(x)/x` and `(x cosh(x) - sinh(x))/x^3`
//! - [`log_add_exp_certified`] and [`log_sum_exp_certified`]: shifted by the maximum
//!   (Blanchard, Higham & Higham 2021)
//!
//! Every series starts with its exact leading coefficients, held to ~106 bits where
//! rounding them would show. The remaining coefficients are minimax fits from Sollya 8.0
//! or from `scripts/certify/kernel_tables_derive.py`. Output bits do not depend on the
//! architecture, nor on whether an FMA runs in hardware. The `*_slice` functions run the
//! same kernels on several elements at a time.
//!
//! The error quoted with each kernel is the largest one found by the random searches of
//! `scripts/certify/sweep_hard_cases.c`, re-evaluated against 256-bit values. It is a
//! measurement, not a proved bound.

use crate::eft::{Sum2, fma_dispatch, fma_f64, sum2, two_prod_fma};
use crate::elem::{
    abs_f64, copysign_f64, exp_certified, exp_certified_slice, exp_dd, exp_dd_unscaled,
    exp_fine_dd, exp_inline, ln_dd, ln_inline, ln1p_certified, ln1p_dd, pow2_normal,
    scale_pow2_exact_or_ro,
};
use crate::lanes::{Kernel, Lanes, fast_two_sum, map_slice, two_sum};

// ============================================================================
// Internal 106-bit double-double arithmetic helpers (no_std, zero libm)
// ============================================================================

#[inline(always)]
fn dd_add<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let (s, e) = two_sum(a.0, b.0);
    fast_two_sum(s, e + (a.1 + b.1))
}

/// A double-double constant in every lane.
#[inline(always)]
fn splat_dd<L: Lanes>((hi, lo): (u64, u64)) -> (L, L) {
    (L::splat_bits(hi), L::splat_bits(lo))
}

#[inline(always)]
fn dd_mul<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let (p, e) = a.0.two_prod(b.0);
    fast_two_sum(p, e + a.0.fma(b.1, a.1 * b.0))
}

#[inline(always)]
fn dd_div<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let q1 = a.0 / b.0;
    let (p_hi, p_lo) = q1.two_prod(b.0);
    let (r_hi, r_lo) = two_sum(a.0, -p_hi);
    let r = r_hi + (r_lo - p_lo + a.1 - q1 * b.1);
    let q2 = r / b.0;
    fast_two_sum(q1, q2)
}

/// `s = x y + c` rounded once, and the rounded value of `x y + c - s`.
///
/// Requires `|x y| <= |c| / 2` or `c == 0`, which makes `c - s` exact.
#[inline(always)]
fn fma_with_error<L: Lanes>(x: L, y: L, c: L) -> (L, L) {
    let s = x.fma(y, c);
    (s, x.fma(y, c - s))
}

/// `2^-900`. Below it, the low part of a product `c x` can underflow.
const TINY: f64 = f64::from_bits(0x07b0_0000_0000_0000);

/// `(c_hi + c_lo) * ax` rounded once, for `0 < ax < TINY`. Scaling by `2^200` keeps the
/// low part.
#[inline]
fn mul_tiny(c_hi: f64, c_lo: f64, ax: f64) -> f64 {
    const TWO_200: f64 = f64::from_bits(0x4c70_0000_0000_0000);
    let xs = ax * TWO_200;
    let (h, h_lo) = two_prod_fma(c_hi, xs);
    scale_pow2_exact_or_ro(h, h_lo + c_lo * xs, -200)
}

use crate::siam::sqrt_f64;

// ============================================================================
// 1. erfcx (Mobius (11, 11) rational), erfc, erf
// ============================================================================

/// Certified supnorm relative error of the Mobius `(11, 11)` rational core of
/// [`erfcx_certified`] across `[0, +inf)` (`min Q(t) = 0.9014 > 0`, pole-free).
pub const ERFCX_MOBIUS_REL_BOUND: f64 = 1.1e-18;

const INV_SQRT_PI_HI: f64 = f64::from_bits(0x3fe2_0dd7_5042_9b6d);
const INV_SQRT_PI_LO: f64 = f64::from_bits(0x3c61_ae3a_914f_ed80);

/// Degree-11 numerator `(hi, lo)` of `g(t) = (x + 3) * erfcx(x)` for `t = (x - 3)/(x + 3)`.
const ERFCX_P: [(u64, u64); 12] = [
    (0x3ff1_2f21_ddd9_f5e2, 0xbc99_61e6_1585_6590),
    (0xbfd4_d78e_7808_ec33, 0x3c7a_b885_7804_faf4),
    (0x3ff0_1ad7_8cac_ad4e, 0x3c75_038f_8c79_845e),
    (0xbfd0_e2cf_836b_20f0, 0x3c7d_fad3_c9a7_1b03),
    (0x3fd7_92c8_102b_62ea, 0x3c7b_d21e_d36e_93fd),
    (0xbfb6_284f_dd90_0327, 0x3c57_4a3c_3845_0620),
    (0x3faf_d2ba_61b3_b644, 0x3c42_49b7_e199_be6c),
    (0xbf89_2753_5dff_befd, 0x3c1a_9e56_fc1c_9743),
    (0x3f71_ba2a_9b38_742a, 0xbc18_d74c_f5ae_a768),
    (0xbf43_b729_3867_811b, 0xbbe6_0257_73da_0e50),
    (0x3f15_520e_3cec_3c8a, 0xbb4f_a54b_bdb4_4062),
    (0xbed2_7584_c0dd_9f43, 0x3b53_5401_a481_a6e9),
];

/// Degree-11 denominator `(hi, lo)` of `g(t) = (x + 3) * erfcx(x)` (`Q(t) >= 0.9014` on `[-1, 1]`).
const ERFCX_Q: [(u64, u64); 12] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3fe0_9e27_0617_78f4, 0x3c87_211c_715e_a291),
    (0x3fea_12a8_3ed5_8f60, 0xbc8a_07b6_6f96_f280),
    (0x3fdb_678d_9a2e_efdc, 0xbc7f_36e4_a1be_ab4c),
    (0x3fd2_514d_fd5b_c5e3, 0xbc51_fb22_2f7b_96ad),
    (0x3fbf_4a20_c346_e6a0, 0xbc55_89db_33e8_f723),
    (0x3fa8_bcff_9d51_fdc8, 0xbc3f_545f_3df4_7a2a),
    (0x3f8d_59fc_b252_5157, 0xbc06_f261_cdb9_0742),
    (0x3f6b_e0a4_b166_c76f, 0xbc00_eadf_d126_47ae),
    (0x3f43_095f_2196_a818, 0xbbdc_8610_c123_43de),
    (0x3f11_1800_94a5_9aa7, 0x3baa_c5db_a45d_3d18),
    (0x3ecd_fbc5_cb96_c8e3, 0xbb0c_f2b0_7b27_6f5d),
];

/// First two coefficients of `erf(x) / x` in `x^2`, `2 / sqrt(pi)` and
/// `-2 / (3 sqrt(pi))`, to ~106 bits.
const ERF_C1_HI: f64 = f64::from_bits(0x3ff2_0dd7_5042_9b6d);
const ERF_C1_LO: f64 = f64::from_bits(0x3c71_ae3a_914f_ed80);
const ERF_C3_HI: f64 = f64::from_bits(0xbfd8_1274_6b03_79e7);
const ERF_C3_LO: f64 = f64::from_bits(0x3c6e_e12e_49ca_b700);
/// Minimax coefficients of the remaining terms on `|x| <= 0.5`, fitted with `c1` and
/// `c3` held at their exact values (`scripts/certify/kernel_tables_derive.py`).
const ERF_TAIL: [u64; 8] = [
    0x3fbc_e2f2_1a04_2bab, // c5
    0xbf9b_82ce_3128_4158, // c7
    0x3f75_65bc_d0c0_05a4, // c9
    0xbf4c_02db_2b0d_ba43, // c11
    0x3f1f_9a2b_d61a_42d4, // c13
    0xbeef_4be5_0f2e_e67c, // c15
    0x3ebb_7a22_c8bf_d15d, // c17
    0xbe83_b277_a960_b090, // c19
];

/// The rational of [`erfcx_certified`] for `0 < x <= 1e15`, in double-double.
///
/// Splits numerator and denominator into even and odd parts in `t`, which cuts the
/// serial dependency depth from 11 to 5.
#[inline(always)]
fn erfcx_rational<L: Lanes>(x: L) -> (L, L) {
    let three = L::splat(3.0);
    let den = two_sum(x, three);
    let t = dd_div(two_sum(x, -three), den);
    let t2 = dd_mul(t, t);

    let (mut p_even, mut p_odd) = (splat_dd(ERFCX_P[10]), splat_dd(ERFCX_P[11]));
    let (mut q_even, mut q_odd) = (splat_dd(ERFCX_Q[10]), splat_dd(ERFCX_Q[11]));
    let mut k = 10;
    while k > 0 {
        k -= 2;
        p_even = dd_add(dd_mul(p_even, t2), splat_dd(ERFCX_P[k]));
        p_odd = dd_add(dd_mul(p_odd, t2), splat_dd(ERFCX_P[k + 1]));
        q_even = dd_add(dd_mul(q_even, t2), splat_dd(ERFCX_Q[k]));
        q_odd = dd_add(dd_mul(q_odd, t2), splat_dd(ERFCX_Q[k + 1]));
    }
    let p = dd_add(p_even, dd_mul(t, p_odd));
    let q = dd_add(q_even, dd_mul(t, q_odd));
    dd_div(dd_div(p, q), den)
}

/// Double-double `erfcx(x)` for `x >= 0`.
#[inline(always)]
fn erfcx_pos_dd(x: f64) -> (f64, f64) {
    if x == 0.0 {
        return (1.0, 0.0);
    }
    if x > 1.0e15 {
        return dd_div((INV_SQRT_PI_HI, INV_SQRT_PI_LO), (x, 0.0));
    }
    erfcx_rational(x)
}

struct Erfcx;

impl Kernel<1> for Erfcx {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        // Subtracting 1 makes a zero negative, like the negative numbers.
        x.sub_bits(1.0e15_f64.to_bits() + 1)
            .and_not(x.sub_bits(1))
            .all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 1] {
        let (hi, lo) = erfcx_rational(x);
        [hi + lo]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erfcx_certified(x)]
    }
}

/// Body of [`erfcx_certified`].
#[inline(always)]
fn erfcx_inline(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if x >= 0.0 {
        let (hi, lo) = erfcx_pos_dd(x);
        return hi + lo;
    }
    let ax = -x;
    // 2*exp(x*x) first overflows at this binary64. The previous float stays finite.
    if ax >= 26.628_735_713_751_492 {
        return f64::INFINITY;
    }
    let (x2_hi, x2_lo) = two_prod_fma(ax, ax);
    let (eh, el, m) = exp_dd_unscaled(x2_hi);
    // Multiply by exp(x2_lo) ~ 1 + x2_lo + 0.5*x2_lo^2 (|x2_lo| < 1e-13).
    let corr = x2_lo + 0.5 * x2_lo * x2_lo;
    let e_unscaled = dd_mul((eh, el), (1.0, corr));
    let two_e_hi = scale_pow2_exact_or_ro(e_unscaled.0, e_unscaled.1, m + 1);
    if ax > 6.5 {
        return two_e_hi;
    }
    let scale = pow2_normal(m + 1);
    let two_e = (e_unscaled.0 * scale, e_unscaled.1 * scale);
    let neg = erfcx_pos_dd(ax);
    let res = dd_add(two_e, (-neg.0, -neg.1));
    res.0 + res.1
}

fma_dispatch! {
    /// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)`.
    ///
    /// For `x >= 0` it evaluates one pole-free Mobius `(11, 11)` rational on
    /// `t = (x - 3) / (x + 3)` in double-double, without calling `exp`. For `x < 0` it
    /// evaluates `2 * exp(x^2) - erfcx(-x)` with an exact split of `x^2`. The largest
    /// error found is `0.510 ULP`.
    pub fn erfcx_certified(x: f64) -> f64 => erfcx_inline;
}

/// `c_k = (2k + 1)!! / 2^k` for `k = 1..=16`. Only the last two products round.
///
/// With `t = 1/x^2`, `erfcx'(x) ~ -(1 - c_1 t + c_2 t^2 - ...) t / sqrt(pi)`.
const ERFCX_DERIV_SERIES: [f64; 16] = {
    let mut c = [1.5; 16];
    let mut k = 1;
    while k < c.len() {
        c[k] = c[k - 1] * (k as f64 + 1.5);
        k += 1;
    }
    c
};

/// Body of [`erfcx_deriv`].
#[inline(always)]
fn erfcx_deriv_inline(x: f64, y: f64) -> f64 {
    if x >= 10.0 {
        // The exact value is below half of the smallest binary64 number.
        if x > 1.0e162 {
            return -0.0;
        }
        let r = 1.0 / x;
        // b + b_lo = 1 / (sqrt(pi) x^2)
        let a = INV_SQRT_PI_HI * r;
        let a_lo = (fma_f64(-a, x, INV_SQRT_PI_HI) + INV_SQRT_PI_LO) * r;
        let b = a * r;
        let b_lo = (fma_f64(-b, x, a) + a_lo) * r;
        // t + t_lo = 1 / x^2
        let t = r * r;
        let t_lo = fma_f64(r, r, -t) + 2.0 * t * fma_f64(-r, x, 1.0);

        let mut tail = ERFCX_DERIV_SERIES[15];
        for &c in ERFCX_DERIV_SERIES[1..15].iter().rev() {
            tail = fma_f64(-t, tail, c);
        }
        let (q, q_lo) = fma_with_error(-t, tail, ERFCX_DERIV_SERIES[0]);
        // The sum of the series is 1 - w - w_lo.
        let w = t * q;
        let w_lo = fma_f64(t, q, -w) + (t_lo * q + t * q_lo);
        return -(b + fma_f64(b, -w, b_lo - (b * w_lo + b_lo * w)));
    }
    let two_y = 2.0 * y;
    let p = x * two_y;
    if !p.is_finite() {
        return p;
    }
    let p_lo = fma_f64(x, two_y, -p);
    let (s, s_lo) = two_sum(p, -2.0 * INV_SQRT_PI_HI);
    s + (s_lo + p_lo - 2.0 * INV_SQRT_PI_LO)
}

fma_dispatch! {
    /// Derivative of `erfcx` at `x`, given `y = erfcx(x)`.
    ///
    /// Below `x = 10` this is `2 x y - 2/sqrt(pi)` in double-double. For `x > 0` the two
    /// terms cancel, which multiplies the rounding error of `y` by about `2 x^2`, so the
    /// relative error grows to about `2e-14` at `x = 10`. From there on the value comes
    /// from 17 terms of the asymptotic series, and `y` is not used. The largest error
    /// found is then `0.510 ULP` up to `x = 1e152`. Above that the correction term
    /// underflows and the error stays below 1 ULP.
    ///
    /// The automatic-differentiation rules for Enzyme, JAX and PyTorch call this
    /// function, and the CUDA kernel repeats its steps.
    pub fn erfcx_deriv(x: f64, y: f64) -> f64 => erfcx_deriv_inline;
}

/// Double-double Horner step `c + w y` for `|c| > |w y|`. The low part collects the
/// rounding errors of the leading product and sum.
#[inline(always)]
fn horner_dd(y: (f64, f64), w: (f64, f64), c: (f64, f64)) -> (f64, f64) {
    let (p, p_err) = two_prod_fma(y.0, w.0);
    let p_lo = fma_f64(y.0, w.1, fma_f64(y.1, w.0, p_err));
    let (s, s_err) = fast_two_sum(c.0, p);
    (s, s_err + (p_lo + c.1))
}

/// Double-double `erf(x)` for `2^-900 <= |x| <= 0.5`.
///
/// The terms up to `x^5` keep their low parts. What follows is below 0.05% of the
/// result, so its rounding errors stay below 0.002 ULP.
#[inline(always)]
fn erf_small_dd(x: f64) -> (f64, f64) {
    let w = two_prod_fma(x, x);
    let mut p = f64::from_bits(ERF_TAIL[7]);
    for i in (1..7).rev() {
        p = fma_f64(p, w.0, f64::from_bits(ERF_TAIL[i]));
    }
    let y = fast_two_sum(f64::from_bits(ERF_TAIL[0]), p * w.0);
    let y = horner_dd(y, w, (ERF_C3_HI, ERF_C3_LO));
    let (q, q_lo) = horner_dd(y, w, (ERF_C1_HI, ERF_C1_LO));
    let (h, h_err) = two_prod_fma(x, q);
    fast_two_sum(h, fma_f64(x, q_lo, h_err))
}

/// `erfc(x) = (hi + lo) * 2^m` for `0.5 < x <= 27.3`.
///
/// Splits `x^2 = h + l` exactly and multiplies `exp(-h) * (1 - l + l^2/2)` by
/// [`erfcx_pos_dd`], which avoids the ~200-ULP rounding cliff of `exp(-x^2)`.
#[inline(always)]
fn erfc_pos_dd(x: f64) -> (f64, f64, i32) {
    let (x2_hi, x2_lo) = two_prod_fma(x, x);
    let (eh, el, m) = exp_dd_unscaled(-x2_hi);
    let corr = -x2_lo + 0.5 * x2_lo * x2_lo;
    let e_unscaled = dd_mul((eh, el), (1.0, corr));
    let (hi, lo) = dd_mul(e_unscaled, erfcx_pos_dd(x));
    (hi, lo, m)
}

/// Body of [`erfc_certified`].
#[inline(always)]
fn erfc_inline(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let ax = abs_f64(x);
    if ax <= 0.5 {
        // 2^-60
        if ax < 8.673_617_379_884_035e-19 {
            return 1.0;
        }
        let (e, e_lo) = erf_small_dd(-x);
        let (s, s_lo) = fast_two_sum(1.0, e);
        return s + (s_lo + e_lo);
    }
    if x < -6.5 {
        return 2.0;
    }
    // Past x = 27.3, erfc(x) < 2^-1075 (rounds to 0.0 in binary64).
    if x > 27.3 {
        return 0.0;
    }
    let (c, c_lo, m) = erfc_pos_dd(ax);
    if x > 0.0 {
        return scale_pow2_exact_or_ro(c, c_lo, m);
    }
    let scale = pow2_normal(m);
    let (s, s_lo) = fast_two_sum(2.0, -c * scale);
    s + (s_lo - c_lo * scale)
}

fma_dispatch! {
    /// Complementary error function `erfc(x) = 1 - erf(x)`, down to subnormal
    /// underflow near `x = 27.28`.
    ///
    /// Every branch is a double-double value that is rounded once, with a
    /// Boldo--Melquiond round-to-odd step in the subnormal range. The largest error
    /// found is `0.511 ULP`.
    pub fn erfc_certified(x: f64) -> f64 => erfc_inline;
}

/// Body of [`erf_certified`].
#[inline(always)]
fn erf_inline(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    let ax = abs_f64(x);
    let y = if ax < TINY {
        mul_tiny(ERF_C1_HI, ERF_C1_LO, ax)
    } else if ax <= 0.5 {
        let (hi, lo) = erf_small_dd(ax);
        hi + lo
    } else if ax >= 6.0 {
        1.0
    } else {
        let (c, c_lo, m) = erfc_pos_dd(ax);
        let scale = pow2_normal(m);
        let (s, s_lo) = fast_two_sum(1.0, -c * scale);
        s + (s_lo - c_lo * scale)
    };
    copysign_f64(y, x)
}

fma_dispatch! {
    /// Error function `erf(x)`, subnormal inputs included.
    ///
    /// Uses a double-double series for `|x| <= 0.5` and `1 - erfc(|x|)` in
    /// double-double above. The largest error found is `0.505 ULP`.
    pub fn erf_certified(x: f64) -> f64 => erf_inline;
}

// ============================================================================
// 2. Certified Lambert W0 and W_{-1} (Puiseux EFT + 106-bit DD Halley)
// ============================================================================

const E_HI: f64 = f64::from_bits(0x4005_bf0a_8b14_5769);
const E_LO: f64 = f64::from_bits(0x3ca4_d57e_e2b1_013a);
/// High binary64 part of `1 / e` (branch point `-1 / e` of Lambert `W`).
pub const INV_E_HI: f64 = f64::from_bits(0x3fd7_8b56_362c_ef38);

/// Exact Puiseux coefficients `c[k]` of `W((p^2/2 - 1)/e) = -1 + sum_{k=1}^{19} c[k] p^k`
/// (Corless, Gonnet, Hare, Jeffrey & Knuth 1996, Adv. Comput. Math. 5, 329--359).
const LAMBERT_PUISEUX: [u64; 20] = [
    0x0000_0000_0000_0000, // c[0]
    0x3ff0_0000_0000_0000, // c[1] = 1
    0xbfd5_5555_5555_5555, // c[2] = -1/3
    0x3fc3_8e38_e38e_38e4, // c[3] = 11/72
    0xbfb4_629b_7f0d_462a, // c[4]
    0x3fa6_c901_e573_ac90, // c[5]
    0xbf9a_9bbc_b24f_e29f, // c[6]
    0x3f90_02c9_8983_bc43, // c[7]
    0xbf83_b205_65de_449c, // c[8]
    0x3f78_a2b4_a926_30e7, // c[9]
    0xbf6f_38df_0d49_1306, // c[10]
    0x3f63_fee4_64a7_d9c5, // c[11]
    0xbf59_d620_108b_4284, // c[12]
    0x3f50_d075_d983_b845, // c[13]
    0xbf46_05a9_5d04_e643, // c[14]
    0x3f3c_ff77_5471_5cf2, // c[15]
    0xbf33_2e4f_1bc6_82e6, // c[16]
    0x3f29_7a8d_fca0_9940, // c[17]
    0xbf20_fbca_7a21_5b09, // c[18]
    0x3f16_b701_d0ea_b7e4, // c[19]
];

/// Compute `2 * (e * z + 1)` in 106-bit EFT for `z` near `-1/e`.
#[inline(always)]
fn branch_distance_2ez1(z: f64) -> (f64, f64) {
    let (p_hi, p_lo) = two_prod_fma(E_HI, z);
    let (s_hi, s_lo) = two_sum(p_hi, 1.0);
    let (ez1_hi, ez1_lo) = two_sum(s_hi, s_lo + p_lo + E_LO * z);
    (2.0 * ez1_hi, 2.0 * ez1_lo)
}

#[inline(always)]
fn eval_puiseux_dd(p_hi: f64, p_lo: f64) -> f64 {
    let mut q = f64::from_bits(LAMBERT_PUISEUX[19]);
    let mut k = 19usize;
    while k > 2 {
        k -= 1;
        q = fma_f64(q, p_hi, f64::from_bits(LAMBERT_PUISEUX[k]));
    }
    let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
    let (t_hi, t_lo) = two_sum(-1.0, p_hi);
    let corr = t_lo + p_lo + fma_f64(p_hi * p_hi, q, 2.0 * p_hi * p_lo * c2);
    t_hi + corr
}

#[inline(always)]
fn halley_dd_polish(mut w: f64, z: f64) -> f64 {
    let (e_hi, e_lo) = exp_dd(w);
    let (we_hi, mut we_lo) = two_prod_fma(w, e_hi);
    we_lo += w * e_lo;
    let (r_hi, r_lo) = two_sum(we_hi, -z);
    let f = r_hi + (r_lo + we_lo);
    let wp1 = w + 1.0;
    let denom = e_hi * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
    w -= f / denom;
    w
}

/// Newton correction for `w + ln|w| = ln|z|` with a double-double residual, where `lz`
/// is `ln|z|`. The caller subtracts it from `w`.
#[inline(always)]
fn lambert_log_correction(w: f64, lz: (f64, f64)) -> f64 {
    let (lw, lw_lo) = ln_dd(abs_f64(w));
    let (s, s_lo) = two_sum(w, lw);
    let (r, r_lo) = two_sum(s, -lz.0);
    let residual = r + (r_lo + (s_lo + (lw_lo - lz.1)));
    residual * w / (w + 1.0)
}

/// Body of [`lambert_w0_certified`].
#[inline(always)]
fn lambert_w0_inline(z: f64) -> f64 {
    if z.is_nan() {
        return z;
    }
    if z == f64::INFINITY {
        return f64::INFINITY;
    }
    if z == 0.0 {
        return z;
    }
    let mut w = if z < -0.32 {
        let (a_hi, a_lo) = branch_distance_2ez1(z);
        if a_hi <= 0.0 {
            return if a_hi == 0.0 { -1.0 } else { f64::NAN };
        }
        let p_hi = sqrt_f64(a_hi);
        let (sq_hi, sq_lo) = two_prod_fma(p_hi, p_hi);
        let p_lo = ((a_hi - sq_hi) - sq_lo + a_lo) / (2.0 * p_hi);
        if p_hi < 0.14 {
            return eval_puiseux_dd(p_hi, p_lo);
        }
        let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
        let c3 = f64::from_bits(LAMBERT_PUISEUX[3]);
        let c4 = f64::from_bits(LAMBERT_PUISEUX[4]);
        -1.0 + p_hi * (1.0 + p_hi * (c2 + p_hi * (c3 + p_hi * c4)))
    } else if z < 1.0 {
        if abs_f64(z) < 0.05 {
            z * (1.0 + z * (-1.0 + z * (1.5 + z * (-8.0 / 3.0 + z * (125.0 / 24.0)))))
        } else if z > -0.22 {
            z * (1.0 + (4.0 / 3.0) * z) / (1.0 + (7.0 / 3.0) * z + (5.0 / 6.0) * z * z)
        } else {
            let (a_hi, _) = branch_distance_2ez1(z);
            let p = sqrt_f64(if a_hi > 0.0 { a_hi } else { 0.0 });
            -1.0 + p * (1.0 + p * (-1.0 / 3.0 + p * (11.0 / 72.0))) / (1.0 + 0.18 * p * p)
        }
    } else {
        let l1 = ln_inline(z);
        if l1 > 1.0 {
            let l2 = ln_inline(l1);
            l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (2.0 * l1 * l1)
        } else {
            0.567_143_290_409_783_8 + (z - 1.0) * 0.361_896_256_634_889_2
        }
    };

    for _ in 0..3 {
        let ew = exp_inline(w);
        let f = fma_f64(w, ew, -z);
        let wp1 = w + 1.0;
        let denom = ew * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
        let dw = f / denom;
        w -= dw;
        if abs_f64(dw) <= 1.0e-13 * (1.0 + abs_f64(w)) {
            break;
        }
    }
    if w > 680.0 {
        // The logarithmic form avoids exp(w) overflow near z ~ 1e300.
        return w - lambert_log_correction(w, ln_dd(z));
    }
    halley_dd_polish(w, z)
}

fma_dispatch! {
    /// Principal branch of the Lambert function, `W_0(z)` for `z >= -1/e`.
    ///
    /// Uses a branch-point Puiseux series near `-1/e`, where Halley steps would divide
    /// `0/0`, and Halley steps with a double-double residual elsewhere. The largest
    /// error found is `0.519 ULP`, near `z = -0.3646`. Away from the branch point it is
    /// `0.502 ULP`.
    pub fn lambert_w0_certified(z: f64) -> f64 => lambert_w0_inline;
}

/// Body of [`lambert_wm1_certified`].
#[inline(always)]
fn lambert_wm1_inline(z: f64) -> f64 {
    if z.is_nan() || z > 0.0 {
        return f64::NAN;
    }
    if z == 0.0 {
        return f64::NEG_INFINITY;
    }
    let mut w = if z < -0.32 {
        let (a_hi, a_lo) = branch_distance_2ez1(z);
        if a_hi <= 0.0 {
            return if a_hi == 0.0 { -1.0 } else { f64::NAN };
        }
        let p_hi = -sqrt_f64(a_hi);
        let (sq_hi, sq_lo) = two_prod_fma(p_hi, p_hi);
        let p_lo = ((a_hi - sq_hi) - sq_lo + a_lo) / (2.0 * p_hi);
        if -p_hi < 0.14 {
            return eval_puiseux_dd(p_hi, p_lo);
        }
        let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
        let c3 = f64::from_bits(LAMBERT_PUISEUX[3]);
        let c4 = f64::from_bits(LAMBERT_PUISEUX[4]);
        -1.0 + p_hi * (1.0 + p_hi * (c2 + p_hi * (c3 + p_hi * c4)))
    } else {
        let l1 = ln_inline(-z);
        let l2 = ln_inline(-l1);
        l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (2.0 * l1 * l1)
    };

    if w < -680.0 {
        // The logarithmic form avoids exp(w) underflow for z near -1e-308.
        let lz = ln_dd(-z);
        for _ in 0..3 {
            let dw = lambert_log_correction(w, lz);
            w -= dw;
            if abs_f64(dw) <= 1.0e-15 * abs_f64(w) {
                break;
            }
        }
        return w;
    }

    for _ in 0..3 {
        let ew = exp_inline(w);
        let f = fma_f64(w, ew, -z);
        let wp1 = w + 1.0;
        let denom = ew * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
        let dw = f / denom;
        w -= dw;
        if abs_f64(dw) <= 1.0e-13 * abs_f64(w) {
            break;
        }
    }
    halley_dd_polish(w, z)
}

fma_dispatch! {
    /// Branch `-1` of the Lambert function, `W_{-1}(z)` for `-1/e <= z < 0`, subnormal
    /// `z` included. The largest error found is `0.509 ULP`.
    pub fn lambert_wm1_certified(z: f64) -> f64 => lambert_wm1_inline;
}

// ============================================================================
// 3. Kassam-Trefethen (2005) Exponential Integrator Functions phi_1, phi_2
// ============================================================================

/// `1/6` to ~106 bits.
const ONE_SIXTH_HI: f64 = f64::from_bits(0x3fc5_5555_5555_5555);
const ONE_SIXTH_LO: f64 = f64::from_bits(0x3c65_5555_5555_5555);
/// `1/24`, rounded.
const ONE_24TH: f64 = f64::from_bits(0x3fa5_5555_5555_5555);

/// Minimax coefficients of `phi1` from `x^3` on, on `|x| <= 0.5`, fitted with the
/// constants above in front of them (`scripts/certify/kernel_tables_derive.py`).
static PHI1_TAIL: [u64; 10] = [
    0x3fa5_5555_5555_558d, // c3
    0x3f81_1111_1111_1119, // c4
    0x3f56_c16c_16c0_0b4e, // c5
    0x3f2a_01a0_1a03_df8a, // c6
    0x3efa_01a0_1fdd_d605, // c7
    0x3ec7_1de3_9f02_fc3b, // c8
    0x3e92_7e44_9f2b_f751, // c9
    0x3e5a_e64f_021f_01d5, // c10
    0x3e22_022a_76ac_1df8, // c11
    0x3de6_164f_a40a_086b, // c12
];

/// Minimax coefficients of `phi2` from `x^3` on, in the same way.
static PHI2_TAIL: [u64; 10] = [
    0x3f81_1111_1111_111d, // c3
    0x3f56_c16c_16c1_6d6c, // c4
    0x3f2a_01a0_1a00_f95a, // c5
    0x3efa_01a0_19fd_d0ae, // c6
    0x3ec7_1de3_a841_418a, // c7
    0x3e92_7e4f_bcd0_cec0, // c8
    0x3e5a_e63a_0206_60f6, // c9
    0x3e21_eecf_f24b_6bb5, // c10
    0x3de6_268e_292a_20f8, // c11
    0x3da9_4e88_489d_46d2, // c12
];

/// `c0 + c1 x + c2 x^2 + x^3 P(x)` for `|x| <= 0.5` and the coefficients of `phi1` or
/// `phi2`.
///
/// The first three terms are within 1% of the sum, and both of their Horner steps have a
/// known error. The rest is small, so only the last addition has an error of half an ULP.
#[inline(always)]
fn phi_small<L: Lanes>(x: L, c0: f64, c1: (f64, f64), c2: f64, tail: &[u64; 10]) -> L {
    let x2 = x * x;
    let p = every_second(x2, tail, 1).fma(x, every_second(x2, tail, 0));
    let (s, s_err) = fma_with_error(x, L::splat(c2), L::splat(c1.0));
    let (r, r_err) = fma_with_error(x, s, L::splat(c0));
    r + x.fma(x2.fma(p, s_err + L::splat(c1.1)), r_err)
}

/// `c[i] + c[i + 2] y + ... + c[i + 8] y^4`.
#[inline(always)]
fn every_second<L: Lanes>(y: L, c: &[u64; 10], i: usize) -> L {
    L::splat_bits(c[i + 8])
        .fma(y, L::splat_bits(c[i + 6]))
        .fma(y, L::splat_bits(c[i + 4]))
        .fma(y, L::splat_bits(c[i + 2]))
        .fma(y, L::splat_bits(c[i]))
}

struct Phi1;

impl Kernel<1> for Phi1 {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(0.5).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 1] {
        // Adding -0.0 changes nothing, and the compiler drops it.
        [phi_small(x, 1.0, (0.5, -0.0), ONE_SIXTH_HI, &PHI1_TAIL)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [phi1_certified(x)]
    }
}

struct Phi2;

impl Kernel<1> for Phi2 {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(0.5).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 1] {
        let c1 = (ONE_SIXTH_HI, ONE_SIXTH_LO);
        [phi_small(x, 0.5, c1, ONE_24TH, &PHI2_TAIL)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [phi2_certified(x)]
    }
}

/// Body of [`phi1_certified`].
#[inline(always)]
fn phi1_inline(x: f64) -> f64 {
    if Phi1::covers(x) {
        return Phi1::eval(x)[0];
    }
    if x.is_nan() {
        return x;
    }
    // exp(-45) < 2^-64
    if x < -45.0 {
        return -1.0 / x;
    }
    // phi_1(x) ~ exp(x)/x first overflows at this binary64, not at 716.
    if x >= 716.356_891_387_817_9 {
        return f64::INFINITY;
    }
    if x <= 709.0 {
        let (eh, el) = exp_dd(x);
        let num = dd_add((eh, el), (-1.0, 0.0));
        let res = dd_div(num, (x, 0.0));
        return res.0 + res.1;
    }
    let (mh, ml, k) = exp_dd_unscaled(x);
    let (qh, ql) = dd_div((mh, ml), (x, 0.0));
    scale_pow2_exact_or_ro(qh, ql, k)
}

fma_dispatch! {
    /// Kassam--Trefethen exponential-integrator function
    /// `phi_1(x) = (exp(x) - 1) / x`, with `phi_1(0) = 1` and no cancellation near 0.
    /// The largest error found is `0.519 ULP`.
    pub fn phi1_certified(x: f64) -> f64 => phi1_inline;
}

/// Body of [`phi2_certified`].
#[inline(always)]
fn phi2_inline(x: f64) -> f64 {
    if Phi2::covers(x) {
        return Phi2::eval(x)[0];
    }
    if x.is_nan() {
        return x;
    }
    if x < -1.0e18 {
        return -1.0 / x;
    }
    if x < -40.0 {
        let (x2_hi, x2_lo) = two_prod_fma(x, x);
        let num = two_sum(-1.0, -x);
        let res = dd_div(num, (x2_hi, x2_lo));
        return res.0 + res.1;
    }
    if x > 723.0 {
        return f64::INFINITY;
    }
    if x <= 709.0 {
        let (eh, el) = exp_dd(x);
        let num = dd_add(dd_add((eh, el), (-1.0, 0.0)), (-x, 0.0));
        let (x2_hi, x2_lo) = two_prod_fma(x, x);
        let res = dd_div(num, (x2_hi, x2_lo));
        return res.0 + res.1;
    }
    let (mh, ml, k) = exp_dd_unscaled(x);
    let (x2_hi, x2_lo) = two_prod_fma(x, x);
    let (qh, ql) = dd_div((mh, ml), (x2_hi, x2_lo));
    scale_pow2_exact_or_ro(qh, ql, k)
}

fma_dispatch! {
    /// Kassam--Trefethen exponential-integrator function
    /// `phi_2(x) = (exp(x) - 1 - x) / x^2`, with `phi_2(0) = 1/2` and no cancellation
    /// near 0. The largest error found is `0.508 ULP`.
    pub fn phi2_certified(x: f64) -> f64 => phi2_inline;
}

// ============================================================================
// 4. IEEE 754-2019 sinpi(x) and cospi(x)
// ============================================================================

// For |r| <= 1/4 and w = r^2, both functions have the form a + b (d1 + d2 w + w^2 P(w)):
// sin(pi r) with a = 0 and b = r, cos(pi r) with a = 1 and b = w. Each constant holds
// the value of the sine, then the value of the cosine.

/// `d1` to ~106 bits: `pi` and `-pi^2 / 2`.
static TRIG_D1_HI: [u64; 2] = [0x4009_21fb_5444_2d18, 0xc013_bd3c_c9be_45de];
static TRIG_D1_LO: [u64; 2] = [0x3ca1_a626_3314_5c07, 0xbcb6_92b7_1366_cc04];
/// `d2`, rounded: `-pi^3 / 6` and `pi^4 / 24`.
static TRIG_D2: [u64; 2] = [0xc014_abbc_e625_be53, 0x4010_3c1f_081b_5ac4];
/// Minimax coefficients of `P`, fitted with the constants above in front of them
/// (`scripts/certify/kernel_tables_derive.py`).
static TRIG_TAIL: [[u64; 2]; 6] = [
    [0x4004_66bc_6775_ab7c, 0xbff5_5d3c_7e3c_b854], // r^5 and r^6
    [0xbfe3_2d2c_ce63_af7f, 0x3fce_1f50_686f_af13], // r^7 and r^8
    [0x3fb5_0783_49d9_d9c9, 0xbf9a_6d1e_f2d9_6ac8], // r^9 and r^10
    [0xbf7e_3076_ec7e_be8d, 0x3f5f_9ce3_95b5_6a2c], // r^11 and r^12
    [0x3f3e_908d_670b_0bc6, 0xbf1b_2f43_cca1_c49a], // r^13 and r^14
    [0xbef7_3d47_8b05_36f7, 0x0000_0000_0000_0000], // r^15 and none
];

/// `2^49`, the largest argument of [`trig_reduce`].
const TRIG_MAX: f64 = 562_949_953_421_312.0;

/// `ax = k / 2 + r` without rounding, for `0 <= ax <= 2^49`, an integer `k` and
/// `|r| <= 1/4`. Returns `(t, r)`, where the lowest bits of `t` are those of `k`.
#[inline(always)]
fn trig_reduce<L: Lanes>(ax: L) -> (L, L) {
    // 1.5 * 2^51, where neighbouring binary64 numbers are 1/2 apart.
    let shift = L::splat(3_377_699_720_527_872.0);
    let t = ax + shift;
    (t, ax - (t - shift))
}

/// `d1 + d2 w + w^2 P(w)` in double-double at `w + w_lo`, with the constants of the sine in
/// the lanes with bit 0 of `bits` clear and those of the cosine in the others. The first
/// two terms are within 1% of the sum.
#[inline(always)]
fn trig_series<L: Lanes>(w: L, w_lo: L, bits: L) -> (L, L) {
    let w2 = w * w;
    let p01 = trig_linear(w, bits, 0);
    let p = trig_linear(w, bits, 4)
        .fma(w2, trig_linear(w, bits, 2))
        .fma(w2, p01);

    let d2 = L::pick(bits, &TRIG_D2);
    let (q, q_err) = fma_with_error(w, d2, L::pick(bits, &TRIG_D1_HI));
    let q_err = q_err + L::pick(bits, &TRIG_D1_LO);
    (q, w_lo.fma(d2, w2.fma(p, q_err)))
}

/// `c[i] + c[i + 1] w` for the coefficients `c` of `P`.
#[inline(always)]
fn trig_linear<L: Lanes>(w: L, bits: L, i: usize) -> L {
    L::pick(bits, &TRIG_TAIL[i + 1]).fma(w, L::pick(bits, &TRIG_TAIL[i]))
}

/// `a + b q` rounded once.
#[inline(always)]
fn trig_sum<L: Lanes>(a: L, b: (L, L), q: (L, L)) -> L {
    let (h, h_err) = fma_with_error(b.0, q.0, a);
    h + b.0.fma(q.1, b.1.fma(q.0, h_err))
}

/// `sin(pi (k / 2 + r))` for the integer `k` in the lowest bits of `t`. Zeros are `+0`.
#[inline(always)]
fn sinpi_quadrant<L: Lanes>(t: L, r: L) -> L {
    // An odd k turns the sine into a cosine, and bit 1 of k is the sign.
    let zero = L::splat(0.0);
    let (w, w_lo) = r.two_prod(r);
    let a = L::pick(t, &[0, 0x3ff0_0000_0000_0000]);
    let b = (L::blend(t, r, w), L::blend(t, zero, w_lo));
    trig_sum(a, b, trig_series(w, w_lo, t)).negate_by_bit(t, 1) + zero
}

struct SinPi;

impl Kernel<1> for SinPi {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        let ax = x.abs();
        // Subtracting 1 makes a zero negative, so a zero does not count as tiny.
        let tiny = ax.sub_bits(TINY.to_bits()).and_not(ax.sub_bits(1));
        ax.abs_within(TRIG_MAX).and_not(tiny).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 1] {
        let (t, r) = trig_reduce(x.abs());
        [sinpi_quadrant(t, r).negate_by_bit(x, 63)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [sinpi_certified(x)]
    }
}

struct CosPi;

impl Kernel<1> for CosPi {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(TRIG_MAX).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 1] {
        // cos(pi x) = sin(pi (x + 1/2)), and t + 1/2 is exact.
        let (t, r) = trig_reduce(x.abs());
        [sinpi_quadrant(t + L::splat(0.5), r)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [cospi_certified(x)]
    }
}

/// [`SinPi`] and [`CosPi`] with one reduction.
struct SinCosPi;

impl Kernel<2> for SinCosPi {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        SinPi::covers(x)
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 2] {
        let zero = L::splat(0.0);
        let (t, r) = trig_reduce(x.abs());
        let (w, w_lo) = r.two_prod(r);
        let sine = trig_series(w, w_lo, L::splat_bits(0));
        let cosine = trig_series(w, w_lo, L::splat_bits(1));
        let even = trig_sum(zero, (r, zero), sine);
        let odd = trig_sum(L::splat(1.0), (w, w_lo), cosine);
        // The cosine is one quadrant ahead of the sine.
        let u = t + L::splat(0.5);
        let s = L::blend(t, even, odd).negate_by_bit(t, 1) + zero;
        let c = L::blend(u, even, odd).negate_by_bit(u, 1) + zero;
        [s.negate_by_bit(x, 63), c]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 2] {
        sincospi_certified(x).into()
    }
}

/// Exact IEEE-754 `floor(x)` without `std`.
#[inline(always)]
fn floor_f64(x: f64) -> f64 {
    const TWO52: f64 = 4_503_599_627_370_496.0; // 2^52
    let ax = abs_f64(x);
    if ax >= TWO52 || x.is_nan() {
        return x;
    }
    let t = if x >= 0.0 {
        (x + TWO52) - TWO52
    } else {
        (x - TWO52) + TWO52
    };
    if t > x { t - 1.0 } else { t }
}

/// [`sincospi_certified`] for the arguments that [`SinCosPi`] does not cover.
#[cold]
fn sincospi_extreme(x: f64) -> [f64; 2] {
    if !x.is_finite() {
        return [f64::NAN; 2];
    }
    let ax = abs_f64(x);
    let [s, c] = if ax < TINY {
        let [pi, pi_lo] = [TRIG_D1_HI[0], TRIG_D1_LO[0]].map(f64::from_bits);
        [mul_tiny(pi, pi_lo, ax), 1.0]
    } else {
        // ax mod 2, without rounding.
        SinCosPi::eval(ax - 2.0 * floor_f64(0.5 * ax))
    };
    [s.negate_by_bit(x, 63), c]
}

/// Body of [`sinpi_certified`].
#[inline(always)]
fn sinpi_inline(x: f64) -> f64 {
    if SinPi::covers(x) {
        SinPi::eval(x)[0]
    } else {
        sincospi_extreme(x)[0]
    }
}

fma_dispatch! {
    /// IEEE 754-2019 `sinpi(x) = sin(pi * x)` with exact zeros at the integers. The
    /// largest error found is `0.511 ULP`.
    pub fn sinpi_certified(x: f64) -> f64 => sinpi_inline;
}

/// Body of [`cospi_certified`].
#[inline(always)]
fn cospi_inline(x: f64) -> f64 {
    if CosPi::covers(x) {
        CosPi::eval(x)[0]
    } else {
        sincospi_extreme(x)[1]
    }
}

fma_dispatch! {
    /// IEEE 754-2019 `cospi(x) = cos(pi * x)` with exact `+0.0` at the half-integers.
    /// The largest error found is `0.511 ULP`.
    pub fn cospi_certified(x: f64) -> f64 => cospi_inline;
}

/// Body of [`sincospi_certified`].
#[inline(always)]
fn sincospi_inline(x: f64) -> (f64, f64) {
    if SinCosPi::covers(x) {
        SinCosPi::eval(x).into()
    } else {
        sincospi_extreme(x).into()
    }
}

fma_dispatch! {
    /// `(sin(pi * x), cos(pi * x))` from one argument reduction. Same bits as
    /// [`sinpi_certified`] and [`cospi_certified`].
    pub fn sincospi_certified(x: f64) -> (f64, f64) => sincospi_inline;
}

// ============================================================================
// 4b. sinhc_pair: (sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)
// ============================================================================

/// Sollya 8.0 minimax coefficients for `sinhc(x) = 1 + (c2_hi + c2_lo)*w + w^2*tail(w)`
/// on `|x| <= 1` (`w = x^2`), relative error `< 3.1e-19`.
const SINHC_C2_HI: f64 = f64::from_bits(0x3fc5_5555_5555_5556);
const SINHC_C2_LO: f64 = f64::from_bits(0xbc69_19e1_3085_dc6e);
const SINHC_TAIL: [u64; 6] = [
    0x3f81_1111_1111_10a1,
    0x3f2a_01a0_1a02_91e2,
    0x3ec7_1de3_a45f_83d0,
    0x3e5a_e646_765c_0a48,
    0x3de6_11a3_a67f_e5ad,
    0x3d6b_4cf6_49aa_99a0,
];

/// First two coefficients of `(x*cosh(x) - sinh(x))/x^3` in `x^2`, `1/3` and `1/30`, to
/// ~106 bits.
const SINHC_E0_HI: f64 = f64::from_bits(0x3fd5_5555_5555_5555);
const SINHC_E0_LO: f64 = f64::from_bits(0x3c75_5555_5555_5555);
const SINHC_E1_HI: f64 = f64::from_bits(0x3fa1_1111_1111_1111);
const SINHC_E1_LO: f64 = f64::from_bits(0x3c21_1111_1111_1111);
/// Minimax coefficients of the remaining terms on `|x| <= 1`, fitted with `e0` and `e1`
/// held at their exact values (`scripts/certify/kernel_tables_derive.py`).
const SINHC_E_TAIL: [u64; 6] = [
    0x3f53_8138_1381_3802, // e2
    0x3ef7_1de3_a557_02c2, // e3
    0x3e90_cfeb_60ad_ce5a, // e4
    0x3e20_8db4_ec8d_f0ca, // e5
    0x3da7_8a7a_a777_f2d6, // e6
    0x3d29_a3f4_b1a3_82ec, // e7
];

/// Body of [`sinhc_pair_certified`].
#[inline(always)]
fn sinhc_pair_inline(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (1.0, 1.0 / 3.0);
    }
    let ax = abs_f64(x);
    if ax.is_infinite() {
        return (f64::INFINITY, f64::INFINITY);
    }
    if ax <= 1.0 {
        let (w_hi, w_lo) = two_prod_fma(ax, ax);
        let mut ps = f64::from_bits(SINHC_TAIL[5]);
        for i in (0..5).rev() {
            ps = fma_f64(ps, w_hi, f64::from_bits(SINHC_TAIL[i]));
        }
        let (t1, e1) = two_prod_fma(SINHC_C2_HI, w_hi);
        let (s1, es1) = two_sum(1.0, t1);
        let corr_s = es1 + e1 + fma_f64(SINHC_C2_HI, w_lo, SINHC_C2_LO * w_hi) + (w_hi * w_hi) * ps;
        let sinhc = s1 + corr_s;

        let mut pe = f64::from_bits(SINHC_E_TAIL[5]);
        for i in (0..5).rev() {
            pe = fma_f64(pe, w_hi, f64::from_bits(SINHC_E_TAIL[i]));
        }
        let (a, a_lo) = two_prod_fma(SINHC_E1_HI, w_hi);
        let (s2, s2_lo) = fast_two_sum(SINHC_E0_HI, a);
        let tail = fma_f64(SINHC_E1_HI, w_lo, w_hi * fma_f64(pe, w_hi, SINHC_E1_LO));
        let e_val = s2 + (s2_lo + ((a_lo + SINHC_E0_LO) + tail));
        return (sinhc, e_val);
    }
    if ax <= 680.0 {
        // Double-double sinh and cosh, so x*cosh(x) - sinh(x) keeps the cancelled bits.
        let ep = exp_dd(ax);
        let em = exp_dd(-ax);
        let sh = dd_mul((0.5, 0.0), dd_add(ep, (-em.0, -em.1)));
        let ch = dd_mul((0.5, 0.0), dd_add(ep, em));
        let sinhc = dd_div(sh, (ax, 0.0));
        let (x2_hi, x2_lo) = two_prod_fma(ax, ax);
        let x3 = dd_mul((x2_hi, x2_lo), (ax, 0.0));
        let num = dd_add(dd_mul((ax, 0.0), ch), (-sh.0, -sh.1));
        let e_dd = dd_div(num, x3);
        return (sinhc.0 + sinhc.1, e_dd.0 + e_dd.1);
    }
    // Both sinh(x)/x (~ exp(x)/(2x)) and (x*cosh(x)-sinh(x))/x^3 (~ exp(x)/(2x^2))
    // overflow f64::MAX well before x = 730 (thresholds ~717.05 and ~723.65), so guard
    // early to keep ax - SHIFT strictly inside exp_dd_unscaled's |x| <= 750 contract.
    if ax >= 730.0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    // Shift by 16 so exp(ax - 16) stays inside exp_dd_unscaled (|x| <= 750).
    // exp(-2*ax) is 0 in binary64 here, so both components are pure exponentials.
    const SHIFT: f64 = 16.0;
    let (th, tl, m) = exp_dd_unscaled(ax - SHIFT);
    let half = dd_mul(exp_dd(SHIFT), (0.5, 0.0));
    let q = dd_div(dd_mul((th, tl), half), (ax, 0.0));
    let sinhc = scale_pow2_exact_or_ro(q.0, q.1, m);
    let (x2_hi, x2_lo) = two_prod_fma(ax, ax);
    let x3 = dd_mul((x2_hi, x2_lo), (ax, 0.0));
    let num = dd_mul(dd_mul((th, tl), half), (ax - 1.0, 0.0));
    let qe = dd_div(num, x3);
    let e_val = scale_pow2_exact_or_ro(qe.0, qe.1, m);
    (sinhc, e_val)
}

fma_dispatch! {
    /// `(sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)`.
    ///
    /// Both components are even in `x`, smooth and cancellation-free across `x = 0`
    /// (`(1.0, 1.0/3.0)` at `0.0`), and finite up to their true binary64 overflow
    /// thresholds (`|x| ~ 717` and `|x| ~ 723.6`). The largest errors found are
    /// `0.514 ULP` and `0.510 ULP`.
    pub fn sinhc_pair_certified(x: f64) -> (f64, f64) => sinhc_pair_inline;
}

// ============================================================================
// 5. Blanchard-Higham-Higham (2021) Compensated log_add_exp and log_sum_exp
// ============================================================================

/// Body of [`log_add_exp_certified`].
#[inline(always)]
fn log_add_exp_inline(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let (d, d_lo) = two_sum(lo, -hi);
    if d <= -746.0 {
        return hi;
    }
    if d < -700.0 {
        // exp(d) is below 2^-1009.
        if abs_f64(hi) >= TINY {
            return hi;
        }
        // The sum may be subnormal. It is formed at 2^1000 times its size and rounds once.
        let (e, e_lo, m) = exp_dd_unscaled(d);
        let unit = pow2_normal(m + 1000);
        let (s, s_lo) = two_sum(hi * pow2_normal(1000), e * unit);
        let (s, s_lo) = two_sum(s, s_lo + e_lo * unit);
        let sign = copysign_f64(1.0, s);
        return sign * scale_pow2_exact_or_ro(sign * s, sign * s_lo, -1000);
    }
    let (q, q_lo) = exp_fine_dd(d);
    let (l, l_lo) = ln1p_dd(q, q_lo + q * d_lo);
    let (s, s_lo) = two_sum(hi, l);
    s + (s_lo + l_lo)
}

fma_dispatch! {
    /// `ln(exp(a) + exp(b))` without overflow.
    ///
    /// Adds `ln(1 + exp(min - max))` to the larger argument in double-double. The
    /// largest error found is `0.501 ULP` away from the zero of the result. The result
    /// crosses zero where `exp(a) + exp(b) = 1`. Next to that curve the absolute error
    /// stays small, but the relative error is not bounded.
    pub fn log_add_exp_certified(a: f64, b: f64) -> f64 => log_add_exp_inline;
}

/// `ln(sum_i exp(x_i))` with a compensated sum (Blanchard, Higham & Higham 2021).
///
/// Shifts by `m = max_i x_i` and leaves one occurrence of `m` out of the sum
/// `s = sum_{i != k} exp(x_i - m)`, so that `m + ln(1 + s)` keeps terms with `s << 1`
/// that `1 + s` would absorb. The sum runs on [`Sum2`].
///
/// Each `x_i - m`, each exponential, the sum and the logarithm are rounded, so the
/// error can reach a few ULP. Next to a zero of the result only the absolute error is
/// small.
#[inline]
#[must_use]
pub fn log_sum_exp_certified(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut max_idx = 0usize;
    let mut max_val = xs[0];
    if max_val.is_nan() {
        return f64::NAN;
    }
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    if max_val.is_infinite() {
        return max_val;
    }
    if xs.len() >= 16 {
        let mut d_buf = [0.0_f64; 256];
        let mut e_buf = [0.0_f64; 256];
        let mut acc = Sum2::new();
        let mut offset = 0usize;
        while offset < xs.len() {
            let chunk_n = (xs.len() - offset).min(256);
            let mut has_any = false;
            for k in 0..chunk_n {
                let d = xs[offset + k] - max_val;
                if offset + k == max_idx || d <= -746.0 {
                    d_buf[k] = -1000.0;
                } else {
                    d_buf[k] = d;
                    has_any = true;
                }
            }
            if has_any {
                exp_certified_slice(&d_buf[..chunk_n], &mut e_buf[..chunk_n]);
                acc.add(sum2(&e_buf[..chunk_n]));
            }
            offset += chunk_n;
        }
        return max_val + ln1p_certified(acc.value());
    }
    let mut acc = Sum2::new();
    for (i, &v) in xs.iter().enumerate() {
        if i == max_idx {
            continue;
        }
        let d = v - max_val;
        if d > -746.0 {
            acc.add(exp_certified(d));
        }
    }
    max_val + ln1p_certified(acc.value())
}

// ============================================================================
// 6. Slices
// ============================================================================

/// `out[i] = erfcx_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// outside `(0, 1e15]` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn erfcx_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Erfcx, 1>(xs, [out]);
}

/// `out[i] = erfcx_deriv(xs[i], ys[i])`, with the same bits.
///
/// # Panics
/// If the slices differ in length.
pub fn erfcx_deriv_slice(xs: &[f64], ys: &[f64], out: &mut [f64]) {
    assert!(
        xs.len() == out.len() && ys.len() == out.len(),
        "slice lengths differ"
    );
    for ((o, &x), &y) in out.iter_mut().zip(xs).zip(ys) {
        *o = erfcx_deriv(x, y);
    }
}

/// `out[i] = phi1_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// outside `[-0.5, 0.5]` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn phi1_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Phi1, 1>(xs, [out]);
}

/// `out[i] = phi2_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// outside `[-0.5, 0.5]` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn phi2_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Phi2, 1>(xs, [out]);
}

/// `out[i] = sinpi_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// above `2^49`, or a nonzero one below `2^-900`, is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn sinpi_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<SinPi, 1>(xs, [out]);
}

/// `out[i] = cospi_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// above `2^49` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn cospi_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<CosPi, 1>(xs, [out]);
}

/// `(s_out[i], c_out[i]) = sincospi_certified(xs[i])`, with the same bits and one
/// argument reduction per element. Vectorized like [`sinpi_certified_slice`].
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn sincospi_certified_slice(xs: &[f64], s_out: &mut [f64], c_out: &mut [f64]) {
    map_slice::<SinCosPi, 2>(xs, [s_out, c_out]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::check_limits;

    #[test]
    fn lanes_cover_their_intervals() {
        check_limits::<Erfcx, 1>(&[1.0e15], |x| x > 0.0 && x <= 1.0e15);
        check_limits::<Phi1, 1>(&[0.5], |x| x.abs() <= 0.5);
        check_limits::<Phi2, 1>(&[0.5], |x| x.abs() <= 0.5);
        check_limits::<CosPi, 1>(&[TRIG_MAX], |x| x.abs() <= TRIG_MAX);
        let sine = |x: f64| x == 0.0 || (TINY..=TRIG_MAX).contains(&x.abs());
        check_limits::<SinPi, 1>(&[TINY, TRIG_MAX], sine);
        check_limits::<SinCosPi, 2>(&[TINY, TRIG_MAX], sine);
    }

    #[test]
    fn erfcx_matches_known_values_to_sub_ulp() {
        assert_eq!(erfcx_certified(0.0), 1.0);
        // erfcx(1) = e * erfc(1) = 0.42758357615580700441
        let e1 = erfcx_certified(1.0);
        assert!((e1 - 0.427_583_576_155_807).abs() < 2.0e-16, "e1={e1}");
        // erfcx(10) = 0.056140992743822585858
        let e10 = erfcx_certified(10.0);
        assert!(
            (e10 - 0.056_140_992_743_822_59).abs() < 2.0e-17,
            "e10={e10}"
        );
        // Large asymptotic: erfcx(1e20) = 1/(sqrt(pi)*1e20)
        let big = erfcx_certified(1.0e20);
        assert!((big - INV_SQRT_PI_HI * 1.0e-20).abs() <= 1.0e-35);
    }

    #[test]
    fn erfcx_deriv_matches_known_values() {
        // Values to 17 digits. Below 10 the tolerance follows the cancellation, 2 x^2 + 1
        // rounding errors of erfcx(x).
        let below = [
            (-2.0, -436.891_996_727_007_4),
            (0.0, -core::f64::consts::FRAC_2_SQRT_PI),
            (1.0, -0.273_212_014_783_898_56),
            (3.0, -0.054_372_260_007_172_87),
            (9.75, -0.005_843_661_481_610_977),
        ];
        for (x, want) in below {
            let got = erfcx_deriv(x, erfcx_certified(x));
            let tol = (2.0 * x * x + 1.0) * 1.2e-16 * f64::abs(want);
            assert!((got - want).abs() <= tol, "x = {x}: {got} vs {want}");
        }
        let above = [
            (10.0, -0.005_559_312_219_060_857),
            (12.5, -0.003_576_692_069_814_553),
            (1.0e3, -5.641_887_372_654_967e-7),
            (9999.0, -5.643_024_299_261_808e-9),
            (1.0e6, -5.641_895_835_469_1e-13),
        ];
        for (x, want) in above {
            let got = erfcx_deriv(x, f64::NAN);
            assert!(
                got.to_bits().abs_diff(f64::to_bits(want)) <= 1,
                "x = {x}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn erfcx_deriv_at_the_ends_of_the_range() {
        // erfcx overflows below -26.6, and its derivative with it.
        assert_eq!(erfcx_deriv(-30.0, f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(
            erfcx_deriv(f64::NEG_INFINITY, f64::INFINITY),
            f64::NEG_INFINITY
        );
        assert!(erfcx_deriv(f64::NAN, 1.0).is_nan());
        // 2 x overflows here, 2 y does not.
        assert_eq!(erfcx_deriv(-1.0e308, 0.0), -2.0 * INV_SQRT_PI_HI);

        // The last results are subnormal, then the value rounds to zero.
        let exact = INV_SQRT_PI_HI * 1.0e-160 * 1.0e-160;
        assert_eq!(erfcx_deriv(1.0e160, 0.0), -exact);
        assert!(erfcx_deriv(4.7e161, 0.0) < 0.0);
        for x in [4.8e161, 1.0e162, 1.0e163, f64::MAX, f64::INFINITY] {
            assert_eq!(erfcx_deriv(x, 0.0).to_bits(), (-0.0_f64).to_bits());
        }
    }

    #[test]
    fn erfcx_deriv_slice_returns_the_scalar_bits() {
        let xs: alloc::vec::Vec<f64> = (0..70).map(|i| f64::from(i) * 0.37 - 9.0).collect();
        let mut ys = alloc::vec![0.0; xs.len()];
        erfcx_certified_slice(&xs, &mut ys);
        let mut out = alloc::vec![0.0; xs.len()];
        erfcx_deriv_slice(&xs, &ys, &mut out);
        for ((&x, &y), &d) in xs.iter().zip(&ys).zip(&out) {
            assert_eq!(d.to_bits(), erfcx_deriv(x, y).to_bits(), "x = {x}");
        }
    }

    #[test]
    fn erfc_and_erf_subnormal_and_symmetry() {
        assert_eq!(erfc_certified(0.0), 1.0);
        assert_eq!(erf_certified(0.0), 0.0);
        // erfc(1) = 0.15729920705028513066
        let c1 = erfc_certified(1.0);
        assert!((c1 - 0.157_299_207_050_285_13).abs() < 2.0e-16, "c1={c1}");
        // Deep tail where naive exp(-x^2) loses >150 ULPs: erfc(26) = 5.6631924088561428465e-296
        let c26 = erfc_certified(26.0);
        assert!(
            (c26 - 5.663_192_408_856_143e-296).abs() < 1.0e-310,
            "c26={c26:e}"
        );
        // Subnormal tail: erfc(27.0) = 5.23705e-319 > 0
        let c27 = erfc_certified(27.0);
        assert!(
            c27 > 0.0 && (c27 - 5.237_05e-319).abs() < 1.0e-322,
            "c27={c27:e}"
        );
        assert_eq!(erf_certified(-0.25), -erf_certified(0.25));
        assert!((erfc_certified(-0.3) + erfc_certified(0.3) - 2.0).abs() < 1.0e-15);
    }

    #[test]
    fn lambert_w0_and_wm1_identities() {
        assert_eq!(lambert_w0_certified(0.0), 0.0);
        // Omega constant: W_0(1) = 0.567143290409783873
        let omega = lambert_w0_certified(1.0);
        assert!((omega - 0.567_143_290_409_783_8).abs() <= 2.0e-16);
        // W_0(e) = 1.0
        assert!((lambert_w0_certified(core::f64::consts::E) - 1.0).abs() <= 2.0e-16);
        // Exact 50-digit check at z = 1e12
        assert!((lambert_w0_certified(1.0e12) - 24.435_004_404_934_91).abs() <= 1.0e-14);
        // Branch point: W_0(-1/e) == W_{-1}(-1/e) == -1
        let z_bp = -INV_E_HI + 1.0e-14;
        let w0 = lambert_w0_certified(z_bp);
        let wm1 = lambert_wm1_certified(z_bp);
        assert!(w0 > -1.0 && w0 < -0.999_999);
        assert!(wm1 < -1.0 && wm1 > -1.000_001);
        // Round-trip w * exp(w) == z on both branches (scaled by condition number |w + 1|)
        for &z in &[-0.36, -0.2, -0.01, 0.5, 10.0, 1.0e12] {
            let w = lambert_w0_certified(z);
            let resid = (w * exp_certified(w) - z).abs();
            let cond = (w + 1.0).abs().max(1.0);
            assert!(
                resid <= 4.0 * cond * f64::EPSILON * z.abs().max(1.0),
                "w0({z})={w}"
            );
        }
        for &z in &[-0.36, -0.2, -0.01, -1.0e-10] {
            let w = lambert_wm1_certified(z);
            let resid = (w * exp_certified(w) - z).abs();
            let cond = (w + 1.0).abs().max(1.0);
            assert!(
                resid <= 4.0 * cond * f64::EPSILON * z.abs().max(1.0e-15),
                "wm1({z})={w}"
            );
        }
    }

    #[test]
    fn phi1_and_phi2_no_cancellation() {
        assert_eq!(phi1_certified(0.0), 1.0);
        assert_eq!(phi2_certified(0.0), 0.5);
        // At x = 1e-12, naive (exp(x) - 1 - x)/x^2 returns 0.0 (total cancellation)!
        let p1 = phi1_certified(1.0e-12);
        let p2 = phi2_certified(1.0e-12);
        assert!((p1 - (1.0 + 0.5e-12)).abs() <= 1.0e-15, "p1={p1}");
        assert!((p2 - (0.5 + 1.0e-12 / 6.0)).abs() <= 1.0e-15, "p2={p2}");
        // At x = 1.0: phi1(1) = e - 1, phi2(1) = e - 2
        assert!((phi1_certified(1.0) - (core::f64::consts::E - 1.0)).abs() < 2.0e-15);
        assert!((phi2_certified(1.0) - (core::f64::consts::E - 2.0)).abs() < 2.0e-15);
    }

    #[test]
    fn sinpi_cospi_exact_nodes() {
        for n in -10..=10 {
            let nf = n as f64;
            assert_eq!(sinpi_certified(nf), 0.0);
            assert_eq!(cospi_certified(nf), if n % 2 == 0 { 1.0 } else { -1.0 });
            assert_eq!(cospi_certified(nf + 0.5), 0.0);
            assert_eq!(
                sinpi_certified(nf + 0.5),
                if n % 2 == 0 { 1.0 } else { -1.0 }
            );
        }
        assert_eq!(sinpi_certified(1.0e16), 0.0);
        assert_eq!(cospi_certified(1.0e16), 1.0);
        let s = sinpi_certified(0.25);
        let c = cospi_certified(0.25);
        assert!((s - core::f64::consts::FRAC_1_SQRT_2).abs() < 2.0e-16);
        assert!((c - core::f64::consts::FRAC_1_SQRT_2).abs() < 2.0e-16);
    }

    #[test]
    fn log_sum_exp_precision_and_overflow_safety() {
        let big = [1000.0, 1000.0];
        assert!((log_sum_exp_certified(&big) - (1000.0 + core::f64::consts::LN_2)).abs() < 2.0e-13);
        let tiny_tail = [0.0, -35.0];
        let got = log_sum_exp_certified(&tiny_tail);
        let expected = exp_certified(-35.0);
        assert!((got - expected).abs() <= 2.0 * f64::EPSILON * expected);
        assert!(
            (log_add_exp_certified(1000.0, 1000.0) - (1000.0 + core::f64::consts::LN_2)).abs()
                < 2.0e-13
        );
    }

    #[test]
    fn simd_slice_kernels_match_scalar_exactly() {
        let mut xs_pos = alloc::vec::Vec::new();
        for i in 0..73usize {
            xs_pos.push((i as f64) * 0.37 + 0.01);
        }
        // Include boundary/special lanes in a mixed slice.
        let mut xs_mix = xs_pos.clone();
        xs_mix[3] = 0.0;
        xs_mix[19] = -1.25;
        xs_mix[37] = 1.0e20;

        let mut out = alloc::vec![0.0; xs_mix.len()];
        erfcx_certified_slice(&xs_mix, &mut out);
        for (i, (&x, &y)) in xs_mix.iter().zip(out.iter()).enumerate() {
            let ref_y = erfcx_certified(x);
            assert_eq!(
                y.to_bits(),
                ref_y.to_bits(),
                "erfcx_slice bit mismatch at i={i} x={x}: {y} vs {ref_y}"
            );
        }

        let xs_exp: alloc::vec::Vec<f64> = (0..73).map(|i| (i as f64) * 0.23 - 8.5).collect();
        let mut out_exp = alloc::vec![0.0; xs_exp.len()];
        exp_certified_slice(&xs_exp, &mut out_exp);
        for (i, (&x, &y)) in xs_exp.iter().zip(out_exp.iter()).enumerate() {
            let ref_y = exp_certified(x);
            assert_eq!(
                y.to_bits(),
                ref_y.to_bits(),
                "exp_slice bit mismatch at i={i} x={x}: {y} vs {ref_y}"
            );
        }

        let xs_phi: alloc::vec::Vec<f64> = (0..73).map(|i| ((i as f64) / 73.0) - 0.5).collect();
        let mut out_p1 = alloc::vec![0.0; xs_phi.len()];
        let mut out_p2 = alloc::vec![0.0; xs_phi.len()];
        phi1_certified_slice(&xs_phi, &mut out_p1);
        phi2_certified_slice(&xs_phi, &mut out_p2);
        for (i, &x) in xs_phi.iter().enumerate() {
            assert_eq!(
                out_p1[i].to_bits(),
                phi1_certified(x).to_bits(),
                "phi1 mismatch at {i}"
            );
            assert_eq!(
                out_p2[i].to_bits(),
                phi2_certified(x).to_bits(),
                "phi2 mismatch at {i}"
            );
        }

        let xs_trig: alloc::vec::Vec<f64> = (0..73).map(|i| (i as f64) * 0.25 - 9.0).collect();
        let mut out_s = alloc::vec![0.0; xs_trig.len()];
        let mut out_c = alloc::vec![0.0; xs_trig.len()];
        sinpi_certified_slice(&xs_trig, &mut out_s);
        cospi_certified_slice(&xs_trig, &mut out_c);
        for (i, &x) in xs_trig.iter().enumerate() {
            let rs = sinpi_certified(x);
            let rc = cospi_certified(x);
            assert_eq!(
                out_s[i].to_bits(),
                rs.to_bits(),
                "sinpi bit mismatch at i={i} x={x}: {} vs {rs}",
                out_s[i]
            );
            assert_eq!(
                out_c[i].to_bits(),
                rc.to_bits(),
                "cospi bit mismatch at i={i} x={x}: {} vs {rc}",
                out_c[i]
            );
        }

        // Verify SIMD chunked log_sum_exp_certified against scalar reference on 300 elements.
        let xs_lse: alloc::vec::Vec<f64> =
            (0..300).map(|i| ((i as f64) * 0.19).sin() * 5.0).collect();
        let got_lse = log_sum_exp_certified(&xs_lse);
        let max_v = xs_lse.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ref_lse = max_v + xs_lse.iter().map(|&v| (v - max_v).exp()).sum::<f64>().ln();
        assert!(
            (got_lse - ref_lse).abs() < 1e-13,
            "lse={got_lse} ref={ref_lse}"
        );

        // Verify sincospi_certified and sincospi_certified_slice across lengths 0..=73
        let mut sc_s = alloc::vec![0.0; xs_trig.len()];
        let mut sc_c = alloc::vec![0.0; xs_trig.len()];
        sincospi_certified_slice(&xs_trig, &mut sc_s, &mut sc_c);
        for (i, &x) in xs_trig.iter().enumerate() {
            let (rs, rc) = sincospi_certified(x);
            assert_eq!(
                rs.to_bits(),
                sinpi_certified(x).to_bits(),
                "sincospi s mismatch at {i}"
            );
            assert_eq!(
                rc.to_bits(),
                cospi_certified(x).to_bits(),
                "sincospi c mismatch at {i}"
            );
            assert_eq!(
                sc_s[i].to_bits(),
                rs.to_bits(),
                "sincospi_slice s mismatch at i={i} x={x}: {} vs {rs}",
                sc_s[i]
            );
            assert_eq!(
                sc_c[i].to_bits(),
                rc.to_bits(),
                "sincospi_slice c mismatch at i={i} x={x}: {} vs {rc}",
                sc_c[i]
            );
        }
    }

    #[test]
    fn sinhc_pair_certified_accuracy_and_overflow_safety() {
        let (s0, e0) = sinhc_pair_certified(0.0);
        assert_eq!(s0.to_bits(), 1.0_f64.to_bits());
        assert_eq!(e0.to_bits(), (1.0_f64 / 3.0).to_bits());

        let (sn, en) = sinhc_pair_certified(f64::NAN);
        assert!(sn.is_nan() && en.is_nan());
        assert_eq!(
            sinhc_pair_certified(f64::INFINITY),
            (f64::INFINITY, f64::INFINITY)
        );
        assert_eq!(
            sinhc_pair_certified(f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY)
        );

        // Even symmetry
        assert_eq!(sinhc_pair_certified(-0.75), sinhc_pair_certified(0.75));
        assert_eq!(sinhc_pair_certified(-5.25), sinhc_pair_certified(5.25));

        // Small x: no catastrophic cancellation
        for &x in &[1.0e-12, 1.0e-6, 0.5, 1.0, 1.0001, 10.0, 50.0] {
            let (sv, ev) = sinhc_pair_certified(x);
            let (s_ref, e_ref) = if x < 1.0e-3 {
                let w = x * x;
                (
                    1.0 + w * (1.0 / 6.0 + w / 120.0),
                    1.0 / 3.0 + w * (1.0 / 30.0 + w / 840.0),
                )
            } else {
                let sh = x.sinh();
                let ch = x.cosh();
                (sh / x, (x * ch - sh) / (x * x * x))
            };
            assert!(
                (sv - s_ref).abs() <= 4.0 * f64::EPSILON * s_ref.abs(),
                "sinhc({x})={sv} ref={s_ref}"
            );
            assert!(
                (ev - e_ref).abs() <= 8.0 * f64::EPSILON * e_ref.abs(),
                "E({x})={ev} ref={e_ref}"
            );
        }

        // Shifted high-exponent regime (naive sinh(709.5) overflows!)
        let (s709, e709) = sinhc_pair_certified(709.0);
        assert!(s709.is_finite() && s709 > 0.0, "s709={s709}");
        assert!(e709.is_finite() && e709 > 0.0, "e709={e709}");
        let (s710, e710) = sinhc_pair_certified(710.0);
        assert!(s710.is_finite() && s710 > s709, "s710={s710}");
        assert!(e710.is_finite() && e710 > 0.0, "e710={e710}");

        // E(x) stays finite up to ~723.6 even where sinhc(x) itself overflows.
        // E(720) = 0.5 * exp(704) * exp(16) * 719 / 720^3 ~= 4.739e306.
        // The ratio is applied before exp(16) so the product does not overflow.
        let (s720, e720) = sinhc_pair_certified(720.0);
        assert!(s720.is_infinite(), "sinhc(720) genuinely overflows: {s720}");
        let ref_e720 =
            0.5 * (704.0_f64).exp() * (719.0 / (720.0 * 720.0 * 720.0)) * (16.0_f64).exp();
        assert!(
            e720.is_finite() && (e720 - ref_e720).abs() <= 8.0 * f64::EPSILON * ref_e720,
            "e720={e720:e} ref={ref_e720:e}"
        );
    }

    #[test]
    fn log_add_exp_certified_preserves_small_hi_past_minus_40() {
        let got = log_add_exp_certified(0.0, -41.0);
        let expected = (-41.0_f64).exp().ln_1p();
        assert!(
            (got - expected).abs() <= 2.0 * f64::EPSILON * expected,
            "got={got:e} expected={expected:e}"
        );
        // hi + ln1p(exp(lo - hi)) = 1e-50 + ln1p(exp(-100 - 1e-50)),
        // which is 1e-50 + exp(-100) in binary64, not bare exp(-100).
        let got2 = log_add_exp_certified(1.0e-50, -100.0);
        let exp2 = 1.0e-50 + (-100.0_f64).exp();
        assert!(
            (got2 - exp2).abs() <= 4.0 * f64::EPSILON * exp2,
            "got2={got2:e} exp2={exp2:e}"
        );
    }

    #[test]
    fn log_add_exp_rounds_once_next_to_the_smallest_numbers() {
        // The larger argument, the smaller one, and a + exp(b) from bc(1) with 420 digits, all
        // but the second in units of 2^-1074. ln(1 + exp(b - a)) exp(a) is the same to 300 digits.
        let unit = f64::from_bits(1);
        let cases = [
            (
                (1_i64 << 52) + 255,
                -702.0 - 155.0 / 8_796_093_022_208.0,
                2_705_282_593_025_263_612_i64,
            ),
            (0, -705.0, 134_463_868_393_161_102),
            (0, -744.5, 1),
            (0, -745.25, 0),
            (2 * ((1 << 53) - 1), -701.3125, 5_389_154_779_835_264_020),
            (-(1 << 52), -708.390625, 26_167_477_616_098),
            (-(1 << 52), -708.40625, -44_060_052_046_891),
            ((1 << 54) + 4_000_012, -703.5, 620_639_647_846_488_074),
            ((1 << 54) + 4_000_012, -702.0625, 2_555_161_464_728_400_863),
        ];
        for (a, b, want) in cases {
            let want = (want as f64) * unit;
            let a = (a as f64) * unit;
            assert_eq!(
                log_add_exp_certified(a, b).to_bits(),
                want.to_bits(),
                "{a:e} {b}"
            );
            assert_eq!(
                log_add_exp_certified(b, a).to_bits(),
                want.to_bits(),
                "{a:e} {b}"
            );
        }
        // A larger number does not notice the smaller one.
        for a in [TINY, -TINY, 1.0, -1.0] {
            assert_eq!(log_add_exp_certified(a, a - 701.0), a);
        }
    }

    #[test]
    fn phi2_certified_large_negative_no_overflow() {
        let v = phi2_certified(-1.0e200);
        assert!(v.is_finite(), "phi2(-1e200)={v}");
        assert!(
            (v - 1.0e-200).abs() <= 2.0 * f64::EPSILON * 1.0e-200,
            "v={v:e}"
        );
        assert_eq!(phi2_certified(f64::NEG_INFINITY), 0.0);
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn special_slices_cross_isa_bit_exact() {
        use crate::lanes::assert_isas_match_scalar;

        let mut xs_erfcx: alloc::vec::Vec<f64> =
            (0..137).map(|i| 0.001 + (i as f64) * 0.37).collect();
        xs_erfcx[0] = 0.0;
        xs_erfcx[1] = -0.0;
        xs_erfcx[9] = -1.5;
        xs_erfcx[25] = 1.0e20;
        xs_erfcx[33] = f64::INFINITY;
        assert_isas_match_scalar::<Erfcx, 1>(&xs_erfcx);

        let mut xs_phi: alloc::vec::Vec<f64> =
            (0..137).map(|i| -0.5 + (i as f64) / 136.0).collect();
        xs_phi[0] = -0.0;
        xs_phi[1] = 0.0;
        xs_phi[17] = -1.5;
        xs_phi[35] = 2.5;
        assert_isas_match_scalar::<Phi1, 1>(&xs_phi);
        assert_isas_match_scalar::<Phi2, 1>(&xs_phi);

        let mut xs_trig: alloc::vec::Vec<f64> =
            (0..137).map(|i| -9.25 + (i as f64) * 0.137).collect();
        let special = [
            0.0,
            -0.0,
            -1.0,
            1.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            4_503_599_627_370_496.0,
            f64::from_bits(1),
            -1.0e-300,
            1.0e300,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        xs_trig[..special.len()].copy_from_slice(&special);
        assert_isas_match_scalar::<SinPi, 1>(&xs_trig);
        assert_isas_match_scalar::<CosPi, 1>(&xs_trig);
        assert_isas_match_scalar::<SinCosPi, 2>(&xs_trig);
    }

    /// Subnormal and tiny arguments of `sinpi`, and arguments past `2^49`.
    #[test]
    fn sinpi_cospi_extreme_arguments() {
        // pi * 2^-1074 = 3.14 ulp and pi * 1.5 * 2^-1000, each rounded once.
        assert_eq!(sinpi_certified(f64::from_bits(1)), f64::from_bits(3));
        assert_eq!(sinpi_certified(-f64::from_bits(1)), -f64::from_bits(3));
        let two_m1000 = pow2_normal(-1000);
        assert_eq!(
            sinpi_certified(1.5 * two_m1000),
            1.5 * core::f64::consts::PI * two_m1000
        );
        assert_eq!(cospi_certified(1.0e-300), 1.0);
        for (x, c) in [
            (4_503_599_627_370_497.0, -1.0), // 2^52 + 1
            (9_007_199_254_740_991.0, -1.0), // 2^53 - 1
            (1.0e300, 1.0),
        ] {
            assert_eq!(sinpi_certified(x).to_bits(), 0.0_f64.to_bits());
            assert_eq!(sinpi_certified(-x).to_bits(), (-0.0_f64).to_bits());
            assert_eq!(sincospi_certified(-x), (-0.0, c));
            assert_eq!(cospi_certified(x), c);
        }
        // The first arguments past 2^49, one eighth of an integer apart.
        let x = 562_949_953_421_312.0 + 0.125;
        assert_eq!(sinpi_certified(x), sinpi_certified(0.125));
        assert_eq!(cospi_certified(x), cospi_certified(0.125));
        assert!(sinpi_certified(f64::INFINITY).is_nan() && cospi_certified(f64::NAN).is_nan());
    }
}
