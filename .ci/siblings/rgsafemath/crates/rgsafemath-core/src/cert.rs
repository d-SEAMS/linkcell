// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Runtime forward-error bounds, error-class calculus, directed-rounding
//! intervals, and a zero-dependency exact dyadic-rational oracle for auditing
//! floating-point reductions to infinite precision.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::eft::unit_roundoff;

/// Higham's \(\gamma_n = \frac{n u}{1 - n u}\) for \(n u < 1\), else `f64::INFINITY`.
#[inline]
pub fn gamma(n: usize) -> f64 {
    let nu = (n as f64) * unit_roundoff();
    if nu >= 1.0 {
        return f64::INFINITY;
    }
    let q = nu / (1.0 - nu);
    // fl(nu / (1 - nu)) can round down. For every integer n < 2^53 both
    // nu and (1 - nu) are exact, so a single division is the only rounding.
    // One ulp upward is therefore an upper bound on the real gamma_n.
    if q.is_finite() && q > 0.0 {
        q.next_up()
    } else {
        q
    }
}

/// Forward-error class count \(\mathcal{E}_D\) for subtraction-free positive
/// arithmetic (as used in certified Grassmann--Taksar--Heyman elimination).
///
/// An exact real quantity \(x > 0\) approximated by \(\hat{x}\) in error class
/// \(k\) satisfies \(|\hat{x} - x| \le \gamma_k \, x\) whenever \(k u < 1\).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ErrorClass(pub u64);

impl ErrorClass {
    /// Exact input (zero rounding operations).
    pub const EXACT: Self = Self(0);

    /// Class of `fl(a * b)` or `fl(a / b)` for positive inputs in classes `self`, `other`.
    #[inline]
    pub const fn mul_or_div(self, other: Self) -> Self {
        Self(self.0.saturating_add(other.0).saturating_add(1))
    }

    /// Class of `fl(a + b)` for positive inputs in classes `self`, `other`.
    #[inline]
    pub const fn add_plain(self, other: Self) -> Self {
        let m = if self.0 >= other.0 { self.0 } else { other.0 };
        Self(m.saturating_add(1))
    }

    /// Class of a `Sum2` compensated sum of `n_terms` positive inputs whose
    /// maximum input class is `max_input`.
    ///
    /// By Ogita--Rump--Oishi (2005), a compensated sum of nonnegative terms adds
    /// at most `1` ulp for `n_terms <= 2` and `2` for `n_terms >= 3` while
    /// `(n_terms - 1) u < 1/2`.
    #[inline]
    pub const fn sum2_positive(max_input: Self, n_terms: usize) -> Self {
        let overhead = if n_terms <= 1 {
            0
        } else if n_terms == 2 {
            1
        } else {
            2
        };
        Self(max_input.0.saturating_add(overhead))
    }

    /// Relative forward-error upper bound \(\gamma_k\).
    #[inline]
    pub fn rel_bound(self) -> f64 {
        gamma(self.0 as usize)
    }
}

/// Closed binary64 interval with tight directed arithmetic for finite endpoints.
///
/// The hardware path assumes IEEE nearest-even and gradual underflow. The
/// public bounds and representation are unchanged.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Interval {
    /// Guaranteed lower bound.
    pub lo: f64,
    /// Guaranteed upper bound.
    pub hi: f64,
}

impl Interval {
    /// Degenerate point interval `[x, x]`.
    #[inline]
    pub const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    /// Construct `[lo, hi]` (if either is NaN, both become NaN).
    #[inline]
    pub fn new(lo: f64, hi: f64) -> Self {
        if lo.is_nan() || hi.is_nan() {
            Self {
                lo: f64::NAN,
                hi: f64::NAN,
            }
        } else {
            Self {
                lo: lo.min(hi),
                hi: lo.max(hi),
            }
        }
    }

    /// `true` if both endpoints are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }

    /// `true` if the interval is identically `[0.0, 0.0]`.
    #[inline]
    pub fn is_zero(self) -> bool {
        self.lo == 0.0 && self.hi == 0.0
    }

    /// Interval width `hi - lo`.
    #[inline]
    pub fn width(self) -> f64 {
        self.hi - self.lo
    }

    /// Midpoint `0.5 * (lo + hi)`.
    #[inline]
    pub fn midpoint(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    /// Outward rounding enclosure of a single rounded binary64 operation.
    #[inline]
    pub fn widen(p: f64) -> Self {
        if p == 0.0 {
            return Self::point(0.0);
        }
        if !p.is_finite() {
            return Self { lo: p, hi: p };
        }
        let mag = (unit_roundoff() * p.abs()).next_up();
        Self {
            lo: (p - mag).next_down(),
            hi: (p + mag).next_up(),
        }
    }

    /// Outwardly inflate both endpoints by `radius >= 0`.
    #[inline]
    pub fn inflate(self, radius: f64) -> Self {
        if radius == 0.0 {
            return self;
        }
        let r = radius.abs();
        Self {
            lo: (self.lo - r).next_down(),
            hi: (self.hi + r).next_up(),
        }
    }

    /// Hull (join) of two intervals, propagating NaNs strictly.
    #[inline]
    pub fn join(self, other: Self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || other.lo.is_nan() || other.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// Negation `[-hi, -lo]`.
    #[inline]
    pub fn negate(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    /// Verified interval addition `self + other`.
    ///
    /// Finite operands always use directed rounding, including signed zeros.
    /// The zero short-circuit stays only for a non-finite operand, so
    /// `NaN + 0` still returns the non-finite interval.
    #[inline]
    pub fn add_interval(self, other: Self) -> Self {
        if self.is_finite() && other.is_finite() {
            return Self {
                lo: add_directed::<false>(self.lo, other.lo),
                hi: add_directed::<true>(self.hi, other.hi),
            };
        }
        if other.is_zero() {
            return self;
        }
        if self.is_zero() {
            return other;
        }
        if self.lo.is_nan() || self.hi.is_nan() || other.lo.is_nan() || other.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        // Opposite infinities are not a real sum. The whole line still
        // encloses every defined finite value of the other corners.
        let lo_opp = self.lo.is_infinite()
            && other.lo.is_infinite()
            && self.lo.is_sign_negative() != other.lo.is_sign_negative();
        let hi_opp = self.hi.is_infinite()
            && other.hi.is_infinite()
            && self.hi.is_sign_negative() != other.hi.is_sign_negative();
        if lo_opp || hi_opp {
            return Self {
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            };
        }
        Self {
            lo: add_endpoint::<false>(self.lo, other.lo),
            hi: add_endpoint::<true>(self.hi, other.hi),
        }
    }

    /// Verified interval subtraction `self - other`.
    #[inline]
    pub fn sub_interval(self, other: Self) -> Self {
        self.add_interval(other.negate())
    }

    /// Verified interval multiplication `self * other` (subnormal-underflow safe).
    ///
    /// Finite factors, including signed zeros, use directed endpoint products.
    /// `+0 * -1` is `-0`, not a canonical `+0`.
    #[inline]
    pub fn mul_interval(self, other: Self) -> Self {
        if self.is_finite() && other.is_finite() {
            return finite_mul(self, other);
        }
        if self.lo.is_nan() || self.hi.is_nan() || other.lo.is_nan() || other.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let mut acc: Option<Self> = None;
        for x in [self.lo, self.hi] {
            for y in [other.lo, other.hi] {
                let Some(prod) = mul_corner(x, y) else {
                    continue;
                };
                acc = Some(match acc {
                    None => prod,
                    Some(prev) => prev.join(prod),
                });
            }
        }
        match acc {
            Some(iv) => iv,
            None => Self {
                lo: f64::NAN,
                hi: f64::NAN,
            },
        }
    }

    /// Verified division by a nonzero finite scalar `d`.
    #[inline]
    pub fn div_scalar(self, d: f64) -> Self {
        if d == 0.0 || !d.is_finite() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        if self.is_finite() {
            let (lo, hi) = if d > 0.0 {
                (self.lo, self.hi)
            } else {
                (self.hi, self.lo)
            };
            return Self {
                lo: div_directed::<false>(lo, d),
                hi: div_directed::<true>(hi, d),
            };
        }
        if self.lo.is_nan() || self.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let (lo, hi) = if d > 0.0 {
            (self.lo, self.hi)
        } else {
            (self.hi, self.lo)
        };
        Self {
            lo: div_endpoint::<false>(lo, d),
            hi: div_endpoint::<true>(hi, d),
        }
    }

    /// Enclose the range of `x^2` for `x` in this interval (unlike independent `X * X`).
    #[inline]
    pub fn square(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let far = self.lo.abs().max(self.hi.abs());
        let near = if self.lo <= 0.0 && self.hi >= 0.0 {
            0.0
        } else {
            self.lo.abs().min(self.hi.abs())
        };
        Self {
            lo: if near.is_infinite() {
                near
            } else {
                mul_directed::<false>(near, near)
            },
            hi: if far.is_infinite() {
                far
            } else {
                mul_directed::<true>(far, far)
            },
        }
    }

    /// Rigorous interval enclosure of a dot product `sum_i x_i * y_i`.
    pub fn dot_enclosure(x: &[f64], y: &[f64]) -> Self {
        assert_eq!(x.len(), y.len());
        let mut acc = Self::point(0.0);
        for (&a, &b) in x.iter().zip(y.iter()) {
            acc = acc + Self::point(a) * Self::point(b);
        }
        acc
    }
}

// Finite endpoint arithmetic, rounding to nearest with gradual underflow.
// A residual sign is sufficient: the rounded result and its immediate
// neighbor on the true side are the two directed roundings.
//
// Addition is a branchless FastTwoSum: the binary64 sum residual is exact
// whenever the sum is finite. Products and quotients take a hardware FMA
// residual when the target has FMA, including `no_std`. Otherwise Dekker's
// product is exact for normal operands whose unbiased exponents lie in
// [-400, 400]; other normal values are scaled to that band first. Subnormal
// and overflow-fringe cases compare integer significands. The outward step
// is a branchless bit increment.
#[cfg(not(all(
    not(feature = "portable"),
    target_arch = "x86_64",
    target_feature = "avx512f"
)))]
mod soft_round {
    use super::decode_f64;
    use core::cmp::Ordering;

    const SIGN_BIT: u64 = 1_u64 << 63;
    const MAG_MASK: u64 = !SIGN_BIT;

    #[inline(always)]
    fn bump_finite<const UP: bool>(bits: u64) -> u64 {
        let sign = bits >> 63;
        let mag = bits & MAG_MASK;
        let plus = sign == u64::from(!UP);
        let delta = if plus { 1_u64 } else { u64::MAX };
        let bumped = bits.wrapping_add(delta);
        let zero_fix = if UP { 1_u64 } else { SIGN_BIT | 1 };
        let mask = u64::from(mag == 0).wrapping_neg();
        (zero_fix & mask) | (bumped & !mask)
    }

    #[inline(always)]
    fn round_with_residual<const UP: bool>(p: f64, err: f64) -> f64 {
        let bits = p.to_bits();
        let bumped = bump_finite::<UP>(bits);
        let take = if UP { err > 0.0 } else { err < 0.0 };
        f64::from_bits(core::hint::select_unpredictable(take, bumped, bits))
    }

    #[inline(always)]
    fn overflow_round<const UP: bool>(p: f64) -> f64 {
        let bits = p.to_bits();
        let neg = (bits >> 63) != 0;
        if UP == neg {
            f64::from_bits(bits.wrapping_sub(1))
        } else {
            p
        }
    }

    #[inline(always)]
    fn underflow_zero<const UP: bool>(signed_zero: f64) -> f64 {
        let neg = (signed_zero.to_bits() >> 63) != 0;
        if UP {
            if neg { signed_zero } else { f64::from_bits(1) }
        } else if neg {
            f64::from_bits(SIGN_BIT | 1)
        } else {
            signed_zero
        }
    }

    #[inline(always)]
    fn exact_zero_sum<const UP: bool>(a: f64, b: f64) -> f64 {
        // IEEE 754: x + x keeps the sign of x, including signed zero.
        // Every other exact zero is -0 under roundDown and +0 under roundUp.
        if a.to_bits() == b.to_bits() {
            return a;
        }
        if UP { 0.0 } else { -0.0 }
    }

    #[inline(always)]
    pub(super) fn add_directed<const UP: bool>(a: f64, b: f64) -> f64 {
        let p = a + b;
        if !p.is_finite() {
            return overflow_round::<UP>(p);
        }
        let ab = a.to_bits() & MAG_MASK;
        let bb = b.to_bits() & MAG_MASK;
        let a_ge = ab >= bb;
        let large = core::hint::select_unpredictable(a_ge, a, b);
        let small = core::hint::select_unpredictable(a_ge, b, a);
        // FastTwoSum. The binary64 addition residual is representable, including
        // gradual underflow, whenever the rounded sum is finite.
        let err = small - (p - large);
        // A zero residual means the sum is exact. Round-to-nearest still
        // collapses 1 + -1 and +0 + -0 to +0, which is not roundDown.
        if p == 0.0 && err == 0.0 {
            return exact_zero_sum::<UP>(a, b);
        }
        round_with_residual::<UP>(p, err)
    }

    /// Exact comparison of nonnegative finite `x * y` and `z`.
    #[inline]
    fn cmp_abs_product(x: f64, y: f64, z: f64) -> Ordering {
        let (_, a, e) = decode_f64(x);
        let (_, b, f) = decode_f64(y);
        let (_, c, g) = decode_f64(z);
        let lhs = u128::from(a) * u128::from(b);
        let rhs = u128::from(c);
        if lhs == 0 || rhs == 0 {
            return lhs.cmp(&rhs);
        }
        let l = lhs.leading_zeros();
        let r = rhs.leading_zeros();
        (e + f - l as i32)
            .cmp(&(g - r as i32))
            .then_with(|| (lhs << l).cmp(&(rhs << r)))
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
    #[inline(always)]
    fn dekker_err(a: f64, b: f64, p: f64) -> f64 {
        const SPLITTER: f64 = 134_217_729.0;
        let c = SPLITTER * a;
        let ah = c - (c - a);
        let al = a - ah;
        let d = SPLITTER * b;
        let bh = d - (d - b);
        let bl = b - bh;
        ((ah * bh - p) + ah * bl + al * bh) + al * bl
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
    #[inline(always)]
    fn in_dekker_band(x: f64) -> bool {
        // Unbiased exponents [-400, 400]. Low parts of the Veltkamp split
        // then stay normal, so Dekker's product residual is exact.
        const DEKKER_LO: u32 = 623;
        const DEKKER_SPAN: u32 = 800;
        let exp = ((x.to_bits() >> 52) & 0x7ff) as u32;
        exp.wrapping_sub(DEKKER_LO) <= DEKKER_SPAN
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
    #[inline(always)]
    fn norm_mant_abs(x: f64) -> f64 {
        f64::from_bits((x.to_bits() & 0x000f_ffff_ffff_ffff) | (1022_u64 << 52))
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
    #[inline(always)]
    fn mag_exp_at_least(x: f64, exp: u64) -> bool {
        (x.to_bits() & MAG_MASK) >= (exp << 52)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
    #[inline(always)]
    fn fmadd(a: f64, b: f64, c: f64) -> f64 {
        // `_mm_fmadd_sd` is the no_std hardware residual. `f64::mul_add` is
        // not available without std on this toolchain.
        // SAFETY: FMA is a compile-time target feature for this function.
        unsafe {
            let r = core::arch::x86_64::_mm_fmadd_sd(
                core::arch::x86_64::_mm_set_sd(a),
                core::arch::x86_64::_mm_set_sd(b),
                core::arch::x86_64::_mm_set_sd(c),
            );
            core::arch::x86_64::_mm_cvtsd_f64(r)
        }
    }

    #[inline(always)]
    fn ord_err(ord: Ordering) -> f64 {
        match ord {
            Ordering::Greater => 1.0,
            Ordering::Less => -1.0,
            Ordering::Equal => 0.0,
        }
    }

    #[inline(always)]
    fn mul_residual(a: f64, b: f64, p: f64) -> f64 {
        #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
        {
            let err = fmadd(a, b, -p);
            // Nonzero FMA residuals keep the exact sign. A zero residual is
            // exact when |p| >= 2^-968: the exact product is then a multiple
            // of 2^-1074, so the residual cannot hide below a binary64.
            if err != 0.0 || mag_exp_at_least(p, 55) {
                return err;
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
        {
            if in_dekker_band(a) && in_dekker_band(b) {
                return dekker_err(a, b, p);
            }
            // The minimum normal binade is excluded. A midpoint just below
            // 2^-1022 can round to 2^-1022 while the unit-mantissa product
            // is exact, so a zero residual would skip the outward step.
            if a.is_normal() && b.is_normal() && p.is_normal() && ((p.to_bits() >> 52) & 0x7ff) >= 2
            {
                let m1 = norm_mant_abs(a);
                let m2 = norm_mant_abs(b);
                let mp = m1 * m2;
                let err = dekker_err(m1, m2, mp);
                return if p.is_sign_negative() { -err } else { err };
            }
        }
        let abs_err = ord_err(cmp_abs_product(a.abs(), b.abs(), p.abs()));
        if p.is_sign_negative() {
            -abs_err
        } else {
            abs_err
        }
    }

    #[inline(always)]
    fn div_residual(a: f64, b: f64, q: f64) -> f64 {
        #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
        {
            // e = a - q*b. sign(a/b - q) = sign(e) * sign(b).
            let err = fmadd(-q, b, a);
            if err != 0.0 || mag_exp_at_least(a, 55) {
                return f64::from_bits(err.to_bits() ^ (b.to_bits() & SIGN_BIT));
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
        {
            if in_dekker_band(a) && in_dekker_band(b) && in_dekker_band(q) {
                let hi = q * b;
                let lo = dekker_err(q, b, hi);
                let err = (a - hi) - lo;
                return f64::from_bits(err.to_bits() ^ (b.to_bits() & SIGN_BIT));
            }
            // Same minimum-normal exclusion as multiplication: a zero
            // mantissa residual is not proof of an exact quotient there.
            if a.is_normal() && b.is_normal() && q.is_normal() && ((q.to_bits() >> 52) & 0x7ff) >= 2
            {
                let m1 = norm_mant_abs(a);
                let m2 = norm_mant_abs(b);
                let mq = m1 / m2;
                let hi = mq * m2;
                let lo = dekker_err(mq, m2, hi);
                let err = (m1 - hi) - lo;
                return if q.is_sign_negative() { -err } else { err };
            }
        }
        let abs_ord = cmp_abs_product(q.abs(), b.abs(), a.abs()).reverse();
        let ord = if q.is_sign_negative() {
            abs_ord.reverse()
        } else {
            abs_ord
        };
        ord_err(ord)
    }

    #[inline(always)]
    pub(super) fn mul_directed<const UP: bool>(a: f64, b: f64) -> f64 {
        let p = a * b;
        if a == 0.0 || b == 0.0 {
            return p;
        }
        if !p.is_finite() {
            return overflow_round::<UP>(p);
        }
        if p == 0.0 {
            return underflow_zero::<UP>(p);
        }
        round_with_residual::<UP>(p, mul_residual(a, b, p))
    }

    #[inline(always)]
    pub(super) fn div_directed<const UP: bool>(a: f64, b: f64) -> f64 {
        let q = a / b;
        if a == 0.0 {
            return q;
        }
        if !q.is_finite() {
            return overflow_round::<UP>(q);
        }
        if q == 0.0 {
            return underflow_zero::<UP>(q);
        }
        round_with_residual::<UP>(q, div_residual(a, b, q))
    }
}

// Select embedded rounding only on builds explicitly targeting AVX-512F.
// SAE avoids modifying the process-wide rounding mode or exception flags.
#[cfg(all(
    not(feature = "portable"),
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
mod embedded_round {
    use core::arch::x86_64::*;
    macro_rules! directed {
        ($name:ident, $intr:ident) => {
            #[inline(always)]
            pub(super) fn $name<const UP: bool>(a: f64, b: f64) -> f64 {
                // SAFETY: this entire module requires AVX-512F at compile time.
                unsafe {
                    let a = _mm_set_sd(a);
                    let b = _mm_set_sd(b);
                    if UP {
                        _mm_cvtsd_f64($intr::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(a, b))
                    } else {
                        _mm_cvtsd_f64($intr::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(a, b))
                    }
                }
            }
        };
    }
    directed!(add, _mm_add_round_sd);
    directed!(mul, _mm_mul_round_sd);
    directed!(div, _mm_div_round_sd);
}

#[inline(always)]
fn add_directed<const UP: bool>(a: f64, b: f64) -> f64 {
    #[cfg(all(
        not(feature = "portable"),
        target_arch = "x86_64",
        target_feature = "avx512f"
    ))]
    {
        embedded_round::add::<UP>(a, b)
    }
    #[cfg(not(all(
        not(feature = "portable"),
        target_arch = "x86_64",
        target_feature = "avx512f"
    )))]
    {
        soft_round::add_directed::<UP>(a, b)
    }
}

#[inline(always)]
fn mul_directed<const UP: bool>(a: f64, b: f64) -> f64 {
    #[cfg(all(
        not(feature = "portable"),
        target_arch = "x86_64",
        target_feature = "avx512f"
    ))]
    {
        embedded_round::mul::<UP>(a, b)
    }
    #[cfg(not(all(
        not(feature = "portable"),
        target_arch = "x86_64",
        target_feature = "avx512f"
    )))]
    {
        soft_round::mul_directed::<UP>(a, b)
    }
}

#[inline(always)]
fn div_directed<const UP: bool>(a: f64, b: f64) -> f64 {
    #[cfg(all(
        not(feature = "portable"),
        target_arch = "x86_64",
        target_feature = "avx512f"
    ))]
    {
        embedded_round::div::<UP>(a, b)
    }
    #[cfg(not(all(
        not(feature = "portable"),
        target_arch = "x86_64",
        target_feature = "avx512f"
    )))]
    {
        soft_round::div_directed::<UP>(a, b)
    }
}

#[inline]
fn add_endpoint<const UP: bool>(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a.is_infinite() {
        return a;
    }
    if b.is_infinite() {
        return b;
    }
    add_directed::<UP>(a, b)
}

fn div_endpoint<const UP: bool>(a: f64, d: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    if a.is_infinite() {
        let neg = a.is_sign_negative() ^ d.is_sign_negative();
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    div_directed::<UP>(a, d)
}

fn mul_corner(x: f64, y: f64) -> Option<Interval> {
    if x.is_nan() || y.is_nan() {
        return None;
    }
    if x == 0.0 || y == 0.0 {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let z = x * y;
        return Some(Interval { lo: z, hi: z });
    }
    if !x.is_finite() || !y.is_finite() {
        let neg = x.is_sign_negative() ^ y.is_sign_negative();
        let inf = if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        return Some(Interval { lo: inf, hi: inf });
    }
    Some(Interval {
        lo: mul_directed::<false>(x, y),
        hi: mul_directed::<true>(x, y),
    })
}

fn finite_mul(a: Interval, b: Interval) -> Interval {
    let pair = if a.lo >= 0.0 {
        if b.lo >= 0.0 {
            (a.lo, b.lo, a.hi, b.hi)
        } else if b.hi <= 0.0 {
            (a.hi, b.lo, a.lo, b.hi)
        } else {
            (a.hi, b.lo, a.hi, b.hi)
        }
    } else if a.hi <= 0.0 {
        if b.lo >= 0.0 {
            (a.lo, b.hi, a.hi, b.lo)
        } else if b.hi <= 0.0 {
            (a.hi, b.hi, a.lo, b.lo)
        } else {
            (a.lo, b.hi, a.lo, b.lo)
        }
    } else if b.lo >= 0.0 {
        (a.lo, b.hi, a.hi, b.hi)
    } else if b.hi <= 0.0 {
        (a.hi, b.lo, a.lo, b.lo)
    } else {
        return Interval {
            lo: mul_directed::<false>(a.lo, b.hi).min(mul_directed::<false>(a.hi, b.lo)),
            hi: mul_directed::<true>(a.lo, b.lo).max(mul_directed::<true>(a.hi, b.hi)),
        };
    };
    let (l1, l2, u1, u2) = pair;
    Interval {
        lo: mul_directed::<false>(l1, l2),
        hi: mul_directed::<true>(u1, u2),
    }
}

impl core::ops::Neg for Interval {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.negate()
    }
}

impl core::ops::Add for Interval {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_interval(rhs)
    }
}

impl core::ops::Sub for Interval {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.sub_interval(rhs)
    }
}

impl core::ops::Mul for Interval {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_interval(rhs)
    }
}

// ============================================================================
// Zero-dependency exact dyadic-rational oracle for infinite-precision audits
// ============================================================================

/// Unsigned big integer (base \(2^{64}\) little-endian limbs) for exact
/// IEEE-754 dyadic-rational oracle audits without external C libraries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BigUInt {
    limbs: Vec<u64>,
}

impl BigUInt {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn from_u128(v: u128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        if hi == 0 {
            Self { limbs: vec![lo] }
        } else {
            Self {
                limbs: vec![lo, hi],
            }
        }
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        let mut out = vec![0u64; word_shift + self.limbs.len() + 1];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for (i, &w) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn cmp_mag(&self, other: &Self) -> core::cmp::Ordering {
        if self.limbs.len() != other.limbs.len() {
            return self.limbs.len().cmp(&other.limbs.len());
        }
        for (&a, &b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
            if a != b {
                return a.cmp(&b);
            }
        }
        core::cmp::Ordering::Equal
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u128;
        for i in 0..len {
            let a = self.limbs.get(i).copied().unwrap_or(0) as u128;
            let b = other.limbs.get(i).copied().unwrap_or(0) as u128;
            let s = a + b + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    /// Requires `self >= other`.
    fn sub(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i128;
        for (i, &limb) in self.limbs.iter().enumerate() {
            let a = limb as i128;
            let b = other.limbs.get(i).copied().unwrap_or(0) as i128;
            let diff = a - b - borrow;
            if diff < 0 {
                out.push((diff + (1i128 << 64)) as u64);
                borrow = 1;
            } else {
                out.push(diff as u64);
                borrow = 0;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    /// Round the exact magnitude with its binary exponent.
    fn to_f64_with_exp(&self, exp2: i32, neg: bool) -> f64 {
        round_dyadic_limbs(&self.limbs, exp2, neg)
    }
}

/// Round a little-endian unsigned magnitude times a power of two, then apply the sign.
pub(crate) fn round_dyadic_limbs(limbs: &[u64], exp2: i32, neg: bool) -> f64 {
    let Some(top) = limbs.iter().rposition(|&w| w != 0) else {
        return round_u128(0, exp2, neg);
    };
    let Some(low) = top.checked_sub(1) else {
        return round_u128(u128::from(limbs[0]), exp2, neg);
    };
    // The two highest limbs hold at least 65 bits, so the rest only decides ties.
    let sticky = limbs[..low].iter().any(|&w| w != 0);
    let magnitude = u128::from(limbs[top]) << 64 | u128::from(limbs[low] | u64::from(sticky));
    round_u128(magnitude, exp2 + 64 * low as i32, neg)
}

/// `magnitude * 2^exp` rounded to nearest, ties to even, with the sign of `neg`.
///
/// If the magnitude has more than 54 bits, bit 0 may stand for anything nonzero below it.
#[inline]
pub(crate) fn round_u128(magnitude: u128, exp: i32, neg: bool) -> f64 {
    let zeros = magnitude.leading_zeros();
    // The exponent field of the result, if it is a normal number.
    let field = exp + 127 - zeros as i32 + 1023;
    if magnitude == 0 || !(1..2047).contains(&field) {
        return round_u128_outside(magnitude, field, neg);
    }
    let top = magnitude << zeros;
    let kept = (top >> 75) as u64;
    let up = (top << 53) | u128::from(kept & 1) > 1 << 127;
    // The highest kept bit adds one to the field, and so does a carry out of the rounding.
    let bits = (((field - 1) as u64) << 52) + kept + u64::from(up);
    f64::from_bits(bits | u64::from(neg) << 63)
}

/// [`round_u128`] for zero, and for an exponent field outside the normal numbers.
#[cold]
fn round_u128_outside(magnitude: u128, field: i32, neg: bool) -> f64 {
    let bits = if magnitude == 0 {
        0
    } else if field > 0 {
        0x7ff << 52
    } else {
        // Bit 0 of a subnormal number, or of the smallest normal one, is `drop` places up.
        let top = magnitude << magnitude.leading_zeros();
        let drop = (76 - field) as u32;
        let kept = top.checked_shr(drop).unwrap_or(0) as u64;
        let rest = top.checked_shl(128_u32.saturating_sub(drop)).unwrap_or(0);
        let up = drop <= 128 && rest | u128::from(kept & 1) > 1 << 127;
        kept + u64::from(up)
    };
    f64::from_bits(bits | u64::from(neg) << 63)
}

/// Decompose a finite `f64` into exact `(neg, significand_u64, exp2_i32)`
/// such that `x = (-1)^neg * significand * 2^exp2`.
#[inline]
pub(crate) fn decode_f64(x: f64) -> (bool, u64, i32) {
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased == 0 {
        (neg, frac, -1074)
    } else {
        (neg, (1u64 << 52) | frac, biased - 1023 - 52)
    }
}

/// Exact infinite-precision sum of finite `f64` values, correctly rounded once
/// to nearest even (IEEE-754) at the very end.
///
/// Serves as a portable, zero-dependency reference oracle equivalent to
/// infinite-precision MPFR for auditing compensated summation kernels.
pub fn exact_sum_f64(values: &[f64]) -> f64 {
    let mut terms: Vec<(bool, u128, i32)> = Vec::with_capacity(values.len());
    let mut min_exp = i32::MAX;
    for &x in values {
        if !x.is_finite() {
            return values.iter().copied().sum();
        }
        if x == 0.0 {
            continue;
        }
        let (neg, m, e) = decode_f64(x);
        min_exp = min_exp.min(e);
        terms.push((neg, u128::from(m), e));
    }
    if terms.is_empty() {
        return 0.0;
    }
    sum_dyadic_terms(&terms, min_exp)
}

/// Exact infinite-precision dot product of finite `f64` slices, correctly
/// rounded once to nearest even at the end.
pub fn exact_dot_f64(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut terms: Vec<(bool, u128, i32)> = Vec::with_capacity(x.len());
    let mut min_exp = i32::MAX;
    for (&a, &b) in x.iter().zip(y.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return f64::NAN;
        }
        if a == 0.0 || b == 0.0 {
            continue;
        }
        let (na, ma, ea) = decode_f64(a);
        let (nb, mb, eb) = decode_f64(b);
        let e = ea + eb;
        min_exp = min_exp.min(e);
        terms.push((na ^ nb, u128::from(ma) * u128::from(mb), e));
    }
    if terms.is_empty() {
        return 0.0;
    }
    sum_dyadic_terms(&terms, min_exp)
}

fn sum_dyadic_terms(terms: &[(bool, u128, i32)], min_exp: i32) -> f64 {
    let mut pos = BigUInt::zero();
    let mut neg = BigUInt::zero();
    for &(is_neg, m, e) in terms {
        let shift = (e - min_exp) as usize;
        let v = BigUInt::from_u128(m).shl(shift);
        if is_neg {
            neg = neg.add(&v);
        } else {
            pos = pos.add(&v);
        }
    }
    match pos.cmp_mag(&neg) {
        core::cmp::Ordering::Equal => 0.0,
        core::cmp::Ordering::Greater => pos.sub(&neg).to_f64_with_exp(min_exp, false),
        core::cmp::Ordering::Less => neg.sub(&pos).to_f64_with_exp(min_exp, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eft::{dot2, sum_k, sum2};

    #[test]
    fn exact_oracle_handles_extreme_cancellation() {
        let v = [1.0e100, 1.0e50, 1.0, 1.0e-50, -1.0e100, -1.0e50, -1.0];
        assert_eq!(exact_sum_f64(&v), 1.0e-50);
    }

    #[test]
    fn rounding_matches_the_hardware() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let power = |exp: i32| f64::from_bits(((exp + 1023) as u64) << 52);
        for _ in 0..100_000 {
            // Zeros at the end make ties.
            let x = (u128::from(next()) << 64 | u128::from(next())) >> (next() % 128);
            let x = x & u128::MAX << (next() % 128);
            let want = x as f64;
            assert_eq!(round_u128(x, 0, false).to_bits(), want.to_bits(), "{x:#x}");
            let want = -(want * power(900));
            assert_eq!(round_u128(x, 900, true).to_bits(), want.to_bits(), "{x:#x}");
            // Of these two factors only the second rounds, into the subnormal numbers.
            let y = (x >> 75) as u64;
            let exp = (next() % 64) as i32;
            let want = y as f64 * power(-1000) * power(-70 - exp);
            let got = round_u128(u128::from(y), -1070 - exp, false);
            assert_eq!(got.to_bits(), want.to_bits(), "{y:#x} * 2^{}", -1070 - exp);
        }
    }

    #[test]
    fn low_limbs_break_ties() {
        for (kept, even) in [(1_u64 << 52, 1_u64 << 52), ((1 << 52) + 1, (1 << 52) + 2)] {
            let tie = 2 * kept + 1;
            for shift in 1..=190 {
                let (word, bit) = (shift / 64, shift % 64);
                let mut limbs = [0_u64; 4];
                limbs[word] = tie << bit;
                if bit != 0 {
                    limbs[word + 1] = tie >> (64 - bit);
                }
                let round = |limbs: &[u64]| round_dyadic_limbs(limbs, -(shift as i32) - 1, false);
                assert_eq!(round(&limbs), even as f64);
                let mut above = limbs;
                above[0] += 1;
                assert_eq!(round(&above), (kept + 1) as f64);
                let mut below = limbs;
                for limb in &mut below {
                    let borrow = *limb == 0;
                    *limb = limb.wrapping_sub(1);
                    if !borrow {
                        break;
                    }
                }
                assert_eq!(round(&below), kept as f64);
            }
        }
    }

    #[test]
    fn exact_dot_oracle_matches_dot2_on_ill_conditioned_vector() {
        let x = [1.0e8, 1.0, 0.25, -1.0e8];
        let y = [1.0e8, 1.0, 4.0, 1.0e8];
        assert_eq!(exact_dot_f64(&x, &y), 2.0);
        assert_eq!(dot2(&x, &y), 2.0);
    }

    #[test]
    fn interval_point_arithmetic_does_not_widen_exact_results() {
        let x = Interval::point(3.0);
        assert_eq!(x + Interval::point(4.0), Interval::point(7.0));
        assert_eq!(x - Interval::point(4.0), Interval::point(-1.0));
        assert_eq!(x * Interval::point(4.0), Interval::point(12.0));
        assert_eq!(x.div_scalar(-2.0), Interval::point(-1.5));
        let p = 0.1_f64 + 0.2_f64;
        assert_eq!(
            Interval::point(0.1) + Interval::point(0.2),
            Interval::new(p.next_down(), p)
        );
    }

    #[test]
    fn interval_extrema_respect_sign_and_dependency() {
        let x = Interval::new(-1.0, 2.0);
        let y = Interval::new(-3.0, 4.0);
        assert_eq!(x * y, Interval::new(-6.0, 8.0));
        assert_eq!(x * Interval::new(2.0, 4.0), Interval::new(-4.0, 8.0));
        assert_eq!(x * Interval::new(-4.0, -2.0), Interval::new(-8.0, 4.0));
        assert_eq!(x.square(), Interval::new(0.0, 4.0));
        assert_eq!(Interval::new(-3.0, -2.0).square(), Interval::new(4.0, 9.0));
        assert_eq!(x.div_scalar(-2.0), Interval::new(-1.0, 0.5));
    }

    #[test]
    fn finite_interval_overflow_remains_an_enclosure() {
        let x = Interval::point(f64::MAX);
        let y = Interval::point(f64::from_bits(1));
        assert_eq!(x + x, Interval::new(f64::MAX, f64::INFINITY));
        assert_eq!(
            x * Interval::point(-2.0),
            Interval::new(f64::NEG_INFINITY, -f64::MAX)
        );
        assert_eq!(x.div_scalar(0.5), Interval::new(f64::MAX, f64::INFINITY));
        assert_eq!(y.div_scalar(2.0), Interval::new(0.0, f64::from_bits(1)));
        assert_eq!(
            y * Interval::point(0.5),
            Interval::new(0.0, f64::from_bits(1))
        );
    }

    #[test]
    fn interval_dot_encloses_exact_oracle() {
        let x = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6];
        let y = [1.3, 0.7, -0.2, 0.4, -1.1, 0.25];
        let exact = exact_dot_f64(&x, &y);
        let iv = Interval::dot_enclosure(&x, &y);
        assert!(iv.lo <= exact && exact <= iv.hi);
    }

    #[test]
    fn sum_k_matches_exact_oracle_on_cond_1e35() {
        let v = [1.0e35, 1.0e18, 3.5, -1.0e35, -1.0e18];
        assert_eq!(sum_k(&v, 4), exact_sum_f64(&v));
        assert_ne!(sum2(&v), exact_sum_f64(&v));
    }

    #[test]
    fn error_class_arithmetic() {
        let c = ErrorClass::EXACT.mul_or_div(ErrorClass::EXACT);
        assert_eq!(c, ErrorClass(1));
        let s = ErrorClass::sum2_positive(c, 100);
        assert_eq!(s, ErrorClass(3));
        assert!(s.rel_bound() < 4.0e-16);
    }
}
