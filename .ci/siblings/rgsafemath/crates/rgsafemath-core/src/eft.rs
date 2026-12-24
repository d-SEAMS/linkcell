// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Error-free transformations (EFTs) and SOTA SIMD-accelerated compensated
//! reductions for IEEE-754 binary64.
//!
//! Implements:
//! - Knuth's [`two_sum`] and Dekker's [`fast_two_sum`]
//! - Dekker's [`two_prod`] and hardware/FMA [`two_prod_fma`]
//! - Boldo--Melquiond (IEEE TC 2008) round-to-odd exact software FMA [`exact_fma_ro`]
//! - Ogita--Rump--Oishi (SIAM J. Sci. Comput. 2005) [`Sum2`], [`sum2`], [`dot2`],
//!   [`sum_k`], and [`dot_k`] with runtime-dispatched AVX-512F / AVX2+FMA /
//!   AArch64 NEON / 4-way ILP unrolled scalar kernels
//! - Neumaier's [`Neumaier`] compensated accumulator
//! - Compensated dense GEMV/GEMM ([`gemv_dot2`], [`gemm_dot2`]) and sparse CSR
//!   residual kernel ([`csr_dot2_residual`]) for iterative refinement and
//!   backward-error certificates.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

/// IEEE-754 binary64 unit roundoff, \(u = 2^{-53}\).
#[inline]
pub const fn unit_roundoff() -> f64 {
    f64::EPSILON * 0.5
}

/// Knuth's error-free two-sum (Algorithm 3.1 of Ogita, Rump & Oishi 2005).
///
/// Returns `(s, e)` with `s = fl(a + b)` and `a + b == s + e` exactly in
/// real arithmetic whenever `s` does not overflow.
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    let e = (a - (s - z)) + (b - z);
    (s, e)
}

/// Dekker's fast two-sum assuming `|a| >= |b|`.
///
/// Returns `(s, e)` with `s = fl(a + b)` and `a + b == s + e` exactly when
/// `|a| >= |b|` and `s` does not overflow.
#[inline(always)]
pub fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Veltkamp split of a finite binary64 into 26-bit high and low halves.
#[inline(always)]
fn veltkamp_split(a: f64) -> (f64, f64) {
    // 2^27 + 1 = 134_217_729.0
    const SPLITTER: f64 = 134_217_729.0;
    let c = SPLITTER * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

/// Product split `(p, e)` with `p = fl(a * b)` and `e = RN(a * b - p)`.
///
/// `e` matches `fma(a, b, -p)`. It is the exact error whenever that error is a
/// binary64. A zero factor returns a zero residual. Magnitudes whose Veltkamp
/// split would overflow use the integer residual below instead of the split.
#[inline(always)]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if !a.is_finite() || !b.is_finite() {
        return (p, f64::NAN);
    }
    if !p.is_finite() {
        // Finite factors. fma(a, b, -p) is the opposite infinity.
        return (p, -p);
    }
    if a == 0.0 || b == 0.0 {
        return (p, 0.0);
    }
    // Unbiased exponents [-400, 400]: the 2^27+1 split cannot overflow, and
    // the product of two such normals cannot underflow to zero.
    let in_band = |x: f64| {
        let exp = ((x.to_bits() >> 52) & 0x7ff) as u32;
        exp.wrapping_sub(623) <= 800
    };
    if in_band(a) && in_band(b) && p != 0.0 {
        let (ah, al) = veltkamp_split(a);
        let (bh, bl) = veltkamp_split(b);
        let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
        return (p, e);
    }
    (p, software_fma(a, b, -p))
}

fn dec(x: f64) -> (u64, u64, i32) {
    let bits = x.to_bits();
    let sign = bits >> 63;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0 {
        (sign, frac, -1074)
    } else {
        (sign, (1u64 << 52) | frac, exp - 1023 - 52)
    }
}

fn trim(v: &mut Vec<u64>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

fn shl_bits(v: &[u64], bits: usize) -> Vec<u64> {
    if v.is_empty() || bits == 0 {
        return v.to_vec();
    }
    let words = bits / 64;
    let b = bits % 64;
    let mut out = vec![0u64; words + v.len() + 1];
    if b == 0 {
        out[words..words + v.len()].copy_from_slice(v);
    } else {
        let mut carry = 0u64;
        for (i, &w) in v.iter().enumerate() {
            out[words + i] = (w << b) | carry;
            carry = w >> (64 - b);
        }
        out[words + v.len()] = carry;
    }
    trim(&mut out);
    out
}

fn from_u128(v: u128) -> Vec<u64> {
    if v == 0 {
        Vec::new()
    } else if (v >> 64) == 0 {
        vec![v as u64]
    } else {
        vec![v as u64, (v >> 64) as u64]
    }
}

fn cmp_mag(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
        if x != y {
            return x.cmp(&y);
        }
    }
    core::cmp::Ordering::Equal
}

fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0u128;
    for i in 0..n {
        let av = *a.get(i).unwrap_or(&0) as u128;
        let bv = *b.get(i).unwrap_or(&0) as u128;
        let s = av + bv + carry;
        out.push(s as u64);
        carry = s >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    trim(&mut out);
    out
}

fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i128;
    for (i, &av_u64) in a.iter().enumerate() {
        let av = av_u64 as i128;
        let bv = *b.get(i).unwrap_or(&0) as i128;
        let d = av - bv - borrow;
        if d < 0 {
            out.push((d + (1i128 << 64)) as u64);
            borrow = 1;
        } else {
            out.push(d as u64);
            borrow = 0;
        }
    }
    trim(&mut out);
    out
}

fn bit_len(mag: &[u64]) -> usize {
    match mag.last() {
        None => 0,
        Some(&hi) => (mag.len() - 1) * 64 + (64 - hi.leading_zeros() as usize),
    }
}

fn bit_at(mag: &[u64], idx: usize) -> bool {
    let w = idx / 64;
    if w >= mag.len() {
        return false;
    }
    ((mag[w] >> (idx % 64)) & 1) != 0
}

fn any_below(mag: &[u64], idx: usize) -> bool {
    let w = idx / 64;
    let r = idx % 64;
    if w >= mag.len() {
        return false;
    }
    if mag[w] & ((1u64 << r) - 1) != 0 {
        return true;
    }
    mag[..w].iter().any(|&x| x != 0)
}

fn extract_top(mag: &[u64], bitlen: usize, keep: usize) -> (u64, bool, bool) {
    if bitlen <= keep {
        let mut acc = 0u128;
        for (i, &w) in mag.iter().enumerate() {
            acc |= (w as u128) << (64 * i);
        }
        return ((acc << (keep - bitlen)) as u64, false, false);
    }
    let drop = bitlen - keep;
    let mut sig = 0u64;
    for i in 0..keep {
        if bit_at(mag, drop + i) {
            sig |= 1u64 << i;
        }
    }
    let round = drop > 0 && bit_at(mag, drop - 1);
    let sticky = drop > 1 && any_below(mag, drop - 1);
    (sig, round, sticky)
}

#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
fn round_dyadic(neg: bool, mag: &[u64], base: i32) -> f64 {
    let bitlen = bit_len(mag);
    if bitlen == 0 {
        return if neg { -0.0 } else { 0.0 };
    }
    let e = base + bitlen as i32 - 1;
    let sign = if neg { 1u64 << 63 } else { 0 };
    if e > 1023 {
        return f64::from_bits(sign | (0x7ffu64 << 52));
    }
    if e >= -1022 {
        let (mut sig, round, sticky) = extract_top(mag, bitlen, 53);
        if round && (sticky || (sig & 1) == 1) {
            sig += 1;
        }
        let mut exp = e;
        if sig == (1u64 << 53) {
            sig >>= 1;
            exp += 1;
            if exp > 1023 {
                return f64::from_bits(sign | (0x7ffu64 << 52));
            }
        }
        let frac = sig & ((1u64 << 52) - 1);
        return f64::from_bits(sign | (((exp + 1023) as u64) << 52) | frac);
    }
    // subnormal: keep bits with weight >= 2^-1074, i.e. bit index (-1074 - base) of mag.
    // LSB of mag has index 0 and weight 2^base.
    // Since e = base + bitlen - 1 <= -1023, we have (base + 1074) + bitlen <= 52.
    let unit = -1074 - base;
    if unit < 0 {
        // Every bit of mag has weight >= 2^base > 2^-1074, and bitlen <= 51 - (-unit - 1) <= 51,
        // so mag fits in mag[0] and shifts left exactly into a subnormal significand (< 2^52).
        let sig = mag[0] << ((-unit) as u32);
        return f64::from_bits(sign | sig);
    }
    if unit >= bitlen as i32 {
        // all bits are strictly below 2^-1074. Halfway or below: if the MSB is exactly the round position.
        // value < 2^-1074. RN -> 0 unless value > 2^-1075 or tie to odd (min sub is odd).
        // 2^-1075 is halfway between 0 and 2^-1074.
        // MSB exponent e = base+bitlen-1. Compare to -1075.
        if e < -1075 {
            return if neg { -0.0 } else { 0.0 };
        }
        if e > -1075 {
            return f64::from_bits(sign | 1);
        }
        // e == -1075: tie. sticky if more than one bit, or the single bit is exactly the tie.
        // value == 2^-1075 only when mag is a power of two (one bit). Tie to even -> 0.
        // value > 2^-1075 if extra bits -> round away from zero?
        // The MSB is at 2^-1075, extra lower bits make it larger than the tie -> round up to min sub.
        let only_msb = mag.iter().filter(|&&w| w != 0).count() == 1
            && mag.iter().any(|&w| w.is_power_of_two());
        if only_msb {
            return if neg { -0.0 } else { 0.0 };
        }
        return f64::from_bits(sign | 1);
    }
    // unit >= 0 and unit < bitlen: bits at index >= unit are kept.
    let (mut sig, round, sticky) = {
        // sig = mag >> unit, then round using the bits below.
        let drop = unit as usize;
        if drop == 0 {
            // base == -1074 and bitlen <= 52, so mag[0] holds the exact subnormal significand.
            (mag[0], false, false)
        } else {
            extract_top_shift(mag, drop)
        }
    };
    if round && (sticky || (sig & 1) == 1) {
        sig += 1;
    }
    if sig == 0 {
        return if neg { -0.0 } else { 0.0 };
    }
    if sig >= (1u64 << 52) {
        // rounded into the minimum normal
        return f64::from_bits(sign | (1u64 << 52));
    }
    f64::from_bits(sign | sig)
}

fn extract_top_shift(mag: &[u64], drop: usize) -> (u64, bool, bool) {
    // return (mag >> drop) as u64, round bit, sticky. Assumes the result fits in 64 bits
    // (subnormal significand < 2^52 before rounding, plus a couple).
    let mut sig = 0u64;
    // take up to 64 bits starting at `drop`
    for i in 0..64 {
        if bit_at(mag, drop + i) {
            sig |= 1u64 << i;
        }
    }
    let round = drop > 0 && bit_at(mag, drop - 1);
    let sticky = drop > 1 && any_below(mag, drop - 1);
    (sig, round, sticky)
}

fn combine(s1: u64, m1: u128, e1: i32, s2: u64, m2: u128, e2: i32) -> f64 {
    if m1 == 0 && m2 == 0 {
        return 0.0;
    }
    if m1 == 0 {
        return round_dyadic(s2 != 0, &from_u128(m2), e2);
    }
    if m2 == 0 {
        return round_dyadic(s1 != 0, &from_u128(m1), e1);
    }
    let base = e1.min(e2);
    let a = shl_bits(&from_u128(m1), (e1 - base) as usize);
    let b = shl_bits(&from_u128(m2), (e2 - base) as usize);
    let (neg, mag) = if s1 == s2 {
        (s1 != 0, add_mag(&a, &b))
    } else {
        match cmp_mag(&a, &b) {
            core::cmp::Ordering::Greater => (s1 != 0, sub_mag(&a, &b)),
            core::cmp::Ordering::Less => (s2 != 0, sub_mag(&b, &a)),
            core::cmp::Ordering::Equal => return 0.0,
        }
    };
    round_dyadic(neg, &mag, base)
}

fn software_fma(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f64::NAN;
    }
    let a_inf = a.is_infinite();
    let b_inf = b.is_infinite();
    let c_inf = c.is_infinite();
    if (a_inf || b_inf) && (a == 0.0 || b == 0.0) {
        return f64::NAN;
    }
    if (a_inf || b_inf) && c_inf {
        let prod_neg = (a.to_bits() >> 63) ^ (b.to_bits() >> 63);
        if prod_neg != (c.to_bits() >> 63) {
            return f64::NAN;
        }
        return c;
    }
    if a_inf || b_inf {
        let prod_neg = (a.to_bits() >> 63) ^ (b.to_bits() >> 63);
        return if prod_neg != 0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if c_inf {
        return c;
    }
    if a == 0.0 || b == 0.0 {
        return a * b + c;
    }
    let (sa, ma, ea) = dec(a);
    let (sb, mb, eb) = dec(b);
    let (sc, mc, ec) = dec(c);
    let prod = (ma as u128) * (mb as u128);
    combine(sa ^ sb, prod, ea + eb, sc, mc as u128, ec)
}

/// Whether `f64::mul_add` is known to round once on every CPU that can run this build.
///
/// It compiles to the instruction, or to a call of `fma` in the C library where the build
/// does not assume the instruction. That call is right in glibc. On Windows it may round
/// incorrectly, and musl drops the sign of a product that underflows when `c` is zero.
#[cfg(feature = "std")]
const MUL_ADD_ROUNDS_ONCE: bool = cfg!(any(
    target_feature = "fma",
    target_arch = "aarch64",
    target_arch = "loongarch64",
    target_arch = "powerpc64",
    target_arch = "riscv64",
    target_arch = "s390x",
    all(target_env = "gnu", not(windows)),
));

#[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
#[target_feature(enable = "fma")]
fn fma_instruction(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// Fused multiply-add that rounds once everywhere: `f64::mul_add` under `std`, and the
/// exact Dekker/Boldo--Melquiond software FMA under `no_std` and where `f64::mul_add`
/// cannot be trusted.
#[inline(always)]
pub(crate) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(feature = "std")]
    if MUL_ADD_ROUNDS_ONCE {
        return a.mul_add(b, c);
    }
    #[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: the CPU has the instruction.
        return unsafe { fma_instruction(a, b, c) };
    }
    exact_fma_ro(a, b, c)
}

/// Public entry of a scalar kernel whose body is an `#[inline(always)]` function.
///
/// Without the `fma` target feature, `f64::mul_add` is a call into `libm`. On such an
/// x86-64 build the entry carries a second copy of the body compiled with `fma` and
/// runs it when the CPU has the instruction. Both copies perform the same IEEE-754
/// operations in the same order, so they return the same bits.
macro_rules! fma_dispatch {
    ($(#[$meta:meta])* pub fn $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty => $body:ident;) => {
        $(#[$meta])*
        #[inline]
        #[must_use]
        pub fn $name($($arg: $ty),+) -> $ret {
            #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
            {
                #[target_feature(enable = "fma")]
                fn with_fma($($arg: $ty),+) -> $ret {
                    $body($($arg),+)
                }
                if std::is_x86_feature_detected!("fma") {
                    // Safety: runtime check confirmed hardware FMA.
                    return unsafe { with_fma($($arg),+) };
                }
            }
            $body($($arg),+)
        }
    };
}
pub(crate) use fma_dispatch;

/// FMA error-free two-product (Algorithm 3.5 of Ogita, Rump & Oishi 2005).
///
/// Returns `(p, e)` with `p = fl(a * b)` and `e = fma(a, b, -p)` so
/// `a * b == p + e` exactly whenever `p` neither overflows nor underflows.
/// Under `no_std`, [`two_prod`] returns that same residual.
#[inline(always)]
pub fn two_prod_fma(a: f64, b: f64) -> (f64, f64) {
    if cfg!(feature = "std") {
        let p = a * b;
        (p, fma_f64(a, b, -p))
    } else {
        two_prod(a, b)
    }
}

/// Boldo--Melquiond (IEEE TC 2008, Algorithm 5.4) round-to-odd exact software
/// FMA returning the bitwise-exact IEEE-754 fused multiply-add `fma(a, b, c)`
/// without hardware FMA instructions on normal inputs in range. For extreme exponents
/// it falls back to `f64::mul_add` where that rounds once, and to integers elsewhere.
#[inline]
pub fn exact_fma_ro(a: f64, b: f64, c: f64) -> f64 {
    #[inline(always)]
    fn exp_in_band(u: u64, lo: u32, hi: u32) -> bool {
        let e = ((u >> 52) as u32) & 0x7ff;
        ((u << 1) == 0) || (e.wrapping_sub(lo) <= hi - lo)
    }

    #[inline(always)]
    fn fallback(a: f64, b: f64, c: f64) -> f64 {
        #[cfg(feature = "std")]
        if MUL_ADD_ROUNDS_ONCE {
            return a.mul_add(b, c);
        }
        software_fma(a, b, c)
    }

    let ua = a.to_bits();
    let ub = b.to_bits();
    let uc = c.to_bits();
    if !(exp_in_band(ua, 1023 - 479, 1023 + 479)
        && exp_in_band(ub, 1023 - 479, 1023 + 479)
        && exp_in_band(uc, 1023 - 899, 1023 + 899))
    {
        return fallback(a, b, c);
    }

    let (p, pe) = two_prod(a, b);
    let (s, t) = two_sum(c, p);
    let (v, ve) = two_sum(t, pe);
    let mut uv = v.to_bits();
    let inexact_even = (ve != 0.0) && ((uv & 1) == 0);
    if inexact_even {
        let toward: u64 = if ((uv ^ ve.to_bits()) >> 63) != 0 {
            u64::MAX
        } else {
            1
        };
        uv = uv.wrapping_add(toward);
    }
    let y = s + f64::from_bits(uv);
    if y == 0.0 {
        return p + c;
    }
    let ey = ((y.to_bits() >> 52) as u32) & 0x7ff;
    if ey == 0 {
        return fallback(a, b, c);
    }
    y
}

/// Running Ogita--Rump--Oishi `Sum2` compensated accumulator.
///
/// Maintains `(sum, comp)` such that `sum + comp` approximates the exact sum
/// to quadratic working precision (`O(u^2)`) with zero heap allocation and
/// associative parallel reduction via [`Sum2::merge`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sum2 {
    sum: f64,
    comp: f64,
}

impl Sum2 {
    /// Zero-initialized accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Accumulator initialized to `initial`.
    #[inline]
    pub const fn from_value(initial: f64) -> Self {
        Self {
            sum: initial,
            comp: 0.0,
        }
    }

    /// Accumulator initialized from raw `(sum, comp)` components.
    #[inline]
    pub const fn from_parts(sum: f64, comp: f64) -> Self {
        Self { sum, comp }
    }

    /// Add `x` into the compensated sum using Knuth's [`two_sum`].
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        let (s, e) = two_sum(self.sum, x);
        self.sum = s;
        self.comp += e;
    }

    /// Add `a * b` into the compensated sum using [`two_prod_fma`] + [`two_sum`].
    #[inline(always)]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        let (h, r) = two_prod_fma(a, b);
        let (s, q) = two_sum(self.sum, h);
        self.sum = s;
        self.comp += q + r;
    }

    /// Add `a * b` using Dekker's [`two_prod`] (no FMA) + [`two_sum`].
    #[inline(always)]
    pub fn add_prod_dekker(&mut self, a: f64, b: f64) {
        let (h, r) = two_prod(a, b);
        let (s, q) = two_sum(self.sum, h);
        self.sum = s;
        self.comp += q + r;
    }

    /// Merge another [`Sum2`] accumulator into `self` (for parallel fold/reduce).
    #[inline(always)]
    pub fn merge(&mut self, other: Self) {
        let (s, e) = two_sum(self.sum, other.sum);
        self.sum = s;
        self.comp += e + other.comp;
    }

    /// Final compensated value `fl(sum + comp)`.
    #[inline(always)]
    pub fn value(&self) -> f64 {
        self.sum + self.comp
    }

    /// Normalized `(hi, lo)` pair from `two_sum(sum, comp)`.
    #[inline(always)]
    pub fn normalized(&self) -> (f64, f64) {
        two_sum(self.sum, self.comp)
    }

    /// Raw running sum component.
    #[inline]
    pub const fn raw_sum(&self) -> f64 {
        self.sum
    }

    /// Raw compensation component.
    #[inline]
    pub const fn raw_comp(&self) -> f64 {
        self.comp
    }
}

/// Neumaier compensated sum accumulator (improved Kahan--Babuska).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Neumaier {
    sum: f64,
    comp: f64,
}

impl Neumaier {
    /// Zero-initialized accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Add `x` into the Neumaier sum.
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Merge another [`Neumaier`] accumulator.
    #[inline(always)]
    pub fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.comp);
    }

    /// Final compensated total `fl(sum + comp)`.
    #[inline(always)]
    pub fn total(&self) -> f64 {
        self.sum + self.comp
    }
}

// ============================================================================
// Sequential reference Sum2 / Dot2 (deterministic left-to-right order)
// ============================================================================

/// Plain left-to-right binary64 sum (reference baseline for error auditing).
#[inline]
pub fn sum_plain(values: &[f64]) -> f64 {
    let mut s = 0.0;
    for &x in values {
        s += x;
    }
    s
}

/// Plain left-to-right binary64 dot product (reference baseline for auditing).
#[inline]
pub fn dot_plain(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut s = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        s += a * b;
    }
    s
}

/// Strictly sequential left-to-right Ogita--Rump--Oishi `Sum2`.
#[inline]
pub fn sum2_seq(values: &[f64]) -> f64 {
    let mut acc = Sum2::new();
    for &x in values {
        acc.add(x);
    }
    acc.value()
}

/// Strictly sequential left-to-right Ogita--Rump--Oishi `Dot2` (FMA).
#[inline]
pub fn dot2_seq(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    {
        if std::is_x86_feature_detected!("fma") {
            // Safety: runtime check confirmed hardware FMA.
            return unsafe { dot2_seq_fma(x, y) };
        }
    }
    let mut acc = Sum2::new();
    for (&a, &b) in x.iter().zip(y.iter()) {
        acc.add_prod(a, b);
    }
    acc.value()
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn dot2_seq_fma(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (s, q) = two_sum(sum, h);
        sum = s;
        comp += q + r;
    }
    sum + comp
}

/// `Dot2` using Dekker's non-FMA two-product.
#[inline]
pub fn dot2_dekker(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut acc = Sum2::new();
    for (&a, &b) in x.iter().zip(y.iter()) {
        acc.add_prod_dekker(a, b);
    }
    acc.value()
}

// ============================================================================
// Cross-architecture bit-exact SIMD Sum2 and Dot2
//
// Canonical reduction topology depends ONLY on slice length `n` (never on
// CPUID, `target_arch`, or `target_feature`), so AVX-512F, AVX2+FMA, AArch64
// NEON, scalar FMA, and `no_std` produce identical IEEE-754 bits:
//   - n < 8:      1 sequential lane (`sum2_seq` / `dot2_seq`)
//   - 8 <= n < 16: 8 fixed lanes -> canonical binary-tree merge -> tail 8..n
//   - n >= 16:    16 fixed lanes -> optional +8 into lanes 0..8 ->
//                 canonical binary-tree merge -> tail
// ============================================================================

/// Canonical 4-lane binary-tree `Sum2` reduction:
/// `(0 <- 2, 1 <- 3)`, then `(0 <- 1)`.
///
/// Pure function of `(s, c)` — bit-identical across every ISA.
#[inline(always)]
pub(crate) fn reduce_lanes4(s: [f64; 4], c: [f64; 4]) -> Sum2 {
    let mut a0 = Sum2::from_parts(s[0], c[0]);
    a0.merge(Sum2::from_parts(s[2], c[2]));
    let mut a1 = Sum2::from_parts(s[1], c[1]);
    a1.merge(Sum2::from_parts(s[3], c[3]));
    a0.merge(a1);
    a0
}

/// Canonical 8-lane binary-tree `Sum2` reduction:
/// `(k <- k + 4)` for `k in 0..4`, then [`reduce_lanes4`].
///
/// Pure function of `(s, c)` — bit-identical across every ISA.
#[inline(always)]
pub(crate) fn reduce_lanes8(s: [f64; 8], c: [f64; 8]) -> Sum2 {
    let mut s4 = [0.0_f64; 4];
    let mut c4 = [0.0_f64; 4];
    for k in 0..4 {
        let mut a = Sum2::from_parts(s[k], c[k]);
        a.merge(Sum2::from_parts(s[k + 4], c[k + 4]));
        s4[k] = a.raw_sum();
        c4[k] = a.raw_comp();
    }
    reduce_lanes4(s4, c4)
}

/// Canonical 16-lane binary-tree `Sum2` reduction:
/// `(k <- k + 8)` for `k in 0..8`, then [`reduce_lanes8`].
///
/// Pure function of `(s, c)` — bit-identical across every ISA.
#[inline(always)]
pub(crate) fn reduce_lanes16(s: [f64; 16], c: [f64; 16]) -> Sum2 {
    let mut s8 = [0.0_f64; 8];
    let mut c8 = [0.0_f64; 8];
    for k in 0..8 {
        let mut a = Sum2::from_parts(s[k], c[k]);
        a.merge(Sum2::from_parts(s[k + 8], c[k + 8]));
        s8[k] = a.raw_sum();
        c8[k] = a.raw_comp();
    }
    reduce_lanes8(s8, c8)
}

/// SIMD-accelerated, cross-architecture bit-exact Ogita--Rump--Oishi `Sum2`.
///
/// Uses a single length-indexed lane topology (`1` for `n < 8`, `8` for
/// `8 <= n < 16`, `16` for `n >= 16`) with an identical binary [`Sum2::merge`]
/// tree across AVX-512F, AVX2, AArch64 NEON, scalar, and `no_std`.
#[inline]
pub fn sum2(values: &[f64]) -> f64 {
    if values.len() < 8 {
        return sum2_seq(values);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: runtime check confirmed AVX-512F.
            return unsafe { sum2_avx512(values) };
        }
        if std::is_x86_feature_detected!("avx2") {
            // Safety: runtime check confirmed AVX2.
            return unsafe { sum2_avx2(values) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return unsafe { sum2_neon(values) };
    }
    #[allow(unreachable_code)]
    sum2_canonical_scalar(values)
}

/// SIMD-accelerated, cross-architecture bit-exact Ogita--Rump--Oishi `Dot2`.
///
/// Uses a single length-indexed lane topology (`1` for `n < 8`, `8` for
/// `8 <= n < 16`, `16` for `n >= 16`) with an identical binary [`Sum2::merge`]
/// tree and IEEE-754 FMA product splitting across AVX-512F, AVX2+FMA, AArch64
/// NEON, scalar FMA, and `no_std`.
#[inline]
pub fn dot2(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dot2: slice lengths differ");
    if x.len() < 8 {
        return dot2_seq(x, y);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: runtime check confirmed AVX-512F (includes FMA).
            return unsafe { dot2_avx512(x, y) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: runtime check confirmed AVX2 + FMA.
            return unsafe { dot2_avx2_fma(x, y) };
        }
        #[cfg(not(target_feature = "fma"))]
        if std::is_x86_feature_detected!("fma") {
            // Safety: runtime check confirmed FMA.
            return unsafe { dot2_canonical_fma(x, y) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return unsafe { dot2_neon(x, y) };
    }
    #[allow(unreachable_code)]
    dot2_canonical_scalar(x, y)
}

#[inline]
fn sum2_canonical_scalar(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        return sum2_seq(values);
    }
    if n < 16 {
        let mut s = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        for k in 0..8 {
            let (t, e) = two_sum(s[k], values[k]);
            s[k] = t;
            c[k] += e;
        }
        let mut acc = reduce_lanes8(s, c);
        for &v in &values[8..] {
            acc.add(v);
        }
        return acc.value();
    }
    let mut s = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let (t, e) = two_sum(s[k], values[i + k]);
            s[k] = t;
            c[k] += e;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let (t, e) = two_sum(s[k], values[i + k]);
            s[k] = t;
            c[k] += e;
        }
        i += 8;
    }
    let mut acc = reduce_lanes16(s, c);
    while i < n {
        acc.add(values[i]);
        i += 1;
    }
    acc.value()
}

#[inline]
fn dot2_canonical_scalar(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        return dot2_seq(x, y);
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        for k in 0..8 {
            let (h, r) = two_prod_fma(x[k], y[k]);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        let mut acc = reduce_lanes8(p, c);
        for i in 8..n {
            acc.add_prod(x[i], y[i]);
        }
        return acc.value();
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let (h, r) = two_prod_fma(x[i + k], y[i + k]);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let (h, r) = two_prod_fma(x[i + k], y[i + k]);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let mut acc = reduce_lanes16(p, c);
    while i < n {
        acc.add_prod(x[i], y[i]);
        i += 1;
    }
    acc.value()
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn dot2_canonical_fma(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        return unsafe { dot2_seq_fma(x, y) };
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        for k in 0..8 {
            let a = x[k];
            let b = y[k];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        let mut acc = reduce_lanes8(p, c);
        let mut sum = acc.raw_sum();
        let mut comp = acc.raw_comp();
        for i in 8..n {
            let a = x[i];
            let b = y[i];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (t, q) = two_sum(sum, h);
            sum = t;
            comp += q + r;
        }
        acc = Sum2::from_parts(sum, comp);
        return acc.value();
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let a = x[i + k];
            let b = y[i + k];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let a = x[i + k];
            let b = y[i + k];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let acc = reduce_lanes16(p, c);
    let mut sum = acc.raw_sum();
    let mut comp = acc.raw_comp();
    while i < n {
        let a = x[i];
        let b = y[i];
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
        i += 1;
    }
    sum + comp
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sum2_avx2(values: &[f64]) -> f64 {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn two_sum_step(s: &mut __m256d, c: &mut __m256d, x: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*s, x);
            let z = _mm256_sub_pd(t, *s);
            let e1 = _mm256_sub_pd(*s, _mm256_sub_pd(t, z));
            let e2 = _mm256_sub_pd(x, z);
            *c = _mm256_add_pd(*c, _mm256_add_pd(e1, e2));
            *s = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(s0: &mut __m256d, c0: &mut __m256d, s1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*s0, s1);
            let z = _mm256_sub_pd(t, *s0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*s0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(s1, z),
            );
            // Exact parenthesization matching `Sum2::merge`: `c0 + (e + c1)`.
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *s0 = t;
        }
    }

    let n = values.len();
    let ptr = values.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut s2 = _mm256_setzero_pd();
        let mut c2 = _mm256_setzero_pd();
        let mut s3 = _mm256_setzero_pd();
        let mut c3 = _mm256_setzero_pd();
        while i + 16 <= n {
            let x0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
            let x1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
            let x2 = unsafe { _mm256_loadu_pd(ptr.add(i + 8)) };
            let x3 = unsafe { _mm256_loadu_pd(ptr.add(i + 12)) };
            unsafe {
                two_sum_step(&mut s0, &mut c0, x0);
                two_sum_step(&mut s1, &mut c1, x1);
                two_sum_step(&mut s2, &mut c2, x2);
                two_sum_step(&mut s3, &mut c3, x3);
            }
            i += 16;
        }
        if i + 8 <= n {
            let x0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
            let x1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
            unsafe {
                two_sum_step(&mut s0, &mut c0, x0);
                two_sum_step(&mut s1, &mut c1, x1);
            }
            i += 8;
        }
        // Canonical merge: lanes 0..8 <- 8..16.
        unsafe {
            merge_vec(&mut s0, &mut c0, s2, c2);
            merge_vec(&mut s1, &mut c1, s3, c3);
        }
    } else {
        let x0 = unsafe { _mm256_loadu_pd(ptr) };
        let x1 = unsafe { _mm256_loadu_pd(ptr.add(4)) };
        unsafe {
            two_sum_step(&mut s0, &mut c0, x0);
            two_sum_step(&mut s1, &mut c1, x1);
        }
        i = 8;
    }

    // Canonical merge: lanes 0..4 <- 4..8.
    unsafe { merge_vec(&mut s0, &mut c0, s1, c1) };

    let mut sa = [0.0_f64; 4];
    let mut ca = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(sa.as_mut_ptr(), s0);
        _mm256_storeu_pd(ca.as_mut_ptr(), c0);
    }

    let mut acc = reduce_lanes4(sa, ca);
    while i < n {
        acc.add(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc.value()
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sum2_avx512(values: &[f64]) -> f64 {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_loadu_pd, _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn two_sum_step(s: &mut __m512d, c: &mut __m512d, x: __m512d) {
        unsafe {
            let t = _mm512_add_pd(*s, x);
            let z = _mm512_sub_pd(t, *s);
            let e1 = _mm512_sub_pd(*s, _mm512_sub_pd(t, z));
            let e2 = _mm512_sub_pd(x, z);
            *c = _mm512_add_pd(*c, _mm512_add_pd(e1, e2));
            *s = t;
        }
    }

    let n = values.len();
    let ptr = values.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut c0 = _mm512_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut s1 = _mm512_setzero_pd();
        let mut c1 = _mm512_setzero_pd();
        while i + 16 <= n {
            let x0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
            let x1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
            unsafe {
                two_sum_step(&mut s0, &mut c0, x0);
                two_sum_step(&mut s1, &mut c1, x1);
            }
            i += 16;
        }
        if i + 8 <= n {
            let x0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
            unsafe { two_sum_step(&mut s0, &mut c0, x0) };
            i += 8;
        }
        // Canonical merge: lanes 0..8 <- 8..16 with exact `Sum2::merge` parenthesization.
        let t = _mm512_add_pd(s0, s1);
        let z = _mm512_sub_pd(t, s0);
        let e = _mm512_add_pd(_mm512_sub_pd(s0, _mm512_sub_pd(t, z)), _mm512_sub_pd(s1, z));
        s0 = t;
        c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    } else {
        let x0 = unsafe { _mm512_loadu_pd(ptr) };
        unsafe { two_sum_step(&mut s0, &mut c0, x0) };
        i = 8;
    }

    let mut sa = [0.0_f64; 8];
    let mut ca = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(sa.as_mut_ptr(), s0);
        _mm512_storeu_pd(ca.as_mut_ptr(), c0);
    }

    let mut acc = reduce_lanes8(sa, ca);
    while i < n {
        acc.add(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc.value()
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2_avx2_fma(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn dot2_step(p: &mut __m256d, c: &mut __m256d, a: __m256d, b: __m256d) {
        unsafe {
            let h = _mm256_mul_pd(a, b);
            let r = _mm256_fmsub_pd(a, b, h);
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
    let mut p0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    let mut p1 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut p2 = _mm256_setzero_pd();
        let mut c2 = _mm256_setzero_pd();
        let mut p3 = _mm256_setzero_pd();
        let mut c3 = _mm256_setzero_pd();
        while i + 16 <= n {
            let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm256_loadu_pd(py.add(i)) };
            let a1 = unsafe { _mm256_loadu_pd(px.add(i + 4)) };
            let b1 = unsafe { _mm256_loadu_pd(py.add(i + 4)) };
            let a2 = unsafe { _mm256_loadu_pd(px.add(i + 8)) };
            let b2 = unsafe { _mm256_loadu_pd(py.add(i + 8)) };
            let a3 = unsafe { _mm256_loadu_pd(px.add(i + 12)) };
            let b3 = unsafe { _mm256_loadu_pd(py.add(i + 12)) };
            unsafe {
                dot2_step(&mut p0, &mut c0, a0, b0);
                dot2_step(&mut p1, &mut c1, a1, b1);
                dot2_step(&mut p2, &mut c2, a2, b2);
                dot2_step(&mut p3, &mut c3, a3, b3);
            }
            i += 16;
        }
        if i + 8 <= n {
            let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm256_loadu_pd(py.add(i)) };
            let a1 = unsafe { _mm256_loadu_pd(px.add(i + 4)) };
            let b1 = unsafe { _mm256_loadu_pd(py.add(i + 4)) };
            unsafe {
                dot2_step(&mut p0, &mut c0, a0, b0);
                dot2_step(&mut p1, &mut c1, a1, b1);
            }
            i += 8;
        }
        unsafe {
            merge_vec(&mut p0, &mut c0, p2, c2);
            merge_vec(&mut p1, &mut c1, p3, c3);
        }
    } else {
        let a0 = unsafe { _mm256_loadu_pd(px) };
        let b0 = unsafe { _mm256_loadu_pd(py) };
        let a1 = unsafe { _mm256_loadu_pd(px.add(4)) };
        let b1 = unsafe { _mm256_loadu_pd(py.add(4)) };
        unsafe {
            dot2_step(&mut p0, &mut c0, a0, b0);
            dot2_step(&mut p1, &mut c1, a1, b1);
        }
        i = 8;
    }

    unsafe { merge_vec(&mut p0, &mut c0, p1, c1) };

    let mut pa = [0.0_f64; 4];
    let mut ca = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(pa.as_mut_ptr(), p0);
        _mm256_storeu_pd(ca.as_mut_ptr(), c0);
    }

    let acc = reduce_lanes4(pa, ca);
    let mut sum = acc.raw_sum();
    let mut comp = acc.raw_comp();
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
        i += 1;
    }
    sum + comp
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot2_avx512(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_setzero_pd,
        _mm512_storeu_pd, _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn dot2_step(p: &mut __m512d, c: &mut __m512d, a: __m512d, b: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, b);
            let r = _mm512_fmsub_pd(a, b, h);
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
    let mut p0 = _mm512_setzero_pd();
    let mut c0 = _mm512_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut p1 = _mm512_setzero_pd();
        let mut c1 = _mm512_setzero_pd();
        while i + 16 <= n {
            let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm512_loadu_pd(py.add(i)) };
            let a1 = unsafe { _mm512_loadu_pd(px.add(i + 8)) };
            let b1 = unsafe { _mm512_loadu_pd(py.add(i + 8)) };
            unsafe {
                dot2_step(&mut p0, &mut c0, a0, b0);
                dot2_step(&mut p1, &mut c1, a1, b1);
            }
            i += 16;
        }
        if i + 8 <= n {
            let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm512_loadu_pd(py.add(i)) };
            unsafe { dot2_step(&mut p0, &mut c0, a0, b0) };
            i += 8;
        }
        let t = _mm512_add_pd(p0, p1);
        let z = _mm512_sub_pd(t, p0);
        let e = _mm512_add_pd(_mm512_sub_pd(p0, _mm512_sub_pd(t, z)), _mm512_sub_pd(p1, z));
        p0 = t;
        c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    } else {
        let a0 = unsafe { _mm512_loadu_pd(px) };
        let b0 = unsafe { _mm512_loadu_pd(py) };
        unsafe { dot2_step(&mut p0, &mut c0, a0, b0) };
        i = 8;
    }

    let mut pa = [0.0_f64; 8];
    let mut ca = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(pa.as_mut_ptr(), p0);
        _mm512_storeu_pd(ca.as_mut_ptr(), c0);
    }

    let acc = reduce_lanes8(pa, ca);
    let mut sum = acc.raw_sum();
    let mut comp = acc.raw_comp();
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
        i += 1;
    }
    sum + comp
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn sum2_neon(values: &[f64]) -> f64 {
    use core::arch::aarch64::{
        float64x2_t, vaddq_f64, vdupq_n_f64, vld1q_f64, vst1q_f64, vsubq_f64,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn two_sum_step(s: &mut float64x2_t, c: &mut float64x2_t, x: float64x2_t) {
        let t = vaddq_f64(*s, x);
        let z = vsubq_f64(t, *s);
        let e = vaddq_f64(vsubq_f64(*s, vsubq_f64(t, z)), vsubq_f64(x, z));
        *c = vaddq_f64(*c, e);
        *s = t;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn merge_vec(
        s0: &mut float64x2_t,
        c0: &mut float64x2_t,
        s1: float64x2_t,
        c1: float64x2_t,
    ) {
        let t = vaddq_f64(*s0, s1);
        let z = vsubq_f64(t, *s0);
        let e = vaddq_f64(vsubq_f64(*s0, vsubq_f64(t, z)), vsubq_f64(s1, z));
        *c0 = vaddq_f64(*c0, vaddq_f64(e, c1));
        *s0 = t;
    }

    let n = values.len();
    let ptr = values.as_ptr();
    let mut s = [vdupq_n_f64(0.0); 4];
    let mut c = [vdupq_n_f64(0.0); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut s_hi = [vdupq_n_f64(0.0); 4];
        let mut c_hi = [vdupq_n_f64(0.0); 4];
        while i + 16 <= n {
            for k in 0..4 {
                let x_lo = unsafe { vld1q_f64(ptr.add(i + 2 * k)) };
                let x_hi = unsafe { vld1q_f64(ptr.add(i + 8 + 2 * k)) };
                unsafe {
                    two_sum_step(&mut s[k], &mut c[k], x_lo);
                    two_sum_step(&mut s_hi[k], &mut c_hi[k], x_hi);
                }
            }
            i += 16;
        }
        if i + 8 <= n {
            for k in 0..4 {
                let x_lo = unsafe { vld1q_f64(ptr.add(i + 2 * k)) };
                unsafe { two_sum_step(&mut s[k], &mut c[k], x_lo) };
            }
            i += 8;
        }
        for k in 0..4 {
            unsafe { merge_vec(&mut s[k], &mut c[k], s_hi[k], c_hi[k]) };
        }
    } else {
        for k in 0..4 {
            let x_lo = unsafe { vld1q_f64(ptr.add(2 * k)) };
            unsafe { two_sum_step(&mut s[k], &mut c[k], x_lo) };
        }
        i = 8;
    }

    let (s2, c2, s3, c3) = (s[2], c[2], s[3], c[3]);
    unsafe {
        merge_vec(&mut s[0], &mut c[0], s2, c2);
        merge_vec(&mut s[1], &mut c[1], s3, c3);
        let (s1, c1) = (s[1], c[1]);
        merge_vec(&mut s[0], &mut c[0], s1, c1);
    }
    let mut sa = [0.0_f64; 2];
    let mut ca = [0.0_f64; 2];
    unsafe {
        vst1q_f64(sa.as_mut_ptr(), s[0]);
        vst1q_f64(ca.as_mut_ptr(), c[0]);
    }
    let mut acc = Sum2::from_parts(sa[0], ca[0]);
    acc.merge(Sum2::from_parts(sa[1], ca[1]));
    while i < n {
        acc.add(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc.value()
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn dot2_neon(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::aarch64::{
        float64x2_t, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vnegq_f64, vst1q_f64,
        vsubq_f64,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn dot2_step(p: &mut float64x2_t, c: &mut float64x2_t, a: float64x2_t, b: float64x2_t) {
        let h = vmulq_f64(a, b);
        let r = vfmaq_f64(vnegq_f64(h), a, b);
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
    let mut p = [vdupq_n_f64(0.0); 4];
    let mut c = [vdupq_n_f64(0.0); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut p_hi = [vdupq_n_f64(0.0); 4];
        let mut c_hi = [vdupq_n_f64(0.0); 4];
        while i + 16 <= n {
            for k in 0..4 {
                let a_lo = unsafe { vld1q_f64(px.add(i + 2 * k)) };
                let b_lo = unsafe { vld1q_f64(py.add(i + 2 * k)) };
                let a_hi = unsafe { vld1q_f64(px.add(i + 8 + 2 * k)) };
                let b_hi = unsafe { vld1q_f64(py.add(i + 8 + 2 * k)) };
                unsafe {
                    dot2_step(&mut p[k], &mut c[k], a_lo, b_lo);
                    dot2_step(&mut p_hi[k], &mut c_hi[k], a_hi, b_hi);
                }
            }
            i += 16;
        }
        if i + 8 <= n {
            for k in 0..4 {
                let a_lo = unsafe { vld1q_f64(px.add(i + 2 * k)) };
                let b_lo = unsafe { vld1q_f64(py.add(i + 2 * k)) };
                unsafe { dot2_step(&mut p[k], &mut c[k], a_lo, b_lo) };
            }
            i += 8;
        }
        for k in 0..4 {
            unsafe { merge_vec(&mut p[k], &mut c[k], p_hi[k], c_hi[k]) };
        }
    } else {
        for k in 0..4 {
            let a_lo = unsafe { vld1q_f64(px.add(2 * k)) };
            let b_lo = unsafe { vld1q_f64(py.add(2 * k)) };
            unsafe { dot2_step(&mut p[k], &mut c[k], a_lo, b_lo) };
        }
        i = 8;
    }

    let (p2, c2, p3, c3) = (p[2], c[2], p[3], c[3]);
    unsafe {
        merge_vec(&mut p[0], &mut c[0], p2, c2);
        merge_vec(&mut p[1], &mut c[1], p3, c3);
        let (p1, c1) = (p[1], c[1]);
        merge_vec(&mut p[0], &mut c[0], p1, c1);
    }
    let mut pa = [0.0_f64; 2];
    let mut ca = [0.0_f64; 2];
    unsafe {
        vst1q_f64(pa.as_mut_ptr(), p[0]);
        vst1q_f64(ca.as_mut_ptr(), c[0]);
    }
    let mut acc = Sum2::from_parts(pa[0], ca[0]);
    acc.merge(Sum2::from_parts(pa[1], ca[1]));
    while i < n {
        acc.add_prod(unsafe { *px.add(i) }, unsafe { *py.add(i) });
        i += 1;
    }
    acc.value()
}

// ============================================================================
// Arbitrary K-fold compensated summation and dot product (SumK / DotK)
// ============================================================================

/// Ogita--Rump--Oishi `SumK` (Algorithm 4.8): \(K\)-fold precision compensated
/// summation by applying \(K - 1\) VecSum error-free passes.
///
/// For `k <= 1` falls back to plain sum; for `k == 2` uses SIMD [`sum2`];
/// for `k >= 3` achieves effective precision \(K \times 53\) bits, surviving
/// extreme cancellation up to condition number \(\sim 10^{16(K-1)}\).
pub fn sum_k(values: &[f64], k: usize) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if k <= 1 {
        return sum_plain(values);
    }
    if k == 2 {
        return sum2(values);
    }
    let mut work = values.to_vec();
    for _ in 1..k {
        for i in 1..work.len() {
            let (s, e) = two_sum(work[i], work[i - 1]);
            work[i] = s;
            work[i - 1] = e;
        }
    }
    let mut total = work[0];
    for &x in &work[1..] {
        total += x;
    }
    total
}

/// Ogita--Rump--Oishi `DotK` (Algorithm 5.10): \(K\)-fold precision compensated
/// dot product (`k == 2` dispatches to SIMD [`dot2`]).
pub fn dot_k(x: &[f64], y: &[f64], k: usize) -> f64 {
    assert_eq!(x.len(), y.len(), "dot_k: slice lengths differ");
    if x.is_empty() {
        return 0.0;
    }
    if k <= 1 {
        return dot_plain(x, y);
    }
    if k == 2 {
        return dot2(x, y);
    }
    let mut terms = Vec::with_capacity(2 * x.len());
    for (&a, &b) in x.iter().zip(y.iter()) {
        let (p, e) = two_prod_fma(a, b);
        terms.push(p);
        terms.push(e);
    }
    sum_k(&terms, k)
}

// ============================================================================
// Compensated dense GEMV / GEMM and sparse CSR residual
// ============================================================================

/// Compensated row-major dense matrix-vector product `y = A * x` via SIMD [`dot2`].
///
/// `a` has shape `m x k` (row-major), `x` has length `k`, `out` has length `m`.
pub fn gemv_dot2(a: &[f64], m: usize, k: usize, x: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), m * k, "gemv_dot2: a.len() != m * k");
    assert_eq!(x.len(), k, "gemv_dot2: x.len() != k");
    assert_eq!(out.len(), m, "gemv_dot2: out.len() != m");
    for i in 0..m {
        out[i] = dot2(&a[i * k..(i + 1) * k], x);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_sum2_avx512(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    use core::arch::x86_64::{
        _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd,
        _mm512_storeu_pd, _mm512_sub_pd,
    };
    let n = s.len();
    let ps = s.as_mut_ptr();
    let pc = c.as_mut_ptr();
    let pa = col.as_ptr();
    let xv = _mm512_set1_pd(x_val);
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let av = _mm512_loadu_pd(pa.add(i));
            let sv = _mm512_loadu_pd(ps.add(i));
            let cv = _mm512_loadu_pd(pc.add(i));
            let h = _mm512_mul_pd(av, xv);
            let r = _mm512_fmsub_pd(av, xv, h);
            let t = _mm512_add_pd(sv, h);
            let z = _mm512_sub_pd(t, sv);
            let q = _mm512_add_pd(_mm512_sub_pd(sv, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            _mm512_storeu_pd(ps.add(i), t);
            _mm512_storeu_pd(pc.add(i), _mm512_add_pd(cv, _mm512_add_pd(q, r)));
        }
        i += 8;
    }
    while i < n {
        let a = col[i];
        let h = a * x_val;
        let r = a.mul_add(x_val, -h);
        let (t, q) = two_sum(s[i], h);
        s[i] = t;
        c[i] += q + r;
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_sum2_avx2_fma(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };
    let n = s.len();
    let ps = s.as_mut_ptr();
    let pc = c.as_mut_ptr();
    let pa = col.as_ptr();
    let xv = _mm256_set1_pd(x_val);
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let av = _mm256_loadu_pd(pa.add(i));
            let sv = _mm256_loadu_pd(ps.add(i));
            let cv = _mm256_loadu_pd(pc.add(i));
            let h = _mm256_mul_pd(av, xv);
            let r = _mm256_fmsub_pd(av, xv, h);
            let t = _mm256_add_pd(sv, h);
            let z = _mm256_sub_pd(t, sv);
            let q = _mm256_add_pd(_mm256_sub_pd(sv, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            _mm256_storeu_pd(ps.add(i), t);
            _mm256_storeu_pd(pc.add(i), _mm256_add_pd(cv, _mm256_add_pd(q, r)));
        }
        i += 4;
    }
    while i < n {
        let a = col[i];
        let h = a * x_val;
        let r = a.mul_add(x_val, -h);
        let (t, q) = two_sum(s[i], h);
        s[i] = t;
        c[i] += q + r;
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn axpy_sum2_scalar_fma(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    for ((si, ci), &ai) in s.iter_mut().zip(c.iter_mut()).zip(col.iter()) {
        let h = ai * x_val;
        let r = ai.mul_add(x_val, -h);
        let (t, q) = two_sum(*si, h);
        *si = t;
        *ci += q + r;
    }
}

#[inline]
fn axpy_sum2_scalar(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    for ((si, ci), &ai) in s.iter_mut().zip(c.iter_mut()).zip(col.iter()) {
        let (h, r) = two_prod_fma(ai, x_val);
        let (t, q) = two_sum(*si, h);
        *si = t;
        *ci += q + r;
    }
}

/// Compensated column-major dense matrix-vector product `y = A * x` via unit-stride
/// compensated AXPY (`Dot2` precision per output row, zero matrix transpose and zero
/// heap allocation).
///
/// `a_cm` has shape `m x k` stored column-major (`A[i, t]` at `a_cm[t * m + i]`),
/// `x` has length `k`, and `out` has length `m`.
pub fn gemv_dot2_colmajor(a_cm: &[f64], m: usize, k: usize, x: &[f64], out: &mut [f64]) {
    assert_eq!(a_cm.len(), m * k, "gemv_dot2_colmajor: a_cm.len() != m * k");
    assert_eq!(x.len(), k, "gemv_dot2_colmajor: x.len() != k");
    assert_eq!(out.len(), m, "gemv_dot2_colmajor: out.len() != m");
    if m == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if m == 1 {
        out[0] = dot2_seq(a_cm, x);
        return;
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    let use_avx512 = std::is_x86_feature_detected!("avx512f");
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    let use_avx2_fma =
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    let use_fma = std::is_x86_feature_detected!("fma");

    const MB: usize = 1024;
    let mut s_buf = [0.0_f64; MB];
    let mut c_buf = [0.0_f64; MB];

    let mut i0 = 0usize;
    while i0 < m {
        let len = (m - i0).min(MB);
        let s = &mut s_buf[..len];
        let c = &mut c_buf[..len];
        s.fill(0.0);
        c.fill(0.0);

        for (t, &xt) in x.iter().enumerate() {
            let col = &a_cm[t * m + i0..t * m + i0 + len];
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            {
                if use_avx512 && len >= 8 {
                    // Safety: runtime check confirmed AVX-512F.
                    unsafe { axpy_sum2_avx512(s, c, col, xt) };
                    continue;
                }
                if use_avx2_fma && len >= 4 {
                    // Safety: runtime check confirmed AVX2 + FMA.
                    unsafe { axpy_sum2_avx2_fma(s, c, col, xt) };
                    continue;
                }
                #[cfg(not(target_feature = "fma"))]
                if use_fma {
                    // Safety: runtime check confirmed FMA.
                    unsafe { axpy_sum2_scalar_fma(s, c, col, xt) };
                    continue;
                }
            }
            axpy_sum2_scalar(s, c, col, xt);
        }

        let dst = &mut out[i0..i0 + len];
        for idx in 0..len {
            dst[idx] = s[idx] + c[idx];
        }
        i0 += len;
    }
}

/// Compensated row-major dense matrix-matrix product `C = A * B` via SIMD [`dot2`].
///
/// Transposes `B` once into a contiguous `n x k` buffer so every inner product
/// is a unit-stride SIMD [`dot2`] over contiguous slices.
pub fn gemm_dot2(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, out: &mut [f64]) {
    assert_eq!(a.len(), m * k, "gemm_dot2: a.len() != m * k");
    assert_eq!(b.len(), k * n, "gemm_dot2: b.len() != k * n");
    assert_eq!(out.len(), m * n, "gemm_dot2: out.len() != m * n");

    // Transpose B into row-major n x k for contiguous SIMD dot2.
    let mut bt = vec![0.0_f64; n * k];
    for t in 0..k {
        let brow = &b[t * n..(t + 1) * n];
        for j in 0..n {
            bt[j * k + t] = brow[j];
        }
    }

    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        if m * n * k >= 65_536 {
            out.par_chunks_mut(n).enumerate().for_each(|(i, crow)| {
                let arow = &a[i * k..(i + 1) * k];
                for j in 0..n {
                    crow[j] = dot2(arow, &bt[j * k..(j + 1) * k]);
                }
            });
            return;
        }
    }

    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let crow = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            crow[j] = dot2(arow, &bt[j * k..(j + 1) * k]);
        }
    }
}

/// Compensated column-major dense matrix-matrix product `C = A * B` via SIMD [`dot2`].
///
/// `a_cm` is column-major `m x k`, `b_cm` is column-major `k x n`, and `out_cm` is
/// column-major `m x n`. Uses zero-copy transpose duality `(A B)^T = B^T A^T` (and
/// allocation-free [`gemv_dot2_colmajor`] for skinny right-hand sides `n <= 4`).
pub fn gemm_dot2_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out_cm: &mut [f64],
) {
    assert_eq!(a_cm.len(), m * k, "gemm_dot2_colmajor: a_cm.len() != m * k");
    assert_eq!(b_cm.len(), k * n, "gemm_dot2_colmajor: b_cm.len() != k * n");
    assert_eq!(
        out_cm.len(),
        m * n,
        "gemm_dot2_colmajor: out_cm.len() != m * n"
    );
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out_cm.fill(0.0);
        return;
    }
    if n <= 4 {
        for j in 0..n {
            gemv_dot2_colmajor(
                a_cm,
                m,
                k,
                &b_cm[j * k..(j + 1) * k],
                &mut out_cm[j * m..(j + 1) * m],
            );
        }
        return;
    }
    // Column-major (A: m x k, B: k x n, C: m x n) has identical bytes to
    // row-major (A^T: k x m, B^T: n x k, C^T: n x m), and C^T = B^T * A^T.
    gemm_dot2(b_cm, a_cm, n, k, m, out_cm);
}

/// Compensated sparse CSR residual `R = B - A * X` and optional `Abs = |A| * |X|`.
///
/// Matches the exact FMA `TwoProduct` + `TwoSum` residual kernel used for
/// iterative refinement and Skeel/Oettli--Prager backward-error certification.
/// `x`, `b`, `out_r`, and (when present) `out_abs` are row-major `m x rhs_cols`.
#[allow(clippy::too_many_arguments)]
pub fn csr_dot2_residual(
    indptr: &[usize],
    indices: &[usize],
    data: &[f64],
    x: &[f64],
    b: &[f64],
    m: usize,
    rhs_cols: usize,
    out_r: &mut [f64],
    mut out_abs: Option<&mut [f64]>,
) {
    assert_eq!(
        indptr.len(),
        m + 1,
        "csr_dot2_residual: indptr len != m + 1"
    );
    assert_eq!(
        indices.len(),
        data.len(),
        "csr_dot2_residual: indices/data mismatch"
    );
    assert_eq!(
        b.len(),
        m * rhs_cols,
        "csr_dot2_residual: b len != m * rhs_cols"
    );
    assert_eq!(
        out_r.len(),
        m * rhs_cols,
        "csr_dot2_residual: out_r len != m * rhs_cols"
    );
    if let Some(ref abs_buf) = out_abs {
        assert_eq!(
            abs_buf.len(),
            m * rhs_cols,
            "csr_dot2_residual: out_abs len mismatch"
        );
    }

    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    {
        if std::is_x86_feature_detected!("fma") {
            // Safety: runtime check confirmed hardware FMA.
            unsafe {
                csr_dot2_residual_fma(indptr, indices, data, x, b, m, rhs_cols, out_r, out_abs);
            }
            return;
        }
    }

    for row in 0..m {
        let start = indptr[row];
        let end = indptr[row + 1];
        for col in 0..rhs_cols {
            let mut s = b[row * rhs_cols + col];
            let mut c = 0.0_f64;
            let mut a_sum = 0.0_f64;
            for idx in start..end {
                let aij = data[idx];
                let xj = x[indices[idx] * rhs_cols + col];
                let (p, e) = two_prod_fma(aij, xj);
                let (t, q) = two_sum(s, -p);
                s = t;
                c += q - e;
                a_sum += aij.abs() * xj.abs();
            }
            out_r[row * rhs_cols + col] = s + c;
            if let Some(ref mut abs_buf) = out_abs {
                abs_buf[row * rhs_cols + col] = a_sum;
            }
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn csr_dot2_residual_fma(
    indptr: &[usize],
    indices: &[usize],
    data: &[f64],
    x: &[f64],
    b: &[f64],
    m: usize,
    rhs_cols: usize,
    out_r: &mut [f64],
    mut out_abs: Option<&mut [f64]>,
) {
    for row in 0..m {
        let start = indptr[row];
        let end = indptr[row + 1];
        for col in 0..rhs_cols {
            let mut s = b[row * rhs_cols + col];
            let mut c = 0.0_f64;
            let mut a_sum = 0.0_f64;
            for idx in start..end {
                let aij = data[idx];
                let xj = x[indices[idx] * rhs_cols + col];
                let p = aij * xj;
                let e = aij.mul_add(xj, -p);
                let (t, q) = two_sum(s, -p);
                s = t;
                c += q - e;
                a_sum += aij.abs() * xj.abs();
            }
            out_r[row * rhs_cols + col] = s + c;
            if let Some(ref mut abs_buf) = out_abs {
                abs_buf[row * rhs_cols + col] = a_sum;
            }
        }
    }
}

/// Self-test verifying that floating-point contraction / `-ffast-math` has NOT
/// silently broken error-free transformations (`two_sum`, `two_prod`,
/// `two_prod_fma`, `exact_fma_ro`, `sum2`, `dot2`).
///
/// Downstream C/C++/Fortran/Rust test suites should call this once in CI.
pub fn verify_no_fp_contraction() -> bool {
    let eps = unit_roundoff(); // 2^-53
    let (s, e) = two_sum(1.0, eps);
    if s != 1.0 || e != eps {
        return false;
    }

    let a = 1.0 + f64::from_bits(0x3e40_0000_0000_0000); // 1 + 2^-27
    let (p_d, e_d) = two_prod(a, a);
    let (p_f, e_f) = two_prod_fma(a, a);
    if p_d != p_f || e_d != e_f || e_d == 0.0 {
        return false;
    }

    // Round-to-odd exact FMA and the FMA of the kernels must match Dekker's exact residual.
    for fma in [exact_fma_ro(a, a, -p_d), fma_f64(a, a, -p_d)] {
        if fma.to_bits() != e_d.to_bits() {
            return false;
        }
    }

    // Catastrophic cancellation survival for Sum2 and Dot2 across SIMD lanes.
    let mut sv = vec![0.0_f64; 64];
    sv[0] = 1.0e16;
    sv[17] = 1.0;
    sv[33] = -1.0e16;
    sv[51] = 2.5;
    if sum2(&sv) != 3.5 {
        return false;
    }

    let mut dx = vec![0.0_f64; 64];
    let mut dy = vec![0.0_f64; 64];
    dx[0] = 1.0e8;
    dy[0] = 1.0e8;
    dx[19] = 1.0;
    dy[19] = 3.25;
    dx[40] = -1.0e8;
    dy[40] = 1.0e8;
    dot2(&dx, &dy) == 3.25
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp_contraction_guard_passes() {
        assert!(verify_no_fp_contraction());
    }

    #[test]
    fn simd_sum2_matches_exact_across_lengths() {
        for n in [0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 257] {
            let mut v = vec![0.0; n];
            if n >= 3 {
                v[0] = 1.0e16;
                v[n / 2] = 3.75;
                v[n - 1] = -1.0e16;
                assert_eq!(sum2(&v), 3.75, "failed at n={n}");
                assert_eq!(sum2_seq(&v), 3.75, "seq failed at n={n}");
            } else {
                assert_eq!(sum2(&v), 0.0);
            }
        }
    }

    #[test]
    fn simd_dot2_matches_exact_across_lengths() {
        for n in [0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 257] {
            let mut x = vec![0.0; n];
            let mut y = vec![0.0; n];
            if n >= 3 {
                x[0] = 1.0e8;
                y[0] = 1.0e8;
                x[n / 2] = 2.0;
                y[n / 2] = 1.875;
                x[n - 1] = -1.0e8;
                y[n - 1] = 1.0e8;
                assert_eq!(dot2(&x, &y), 3.75, "failed at n={n}");
                assert_eq!(dot2_seq(&x, &y), 3.75, "seq failed at n={n}");
                assert_eq!(dot2_dekker(&x, &y), 3.75, "dekker failed at n={n}");
            } else {
                assert_eq!(dot2(&x, &y), 0.0);
            }
        }
    }

    #[test]
    fn sum_k_survives_condition_1e35() {
        // Condition number ~1e35 (> 2^106): plain and Sum2 both fail, Sum4 recovers 1.0.
        let v = [1.0e35, 1.0e18, 1.0, -1.0e35, -1.0e18];
        assert_ne!(sum_plain(&v), 1.0);
        assert_ne!(sum2(&v), 1.0);
        assert_eq!(sum_k(&v, 4), 1.0);
    }

    #[test]
    fn csr_residual_recovers_canceling_rhs() {
        // A = [[1e8, 1.0, -1e8]], x = [1e8, 1.0, 1e8], b = [1.0] -> r = b - A*x = 0.0
        let indptr = [0, 3];
        let indices = [0, 1, 2];
        let data = [1.0e8, 1.0, -1.0e8];
        let x = [1.0e8, 1.0, 1.0e8];
        let b = [1.0];
        let mut r = [0.0];
        let mut abs_ax = [0.0];
        csr_dot2_residual(
            &indptr,
            &indices,
            &data,
            &x,
            &b,
            1,
            1,
            &mut r,
            Some(&mut abs_ax),
        );
        assert_eq!(r[0], 0.0);
        assert_eq!(abs_ax[0], 2.0e16 + 1.0);
    }

    #[test]
    fn exact_fma_ro_matches_ieee_fma_on_stress_values() {
        let cases = [
            (1.0 + 2.0_f64.powi(-27), 1.0 + 2.0_f64.powi(-27), -1.0),
            (1.3, 0.7, -0.91),
            (1.0e200, 1.0e200, -1.0e200),
            (1.0e-200, 1.0e-200, 1.0e-320),
            (0.0, 5.0, -0.0),
            (
                -core::f64::consts::PI,
                core::f64::consts::E,
                8.539734222673566,
            ),
        ];
        for (a, b, c) in cases {
            assert_eq!(
                exact_fma_ro(a, b, c).to_bits(),
                a.mul_add(b, c).to_bits(),
                "mismatch on ({a}, {b}, {c})"
            );
        }
    }

    #[test]
    fn every_fma_rounds_once() {
        const EXPONENT: u64 = 0x7ff << 52;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for i in 0..30_000 {
            let [a, b, c] = [next(), next(), next()].map(f64::from_bits);
            let p = a * b;
            let c = match i % 3 {
                0 => c,
                1 => -p,
                _ => f64::from_bits((p.to_bits() & EXPONENT) | (c.to_bits() & !EXPONENT)),
            };
            let want = software_fma(a, b, c);
            for got in [fma_f64(a, b, c), exact_fma_ro(a, b, c)] {
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "fma({a:e}, {b:e}, {c:e}) = {want:e}, not {got:e}"
                );
            }
        }
    }

    #[test]
    fn gemv_and_gemm_dot2_colmajor_match_rowmajor() {
        for &(m, k, n) in &[
            (1usize, 1usize, 1usize),
            (7, 5, 3),
            (16, 19, 4),
            (33, 17, 9),
        ] {
            let mut a_rm = vec![0.0; m * k];
            let mut b_rm = vec![0.0; k * n];
            let mut x = vec![0.0; k];
            for i in 0..m {
                for t in 0..k {
                    a_rm[i * k + t] = if t == 0 {
                        1.0e8
                    } else if t == k - 1 && k >= 3 {
                        -1.0e8
                    } else {
                        ((i * 13 + t * 7) as f64).sin() + 0.25 * (t as f64)
                    };
                }
            }
            for t in 0..k {
                x[t] = if t == 0 || (t == k - 1 && k >= 3) {
                    1.0e8
                } else {
                    ((t * 11 + 3) as f64).cos()
                };
                for j in 0..n {
                    b_rm[t * n + j] = if t == 0 || (t == k - 1 && k >= 3) {
                        1.0e8
                    } else {
                        ((t * 5 + j * 17) as f64).cos() - 0.125 * (j as f64)
                    };
                }
            }
            let mut a_cm = vec![0.0; m * k];
            for i in 0..m {
                for t in 0..k {
                    a_cm[t * m + i] = a_rm[i * k + t];
                }
            }
            let mut b_cm = vec![0.0; k * n];
            for t in 0..k {
                for j in 0..n {
                    b_cm[j * k + t] = b_rm[t * n + j];
                }
            }

            let mut y_rm = vec![0.0; m];
            let mut y_cm = vec![0.0; m];
            gemv_dot2(&a_rm, m, k, &x, &mut y_rm);
            gemv_dot2_colmajor(&a_cm, m, k, &x, &mut y_cm);
            for i in 0..m {
                let tol = 8.0 * f64::EPSILON * y_rm[i].abs().max(1.0);
                assert!(
                    (y_cm[i] - y_rm[i]).abs() <= tol,
                    "gemv mismatch ({m}x{k}) at {i}: cm={} rm={}",
                    y_cm[i],
                    y_rm[i]
                );
            }

            let mut c_rm = vec![0.0; m * n];
            let mut c_cm = vec![0.0; m * n];
            gemm_dot2(&a_rm, &b_rm, m, k, n, &mut c_rm);
            gemm_dot2_colmajor(&a_cm, &b_cm, m, k, n, &mut c_cm);
            for i in 0..m {
                for j in 0..n {
                    let got = c_cm[j * m + i];
                    let want = c_rm[i * n + j];
                    let tol = 8.0 * f64::EPSILON * want.abs().max(1.0);
                    assert!(
                        (got - want).abs() <= tol,
                        "gemm mismatch ({m}x{k}x{n}) at ({i},{j}): cm={got} rm={want}"
                    );
                }
            }
        }
    }

    #[test]
    fn cross_isa_sum2_dot2_axpy_bit_exact() {
        let mut lengths: Vec<usize> = (0..=67).collect();
        lengths.extend_from_slice(&[127, 128, 129, 257]);
        let scales = [1.0_f64, 1.0e8, 1.0e-150, 1.0e150];
        for &n in &lengths {
            for (case_idx, &scale) in scales.iter().enumerate() {
                let mut x = vec![0.0_f64; n];
                let mut y = vec![0.0_f64; n];
                let mut state = 0x9e37_79b9_7f4a_7c15_u64
                    ^ ((n as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    ^ ((case_idx as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
                for i in 0..n {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
                    x[i] = if i % 11 == 0 && n > 4 {
                        1.0e16 * if i % 22 == 0 { 1.0 } else { -1.0 }
                    } else if i % 17 == 1 {
                        f64::from_bits(1 + (i as u64))
                    } else {
                        scale * u
                    };
                    y[i] = if i % 11 == 0 && n > 4 {
                        1.0
                    } else {
                        (scale.recip().clamp(1.0e-150, 1.0e150)) * v
                    };
                }

                let ref_s = sum2_canonical_scalar(&x);
                let got_s = sum2(&x);
                assert_eq!(
                    got_s.to_bits(),
                    ref_s.to_bits(),
                    "sum2 dispatch vs scalar mismatch n={n} case={case_idx}"
                );
                let ref_d = dot2_canonical_scalar(&x, &y);
                let got_d = dot2(&x, &y);
                assert_eq!(
                    got_d.to_bits(),
                    ref_d.to_bits(),
                    "dot2 dispatch vs scalar mismatch n={n} case={case_idx}"
                );

                // Verify m == 1 gemv_dot2_colmajor matches dot2_seq bit-for-bit.
                let mut y1 = [0.0_f64; 1];
                gemv_dot2_colmajor(&x, 1, n, &y, &mut y1);
                assert_eq!(
                    y1[0].to_bits(),
                    dot2_seq(&x, &y).to_bits(),
                    "gemv_dot2_colmajor m=1 mismatch n={n}"
                );

                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                {
                    if n >= 8 && std::is_x86_feature_detected!("avx2") {
                        let avx2_s = unsafe { sum2_avx2(&x) };
                        assert_eq!(
                            avx2_s.to_bits(),
                            ref_s.to_bits(),
                            "sum2_avx2 vs scalar mismatch n={n} case={case_idx}"
                        );
                    }
                    if n >= 8 && std::is_x86_feature_detected!("avx512f") {
                        let avx512_s = unsafe { sum2_avx512(&x) };
                        assert_eq!(
                            avx512_s.to_bits(),
                            ref_s.to_bits(),
                            "sum2_avx512 vs scalar mismatch n={n} case={case_idx}"
                        );
                        let avx512_d = unsafe { dot2_avx512(&x, &y) };
                        assert_eq!(
                            avx512_d.to_bits(),
                            ref_d.to_bits(),
                            "dot2_avx512 vs scalar mismatch n={n} case={case_idx}"
                        );
                    }
                    if n >= 8
                        && std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("fma")
                    {
                        let avx2_d = unsafe { dot2_avx2_fma(&x, &y) };
                        assert_eq!(
                            avx2_d.to_bits(),
                            ref_d.to_bits(),
                            "dot2_avx2_fma vs scalar mismatch n={n} case={case_idx}"
                        );
                    }
                    #[cfg(not(target_feature = "fma"))]
                    if std::is_x86_feature_detected!("fma") {
                        let fma_d = unsafe { dot2_canonical_fma(&x, &y) };
                        assert_eq!(
                            fma_d.to_bits(),
                            ref_d.to_bits(),
                            "dot2_canonical_fma vs scalar mismatch n={n} case={case_idx}"
                        );
                    }
                }

                // axpy_sum2 cross-ISA bit identity
                let mut s_ref = y.clone();
                let mut c_ref = vec![0.0_f64; n];
                axpy_sum2_scalar(&mut s_ref, &mut c_ref, &x, -1.375);
                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                {
                    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
                    {
                        let mut s2 = y.clone();
                        let mut c2 = vec![0.0_f64; n];
                        unsafe { axpy_sum2_avx2_fma(&mut s2, &mut c2, &x, -1.375) };
                        for i in 0..n {
                            assert_eq!(
                                s2[i].to_bits(),
                                s_ref[i].to_bits(),
                                "axpy avx2 s[{i}] n={n}"
                            );
                            assert_eq!(
                                c2[i].to_bits(),
                                c_ref[i].to_bits(),
                                "axpy avx2 c[{i}] n={n}"
                            );
                        }
                    }
                    if std::is_x86_feature_detected!("avx512f") {
                        let mut s5 = y.clone();
                        let mut c5 = vec![0.0_f64; n];
                        unsafe { axpy_sum2_avx512(&mut s5, &mut c5, &x, -1.375) };
                        for i in 0..n {
                            assert_eq!(
                                s5[i].to_bits(),
                                s_ref[i].to_bits(),
                                "axpy avx512 s[{i}] n={n}"
                            );
                            assert_eq!(
                                c5[i].to_bits(),
                                c_ref[i].to_bits(),
                                "axpy avx512 c[{i}] n={n}"
                            );
                        }
                    }
                }
            }
        }

        // Edge cases: signed zeros, Inf, NaN across lengths 0..=33.
        for n in [1usize, 7, 8, 15, 16, 24, 33] {
            let neg_zeros = vec![-0.0_f64; n];
            let s_ref = sum2_canonical_scalar(&neg_zeros);
            assert_eq!(sum2(&neg_zeros).to_bits(), s_ref.to_bits(), "-0.0 n={n}");
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            {
                if n >= 8 && std::is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { sum2_avx2(&neg_zeros) }.to_bits(), s_ref.to_bits());
                }
                if n >= 8 && std::is_x86_feature_detected!("avx512f") {
                    assert_eq!(
                        unsafe { sum2_avx512(&neg_zeros) }.to_bits(),
                        s_ref.to_bits()
                    );
                }
            }
        }
    }
}
