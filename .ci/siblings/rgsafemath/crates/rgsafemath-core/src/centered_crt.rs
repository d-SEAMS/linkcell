// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Selectable same-bit exact GEMM backends:
//! 1. **Centered residue lifting** (`CenterMode::Zero | Fp32 | Fp64 | Mean | MeanFp32 | MeanFp64`)
//!    over fixed-point integer tiles with proved absolute radius `R` and minimum
//!    coprime modulus prefix `P > 2R` (`z = C + centered_P((z mod P) - (C mod P))`),
//!    plus order- and partition-invariant split-K reduction.
//! 2. **Output-lattice exact binary64 GEMM** using the dyadic-to-odd-ring
//!    homomorphism on `Z[1/2]` with contraction-aligned output lattice
//!    `E = min_t (L_A(t) + L_B(t))`, optional cost-gated sparse mod-256 low
//!    byte, guarded 32-bit quotient CRT in two's-complement radix-`2^64` limbs
//!    (zero per-output big division, exact single-entry fallback on half-modulus
//!    ambiguity), split-K rank-invariant residue reduction before rounding, and
//!    measured crossover dispatch to [`crate::exact::gemm_exact_residual`].

use crate::cert::{decode_f64, exact_dot_f64, round_dyadic_limbs};
use crate::dispatch::ExactGemmArm;
#[cfg(feature = "std")]
use crate::dispatch::context_features;
use crate::exact::{
    DenseResidualError, ExactResidualEngine, gemm_exact_residual,
    sparse_live_fraction_exceeds_cutoff,
};
use alloc::{vec, vec::Vec};

/// Pairwise-coprime moduli shared with the Q16.112 GPU/CPU Ozaki-II sequence.
/// Product of the first 16 moduli exceeds `2^{124.2}`.
pub const CENTERED_MODULI: [u64; 16] = [
    256, 243, 251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179,
];

/// Pairwise-coprime odd moduli `< 256` where `2` is invertible (`Z[1/2] -> Z/pZ`).
/// Product of all 46 moduli exceeds `2^{314}` (covering signed envelopes up to
/// 308 bits in `<= 5` radix-`2^64` limbs, or 316 bits with the sparse mod-256
/// low-byte channel).
pub const ODD_LATTICE_MODULI: [u16; 46] = [
    255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173, 167,
    163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103, 101, 97, 89, 83, 79, 73, 71, 67,
    61, 59, 53, 47, 43, 41, 37,
];

/// Centering strategy for exact integer matrix products under residue lifting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CenterMode {
    /// Zero center (`C = 0`); full Cauchy--Schwarz L2 norm bound.
    Zero,
    /// Native binary32 GEMM rounded to nearest integer with proved `gamma_{2k+2}` radius (`p = 24`).
    Fp32,
    /// Native binary64 GEMM rounded to nearest integer with proved `gamma_{2k+2}` radius (`p = 53`).
    Fp64,
    /// Nearest-integer row/column mean outer-product center (`C` exact, zero extra GEMM).
    Mean,
    /// Integer row/column mean subtraction plus binary32 residual center.
    MeanFp32,
    /// Integer row/column mean subtraction plus binary64 residual center.
    MeanFp64,
}

/// Moduli cost of one centering strategy against the zero-center baseline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CenteredCrtModeCost {
    pub mode: CenterMode,
    /// Residue passes required by this mode (`0` when `R == 0`).
    pub moduli_used: usize,
    /// Proved absolute radius for this mode.
    pub radius: u128,
}

/// Cheapest centering strategy and the pass-count savings versus [`CenterMode::Zero`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CenteredCrtRecommendation {
    pub mode: CenterMode,
    pub moduli_used: usize,
    /// Pass count of [`CenterMode::Zero`] on the same tile.
    pub baseline_moduli: usize,
    pub costs: [CenteredCrtModeCost; 6],
}

/// Result of an exact centered-CRT integer GEMM.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CenteredCrtGemm {
    /// Exact row-major `m x n` integer product `A * B`.
    pub value: Vec<i128>,
    /// Number of pairwise-coprime residue passes executed (`0` if `R == 0`).
    pub moduli_used: usize,
    /// Proved absolute integer radius `R >= max_{i,j} |(A*B - C)_{i,j}|`.
    pub radius: u128,
}

/// Order- and partition-invariant split-K partial tile state.
#[derive(Clone, Debug)]
pub struct SplitKPartial {
    pub m: usize,
    pub n: usize,
    /// Exact integer center for this inner-dimension slice (`m x n`).
    pub center: Vec<i128>,
    /// Proved absolute integer radius `R_l` for this slice.
    pub radius: u128,
    /// Residues modulo every modulus in [`CENTERED_MODULI`] (`16 x (m * n)`).
    pub residues: Vec<Vec<u64>>,
}

/// Errors returned by centered residue lifting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CenteredCrtError {
    Shape,
    RadiusExceedsBasis,
    IncompatibleSplitK,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct U256 {
    hi: u128,
    lo: u128,
}

fn mul_u128(a: u128, b: u128) -> U256 {
    let a0 = a & 0xffff_ffff_ffff_ffff;
    let a1 = a >> 64;
    let b0 = b & 0xffff_ffff_ffff_ffff;
    let b1 = b >> 64;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 & 0xffff_ffff_ffff_ffff) + (p10 & 0xffff_ffff_ffff_ffff);
    let lo = (p00 & 0xffff_ffff_ffff_ffff) | ((mid & 0xffff_ffff_ffff_ffff) << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    U256 { hi, lo }
}

fn u256_cmp(a: U256, b: U256) -> core::cmp::Ordering {
    a.hi.cmp(&b.hi).then(a.lo.cmp(&b.lo))
}

fn u256_add(a: U256, b: U256) -> Option<U256> {
    let (lo, c) = a.lo.overflowing_add(b.lo);
    let (hi, c2) = a.hi.overflowing_add(b.hi);
    let (hi, c3) = hi.overflowing_add(u128::from(c));
    if c2 || c3 {
        None
    } else {
        Some(U256 { hi, lo })
    }
}

fn isqrt_floor_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let q = n / x;
        let (sum, ov) = x.overflowing_add(q);
        let y = if ov {
            (sum >> 1) | (1u128 << 127)
        } else {
            sum >> 1
        };
        if y >= x {
            let sq = mul_u128(x, x);
            return if sq.hi != 0 || sq.lo > n { x - 1 } else { x };
        }
        x = y;
    }
}

fn isqrt_ceil_u128(n: u128) -> u128 {
    let f = isqrt_floor_u128(n);
    let sq = mul_u128(f, f);
    if sq.hi == 0 && sq.lo == n { f } else { f + 1 }
}

fn isqrt_ceil_u256(n: U256) -> Option<u128> {
    if n.hi == 0 {
        return Some(isqrt_ceil_u128(n.lo));
    }
    let max_sq = mul_u128(u128::MAX, u128::MAX);
    if u256_cmp(n, max_sq) == core::cmp::Ordering::Greater {
        return None;
    }
    let mut lo = 1u128;
    let mut hi = u128::MAX;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if u256_cmp(mul_u128(mid, mid), n) == core::cmp::Ordering::Less {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

fn sqr_i128(v: i128) -> U256 {
    let u = v.unsigned_abs();
    mul_u128(u, u)
}

/// `ceil(sqrt(max_i ||A_i||_2^2 * max_j ||B_j||_2^2))` with exact 256-bit products.
fn l2_product_radius_i128(a: &[i128], b: &[i128], m: usize, k: usize, n: usize) -> Option<u128> {
    let max_a2 = max_row_sqr(a, m, k)?;
    let max_b2 = max_col_sqr(b, k, n)?;
    if max_a2.hi == 0 && max_b2.hi == 0 {
        return isqrt_ceil_u256(mul_u128(max_a2.lo, max_b2.lo));
    }
    if !square_ge_product(u128::MAX, max_a2, max_b2)? {
        return None;
    }
    let mut lo = 0u128;
    let mut hi = u128::MAX;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if square_ge_product(mid, max_a2, max_b2)? {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Some(lo)
}

fn max_row_sqr(a: &[i128], m: usize, k: usize) -> Option<U256> {
    let mut max_s = U256 { hi: 0, lo: 0 };
    for i in 0..m {
        let mut s = U256 { hi: 0, lo: 0 };
        for t in 0..k {
            s = u256_add(s, sqr_i128(a[i * k + t]))?;
        }
        if u256_cmp(s, max_s) == core::cmp::Ordering::Greater {
            max_s = s;
        }
    }
    Some(max_s)
}

fn max_col_sqr(b: &[i128], k: usize, n: usize) -> Option<U256> {
    let mut max_s = U256 { hi: 0, lo: 0 };
    for j in 0..n {
        let mut s = U256 { hi: 0, lo: 0 };
        for t in 0..k {
            s = u256_add(s, sqr_i128(b[t * n + j]))?;
        }
        if u256_cmp(s, max_s) == core::cmp::Ordering::Greater {
            max_s = s;
        }
    }
    Some(max_s)
}

/// `r*r >= a*b`, or `None` when `a*b` does not fit in 512 bits (it always does)
/// or when `r*r` cannot reach it.
fn square_ge_product(r: u128, a: U256, b: U256) -> Option<bool> {
    if (a.hi | a.lo) == 0 || (b.hi | b.lo) == 0 {
        return Some(true);
    }
    let rr = mul_u128(r, r);
    let prod = mul_u256(a, b);
    if prod.hi2 != 0 || prod.hi1 != 0 {
        return Some(false);
    }
    Some(
        u256_cmp(
            rr,
            U256 {
                hi: prod.lo_hi,
                lo: prod.lo_lo,
            },
        ) != core::cmp::Ordering::Less,
    )
}

struct U512Mul {
    hi2: u128,
    hi1: u128,
    lo_hi: u128,
    lo_lo: u128,
}

fn mul_u256(a: U256, b: U256) -> U512Mul {
    let p00 = mul_u128(a.lo, b.lo);
    let p01 = mul_u128(a.lo, b.hi);
    let p10 = mul_u128(a.hi, b.lo);
    let p11 = mul_u128(a.hi, b.hi);
    let (mid_lo, c0) = p01.lo.overflowing_add(p10.lo);
    let (mid_hi, c1) = p01.hi.overflowing_add(p10.hi);
    let (mid_hi, c2) = mid_hi.overflowing_add(u128::from(c0));
    let mid_carry = u128::from(c1) + u128::from(c2);
    let (lo_hi, c3) = p00.hi.overflowing_add(mid_lo);
    let (hi1, c4) = p11.lo.overflowing_add(mid_hi);
    let (hi1, c5) = hi1.overflowing_add(u128::from(c3));
    let hi2 = p11.hi + mid_carry + u128::from(c4) + u128::from(c5);
    U512Mul {
        hi2,
        hi1,
        lo_hi,
        lo_lo: p00.lo,
    }
}

fn mod_inv_u128(a: u128, m: u128) -> u128 {
    let (mut t, mut nt): (i128, i128) = (0, 1);
    let (mut r, mut nr): (i128, i128) = (m as i128, (a % m) as i128);
    while nr != 0 {
        let q = r / nr;
        (t, nt) = (nt, t - q * nt);
        (r, nr) = (nr, r - q * nr);
    }
    t.rem_euclid(m as i128) as u128
}

fn select_modulus_count(radius: u128) -> Result<(usize, u128), CenteredCrtError> {
    if radius == 0 {
        return Ok((0, 1));
    }
    let need = radius
        .checked_mul(2)
        .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
    let mut prod: u128 = 1;
    for (idx, &m) in CENTERED_MODULI.iter().enumerate() {
        prod = prod
            .checked_mul(u128::from(m))
            .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
        if prod > need {
            return Ok((idx + 1, prod));
        }
    }
    Err(CenteredCrtError::RadiusExceedsBasis)
}

#[derive(Clone, Copy)]
struct I256 {
    lo: u128,
    hi: u128,
}

fn i256_from_i128(v: i128) -> I256 {
    if v < 0 {
        I256 {
            lo: v as u128,
            hi: u128::MAX,
        }
    } else {
        I256 {
            lo: v as u128,
            hi: 0,
        }
    }
}

fn i256_add(a: I256, b: I256) -> I256 {
    let (lo, c) = a.lo.overflowing_add(b.lo);
    I256 {
        lo,
        hi: a.hi.wrapping_add(b.hi).wrapping_add(u128::from(c)),
    }
}

fn i256_neg(a: I256) -> I256 {
    let (lo, c) = (!a.lo).overflowing_add(1);
    I256 {
        lo,
        hi: (!a.hi).wrapping_add(u128::from(c)),
    }
}

fn i256_mul_i128(a: i128, b: i128) -> I256 {
    let neg = (a < 0) ^ (b < 0);
    let prod = mul_u128(a.unsigned_abs(), b.unsigned_abs());
    let r = I256 {
        lo: prod.lo,
        hi: prod.hi,
    };
    if neg { i256_neg(r) } else { r }
}

fn i256_to_i128(a: I256) -> Option<i128> {
    if (a.hi == 0 && a.lo <= i128::MAX as u128) || (a.hi == u128::MAX && a.lo >= (1u128 << 127)) {
        Some(a.lo as i128)
    } else {
        None
    }
}

fn mul_mod_u128(mut a: u128, mut b: u128, m: u128) -> u128 {
    a %= m;
    b %= m;
    let mut acc = 0u128;
    while b > 0 {
        if (b & 1) == 1 {
            acc = add_mod_u128(acc, a, m);
        }
        a = add_mod_u128(a, a, m);
        b >>= 1;
    }
    acc
}

fn pow2_mod_u128(mut exp: u32, m: u128) -> u128 {
    let mut acc = 1u128;
    let mut base = 2u128 % m;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = mul_mod_u128(acc, base, m);
        }
        base = mul_mod_u128(base, base, m);
        exp >>= 1;
    }
    acc
}

fn u256_rem_u128(hi: u128, lo: u128, m: u128) -> u128 {
    let hi_mod = if hi == 0 {
        0
    } else {
        mul_mod_u128(hi % m, pow2_mod_u128(128, m), m)
    };
    add_mod_u128(hi_mod, lo % m, m)
}

fn i256_rem_euclid(a: I256, m: u128) -> u128 {
    if (a.hi >> 127) == 0 {
        u256_rem_u128(a.hi, a.lo, m)
    } else {
        let mag = i256_neg(a);
        let r = u256_rem_u128(mag.hi, mag.lo, m);
        if r == 0 { 0 } else { m - r }
    }
}

fn compute_center_and_radius(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
    mode: CenterMode,
) -> Result<(Vec<I256>, u128), CenteredCrtError> {
    let mut c = vec![I256 { lo: 0, hi: 0 }; m * n];
    if k == 0 || m == 0 || n == 0 {
        return Ok((c, 0));
    }

    let mut a_work: Vec<i128> = a.iter().copied().map(i128::from).collect();
    let mut b_work: Vec<i128> = b.iter().copied().map(i128::from).collect();
    let use_mean = matches!(
        mode,
        CenterMode::Mean | CenterMode::MeanFp32 | CenterMode::MeanFp64
    );
    if use_mean {
        let ki = k as i128;
        let mut ia = vec![0i128; m];
        let mut ib = vec![0i128; n];
        for i in 0..m {
            let sum: i128 = a_work[i * k..(i + 1) * k].iter().copied().sum();
            let mean = (sum * 2 + ki).div_euclid(2 * ki);
            ia[i] = mean;
            for t in 0..k {
                a_work[i * k + t] -= mean;
            }
        }
        for j in 0..n {
            let mut sum = 0i128;
            for t in 0..k {
                sum += b_work[t * n + j];
            }
            let mean = (sum * 2 + ki).div_euclid(2 * ki);
            ib[j] = mean;
            for t in 0..k {
                b_work[t * n + j] -= mean;
            }
        }
        let mut sum_e = vec![0i128; m];
        for i in 0..m {
            sum_e[i] = a_work[i * k..(i + 1) * k].iter().copied().sum();
        }
        let mut sum_f = vec![0i128; n];
        for j in 0..n {
            let mut s = 0i128;
            for t in 0..k {
                s += b_work[t * n + j];
            }
            sum_f[j] = s;
        }
        for i in 0..m {
            for j in 0..n {
                let kia = ki
                    .checked_mul(ia[i])
                    .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
                let t0 = i256_mul_i128(kia, ib[j]);
                let t1 = i256_mul_i128(ia[i], sum_f[j]);
                let t2 = i256_mul_i128(sum_e[i], ib[j]);
                c[i * n + j] = i256_add(t0, i256_add(t1, t2));
            }
        }
    }

    let mut r = l2_product_radius_i128(&a_work, &b_work, m, k, n)
        .ok_or(CenteredCrtError::RadiusExceedsBasis)?;

    let sig_bits = match mode {
        CenterMode::Fp32 | CenterMode::MeanFp32 => Some(24u32),
        CenterMode::Fp64 | CenterMode::MeanFp64 => Some(53u32),
        CenterMode::Zero | CenterMode::Mean => None,
    };
    if let Some(p) = sig_bits
        && r > 0
    {
        let n_ops = (2u128 * (k as u128)) + 2;
        let p_two = 1u128 << p;
        if n_ops < p_two
            && let Some(cr) = float_integer_center(&a_work, &b_work, m, k, n, p == 24)
        {
            for idx in 0..(m * n) {
                c[idx] = i256_add(c[idx], i256_from_i128(cr[idx]));
            }
            let denom = p_two - n_ops;
            r = n_ops
                .checked_mul(r)
                .ok_or(CenteredCrtError::RadiusExceedsBasis)?
                .div_ceil(denom)
                + 1;
        }
    }

    Ok((c, r))
}

fn float_integer_center(
    a: &[i128],
    b: &[i128],
    m: usize,
    k: usize,
    n: usize,
    fp32: bool,
) -> Option<Vec<i128>> {
    let mut cr = vec![0i128; m * n];
    for i in 0..m {
        for j in 0..n {
            let acc = if fp32 {
                let mut s = 0.0f32;
                for t in 0..k {
                    s += (a[i * k + t] as f32) * (b[t * n + j] as f32);
                }
                f64::from(s)
            } else {
                let mut s = 0.0f64;
                for t in 0..k {
                    s += (a[i * k + t] as f64) * (b[t * n + j] as f64);
                }
                s
            };
            cr[i * n + j] = round_half_even_i128(acc)?;
        }
    }
    Some(cr)
}

fn round_ties_even_finite(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.round_ties_even()
    }
    #[cfg(not(feature = "std"))]
    {
        // `f64::round_ties_even` is a std inherent method on this toolchain.
        // For |x| < 2^52, adding and subtracting 2^52 rounds ties to even.
        const TWO52: f64 = 4_503_599_627_370_496.0;
        let abs_bits = x.to_bits() & !(1_u64 << 63);
        if f64::from_bits(abs_bits) >= TWO52 {
            x
        } else if x >= 0.0 {
            (x + TWO52) - TWO52
        } else {
            (x - TWO52) + TWO52
        }
    }
}

fn round_half_even_i128(x: f64) -> Option<i128> {
    if !x.is_finite() {
        return None;
    }
    let y = round_ties_even_finite(x);
    const LIMIT: f64 = 170141183460469231731687303715884105728.0; // 2^127
    if !(-LIMIT..LIMIT).contains(&y) {
        return None;
    }
    Some(y as i128)
}

const CENTER_MODES: [CenterMode; 6] = [
    CenterMode::Zero,
    CenterMode::Mean,
    CenterMode::Fp32,
    CenterMode::MeanFp32,
    CenterMode::Fp64,
    CenterMode::MeanFp64,
];

fn mode_cost_rank(mode: CenterMode) -> u8 {
    match mode {
        CenterMode::Zero => 0,
        CenterMode::Mean => 1,
        CenterMode::Fp32 => 2,
        CenterMode::MeanFp32 => 3,
        CenterMode::Fp64 => 4,
        CenterMode::MeanFp64 => 5,
    }
}

fn matmul_mod(a: &[i64], b: &[i64], m: usize, k: usize, n: usize, modulus: u64) -> Vec<u64> {
    if modulus <= 256 {
        let mp = modulus as i64;
        let a_m: Vec<u8> = a.iter().map(|&v| v.rem_euclid(mp) as u8).collect();
        let b_m: Vec<u8> = b.iter().map(|&v| v.rem_euclid(mp) as u8).collect();
        return residue_gemm_mod_u8(&a_m, &b_m, m, k, n, modulus as u32, false)
            .into_iter()
            .map(u64::from)
            .collect();
    }
    residue_gemm_scalar_u64(a, b, m, k, n, modulus)
}

fn residue_gemm_scalar_u64(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
    modulus: u64,
) -> Vec<u64> {
    let mp = modulus as i64;
    let mut a_m = vec![0u64; m * k];
    let mut b_m = vec![0u64; k * n];
    for (dst, &v) in a_m.iter_mut().zip(a.iter()) {
        *dst = v.rem_euclid(mp) as u64;
    }
    for (dst, &v) in b_m.iter_mut().zip(b.iter()) {
        *dst = v.rem_euclid(mp) as u64;
    }
    let mut out = vec![0u64; m * n];
    for i in 0..m {
        let a_row = &a_m[i * k..(i + 1) * k];
        for t in 0..k {
            let av = a_row[t];
            if av == 0 {
                continue;
            }
            let b_row = &b_m[t * n..(t + 1) * n];
            let o_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                o_row[j] = (o_row[j] + av * b_row[j]) % modulus;
            }
        }
    }
    out
}

/// Modular residue GEMM on raw `u8` lanes: `(sum_t a[i,t] * b[t,j]) mod modulus`.
///
/// `force_scalar` disables the AVX-512 VNNI kernel. The kernel is also skipped
/// when `std` is off (no runtime feature detection) or VNNI is absent. Both
/// paths are bit-exact.
pub fn residue_gemm_mod_u8(
    a: &[u8],
    b: &[u8],
    m: usize,
    k: usize,
    n: usize,
    modulus: u32,
    force_scalar: bool,
) -> Vec<u32> {
    debug_assert_eq!(a.len(), m.saturating_mul(k));
    debug_assert_eq!(b.len(), k.saturating_mul(n));
    if modulus <= 1 || m == 0 || n == 0 {
        return vec![0; m.saturating_mul(n)];
    }
    if !force_scalar
        && modulus <= 256
        && vnni_residue_ready()
        && let Some(out) = residue_gemm_vnni(a, b, m, k, n, modulus)
    {
        return out;
    }
    residue_gemm_scalar_u8(a, b, m, k, n, modulus)
}

fn residue_gemm_scalar_u8(
    a: &[u8],
    b: &[u8],
    m: usize,
    k: usize,
    n: usize,
    modulus: u32,
) -> Vec<u32> {
    let p = u64::from(modulus);
    let mut out = vec![0u32; m * n];
    for i in 0..m {
        for t in 0..k {
            let av = u64::from(a[i * k + t]);
            if av == 0 {
                continue;
            }
            for j in 0..n {
                let idx = i * n + j;
                let sum = u64::from(out[idx]) + av * u64::from(b[t * n + j]);
                out[idx] = (sum % p) as u32;
            }
        }
    }
    out
}

fn vnni_residue_ready() -> bool {
    #[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64"))))]
    {
        false
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn residue_gemm_vnni(
    a: &[u8],
    b: &[u8],
    m: usize,
    k: usize,
    n: usize,
    modulus: u32,
) -> Option<Vec<u32>> {
    if !vnni_residue_ready() {
        return None;
    }
    Some(unsafe { residue_gemm_vnni_kernel(a, b, m, k, n, modulus) })
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn residue_gemm_vnni(_: &[u8], _: &[u8], _: usize, _: usize, _: usize, _: u32) -> Option<Vec<u32>> {
    None
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn residue_gemm_vnni_kernel(
    a: &[u8],
    b: &[u8],
    m: usize,
    k: usize,
    n: usize,
    modulus: u32,
) -> Vec<u32> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let p = u64::from(modulus);
    let mut acc = vec![0u64; m * n];
    let ncol = n / 16 * 16;
    // i32 lanes hold sum a*(b-128). 255*128*4096 fits in i32.
    const K_BLOCK: usize = 4096;
    for i in 0..m {
        let mut j0 = 0;
        while j0 < ncol {
            let mut t0 = 0;
            while t0 < k {
                let t1 = (t0 + K_BLOCK).min(k);
                let mut sum_a = 0i64;
                let mut lane = [0i32; 16];
                let mut vec = _mm512_setzero_si512();
                let mut t = t0;
                while t + 4 <= t1 {
                    let a0 = a[i * k + t];
                    let a1 = a[i * k + t + 1];
                    let a2 = a[i * k + t + 2];
                    let a3 = a[i * k + t + 3];
                    sum_a += i64::from(a0) + i64::from(a1) + i64::from(a2) + i64::from(a3);
                    let a_vec = _mm512_set1_epi32(i32::from_le_bytes([a0, a1, a2, a3]));
                    let mut packed = [0u8; 64];
                    for col in 0..16 {
                        for r in 0..4 {
                            let bv = i16::from(b[(t + r) * n + j0 + col]) - 128;
                            packed[col * 4 + r] = bv as u8;
                        }
                    }
                    let b_vec = unsafe { _mm512_loadu_si512(packed.as_ptr().cast()) };
                    vec = _mm512_dpbusd_epi32(vec, a_vec, b_vec);
                    t += 4;
                }
                unsafe { _mm512_storeu_si512(lane.as_mut_ptr().cast(), vec) };
                for col in 0..16 {
                    let mut dot = i64::from(lane[col]) + 128 * sum_a;
                    let mut tt = t;
                    while tt < t1 {
                        dot += i64::from(a[i * k + tt]) * i64::from(b[tt * n + j0 + col]);
                        tt += 1;
                    }
                    acc[i * n + j0 + col] += dot as u64;
                }
                t0 = t1;
            }
            j0 += 16;
        }
        for j in ncol..n {
            let mut dot = 0u64;
            for t in 0..k {
                dot += u64::from(a[i * k + t]) * u64::from(b[t * n + j]);
            }
            acc[i * n + j] = dot;
        }
    }
    acc.into_iter().map(|v| (v % p) as u32).collect()
}

fn reconstruct_centered(
    center: &[I256],
    residues: &[Vec<u64>],
    s: usize,
    big_p: u128,
) -> Result<Vec<i128>, CenteredCrtError> {
    let mn = center.len();
    if s == 0 {
        let mut out = Vec::with_capacity(mn);
        for c in center {
            out.push(i256_to_i128(*c).ok_or(CenteredCrtError::RadiusExceedsBasis)?);
        }
        return Ok(out);
    }
    let mut weights = Vec::with_capacity(s);
    for &m in &CENTERED_MODULI[..s] {
        let mu = u128::from(m);
        let mp = big_p / mu;
        let inv = mod_inv_u128(mp % mu, mu);
        weights.push((mp, inv, mu));
    }

    let half_p = big_p / 2;
    let mut out = Vec::with_capacity(mn);
    for (idx, c_val) in center.iter().copied().enumerate() {
        let mut z_mod_p: u128 = 0;
        for (r, &(mp, inv, mu)) in weights.iter().enumerate() {
            let coeff = (u128::from(residues[r][idx]) * inv) % mu;
            let term = (coeff * mp) % big_p;
            z_mod_p = add_mod_u128(z_mod_p, term, big_p);
        }
        let c_mod_p = i256_rem_euclid(c_val, big_p);
        let diff = if z_mod_p >= c_mod_p {
            z_mod_p - c_mod_p
        } else {
            big_p - (c_mod_p - z_mod_p)
        };
        let signed_delta: i128 = if diff <= half_p {
            diff as i128
        } else {
            -((big_p - diff) as i128)
        };
        let wide = i256_add(c_val, i256_from_i128(signed_delta));
        out.push(i256_to_i128(wide).ok_or(CenteredCrtError::RadiusExceedsBasis)?);
    }
    Ok(out)
}

#[inline]
fn add_mod_u128(a: u128, b: u128, m: u128) -> u128 {
    let rem = m - a;
    if b >= rem { b - rem } else { a + b }
}

/// Exact same-bit integer matrix product `A * B` using centered residue lifting.
///
/// Every [`CenterMode`] produces the **exact same integer output**; only the
/// number of residue passes `moduli_used` changes based on the proved radius `R`.
pub fn centered_crt_gemm_i64(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
    mode: CenterMode,
) -> Result<CenteredCrtGemm, CenteredCrtError> {
    if a.len() != m.checked_mul(k).ok_or(CenteredCrtError::Shape)?
        || b.len() != k.checked_mul(n).ok_or(CenteredCrtError::Shape)?
    {
        return Err(CenteredCrtError::Shape);
    }
    let (center, radius) = compute_center_and_radius(a, b, m, k, n, mode)?;
    let (s, big_p) = select_modulus_count(radius)?;
    let mut residues = Vec::with_capacity(s);
    for &modulus in &CENTERED_MODULI[..s] {
        residues.push(matmul_mod(a, b, m, k, n, modulus));
    }
    let value = reconstruct_centered(&center, &residues, s, big_p)?;
    Ok(CenteredCrtGemm {
        value,
        moduli_used: s,
        radius,
    })
}

/// Report every centering mode's residue-pass count and the cheapest mode.
///
/// Ties keep the cheaper center: zero, then mean (no extra GEMM), then FP32, then FP64.
/// `baseline_moduli` is the zero-center pass count, so callers can read savings such as
/// `15 -> 10`, `15 -> 7`, and `15 -> 2` directly.
pub fn centered_crt_recommended_mode(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<CenteredCrtRecommendation, CenteredCrtError> {
    if a.len() != m.checked_mul(k).ok_or(CenteredCrtError::Shape)?
        || b.len() != k.checked_mul(n).ok_or(CenteredCrtError::Shape)?
    {
        return Err(CenteredCrtError::Shape);
    }
    let mut costs = [CenteredCrtModeCost {
        mode: CenterMode::Zero,
        moduli_used: 0,
        radius: 0,
    }; 6];
    for (slot, &mode) in CENTER_MODES.iter().enumerate() {
        let radius = match compute_center_and_radius(a, b, m, k, n, mode) {
            Ok((_center, radius)) => radius,
            Err(CenteredCrtError::RadiusExceedsBasis) => {
                costs[slot] = CenteredCrtModeCost {
                    mode,
                    moduli_used: usize::MAX,
                    radius: u128::MAX,
                };
                continue;
            }
            Err(err) => return Err(err),
        };
        let used = match select_modulus_count(radius) {
            Ok((used, _)) => used,
            Err(CenteredCrtError::RadiusExceedsBasis) => {
                costs[slot] = CenteredCrtModeCost {
                    mode,
                    moduli_used: usize::MAX,
                    radius,
                };
                continue;
            }
            Err(err) => return Err(err),
        };
        costs[slot] = CenteredCrtModeCost {
            mode,
            moduli_used: used,
            radius,
        };
    }
    let mut best: Option<usize> = None;
    for i in 0..costs.len() {
        if costs[i].moduli_used == usize::MAX {
            continue;
        }
        let replace = match best {
            None => true,
            Some(b) => {
                costs[i].moduli_used < costs[b].moduli_used
                    || (costs[i].moduli_used == costs[b].moduli_used
                        && mode_cost_rank(costs[i].mode) < mode_cost_rank(costs[b].mode))
            }
        };
        if replace {
            best = Some(i);
        }
    }
    let best = best.ok_or(CenteredCrtError::RadiusExceedsBasis)?;
    // usize::MAX means CenterMode::Zero does not fit in CENTERED_MODULI.
    let baseline = costs
        .iter()
        .find(|c| c.mode == CenterMode::Zero)
        .map(|c| c.moduli_used)
        .unwrap_or(costs[best].moduli_used);
    Ok(CenteredCrtRecommendation {
        mode: costs[best].mode,
        moduli_used: costs[best].moduli_used,
        baseline_moduli: baseline,
        costs,
    })
}

/// Build a rank-local split-K partial tile state (exact center, conservative
/// radius, and modular residues across [`CENTERED_MODULI`]).
pub fn centered_crt_split_k_partial(
    a_tile: &[i64],
    b_tile: &[i64],
    m: usize,
    k_tile: usize,
    n: usize,
    mode: CenterMode,
) -> Result<SplitKPartial, CenteredCrtError> {
    if a_tile.len() != m.checked_mul(k_tile).ok_or(CenteredCrtError::Shape)?
        || b_tile.len() != k_tile.checked_mul(n).ok_or(CenteredCrtError::Shape)?
    {
        return Err(CenteredCrtError::Shape);
    }
    let (center_wide, radius) = compute_center_and_radius(a_tile, b_tile, m, k_tile, n, mode)?;
    // One partial whose center does not fit in i128 fails closed. The direct
    // GEMM keeps that center in I256 and can still return the product.
    let mut center = Vec::with_capacity(center_wide.len());
    for entry in center_wide {
        center.push(i256_to_i128(entry).ok_or(CenteredCrtError::RadiusExceedsBasis)?);
    }
    let mut residues = Vec::with_capacity(CENTERED_MODULI.len());
    for &modulus in &CENTERED_MODULI {
        residues.push(matmul_mod(a_tile, b_tile, m, k_tile, n, modulus));
    }
    Ok(SplitKPartial {
        m,
        n,
        center,
        radius,
        residues,
    })
}

/// Reduce an arbitrary partition/order of split-K partial tiles and perform a
/// single exact CRT reconstruction.
pub fn merge_split_k_partials(
    partials: &[SplitKPartial],
) -> Result<CenteredCrtGemm, CenteredCrtError> {
    let first = partials
        .first()
        .ok_or(CenteredCrtError::IncompatibleSplitK)?;
    let (m, n) = (first.m, first.n);
    let mn = m * n;
    let mut center = vec![I256 { lo: 0, hi: 0 }; mn];
    let mut total_radius: u128 = 0;
    for p in partials {
        if p.m != m
            || p.n != n
            || p.center.len() != mn
            || p.residues.len() != CENTERED_MODULI.len()
            || p.residues.iter().any(|row| row.len() != mn)
        {
            return Err(CenteredCrtError::IncompatibleSplitK);
        }
        for (c, &pc) in center.iter_mut().zip(&p.center) {
            *c = i256_add(*c, i256_from_i128(pc));
        }
        total_radius = total_radius
            .checked_add(p.radius)
            .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
    }
    let (s, big_p) = select_modulus_count(total_radius)?;
    let mut sum_residues = Vec::with_capacity(s);
    for (r, &modulus) in CENTERED_MODULI[..s].iter().enumerate() {
        let mut acc = vec![0u64; mn];
        for p in partials {
            for (a, &pr) in acc.iter_mut().zip(&p.residues[r]) {
                *a = (*a + pr) % modulus;
            }
        }
        sum_residues.push(acc);
    }
    let value = reconstruct_centered(&center, &sum_residues, s, big_p)?;
    Ok(CenteredCrtGemm {
        value,
        moduli_used: s,
        radius: total_radius,
    })
}

/// Selected execution backend for exact single-rounding binary64 GEMM.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactGemmBackend {
    /// Support-aware sparse exact outer-product engine.
    SparseBoundedLimbs,
    /// Deferred-carry radix-`2^64` dense bounded-limb engine.
    DenseBoundedLimbs,
    /// Dyadic-to-odd-ring output-lattice modular plan (requires `moduli_needed` odd channels).
    OutputLatticeCrt,
}

/// How [`plan_output_lattice_with`] forms the integer magnitude bound `B`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputLatticeScaling {
    /// One tile exponent and `B = sum_t X_t Y_t 2^{-E}`.
    Tile,
    /// Inner-balanced row/column Cauchy--Schwarz cap (`fast_inner_balanced_cs`).
    RowColBalanced,
}

/// Exact output-lattice plan for finite binary64 `A (m x k) * B (k x n)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutputLatticePlan {
    /// Contraction-aligned output exponent `E = min_t (L_A(t) + L_B(t))` for [`OutputLatticeScaling::Tile`].
    pub lattice_exp: i32,
    /// Bit length of `2B` for the exact nonnegative integer bound `B`.
    pub bit_width: u32,
    /// Nonzero contraction pairs `W = sum_t a_t b_t`.
    pub active_products: usize,
    /// Recommended backend from the measured modulus-count crossover.
    pub recommended_backend: ExactGemmBackend,
    pub scaling: OutputLatticeScaling,
    /// Little-endian limbs of the exact bound `B` when [`Self::bound_saturated`] is false.
    pub bound_limbs: [u64; 8],
    /// `B` does not fit in eight radix-`2^64` limbs, so the odd-modulus basis cannot cover it.
    pub bound_saturated: bool,
}

/// Explicit backend for [`exact_gemm_dispatch`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactGemmSelect {
    /// Fastest bit-exact engine: sparse panel, deferred-carry limbs, or
    /// output-lattice CRT when that modulus count is cheaper.
    Auto,
    /// Deferred-carry dense bounded-limb product.
    BoundedLimb,
    /// Packed sparse outer-product product.
    SparsePanel,
    /// Dyadic output-lattice CRT without the mod-256 channel.
    OutputLatticeCrt,
    /// Dyadic output-lattice CRT with the sparse mod-256 channel forced on.
    OutputLatticeLowByte,
}

/// Packed per-channel `uint8` residues for an output-lattice tile.
#[derive(Clone, Debug)]
pub struct OutputLatticePacked {
    pub plan: OutputLatticePlan,
    pub moduli: Vec<u16>,
    /// Channel-major `moduli.len() * m * n` bytes, each entry in `0..p`.
    pub packed: Vec<u8>,
    /// False when `2B` exceeds the modulus basis and the caller must use the limb fallback.
    pub covered: bool,
}

/// Analyze finite binary64 operands with the tile output lattice.
pub fn plan_output_lattice(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<OutputLatticePlan, DenseResidualError> {
    plan_output_lattice_with(a, b, m, k, n, OutputLatticeScaling::Tile)
}

/// Analyze finite binary64 operands `A (m x k)` and `B (k x n)`.
///
/// [`OutputLatticeScaling::Tile`] uses the exact integer
/// `B = sum_t X_t Y_t 2^{-E}`. [`OutputLatticeScaling::RowColBalanced`] uses the
/// inner-balanced row/column Cauchy--Schwarz cap.
pub fn plan_output_lattice_with(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    scaling: OutputLatticeScaling,
) -> Result<OutputLatticePlan, DenseResidualError> {
    if a.len() != m.checked_mul(k).ok_or(DenseResidualError::Shape)?
        || b.len() != k.checked_mul(n).ok_or(DenseResidualError::Shape)?
    {
        return Err(DenseResidualError::Shape);
    }
    if a.iter().any(|x| !x.is_finite()) || b.iter().any(|x| !x.is_finite()) {
        return Err(DenseResidualError::NonFinite);
    }
    match scaling {
        OutputLatticeScaling::Tile => plan_tile_lattice(a, b, m, k, n),
        OutputLatticeScaling::RowColBalanced => plan_balanced_lattice(a, b, m, k, n),
    }
}

#[derive(Clone, Copy)]
struct AbsTerm {
    mant: u64,
    exp: i32,
}

/// Exponent of the odd part of a finite bit pattern, matching [`split_abs`].
#[inline(always)]
fn odd_exp_bits(bits: u64) -> i32 {
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased == 0 {
        -1074 + frac.trailing_zeros() as i32
    } else {
        // `biased - 1023 - 52` plus the trailing zeros of the explicit significand.
        biased - 1075 + ((1u64 << 52) | frac).trailing_zeros() as i32
    }
}

#[inline(always)]
fn absorb_col(col: &mut ColScan, x: f64) {
    let bits = x.to_bits();
    let abs_bits = bits & 0x7fff_ffff_ffff_ffff;
    if abs_bits == 0 {
        return;
    }
    col.count += 1;
    let exp = odd_exp_bits(bits);
    if exp < col.min_e {
        col.min_e = exp;
    }
    if abs_bits > col.max_bits {
        col.max_bits = abs_bits;
    }
}

#[derive(Clone, Copy)]
struct ColScan {
    count: usize,
    min_e: i32,
    max_bits: u64,
}

/// `AbsTerm` for a sign-cleared finite bit pattern.
#[inline]
fn abs_term_from_bits(abs_bits: u64) -> AbsTerm {
    let biased = ((abs_bits >> 52) & 0x7ff) as i32;
    let frac = abs_bits & ((1u64 << 52) - 1);
    let (mant, exp) = if biased == 0 {
        (frac, -1074)
    } else {
        ((1u64 << 52) | frac, biased - 1023 - 52)
    };
    let tz = mant.trailing_zeros();
    AbsTerm {
        mant: mant >> tz,
        exp: exp + tz as i32,
    }
}

fn split_abs(x: f64) -> Option<AbsTerm> {
    if x == 0.0 {
        return None;
    }
    let (_, mant, exp) = decode_f64(x);
    if mant == 0 {
        return None;
    }
    let tz = mant.trailing_zeros();
    Some(AbsTerm {
        mant: mant >> tz,
        exp: exp + tz as i32,
    })
}

fn mag_greater(a: &AbsTerm, b: &AbsTerm) -> bool {
    let h1 = a.exp + (64 - a.mant.leading_zeros() as i32) - 1;
    let h2 = b.exp + (64 - b.mant.leading_zeros() as i32) - 1;
    if h1 != h2 {
        return h1 > h2;
    }
    let b1 = 64 - a.mant.leading_zeros();
    let b2 = 64 - b.mant.leading_zeros();
    (a.mant << (53 - b1)) > (b.mant << (53 - b2))
}

fn hi_term(t: &AbsTerm) -> i32 {
    t.exp + (64 - t.mant.leading_zeros() as i32) - 1
}

/// Odd channels required to cover `2B`. `None` when the 308-bit odd basis cannot.
///
/// Same product test as [`select_output_lattice_moduli`] with the mod-256
/// channel left off. The low-byte channel is a later gating choice, not a
/// reason to enter the CRT engine.
fn odd_lattice_channel_count(bound: &[u64; 8], saturated: bool, bit_width: u32) -> Option<usize> {
    if saturated || bit_width > 308 {
        return None;
    }
    if bit_width == 0 {
        return Some(0);
    }
    let twice = limbs8_shl1(bound)?;
    let mut prod = [1u64, 0, 0, 0, 0, 0, 0, 0];
    let mut channels = 0usize;
    for &p in &ODD_LATTICE_MODULI {
        if limbs8_cmp(&prod, &twice) == core::cmp::Ordering::Greater {
            return Some(channels);
        }
        prod = limbs8_mul_u64_checked(&prod, u64::from(p))?;
        channels += 1;
    }
    if limbs8_cmp(&prod, &twice) == core::cmp::Ordering::Greater {
        Some(channels)
    } else {
        None
    }
}

/// Thousandths of one i128 dense GEMM.
///
/// On an i7-1365U (no AVX-512 VNNI) dense `96x768x96` output-lattice CRT took
/// 896 ms against 86 ms for deferred-carry `gemm_exact_residual`. That bound
/// is 164 bits (22 odd channels, the 3-limb bucket). One scalar channel is
/// about half of a 3-limb product, so a channel weighs 950 and a 3-limb
/// product weighs 2000. The VNNI kernel repacks `B` on every row, so a
/// channel weighs 320 there.
fn crt_channel_cost_milli() -> u32 {
    if vnni_residue_ready() { 320 } else { 950 }
}

/// Thousandths of one i128 dense GEMM for a deferred-carry product of this width.
///
/// Buckets follow the limb plan in `exact`: an i128, then 3, 4, 5, and 6
/// radix-2^64 digits. One product touches at most three digits, so crossing
/// 254 bits is a small step (2600 to 3400), not a 67-limb scan. Covering a
/// 255-bit bound takes at least 35 odd channels. Scalar channels stay above
/// that 5-limb weight. VNNI on a long K panel quarters the channel weight,
/// which is enough for the 5-limb bucket to lose.
fn deferred_limb_cost_milli(bit_width: u32) -> u32 {
    match bit_width {
        0..=126 => 1_000,
        127..=190 => 2_000,
        191..=254 => 2_600,
        255..=318 => 3_400,
        319..=382 => 4_200,
        _ => 6_000,
    }
}

fn crt_cost_beats_deferred(
    bound: &[u64; 8],
    saturated: bool,
    bit_width: u32,
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(channels) = odd_lattice_channel_count(bound, saturated, bit_width) else {
        return false;
    };
    // One i128 pass covers the dense 96x768x96 tile. CRT setup does not.
    if channels == 0 || bit_width <= 254 {
        return false;
    }
    let mut crt = (channels as u64).saturating_mul(u64::from(crt_channel_cost_milli()));
    let deferred = u64::from(deferred_limb_cost_milli(bit_width));
    // The VNNI kernel repacks B on every row. That cost is hidden once K is
    // long and the tile is large enough to amortize Garner. The 8x4x8 wide
    // unit tile stays on deferred limbs; a 32x256x32 tile does not.
    if vnni_residue_ready() && k >= 256 {
        let dense = (m as u64).saturating_mul(k as u64).saturating_mul(n as u64);
        if dense >= 65_536 {
            crt /= 4;
        }
    }
    crt < deferred
}

/// Sparse when the packed outer product is cheaper than a dense pass.
///
/// The cutoff is the same 55% gate as [`crate::exact::gemm_exact_residual`]'s
/// Auto path. A half-dense `96x768x96` tile is about 25% live and takes the
/// sparse panel; a fully dense tile stays on deferred limbs.
fn prefer_sparse_panel(active_products: usize, m: usize, k: usize, n: usize) -> bool {
    if active_products == 0 || m == 0 || k == 0 || n == 0 {
        return true;
    }
    let dense_work = (m as u128)
        .saturating_mul(k as u128)
        .saturating_mul(n as u128);
    !sparse_live_fraction_exceeds_cutoff(active_products as u128, dense_work)
}

#[allow(clippy::too_many_arguments)]
fn finish_plan(
    scaling: OutputLatticeScaling,
    lattice_exp: i32,
    active_products: usize,
    bound: [u64; 8],
    saturated: bool,
    m: usize,
    k: usize,
    n: usize,
) -> OutputLatticePlan {
    let bit_width = if saturated {
        4096
    } else if limbs8_bit_len(&bound) == 0 {
        0
    } else {
        match limbs8_shl1(&bound) {
            Some(twice) => limbs8_bit_len(&twice),
            None => limbs8_bit_len(&bound).saturating_add(1),
        }
    };
    let recommended_backend = if prefer_sparse_panel(active_products, m, k, n) {
        ExactGemmBackend::SparseBoundedLimbs
    } else if crt_cost_beats_deferred(&bound, saturated, bit_width, m, k, n) {
        ExactGemmBackend::OutputLatticeCrt
    } else {
        ExactGemmBackend::DenseBoundedLimbs
    };
    OutputLatticePlan {
        lattice_exp,
        bit_width,
        active_products,
        recommended_backend,
        scaling,
        bound_limbs: bound,
        bound_saturated: saturated,
    }
}

fn plan_tile_lattice(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<OutputLatticePlan, DenseResidualError> {
    #[derive(Clone, Copy)]
    struct Side {
        min_e: i32,
        max: AbsTerm,
        count: usize,
    }
    let empty = Side {
        min_e: i32::MAX,
        max: AbsTerm { mant: 0, exp: 0 },
        count: 0,
    };
    // Column summaries. The running maximum is the sign-cleared bit pattern:
    // IEEE absolute order is unsigned integer order, so the hot loop is one
    // compare instead of a normalized `mag_greater` on every entry.
    let blank = ColScan {
        count: 0,
        min_e: i32::MAX,
        max_bits: 0,
    };
    let mut acol = vec![blank; k];
    let mut bcol = vec![blank; k];
    for i in 0..m {
        for t in 0..k {
            // `t < k` and both columns were allocated to length `k`.
            unsafe {
                absorb_col(acol.get_unchecked_mut(t), *a.get_unchecked(i * k + t));
            }
        }
    }
    for t in 0..k {
        let row = &b[t * n..(t + 1) * n];
        for &x in row {
            absorb_col(&mut bcol[t], x);
        }
    }
    let mut aside = vec![empty; k];
    let mut bside = vec![empty; k];
    for t in 0..k {
        if acol[t].count > 0 {
            aside[t] = Side {
                min_e: acol[t].min_e,
                max: abs_term_from_bits(acol[t].max_bits),
                count: acol[t].count,
            };
        }
        if bcol[t].count > 0 {
            bside[t] = Side {
                min_e: bcol[t].min_e,
                max: abs_term_from_bits(bcol[t].max_bits),
                count: bcol[t].count,
            };
        }
    }
    let mut active_products = 0usize;
    for t in 0..k {
        if aside[t].count > 0 && bside[t].count > 0 {
            active_products =
                active_products.saturating_add(aside[t].count.saturating_mul(bside[t].count));
        }
    }
    let mut e_min = i32::MAX;
    let mut active_k = 0usize;
    for t in 0..k {
        if aside[t].count > 0 && bside[t].count > 0 {
            active_k += 1;
            e_min = e_min.min(aside[t].min_e + bside[t].min_e);
        }
    }
    if active_k == 0 {
        return Ok(finish_plan(
            OutputLatticeScaling::Tile,
            0,
            0,
            [0; 8],
            false,
            m,
            k,
            n,
        ));
    }
    let mut bound = [0u64; 8];
    let mut saturated = false;
    for t in 0..k {
        if aside[t].count == 0 || bside[t].count == 0 {
            continue;
        }
        let shift = i64::from(aside[t].max.exp) + i64::from(bside[t].max.exp) - i64::from(e_min);
        if shift < 0 || shift > i64::from(u32::MAX) {
            saturated = true;
            break;
        }
        let prod = u128::from(aside[t].max.mant) * u128::from(bside[t].max.mant);
        if !limbs8_add_u128_shl(&mut bound, prod, shift as u32) {
            saturated = true;
            break;
        }
    }
    Ok(finish_plan(
        OutputLatticeScaling::Tile,
        e_min,
        active_products,
        if saturated { [0; 8] } else { bound },
        saturated,
        m,
        k,
        n,
    ))
}

fn plan_balanced_lattice(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<OutputLatticePlan, DenseResidualError> {
    let tile = plan_tile_lattice(a, b, m, k, n)?;
    if tile.active_products == 0 || tile.bound_saturated {
        return Ok(OutputLatticePlan {
            scaling: OutputLatticeScaling::RowColBalanced,
            ..tile
        });
    }
    let e = tile.lattice_exp;
    let mut d = vec![0i32; k];
    let mut active = vec![false; k];
    for t in 0..k {
        let mut la = i32::MAX;
        let mut lb = i32::MAX;
        let mut mx: Option<AbsTerm> = None;
        let mut my: Option<AbsTerm> = None;
        for i in 0..m {
            if let Some(term) = split_abs(a[i * k + t]) {
                la = la.min(term.exp);
                mx = Some(match mx {
                    Some(cur) if mag_greater(&cur, &term) => cur,
                    _ => term,
                });
            }
        }
        for j in 0..n {
            if let Some(term) = split_abs(b[t * n + j]) {
                lb = lb.min(term.exp);
                my = Some(match my {
                    Some(cur) if mag_greater(&cur, &term) => cur,
                    _ => term,
                });
            }
        }
        if let (Some(mx), Some(my)) = (mx, my) {
            active[t] = true;
            let target = (hi_term(&my) - hi_term(&mx)).div_euclid(2);
            let lo = e.div_euclid(2) - la;
            let hi = lb - (e - e.div_euclid(2));
            d[t] = if lo > hi { 0 } else { target.clamp(lo, hi) };
        }
    }
    let norm = |entries: &[(u64, i32)]| -> Option<u128> {
        if entries.is_empty() {
            return Some(0);
        }
        let el = entries.iter().map(|(_, e)| *e).min()?;
        let mut sum = [0u64; 8];
        for &(mant, exp) in entries {
            let shift = 2 * (exp - el);
            if shift < 0 {
                return None;
            }
            let sq = u128::from(mant) * u128::from(mant);
            if !limbs8_add_u128_shl(&mut sum, sq, shift as u32) {
                return None;
            }
        }
        let wide = sum[4] | sum[5] | sum[6] | sum[7] != 0;
        if wide {
            return None;
        }
        let n256 = U256 {
            lo: u128::from(sum[0]) | (u128::from(sum[1]) << 64),
            hi: u128::from(sum[2]) | (u128::from(sum[3]) << 64),
        };
        isqrt_ceil_u256(n256)
    };
    let mut an = vec![0u128; m];
    let mut el = vec![0i32; m];
    let mut bn = vec![0u128; n];
    let mut er = vec![0i32; n];
    for i in 0..m {
        let mut entries = Vec::new();
        for t in 0..k {
            if active[t]
                && let Some(term) = split_abs(a[i * k + t])
            {
                entries.push((term.mant, term.exp + d[t]));
            }
        }
        an[i] = match norm(&entries) {
            Some(v) => v,
            None => {
                return Ok(finish_plan(
                    OutputLatticeScaling::RowColBalanced,
                    e,
                    tile.active_products,
                    [0; 8],
                    true,
                    m,
                    k,
                    n,
                ));
            }
        };
        el[i] = entries.iter().map(|(_, e)| *e).min().unwrap_or(0);
    }
    for j in 0..n {
        let mut entries = Vec::new();
        for t in 0..k {
            if active[t]
                && let Some(term) = split_abs(b[t * n + j])
            {
                entries.push((term.mant, term.exp - d[t]));
            }
        }
        bn[j] = match norm(&entries) {
            Some(v) => v,
            None => {
                return Ok(finish_plan(
                    OutputLatticeScaling::RowColBalanced,
                    e,
                    tile.active_products,
                    [0; 8],
                    true,
                    m,
                    k,
                    n,
                ));
            }
        };
        er[j] = entries.iter().map(|(_, e)| *e).min().unwrap_or(0);
    }
    let mut lattice_exp = i32::MAX;
    for i in 0..m {
        if an[i] == 0 {
            continue;
        }
        for j in 0..n {
            if bn[j] != 0 {
                lattice_exp = lattice_exp.min(el[i] + er[j]);
            }
        }
    }
    if lattice_exp == i32::MAX {
        lattice_exp = 0;
    }
    let mut bound = [0u64; 8];
    let mut saturated = false;
    'cap: for i in 0..m {
        if an[i] == 0 {
            continue;
        }
        for j in 0..n {
            if bn[j] == 0 {
                continue;
            }
            let shift = i64::from(el[i]) + i64::from(er[j]) - i64::from(lattice_exp);
            if shift < 0 || shift > i64::from(u32::MAX) {
                saturated = true;
                break 'cap;
            }
            let mut term = [0u64; 8];
            if !limbs8_add_u256_shl(&mut term, mul_u128(an[i], bn[j]), shift as u32) {
                saturated = true;
                break 'cap;
            }
            if limbs8_cmp(&term, &bound) == core::cmp::Ordering::Greater {
                bound = term;
            }
        }
    }
    Ok(finish_plan(
        OutputLatticeScaling::RowColBalanced,
        lattice_exp,
        tile.active_products,
        if saturated { [0; 8] } else { bound },
        saturated,
        m,
        k,
        n,
    ))
}

/// Order- and partition-invariant split-K partial residue state for the
/// dyadic-to-odd-ring output-lattice exact binary64 GEMM.
///
/// Each rank computes residues for its inner-dimension slice `t in [t0, t1)`
/// modulo the shared channel list (odd moduli plus optional cost-gated `256`).
/// Merging sums residues modulo each channel in any tree/order and rounds
/// **once** after CRT reconstruction.
#[derive(Clone, Debug)]
pub struct OutputLatticeSplitKPartial {
    pub m: usize,
    pub n: usize,
    /// Shared contraction-aligned output lattice exponent `E = min_t (L_A(t) + L_B(t))`.
    pub lattice_exp: i32,
    /// Proved signed bit width `ceil(log2(2*B + 1))`.
    pub bit_width: u32,
    /// Pairwise-coprime moduli selected for this tile (odd moduli `< 256`, optionally ending in `256`).
    pub moduli: Vec<u16>,
    /// Per-channel packed residues (`moduli.len() x (m * n)`), each entry in `0..p`.
    pub residues: Vec<Vec<u8>>,
}

type Limbs8 = [u64; 8];

fn limbs8_cmp(a: &Limbs8, b: &Limbs8) -> core::cmp::Ordering {
    for i in (0..8).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    core::cmp::Ordering::Equal
}

fn limbs8_shl1(a: &Limbs8) -> Option<Limbs8> {
    let mut out = [0u64; 8];
    let mut carry = 0u64;
    for i in 0..8 {
        out[i] = (a[i] << 1) | carry;
        carry = a[i] >> 63;
    }
    if carry == 0 { Some(out) } else { None }
}

fn limbs8_add_u128_shl(acc: &mut Limbs8, val: u128, shift: u32) -> bool {
    if val == 0 {
        return true;
    }
    let start = (shift / 64) as usize;
    let r = shift % 64;
    let v0 = val as u64;
    let v1 = (val >> 64) as u64;
    let mut parts = [0u64; 3];
    if r == 0 {
        parts[0] = v0;
        parts[1] = v1;
    } else {
        parts[0] = v0 << r;
        parts[1] = (v1 << r) | (v0 >> (64 - r));
        parts[2] = v1 >> (64 - r);
    }
    let mut carry = 0u128;
    for (i, part) in parts.into_iter().chain([0; 5]).enumerate() {
        let add = carry + u128::from(part);
        if add == 0 {
            continue;
        }
        let idx = start + i;
        if idx >= 8 {
            return false;
        }
        let sum = u128::from(acc[idx]) + add;
        acc[idx] = sum as u64;
        carry = sum >> 64;
    }
    carry == 0
}

fn limbs8_add_u256_shl(acc: &mut Limbs8, val: U256, shift: u32) -> bool {
    if val.lo == 0 && val.hi == 0 {
        return true;
    }
    if !limbs8_add_u128_shl(acc, val.lo, shift) {
        return false;
    }
    if val.hi == 0 {
        return true;
    }
    let shift_hi = u64::from(shift) + 128;
    if shift_hi > u64::from(u32::MAX) {
        return false;
    }
    limbs8_add_u128_shl(acc, val.hi, shift_hi as u32)
}

fn limbs8_mul_u64_checked(a: &Limbs8, d: u64) -> Option<Limbs8> {
    let mut out = [0u64; 8];
    let mut carry = 0u128;
    let du = u128::from(d);
    for i in 0..8 {
        let v = u128::from(a[i]) * du + carry;
        out[i] = v as u64;
        carry = v >> 64;
    }
    if carry == 0 { Some(out) } else { None }
}

#[inline]
fn limbs8_bit_len(a: &Limbs8) -> u32 {
    for i in (0..8).rev() {
        if a[i] != 0 {
            return (i as u32) * 64 + (64 - a[i].leading_zeros());
        }
    }
    0
}

#[inline]
fn limbs8_mul_u64(a: &Limbs8, d: u64) -> Limbs8 {
    let mut out = [0u64; 8];
    let mut carry = 0u128;
    let du = u128::from(d);
    for i in 0..8 {
        let v = u128::from(a[i]) * du + carry;
        out[i] = v as u64;
        carry = v >> 64;
    }
    out
}

#[inline]
fn limbs8_div_u64(a: &Limbs8, d: u64) -> (Limbs8, u64) {
    let mut q = [0u64; 8];
    let mut rem = 0u128;
    let du = u128::from(d);
    for i in (0..8).rev() {
        let cur = (rem << 64) | u128::from(a[i]);
        q[i] = (cur / du) as u64;
        rem = cur % du;
    }
    (q, rem as u64)
}

#[inline]
fn limbs8_add_mul_u64(acc: &mut Limbs8, x: &Limbs8, d: u64, nlimbs: usize) {
    let mut carry = 0u128;
    let du = u128::from(d);
    for i in 0..nlimbs {
        let v = u128::from(x[i]) * du + u128::from(acc[i]) + carry;
        acc[i] = v as u64;
        carry = v >> 64;
    }
}

#[inline]
fn limbs8_sub_in_place(a: &mut Limbs8, b: &Limbs8, nlimbs: usize) {
    let mut borrow = 0u128;
    for i in 0..nlimbs {
        let rhs = u128::from(b[i]) + borrow;
        let lhs = u128::from(a[i]);
        if lhs < rhs {
            a[i] = ((lhs + (1u128 << 64)) - rhs) as u64;
            borrow = 1;
        } else {
            a[i] = (lhs - rhs) as u64;
            borrow = 0;
        }
    }
}

fn round_signed_limbs8_to_f64(mut a: Limbs8, e: i32, nlimbs: usize) -> f64 {
    let a = &mut a[..nlimbs];
    let neg = (a[nlimbs - 1] >> 63) != 0;
    if neg {
        let mut cy = 1u64;
        for word in a.iter_mut() {
            let (v, ov) = (!*word).overflowing_add(cy);
            *word = v;
            cy = u64::from(ov);
        }
    }
    round_dyadic_limbs(a, e, neg)
}

#[inline]
fn pow_mod_u32(mut base: u32, mut exp: u32, p: u32) -> u32 {
    let mut acc = 1u32;
    base %= p;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * base) % p;
        }
        base = (base * base) % p;
        exp >>= 1;
    }
    acc
}

#[inline]
fn pow2_signed_mod(exp: i32, p: u32) -> u32 {
    if exp >= 0 {
        pow_mod_u32(2, exp as u32, p)
    } else {
        pow_mod_u32(p.div_ceil(2), exp.unsigned_abs(), p)
    }
}

#[inline]
fn mod_inv_u32(a: u32, p: u32) -> u32 {
    let (mut t, mut nt): (i64, i64) = (0, 1);
    let (mut r, mut nr): (i64, i64) = (i64::from(p), i64::from(a % p));
    while nr != 0 {
        let q = r / nr;
        (t, nt) = (nt, t - q * nt);
        (r, nr) = (nr, r - q * nr);
    }
    t.rem_euclid(i64::from(p)) as u32
}

#[inline]
fn encode_dyadic_odd_mod(x: f64, p: u32) -> u8 {
    if x == 0.0 {
        return 0;
    }
    let (neg, mant, exp) = decode_f64(x);
    let mut u = (mant % u64::from(p)) as u32;
    if neg && u != 0 {
        u = p - u;
    }
    ((u * pow2_signed_mod(exp, p)) % p) as u8
}

fn select_output_lattice_moduli(
    plan: &OutputLatticePlan,
    use_sparse_low_byte: bool,
) -> Option<(Vec<u16>, Limbs8, usize)> {
    if plan.active_products == 0 || (plan.bit_width == 0 && !plan.bound_saturated) {
        return Some((Vec::new(), [1, 0, 0, 0, 0, 0, 0, 0], 1));
    }
    let limit = if use_sparse_low_byte { 316 } else { 308 };
    if plan.bound_saturated || plan.bit_width > limit {
        return None;
    }
    let twice = limbs8_shl1(&plan.bound_limbs)?;
    let mut prod: Limbs8 = [
        if use_sparse_low_byte { 256 } else { 1 },
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let mut chosen = Vec::new();
    if use_sparse_low_byte && limbs8_cmp(&prod, &twice) == core::cmp::Ordering::Greater {
        chosen.push(256);
        let nlimbs = (limbs8_bit_len(&prod) as usize + 1).div_ceil(64).max(1);
        return Some((chosen, prod, nlimbs));
    }
    for &p in &ODD_LATTICE_MODULI {
        if limbs8_cmp(&prod, &twice) == core::cmp::Ordering::Greater {
            break;
        }
        prod = limbs8_mul_u64_checked(&prod, u64::from(p))?;
        chosen.push(p);
    }
    if limbs8_cmp(&prod, &twice) != core::cmp::Ordering::Greater {
        return None;
    }
    if use_sparse_low_byte {
        chosen.push(256);
    }
    let prod_bits = limbs8_bit_len(&prod) as usize;
    let nlimbs = (prod_bits + 1).div_ceil(64);
    if nlimbs == 0 || nlimbs > 8 {
        return None;
    }
    Some((chosen, prod, nlimbs))
}

fn compute_sparse_mod256_slice(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    lattice_exp: i32,
) -> (Vec<u8>, usize) {
    let mut out = vec![0u8; m * n];
    let mut active_cols = 0usize;
    let mut a_col = vec![0u8; m];
    let mut b_row = vec![0u8; n];

    for t in 0..k {
        let mut la = i32::MAX;
        for i in 0..m {
            let v = a[i * k + t];
            if v != 0.0 {
                let (_, mant, exp) = decode_f64(v);
                la = la.min(exp + mant.trailing_zeros() as i32);
            }
        }
        if la == i32::MAX {
            continue;
        }
        let mut lb = i32::MAX;
        for j in 0..n {
            let v = b[t * n + j];
            if v != 0.0 {
                let (_, mant, exp) = decode_f64(v);
                lb = lb.min(exp + mant.trailing_zeros() as i32);
            }
        }
        if lb == i32::MAX || la + lb - lattice_exp >= 8 {
            continue;
        }
        active_cols += 1;
        for i in 0..m {
            let v = a[i * k + t];
            a_col[i] = if v == 0.0 {
                0
            } else {
                let (neg, mant, exp) = decode_f64(v);
                let tz = mant.trailing_zeros();
                let odd_m = mant >> tz;
                let shift = (exp + tz as i32) - la;
                if shift >= 8 {
                    0
                } else {
                    let u = ((odd_m << (shift as u32)) & 0xff) as u8;
                    if neg { u.wrapping_neg() } else { u }
                }
            };
        }
        let b_base = lattice_exp - la;
        for j in 0..n {
            let v = b[t * n + j];
            b_row[j] = if v == 0.0 {
                0
            } else {
                let (neg, mant, exp) = decode_f64(v);
                let tz = mant.trailing_zeros();
                let odd_m = mant >> tz;
                let shift = (exp + tz as i32) - b_base;
                if shift >= 8 {
                    0
                } else {
                    let u = ((odd_m << (shift as u32)) & 0xff) as u8;
                    if neg { u.wrapping_neg() } else { u }
                }
            };
        }
        for i in 0..m {
            let av = a_col[i];
            if av == 0 {
                continue;
            }
            let row_out = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                row_out[j] = row_out[j].wrapping_add(av.wrapping_mul(b_row[j]));
            }
        }
    }
    (out, active_cols)
}

fn compute_odd_channel_residues(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    p: u16,
) -> Vec<u8> {
    let pu = u32::from(p);
    let mut a_m = vec![0u8; m * k];
    let mut b_m = vec![0u8; k * n];
    for (dst, &v) in a_m.iter_mut().zip(a.iter()) {
        *dst = encode_dyadic_odd_mod(v, pu);
    }
    for (dst, &v) in b_m.iter_mut().zip(b.iter()) {
        *dst = encode_dyadic_odd_mod(v, pu);
    }
    residue_gemm_mod_u8(&a_m, &b_m, m, k, n, pu, false)
        .into_iter()
        .map(|v| v as u8)
        .collect()
}

/// The centered range is `(-P/2, P/2]`. For even `P` the fast
/// quotient can land on `-P/2` without the 32-bit window straddling an
/// integer (`k_lo == k_hi`). `-P/2` and `+P/2` are the same residue, and
/// Garner keeps the included endpoint `+P/2`.
fn canonicalize_even_half(a: &mut Limbs8, prod: &Limbs8, nlimbs: usize) {
    if nlimbs == 0 || prod[0] & 1 == 1 || (a[nlimbs - 1] >> 63) == 0 {
        return;
    }
    let mut mag = *a;
    let mut cy = 1u64;
    for word in &mut mag[..nlimbs] {
        let (v, ov) = (!*word).overflowing_add(cy);
        *word = v;
        cy = u64::from(ov);
    }
    for word in &mut mag[nlimbs..] {
        *word = 0;
    }
    let (half, _) = limbs8_div_u64(prod, 2);
    if limbs8_cmp(&mag, &half) == core::cmp::Ordering::Equal {
        limbs8_add_mul_u64(a, prod, 1, nlimbs);
    }
}

fn reconstruct_output_lattice_crt(
    moduli: &[u16],
    residues: &[Vec<u8>],
    m: usize,
    n: usize,
    lattice_exp: i32,
    fallback_ab: Option<(&[f64], &[f64], usize)>,
) -> Result<Vec<f64>, DenseResidualError> {
    let mn = m * n;
    if moduli.is_empty() {
        return Ok(vec![0.0; mn]);
    }
    let mut prod: Limbs8 = [1, 0, 0, 0, 0, 0, 0, 0];
    for &p in moduli {
        prod = limbs8_mul_u64(&prod, u64::from(p));
    }
    let prod_bits = limbs8_bit_len(&prod) as usize;
    let nlimbs = (prod_bits + 1).div_ceil(64);
    if nlimbs > 8 {
        return Err(DenseResidualError::Shape);
    }
    let pcount = moduli.len();
    let mut factors = Vec::with_capacity(pcount);
    let mut mult_tbl = Vec::with_capacity(pcount);
    let mut quot_tbl = Vec::with_capacity(pcount);
    for &p in moduli {
        let pu = u32::from(p);
        let (rest, _) = limbs8_div_u64(&prod, u64::from(p));
        let (_, rest_mod_p) = limbs8_div_u64(&rest, u64::from(p));
        let inv = mod_inv_u32(rest_mod_p as u32, pu);
        let shift_mod = if p == 256 {
            1u32
        } else {
            pow2_signed_mod(-lattice_exp, pu)
        };
        let mut mul_row = vec![0u8; p as usize];
        let mut quo_row = vec![0u64; p as usize];
        for v in 0..pu {
            let w = (v * inv % pu) * shift_mod % pu;
            mul_row[v as usize] = w as u8;
            quo_row[v as usize] = (u64::from(w) << 32) / u64::from(pu);
        }
        factors.push(rest);
        mult_tbl.push(mul_row);
        quot_tbl.push(quo_row);
    }

    let mut out = vec![0.0f64; mn];
    let mut dw = vec![0u64; pcount];
    for (ij, out_ij) in out.iter_mut().enumerate() {
        let mut q = 1u64 << 31;
        for h in 0..pcount {
            let v = usize::from(residues[h][ij]);
            q += quot_tbl[h][v];
            dw[h] = u64::from(mult_tbl[h][v]);
        }
        let k_lo = q >> 32;
        let k_hi = (q + (pcount as u64) - 1) >> 32;
        if k_lo == k_hi {
            let mut a_limbs = [0u64; 8];
            let mut b_limbs = [0u64; 8];
            for h in 0..pcount {
                limbs8_add_mul_u64(&mut a_limbs, &factors[h], dw[h], nlimbs);
            }
            limbs8_add_mul_u64(&mut b_limbs, &prod, k_lo, nlimbs);
            limbs8_sub_in_place(&mut a_limbs, &b_limbs, nlimbs);
            canonicalize_even_half(&mut a_limbs, &prod, nlimbs);
            *out_ij = round_signed_limbs8_to_f64(a_limbs, lattice_exp, nlimbs);
        } else if let Some((a, b, k)) = fallback_ab {
            let i = ij / n;
            let j = ij % n;
            let row = &a[i * k..(i + 1) * k];
            let col: Vec<f64> = (0..k).map(|t| b[t * n + j]).collect();
            *out_ij = exact_dot_f64(row, &col);
        } else {
            // The 32-bit quotient is ambiguous and no source operands are available
            // (split-K merge). P > 2B, so the residues alone determine the unique
            // centered integer in (-P/2, P/2]. Reconstruct it with Garner; do not
            // guess the smaller-magnitude candidate.
            let _ = (k_lo, &dw);
            let mut scaled = vec![0u32; pcount];
            for h in 0..pcount {
                let p = u32::from(moduli[h]);
                let shift = if moduli[h] == 256 {
                    1
                } else {
                    pow2_signed_mod(-lattice_exp, p)
                };
                let v = u32::from(residues[h][ij]) % p;
                scaled[h] = v * shift % p;
            }
            let limbs = garner_centered(moduli, &scaled, nlimbs);
            *out_ij = round_signed_limbs8_to_f64(limbs, lattice_exp, nlimbs);
        }
    }
    Ok(out)
}

/// Execute the dyadic-to-odd-ring output-lattice CRT engine directly on finite
/// binary64 `A (m x k) * B (k x n)`, with optional cost-gated sparse mod-256
/// low byte and guarded 32-bit quotient CRT reconstruction.
///
/// Falls back cleanly to [`gemm_exact_residual`] when the exact output envelope
/// exceeds the 308-bit odd-modulus basis.
pub fn output_lattice_crt_gemm(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    use_sparse_low_byte: bool,
) -> Result<(Vec<f64>, OutputLatticePlan, usize), DenseResidualError> {
    let plan = plan_output_lattice(a, b, m, k, n)?;
    if plan.active_products == 0 {
        return Ok((vec![0.0; m * n], plan, 0));
    }
    let Some((moduli, _prod, _nlimbs)) = select_output_lattice_moduli(&plan, use_sparse_low_byte)
    else {
        let neg_a: Vec<f64> = a.iter().map(|&x| -x).collect();
        let zeros = vec![0.0f64; m * n];
        let mut out = vec![0.0f64; m * n];
        gemm_exact_residual(&neg_a, b, &zeros, m, k, n, &mut out)?;
        return Ok((out, plan, 0));
    };

    let mut residues = Vec::with_capacity(moduli.len());
    for &p in &moduli {
        if p == 256 {
            let (low, _) = compute_sparse_mod256_slice(a, b, m, k, n, plan.lattice_exp);
            residues.push(low);
        } else {
            residues.push(compute_odd_channel_residues(a, b, m, k, n, p));
        }
    }
    let pcount = moduli.len();
    let out = reconstruct_output_lattice_crt(
        &moduli,
        &residues,
        m,
        n,
        plan.lattice_exp,
        Some((a, b, k)),
    )?;
    Ok((out, plan, pcount))
}

/// Build a rank-local split-K partial residue state under a globally planned
/// [`OutputLatticePlan`] (shared `lattice_exp` and `bit_width`), enabling
/// rank- and tree-invariant MPI/distributed reduction before single rounding.
pub fn output_lattice_split_k_partial(
    a_tile: &[f64],
    b_tile: &[f64],
    m: usize,
    k_tile: usize,
    n: usize,
    global_plan: &OutputLatticePlan,
    use_sparse_low_byte: bool,
) -> Result<OutputLatticeSplitKPartial, DenseResidualError> {
    if a_tile.len() != m.checked_mul(k_tile).ok_or(DenseResidualError::Shape)?
        || b_tile.len() != k_tile.checked_mul(n).ok_or(DenseResidualError::Shape)?
    {
        return Err(DenseResidualError::Shape);
    }
    if a_tile.iter().any(|x| !x.is_finite()) || b_tile.iter().any(|x| !x.is_finite()) {
        return Err(DenseResidualError::NonFinite);
    }
    let (moduli, _, _) = select_output_lattice_moduli(global_plan, use_sparse_low_byte)
        .ok_or(DenseResidualError::Shape)?;
    let mut residues = Vec::with_capacity(moduli.len());
    for &p in &moduli {
        if p == 256 {
            let (low, _) =
                compute_sparse_mod256_slice(a_tile, b_tile, m, k_tile, n, global_plan.lattice_exp);
            residues.push(low);
        } else {
            residues.push(compute_odd_channel_residues(
                a_tile, b_tile, m, k_tile, n, p,
            ));
        }
    }
    Ok(OutputLatticeSplitKPartial {
        m,
        n,
        lattice_exp: global_plan.lattice_exp,
        bit_width: global_plan.bit_width,
        moduli,
        residues,
    })
}

/// Merge split-K partial residue states in any partition/order and round once
/// to nearest-even binary64 after CRT reconstruction.
pub fn merge_output_lattice_partials(
    partials: &[OutputLatticeSplitKPartial],
) -> Result<Vec<f64>, DenseResidualError> {
    let first = partials.first().ok_or(DenseResidualError::Shape)?;
    let (m, n) = (first.m, first.n);
    let mn = m * n;
    let pcount = first.moduli.len();
    for p in partials {
        if p.m != m
            || p.n != n
            || p.lattice_exp != first.lattice_exp
            || p.moduli != first.moduli
            || p.residues.len() != pcount
        {
            return Err(DenseResidualError::Shape);
        }
    }
    let mut merged = Vec::with_capacity(pcount);
    for (h, &modulus) in first.moduli.iter().enumerate() {
        let mut acc = vec![0u8; mn];
        if modulus == 256 {
            for p in partials {
                for (dst, &v) in acc.iter_mut().zip(p.residues[h].iter()) {
                    *dst = dst.wrapping_add(v);
                }
            }
        } else {
            let pm = u16::from(modulus as u8);
            for p in partials {
                for (dst, &v) in acc.iter_mut().zip(p.residues[h].iter()) {
                    let s = u16::from(*dst) + u16::from(v);
                    *dst = if s >= pm { (s - pm) as u8 } else { s as u8 };
                }
            }
        }
        merged.push(acc);
    }
    reconstruct_output_lattice_crt(&first.moduli, &merged, m, n, first.lattice_exp, None)
}

fn garner_centered(moduli: &[u16], residues: &[u32], nlimbs: usize) -> Limbs8 {
    let mut x = [0u64; 8];
    if moduli.is_empty() {
        return x;
    }
    let nl = nlimbs.clamp(1, 8);
    x[0] = u64::from(residues[0] % u32::from(moduli[0]));
    let mut prod = [0u64; 8];
    prod[0] = u64::from(moduli[0]);
    for i in 1..moduli.len() {
        let p = u64::from(moduli[i]);
        let (_, prod_mod) = limbs8_div_u64(&prod, p);
        let inv = u64::from(mod_inv_u32((prod_mod % p) as u32, p as u32));
        let (_, x_mod) = limbs8_div_u64(&x, p);
        let ri = u64::from(residues[i] % u32::from(moduli[i]));
        let diff = (ri + p - (x_mod % p)) % p;
        let t = (diff * inv) % p;
        limbs8_add_mul_u64(&mut x, &prod, t, nl);
        prod = limbs8_mul_u64(&prod, p);
    }
    let (half, _) = limbs8_div_u64(&prod, 2);
    if limbs8_cmp(&x, &half) == core::cmp::Ordering::Greater {
        limbs8_sub_in_place(&mut x, &prod, nl);
    }
    x
}

fn sparse_low_byte_active_cols(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    lattice_exp: i32,
) -> usize {
    let mut active = 0usize;
    for t in 0..k {
        let mut la = i32::MAX;
        for i in 0..m {
            if let Some(term) = split_abs(a[i * k + t]) {
                la = la.min(term.exp);
            }
        }
        if la == i32::MAX {
            continue;
        }
        let mut lb = i32::MAX;
        for j in 0..n {
            if let Some(term) = split_abs(b[t * n + j]) {
                lb = lb.min(term.exp);
            }
        }
        if lb != i32::MAX && la + lb - lattice_exp < 8 {
            active += 1;
        }
    }
    active
}

fn prefers_sparse_low_byte(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    plan: &OutputLatticePlan,
) -> bool {
    let Some((without, _, _)) = select_output_lattice_moduli(plan, false) else {
        return select_output_lattice_moduli(plan, true).is_some()
            && sparse_low_byte_active_cols(a, b, m, k, n, plan.lattice_exp) < k;
    };
    let Some((with, _, _)) = select_output_lattice_moduli(plan, true) else {
        return false;
    };
    let odd_with = with.iter().filter(|&&p| p != 256).count();
    let saved = without.len().saturating_sub(odd_with);
    let active = sparse_low_byte_active_cols(a, b, m, k, n, plan.lattice_exp);
    saved > 0 && active < saved.saturating_mul(k.max(1))
}

#[allow(clippy::too_many_arguments)]
fn exact_product_into(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    engine: ExactResidualEngine,
) -> Result<(), DenseResidualError> {
    crate::exact::gemm_exact_product_engine(a, b, m, k, n, out, engine)
}

fn exact_product(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    engine: ExactResidualEngine,
) -> Result<Vec<f64>, DenseResidualError> {
    let mn = m.checked_mul(n).ok_or(DenseResidualError::Shape)?;
    let mut out = vec![0.0f64; mn];
    exact_product_into(a, b, m, k, n, &mut out, engine)?;
    Ok(out)
}

/// Exact `A*B` written directly into `out`, with an explicit backend.
#[allow(clippy::too_many_arguments)]
pub fn exact_gemm_dispatch_into(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    backend: ExactGemmSelect,
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    let mn = m.checked_mul(n).ok_or(DenseResidualError::Shape)?;
    if out.len() != mn {
        return Err(DenseResidualError::Shape);
    }
    match backend {
        ExactGemmSelect::Auto => {
            let plan = plan_output_lattice(a, b, m, k, n)?;
            if plan.active_products == 0 {
                out.fill(0.0);
                return Ok(());
            }
            execute_planned_product_into(a, b, m, k, n, &plan, out)
        }
        ExactGemmSelect::BoundedLimb => {
            exact_product_into(a, b, m, k, n, out, ExactResidualEngine::DeferredDense)
        }
        ExactGemmSelect::SparsePanel => {
            exact_product_into(a, b, m, k, n, out, ExactResidualEngine::SparseOuter)
        }
        ExactGemmSelect::OutputLatticeCrt => {
            let (vals, _, _) = output_lattice_crt_gemm(a, b, m, k, n, false)?;
            out.copy_from_slice(&vals);
            Ok(())
        }
        ExactGemmSelect::OutputLatticeLowByte => {
            let (vals, _, _) = output_lattice_crt_gemm(a, b, m, k, n, true)?;
            out.copy_from_slice(&vals);
            Ok(())
        }
    }
}

/// Exact column-major `A*B` written directly into `out_cm`, with an explicit backend.
#[allow(clippy::too_many_arguments)]
pub fn exact_gemm_dispatch_colmajor_into(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    backend: ExactGemmSelect,
    out_cm: &mut [f64],
) -> Result<(), DenseResidualError> {
    exact_gemm_dispatch_into(b_cm, a_cm, n, k, m, backend, out_cm)
}

/// Exact `A*B` with an explicit backend. Every finite input rounds once, to nearest even.
pub fn exact_gemm_dispatch(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    backend: ExactGemmSelect,
) -> Result<Vec<f64>, DenseResidualError> {
    match backend {
        ExactGemmSelect::Auto => output_lattice_exact_gemm(a, b, m, k, n).map(|(v, _)| v),
        ExactGemmSelect::BoundedLimb => {
            exact_product(a, b, m, k, n, ExactResidualEngine::DeferredDense)
        }
        ExactGemmSelect::SparsePanel => {
            exact_product(a, b, m, k, n, ExactResidualEngine::SparseOuter)
        }
        ExactGemmSelect::OutputLatticeCrt => {
            output_lattice_crt_gemm(a, b, m, k, n, false).map(|(v, _, _)| v)
        }
        ExactGemmSelect::OutputLatticeLowByte => {
            output_lattice_crt_gemm(a, b, m, k, n, true).map(|(v, _, _)| v)
        }
    }
}

/// Exact column-major `A*B` with an explicit backend. Every finite input rounds
/// once, to nearest even.
///
/// Exploits the zero-copy transpose identity `(A * B)^T = B^T * A^T` so
/// column-major inputs (`A: m x k`, `B: k x n`) avoid intermediate copies.
pub fn exact_gemm_dispatch_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    backend: ExactGemmSelect,
) -> Result<Vec<f64>, DenseResidualError> {
    exact_gemm_dispatch(b_cm, a_cm, n, k, m, backend)
}

/// Pack per-channel output residues so a later modular add can merge split-K tiles.
pub fn output_lattice_pack_residues(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    use_sparse_low_byte: bool,
) -> Result<OutputLatticePacked, DenseResidualError> {
    let plan = plan_output_lattice(a, b, m, k, n)?;
    let Some((moduli, _, _)) = select_output_lattice_moduli(&plan, use_sparse_low_byte) else {
        return Ok(OutputLatticePacked {
            plan,
            moduli: Vec::new(),
            packed: Vec::new(),
            covered: false,
        });
    };
    let mut packed = Vec::with_capacity(moduli.len().saturating_mul(m.saturating_mul(n)));
    for &p in &moduli {
        if p == 256 {
            let (low, _) = compute_sparse_mod256_slice(a, b, m, k, n, plan.lattice_exp);
            packed.extend(low);
        } else {
            packed.extend(compute_odd_channel_residues(a, b, m, k, n, p));
        }
    }
    Ok(OutputLatticePacked {
        plan,
        moduli,
        packed,
        covered: true,
    })
}

/// `acc[i] = (acc[i] + rhs[i]) mod modulus` for packed `uint8` residues.
///
/// Modulus `256` is wrapping byte addition. Any other modulus uses one subtraction,
/// which is exact when both inputs already lie in `0..modulus`.
pub fn output_lattice_mod_add_inplace(acc: &mut [u8], rhs: &[u8], modulus: u16) {
    let n = acc.len().min(rhs.len());
    if modulus == 256 {
        for i in 0..n {
            acc[i] = acc[i].wrapping_add(rhs[i]);
        }
        return;
    }
    for i in 0..n {
        let s = u16::from(acc[i]) + u16::from(rhs[i]);
        acc[i] = if s >= modulus {
            (s - modulus) as u8
        } else {
            s as u8
        };
    }
}

/// Round one output tile from channel-major packed residues. No source fallback.
pub fn output_lattice_finalize_from_residues(
    moduli: &[u16],
    packed: &[u8],
    m: usize,
    n: usize,
    lattice_exp: i32,
) -> Result<Vec<f64>, DenseResidualError> {
    let mn = m.checked_mul(n).ok_or(DenseResidualError::Shape)?;
    if moduli.len().saturating_mul(mn) != packed.len() {
        return Err(DenseResidualError::Shape);
    }
    let mut residues = Vec::with_capacity(moduli.len());
    for h in 0..moduli.len() {
        residues.push(packed[h * mn..(h + 1) * mn].to_vec());
    }
    reconstruct_output_lattice_crt(moduli, &residues, m, n, lattice_exp, None)
}

/// Centered integer in `(-P/2, P/2]` from one output's residues, as two's-complement limbs.
///
/// `lattice_exp` scales odd channels by `2^{-E}` before Garner. Limb `nlimbs` is the
/// signed window width used by the CRT epilogue.
pub fn output_lattice_integer_from_residues(
    moduli: &[u16],
    residues: &[u8],
    lattice_exp: i32,
) -> Result<([u64; 8], usize), DenseResidualError> {
    if residues.len() != moduli.len() {
        return Err(DenseResidualError::Shape);
    }
    if moduli.is_empty() {
        return Ok(([0; 8], 1));
    }
    let mut prod = [1u64, 0, 0, 0, 0, 0, 0, 0];
    for &p in moduli {
        prod = limbs8_mul_u64_checked(&prod, u64::from(p)).ok_or(DenseResidualError::Shape)?;
    }
    let nlimbs = (limbs8_bit_len(&prod) as usize + 1)
        .div_ceil(64)
        .clamp(1, 8);
    let mut scaled = vec![0u32; moduli.len()];
    for (h, &p) in moduli.iter().enumerate() {
        let pu = u32::from(p);
        let shift = if p == 256 {
            1
        } else {
            pow2_signed_mod(-lattice_exp, pu)
        };
        let v = u32::from(residues[h]) % pu;
        scaled[h] = v * shift % pu;
    }
    Ok((garner_centered(moduli, &scaled, nlimbs), nlimbs))
}

/// Compute exact single-rounding binary64 `A * B`.
///
/// With `std`, the arm is chosen by the process-wide Bayesian dispatcher and
/// the elapsed time is reported back. Without `std`, the arm is
/// [`OutputLatticePlan::recommended_backend`]. Every arm rounds once, to
/// nearest even, so the bits match [`exact_gemm_dispatch`].
pub fn output_lattice_exact_gemm(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(Vec<f64>, OutputLatticePlan), DenseResidualError> {
    let plan = plan_output_lattice(a, b, m, k, n)?;
    if plan.active_products == 0 {
        return Ok((vec![0.0; m.saturating_mul(n)], plan));
    }
    let out = execute_planned_product(a, b, m, k, n, &plan)?;
    Ok((out, plan))
}

fn execute_planned_product(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    plan: &OutputLatticePlan,
) -> Result<Vec<f64>, DenseResidualError> {
    let mn = m.checked_mul(n).ok_or(DenseResidualError::Shape)?;
    let mut out = vec![0.0f64; mn];
    execute_planned_product_into(a, b, m, k, n, plan, &mut out)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn execute_planned_product_into(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    plan: &OutputLatticePlan,
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    #[cfg(feature = "std")]
    {
        let channels =
            odd_lattice_channel_count(&plan.bound_limbs, plan.bound_saturated, plan.bit_width)
                .unwrap_or(0);
        let crt_eligible = channels > 0;
        let phi = context_features(m, k, n, plan.active_products, plan.bit_width, channels);
        let mut arm = crate::dispatch::global_dispatcher_select(phi, crt_eligible, crt_eligible);
        if matches!(
            arm,
            ExactGemmArm::OutputLatticeCrt | ExactGemmArm::OutputLatticeLowByte
        ) {
            arm = if prefers_sparse_low_byte(a, b, m, k, n, plan) {
                ExactGemmArm::OutputLatticeLowByte
            } else {
                ExactGemmArm::OutputLatticeCrt
            };
        }
        let started = std::time::Instant::now();
        execute_exact_arm_into(a, b, m, k, n, arm, out)?;
        crate::dispatch::global_dispatcher_observe(arm, phi, started.elapsed().as_nanos());
        Ok(())
    }
    #[cfg(not(feature = "std"))]
    {
        let arm = match plan.recommended_backend {
            ExactGemmBackend::SparseBoundedLimbs => ExactGemmArm::SparsePanel,
            ExactGemmBackend::DenseBoundedLimbs => ExactGemmArm::BoundedLimb,
            ExactGemmBackend::OutputLatticeCrt => {
                if prefers_sparse_low_byte(a, b, m, k, n, plan) {
                    ExactGemmArm::OutputLatticeLowByte
                } else {
                    ExactGemmArm::OutputLatticeCrt
                }
            }
        };
        execute_exact_arm_into(a, b, m, k, n, arm, out)
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_exact_arm_into(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    arm: ExactGemmArm,
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    match arm {
        ExactGemmArm::BoundedLimb => {
            exact_product_into(a, b, m, k, n, out, ExactResidualEngine::DeferredDense)
        }
        ExactGemmArm::SparsePanel => {
            exact_product_into(a, b, m, k, n, out, ExactResidualEngine::SparseOuter)
        }
        ExactGemmArm::OutputLatticeCrt => {
            let (vals, _, _) = output_lattice_crt_gemm(a, b, m, k, n, false)?;
            out.copy_from_slice(&vals);
            Ok(())
        }
        ExactGemmArm::OutputLatticeLowByte => {
            let (vals, _, _) = output_lattice_crt_gemm(a, b, m, k, n, true)?;
            out.copy_from_slice(&vals);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::siam::ldexp_f64;

    fn i128_oracle(a: &[i64], b: &[i64], m: usize, k: usize, n: usize) -> Vec<i128> {
        let mut out = vec![0i128; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0i128;
                for t in 0..k {
                    s += i128::from(a[i * k + t]) * i128::from(b[t * n + j]);
                }
                out[i * n + j] = s;
            }
        }
        out
    }

    #[test]
    fn centered_crt_modes_match_exact_oracle_and_reduce_moduli() {
        let (m, k, n) = (7, 256, 5);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_i64 = |lo: i64, hi: i64| -> i64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let span = (hi - lo) as u64;
            lo + (state % span) as i64
        };

        // 1. Biased tile: Mean center saves passes with ZERO extra GEMM!
        let a_biased: Vec<i64> = (0..m * k)
            .map(|_| (1i64 << 42) + next_i64(-1024, 1024))
            .collect();
        let b_biased: Vec<i64> = (0..k * n)
            .map(|_| -(1i64 << 41) + next_i64(-1024, 1024))
            .collect();
        let ref_biased = i128_oracle(&a_biased, &b_biased, m, k, n);

        let r_zero =
            centered_crt_gemm_i64(&a_biased, &b_biased, m, k, n, CenterMode::Zero).unwrap();
        let r_mean =
            centered_crt_gemm_i64(&a_biased, &b_biased, m, k, n, CenterMode::Mean).unwrap();
        let r_fp64 =
            centered_crt_gemm_i64(&a_biased, &b_biased, m, k, n, CenterMode::Fp64).unwrap();
        let r_both =
            centered_crt_gemm_i64(&a_biased, &b_biased, m, k, n, CenterMode::MeanFp64).unwrap();

        assert_eq!(r_zero.value, ref_biased);
        assert_eq!(r_mean.value, ref_biased);
        assert_eq!(r_fp64.value, ref_biased);
        assert_eq!(r_both.value, ref_biased);
        assert!(
            r_mean.moduli_used < r_zero.moduli_used,
            "mean centering should cut moduli on biased tile: mean={} vs zero={}",
            r_mean.moduli_used,
            r_zero.moduli_used
        );
        assert!(r_both.moduli_used <= r_mean.moduli_used);

        // 2. Signed dense tile: FP64 center cuts moduli over Zero center
        let a_signed: Vec<i64> = (0..m * k)
            .map(|_| next_i64(-(1i64 << 45), 1i64 << 45))
            .collect();
        let b_signed: Vec<i64> = (0..k * n)
            .map(|_| next_i64(-(1i64 << 45), 1i64 << 45))
            .collect();
        let ref_signed = i128_oracle(&a_signed, &b_signed, m, k, n);
        let s_zero =
            centered_crt_gemm_i64(&a_signed, &b_signed, m, k, n, CenterMode::Zero).unwrap();
        let s_fp64 =
            centered_crt_gemm_i64(&a_signed, &b_signed, m, k, n, CenterMode::Fp64).unwrap();
        assert_eq!(s_zero.value, ref_signed);
        assert_eq!(s_fp64.value, ref_signed);
        assert!(
            s_fp64.moduli_used < s_zero.moduli_used,
            "FP64 centering should cut moduli on signed tile: fp64={} vs zero={}",
            s_fp64.moduli_used,
            s_zero.moduli_used
        );
    }

    #[test]
    fn split_k_partition_invariance() {
        let (m, k, n) = (5, 96, 4);
        let mut state: u64 = 0xfedc_ba98_7654_3210;
        let mut next = || -> i64 {
            state = state
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            (1i64 << 38) + ((state >> 48) as i64) - 32768
        };
        let a: Vec<i64> = (0..m * k).map(|_| next()).collect();
        let b: Vec<i64> = (0..k * n).map(|_| -next()).collect();
        let ref_val = i128_oracle(&a, &b, m, k, n);

        // Partition k into 3 unequal chunks and merge in both forward and reversed order.
        let splits: &[&[usize]] = &[&[0, 29, 61, 96], &[0, 12, 24, 48, 72, 96]];
        for bounds in splits {
            let mut partials = Vec::new();
            for w in bounds.windows(2) {
                let (lo, hi) = (w[0], w[1]);
                let kt = hi - lo;
                let mut at = Vec::with_capacity(m * kt);
                for i in 0..m {
                    at.extend_from_slice(&a[i * k + lo..i * k + hi]);
                }
                let bt = b[lo * n..hi * n].to_vec();
                partials.push(
                    centered_crt_split_k_partial(&at, &bt, m, kt, n, CenterMode::MeanFp64).unwrap(),
                );
            }
            let fwd = merge_split_k_partials(&partials).unwrap();
            partials.reverse();
            let rev = merge_split_k_partials(&partials).unwrap();
            assert_eq!(fwd.value, ref_val);
            assert_eq!(rev.value, ref_val);
        }
    }

    #[test]
    fn output_lattice_exact_gemm_matches_exact_dot_and_invariance() {
        let (m, k, n) = (6, 12, 5);
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                if (i + t) % 3 == 0 {
                    a[i * k + t] = ((i as f64) - 2.5) * 2.0f64.powi((t as i32) * 3 - 20);
                }
            }
        }
        for t in 0..k {
            for j in 0..n {
                if (t + j) % 2 == 0 {
                    b[t * n + j] = ((j as f64) + 1.25) * 2.0f64.powi(10 - (t as i32) * 2);
                }
            }
        }
        let (out, plan) = output_lattice_exact_gemm(&a, &b, m, k, n).unwrap();
        for i in 0..m {
            for j in 0..n {
                let row = &a[i * k..(i + 1) * k];
                let col: Vec<f64> = (0..k).map(|t| b[t * n + j]).collect();
                assert_eq!(out[i * n + j].to_bits(), exact_dot_f64(row, &col).to_bits());
            }
        }

        // Exact reciprocal power-of-two column/row scaling leaves lattice_exp, bit_width, and outputs invariant!
        let mut a2 = a.clone();
        let mut b2 = b.clone();
        for t in 0..k {
            let d = if t % 2 == 0 { 17 } else { -13 };
            let sa = 2.0f64.powi(d);
            let sb = 2.0f64.powi(-d);
            for i in 0..m {
                a2[i * k + t] *= sa;
            }
            for j in 0..n {
                b2[t * n + j] *= sb;
            }
        }
        let (out2, plan2) = output_lattice_exact_gemm(&a2, &b2, m, k, n).unwrap();
        assert_eq!(plan.lattice_exp, plan2.lattice_exp);
        assert_eq!(plan.bit_width, plan2.bit_width);
        for (x, y) in out.iter().zip(out2.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn odd_lattice_moduli_are_pairwise_coprime_and_odd() {
        fn gcd(mut a: u32, mut b: u32) -> u32 {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        }
        for (i, &p) in ODD_LATTICE_MODULI.iter().enumerate() {
            assert_eq!(p % 2, 1, "modulus {p} must be odd");
            assert_eq!(gcd(u32::from(p), 256), 1);
            for &q in &ODD_LATTICE_MODULI[i + 1..] {
                assert_eq!(gcd(u32::from(p), u32::from(q)), 1, "gcd({p}, {q}) != 1");
            }
        }
    }

    #[test]
    fn output_lattice_crt_and_sparse_low_byte_match_exact_oracle() {
        let (m, k, n) = (8, 24, 6);
        let mut state: u64 = 0x243f_6a88_85a3_08d3;
        let mut next_f64 = |exp_lo: i32, exp_hi: i32| -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sign = if (state >> 63) != 0 { -1.0 } else { 1.0 };
            let frac = 1.0 + (((state >> 11) & ((1u64 << 52) - 1)) as f64) / ((1u64 << 52) as f64);
            let span = (exp_hi - exp_lo + 1) as u64;
            let exp = exp_lo + ((state >> 3) % span) as i32;
            sign * ldexp_f64(frac, exp)
        };
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                // Deliberately create low-exponent column t == 3 so sparse mod-256 activates selectively.
                a[i * k + t] = if t == 3 {
                    next_f64(-18, -12)
                } else {
                    next_f64(-4, 6)
                };
            }
        }
        for t in 0..k {
            for j in 0..n {
                b[t * n + j] = if t == 3 {
                    next_f64(-14, -8)
                } else {
                    next_f64(-4, 6)
                };
            }
        }

        let (out_odd, plan_odd, p_odd) = output_lattice_crt_gemm(&a, &b, m, k, n, false).unwrap();
        let (out_low, plan_low, p_low) = output_lattice_crt_gemm(&a, &b, m, k, n, true).unwrap();
        assert!(p_odd > 0 && p_low > 0);
        assert_eq!(plan_odd.lattice_exp, plan_low.lattice_exp);

        for i in 0..m {
            for j in 0..n {
                let row = &a[i * k..(i + 1) * k];
                let col: Vec<f64> = (0..k).map(|t| b[t * n + j]).collect();
                let want = exact_dot_f64(row, &col).to_bits();
                assert_eq!(out_odd[i * n + j].to_bits(), want);
                assert_eq!(out_low[i * n + j].to_bits(), want);
            }
        }

        // Split-K invariance across 1, 2, 3, and 4 ranks in forward and reversed merge order.
        for ranks in 1..=4usize {
            let mut partials = Vec::new();
            for r in 0..ranks {
                let lo = r * k / ranks;
                let hi = (r + 1) * k / ranks;
                let kt = hi - lo;
                let mut at = Vec::with_capacity(m * kt);
                for i in 0..m {
                    at.extend_from_slice(&a[i * k + lo..i * k + hi]);
                }
                let bt = b[lo * n..hi * n].to_vec();
                partials.push(
                    output_lattice_split_k_partial(&at, &bt, m, kt, n, &plan_low, true).unwrap(),
                );
            }
            let fwd = merge_output_lattice_partials(&partials).unwrap();
            partials.reverse();
            let rev = merge_output_lattice_partials(&partials).unwrap();
            for idx in 0..m * n {
                assert_eq!(fwd[idx].to_bits(), out_odd[idx].to_bits());
                assert_eq!(rev[idx].to_bits(), out_odd[idx].to_bits());
            }
        }

        // Wide-exponent range escape (> 308 bits) falls back cleanly to exact residual.
        let wide_a = [ldexp_f64(1.0, 500), ldexp_f64(1.0, -500)];
        let wide_b = [ldexp_f64(1.0, 500), ldexp_f64(1.0, -500)];
        let (wide_out, wide_plan, wide_p) =
            output_lattice_crt_gemm(&wide_a, &wide_b, 1, 2, 1, false).unwrap();
        assert_eq!(wide_p, 0);
        assert!(wide_plan.bit_width > 308);
        assert_eq!(
            wide_out[0].to_bits(),
            exact_dot_f64(&wide_a, &wide_b).to_bits()
        );
    }

    #[test]
    fn mean_center_survives_full_range_i64_without_wrapping() {
        let a = [i64::MIN, i64::MAX, i64::MAX];
        let b = [1i64, 1, 1];
        let want = i128::from(i64::MIN) + i128::from(i64::MAX) + i128::from(i64::MAX);
        let got = centered_crt_gemm_i64(&a, &b, 1, 3, 1, CenterMode::Mean).unwrap();
        assert_eq!(got.value, vec![want]);
        let fp = centered_crt_gemm_i64(&a, &b, 1, 3, 1, CenterMode::Fp32).unwrap();
        assert_eq!(fp.value, vec![want]);
    }

    #[test]
    fn vnni_residue_gemm_matches_scalar_on_ragged_shapes() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 56) as u8
        };
        for (m, k, n) in [
            (1usize, 1, 1),
            (3, 5, 7),
            (8, 7, 17),
            (15, 64, 31),
            (4, 128, 16),
        ] {
            let a: Vec<u8> = (0..m * k).map(|_| next()).collect();
            let b: Vec<u8> = (0..k * n).map(|_| next()).collect();
            for &modulus in &[251u32, 256, 179, 255] {
                let scalar = residue_gemm_mod_u8(&a, &b, m, k, n, modulus, true);
                let auto = residue_gemm_mod_u8(&a, &b, m, k, n, modulus, false);
                assert_eq!(scalar, auto, "m={m} k={k} n={n} p={modulus}");
            }
        }
    }

    fn synth_tile(m: usize, k: usize, n: usize, density: f64) -> (Vec<f64>, Vec<f64>) {
        let mut state = 0x5a17u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        if density == 0.0 {
            for i in 0..m {
                for t in 0..=i.min(k - 1) {
                    if (i + t) % 3 == 0 {
                        a[i * k + t] =
                            ((next() % 17) as f64 - 8.0) * ldexp_f64(1.0, ((t % 9) as i32) - 4);
                    }
                }
            }
            for t in 0..k {
                for j in t.min(n - 1)..n {
                    if (t + j) % 2 == 0 {
                        b[t * n + j] =
                            ((next() % 13) as f64 - 6.0) * ldexp_f64(1.0, 3 - ((t % 7) as i32));
                    }
                }
            }
            return (a, b);
        }
        for v in a.iter_mut().chain(b.iter_mut()) {
            let bits = next();
            if density < 1.0 && ((bits >> 17) % 1000) as f64 > density * 1000.0 {
                continue;
            }
            let mag = ((bits % 21) as i32) - 10;
            let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
            *v = sign * ldexp_f64(((bits >> 3) % 100) as f64 / 9.0 + 0.5, mag);
        }
        (a, b)
    }

    #[test]
    fn auto_backend_follows_measured_crossover() {
        let (a, b) = synth_tile(96, 768, 96, 1.0);
        let dense = plan_output_lattice(&a, &b, 96, 768, 96).unwrap();
        assert!(
            dense.bit_width <= 254,
            "dense bit_width {}",
            dense.bit_width
        );
        assert_eq!(
            dense.recommended_backend,
            ExactGemmBackend::DenseBoundedLimbs,
            "dense bit_width {} active {}",
            dense.bit_width,
            dense.active_products
        );

        let (a, b) = synth_tile(96, 768, 96, 0.5);
        let half = plan_output_lattice(&a, &b, 96, 768, 96).unwrap();
        // Independent density 0.5 on A and B leaves about a quarter of the
        // products live. That is under the 55% gate, so the packed panel wins
        // (about 4 ms on the 9950X, versus about 20 ms deferred).
        assert_eq!(
            half.recommended_backend,
            ExactGemmBackend::SparseBoundedLimbs,
            "half bit_width {} active {}",
            half.bit_width,
            half.active_products
        );

        let (a, b) = synth_tile(96, 96, 96, 0.0);
        let sparse = plan_output_lattice(&a, &b, 96, 96, 96).unwrap();
        assert_eq!(
            sparse.recommended_backend,
            ExactGemmBackend::SparseBoundedLimbs,
            "sparse bit_width {} active {}",
            sparse.bit_width,
            sparse.active_products
        );

        // Span past the 4-limb bucket (2^130 * 2^130), still inside the 308-bit
        // odd basis. Five deferred limbs cover it; 36 scalar channels do not.
        let (m, k, n) = (8usize, 4, 8);
        let mut a = vec![1.0; m * k];
        let mut b = vec![1.0; k * n];
        a[0] = ldexp_f64(1.0, 130);
        b[0] = ldexp_f64(1.0, 130);
        let wide = plan_output_lattice(&a, &b, m, k, n).unwrap();
        assert!(
            wide.bit_width > 254 && wide.bit_width <= 308,
            "wide bit_width {}",
            wide.bit_width
        );
        assert_eq!(
            wide.recommended_backend,
            ExactGemmBackend::DenseBoundedLimbs
        );

        // Same exponent span, but K is long enough for VNNI to hide the
        // per-row repack. Scalar hosts stay on deferred limbs.
        let (m, k, n) = (32usize, 256, 32);
        let mut a = vec![1.0; m * k];
        let mut b = vec![1.0; k * n];
        a[0] = ldexp_f64(1.0, 140);
        b[0] = ldexp_f64(1.0, 140);
        let wide_k = plan_output_lattice(&a, &b, m, k, n).unwrap();
        assert!(
            wide_k.bit_width > 254 && wide_k.bit_width <= 308,
            "wide-k bit_width {}",
            wide_k.bit_width
        );
        let want = if super::vnni_residue_ready() {
            ExactGemmBackend::OutputLatticeCrt
        } else {
            ExactGemmBackend::DenseBoundedLimbs
        };
        assert_eq!(
            wide_k.recommended_backend,
            want,
            "wide-k bit_width {} vnni {}",
            wide_k.bit_width,
            super::vnni_residue_ready()
        );
        let auto = exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::Auto).unwrap();
        let limbs = exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::BoundedLimb).unwrap();
        for (got, want) in auto.iter().zip(&limbs) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn exact_gemm_selectors_are_bit_identical() {
        let (m, k, n) = (3usize, 5, 4);
        let mut state = 0x00d1u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for (i, v) in a.iter_mut().chain(b.iter_mut()).enumerate() {
            let bits = next();
            if i % 4 == 0 {
                continue;
            }
            let mag = ((bits % 15) as i32) - 7;
            let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
            *v = sign * ldexp_f64(((bits >> 3) % 50) as f64 / 5.0 + 0.25, mag);
        }
        let reference = exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::BoundedLimb).unwrap();
        for select in [
            ExactGemmSelect::Auto,
            ExactGemmSelect::SparsePanel,
            ExactGemmSelect::OutputLatticeCrt,
            ExactGemmSelect::OutputLatticeLowByte,
        ] {
            let got = exact_gemm_dispatch(&a, &b, m, k, n, select).unwrap();
            for (i, (got, want)) in got.iter().zip(&reference).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "{select:?} entry {i}");
            }
        }
    }

    #[test]
    fn exact_gemm_dispatch_colmajor_is_bit_identical_to_rowmajor() {
        let (m, k, n) = (5usize, 7usize, 4usize);
        let mut a_rm = vec![0.0; m * k];
        let mut b_rm = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                a_rm[i * k + t] = ((i * 5 + t * 3 + 1) as f64) * ldexp_f64(1.0, -4);
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_rm[t * n + j] = (((t + j) as f64) - 4.5) * ldexp_f64(1.0, -3);
            }
        }
        let mut a_cm = vec![0.0; m * k];
        let mut b_cm = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                a_cm[t * m + i] = a_rm[i * k + t];
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_cm[j * k + t] = b_rm[t * n + j];
            }
        }
        for select in [
            ExactGemmSelect::Auto,
            ExactGemmSelect::BoundedLimb,
            ExactGemmSelect::OutputLatticeCrt,
            ExactGemmSelect::OutputLatticeLowByte,
            ExactGemmSelect::SparsePanel,
        ] {
            let rm = exact_gemm_dispatch(&a_rm, &b_rm, m, k, n, select).unwrap();
            let cm = exact_gemm_dispatch_colmajor(&a_cm, &b_cm, m, k, n, select).unwrap();
            for i in 0..m {
                for j in 0..n {
                    assert_eq!(
                        cm[j * m + i].to_bits(),
                        rm[i * n + j].to_bits(),
                        "{select:?} colmajor mismatch at ({i},{j})"
                    );
                }
            }
        }
    }
}
