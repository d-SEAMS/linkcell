// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! SOTA Ozaki Scheme II modular matrix multiplication and exact integer Gram
//! kernels (Ozaki, Uchino & Imamura, arXiv:2504.08009, 2025).
//!
//! Includes:
//! - General binary64 Scheme II GEMM ([`ozaki2_gemm`], [`ozaki2_dot`]) using
//!   flat contiguous transposed panels, 4x4 register-tiled `u128` accumulation
//!   with zero inner-loop modular reductions, compile-time 31-bit covering
//!   primes, chunked `TwoSum` compensation (`MAX_CRT_CHUNK = 32_768`), optional
//!   `rayon` parallelism, and outward-rounded entrywise forward-error bounds.
//! - Exact integer and INT8-modulus Ozaki-II Gram kernels for `u16` tables
//!   ([`gram_upper_u64`], [`gram_upper_f64`], [`gram_upper_f32`],
//!   [`gram_upper_f64_simd`] with AVX-512F/AVX2+FMA, [`gram_upper_ozaki_ii`]).

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::eft::{two_sum, unit_roundoff};

/// Accurate reconstructs the binary64 product. Certified additionally attaches
/// an entrywise outward-rounded absolute forward-error bound.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OzakiMode {
    /// Reconstruct the binary64 product only.
    Accurate = 0,
    /// Reconstruct the product and compute entrywise absolute forward-error bounds.
    Certified = 1,
}

/// Output of a general binary64 Ozaki Scheme II matrix product `C = A * B`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OzakiGemm {
    /// Row-major `m x n` reconstructed binary64 product.
    pub value: Vec<f64>,
    /// Row-major `m x n` entrywise absolute error bound (when [`OzakiMode::Certified`]).
    pub abs_bound: Option<Vec<f64>>,
    /// Number of rows `m`.
    pub m: usize,
    /// Number of columns `n`.
    pub n: usize,
    /// Number of covering prime moduli used per chunk.
    pub moduli: usize,
    /// Significand bits retained per scaled entry (`53`).
    pub sigma: u32,
}

/// Binary64 significand width, including the implicit leading bit.
const SIGMA: u32 = 53;

/// Maximum inner dimension per CRT chunk so `2*SIGMA + ceil(log2(chunk)) + 2 <= 123`,
/// guaranteeing that the 4 fixed 31-bit covering primes suffice and their product
/// (`~2^124`) fits cleanly inside signed `i128` (`< 2^127`).
pub const MAX_CRT_CHUNK: usize = 32_768;

/// Six largest primes strictly below `2^21`. Their product `M ~ 8.506e37`
/// (`< 2^126`, so `2*M < 2^127 = i128::MAX`) covers any signed integer dot
/// product up to `MAX_CRT_CHUNK * 2^106`, while every modular product satisfies
/// `a * b < 2^42` so `MAX_CRT_CHUNK * 2^42 = 2^57 << 2^64` - enabling pure
/// 64-bit AVX-512F (`_mm512_mul_epu32`) and AVX2 (`_mm256_mul_epu32`)
/// accumulation with zero `u128` arithmetic and zero inner-loop divisions.
const PRIMES_21: [u64; 6] = [
    2_097_143, 2_097_133, 2_097_131, 2_097_097, 2_097_091, 2_097_083,
];

/// Compile-time CRT tables for every nonempty prefix of [`PRIMES_21`].
///
/// `weights[r] = (M / p_r, inv(M / p_r, p_r))` with unused slots left at `(0, 0)`.
/// Both [`ozaki2_gemm`] and [`ozaki2_dot`] read these instead of allocating.
struct CrtPrefix {
    mod_prod: i128,
    weights: [(i128, u64); 6],
}

const fn mod_inv_i128_const(a: i128, m: i128) -> i128 {
    let mut t = 0i128;
    let mut new_t = 1i128;
    let mut r = m;
    let mut new_r = a.rem_euclid(m);
    while new_r != 0 {
        let q = r / new_r;
        let next_t = t - q * new_t;
        t = new_t;
        new_t = next_t;
        let next_r = r - q * new_r;
        r = new_r;
        new_r = next_r;
    }
    t.rem_euclid(m)
}

const fn crt_prefix(n: usize) -> CrtPrefix {
    let mut prod: i128 = 1;
    let mut i = 0usize;
    while i < n {
        prod *= PRIMES_21[i] as i128;
        i += 1;
    }
    let mut weights = [(0i128, 0u64); 6];
    i = 0;
    while i < n {
        let p = PRIMES_21[i] as i128;
        let mi = prod / p;
        let inv = mod_inv_i128_const(mi.rem_euclid(p), p) as u64;
        weights[i] = (mi, inv);
        i += 1;
    }
    CrtPrefix {
        mod_prod: prod,
        weights,
    }
}

const CRT_PREFIX: [CrtPrefix; 6] = [
    crt_prefix(1),
    crt_prefix(2),
    crt_prefix(3),
    crt_prefix(4),
    crt_prefix(5),
    crt_prefix(6),
];

/// `v mod PRIMES_21[r]` with a constant divisor so `%` lowers to a multiply-shift.
#[inline(always)]
fn mod_prime_u64(v: u64, r: usize) -> u64 {
    match r {
        0 => v % PRIMES_21[0],
        1 => v % PRIMES_21[1],
        2 => v % PRIMES_21[2],
        3 => v % PRIMES_21[3],
        4 => v % PRIMES_21[4],
        _ => v % PRIMES_21[5],
    }
}

/// Division-free CRT lift of `n_primes` residues into a signed representative in
/// `(-M/2, M/2]`. Residues may be unreduced: each is reduced mod `p_r` first,
/// which is a no-op for the already-reduced GEMM residue matrix.
#[inline]
fn crt_signed(rem_acc: &[u64; 6], n_primes: usize) -> i128 {
    debug_assert!((1..=6).contains(&n_primes));
    let table = &CRT_PREFIX[n_primes - 1];
    let mod_prod = table.mod_prod;
    let mut acc: i128 = 0;
    // `r` selects the prime, the residue, and the CRT weight together.
    #[allow(clippy::needless_range_loop)]
    for r in 0..n_primes {
        let rem = mod_prime_u64(rem_acc[r], r);
        let (mi, inv) = table.weights[r];
        let prod_u = rem * inv;
        let coeff = mod_prime_u64(prod_u, r) as i128;
        acc += coeff * mi;
        if acc >= mod_prod {
            acc -= mod_prod;
        }
    }
    let half_prod = mod_prod / 2;
    if acc > half_prod { acc - mod_prod } else { acc }
}

/// Modulus count [`ozaki2_gemm`] reports for an inner dimension `k`, including
/// the non-finite path (the chunk loop still records how many primes it would use).
#[inline]
fn moduli_for_len(k: usize) -> usize {
    let mut total = 0usize;
    let mut chunk_start = 0usize;
    while chunk_start < k {
        let ck = (k - chunk_start).min(MAX_CRT_CHUNK);
        let bits = 2 * SIGMA + log2_ceil(ck.max(1) as u128) + 2;
        total = total.max(cover_primes_21(bits).len());
        chunk_start += ck;
    }
    total
}

#[inline]
fn cover_primes_21(bits: u32) -> &'static [u64] {
    // Each 21-bit prime adds 20.9999 bits of dynamic range.
    if bits <= 20 {
        &PRIMES_21[..1]
    } else if bits <= 41 {
        &PRIMES_21[..2]
    } else if bits <= 62 {
        &PRIMES_21[..3]
    } else if bits <= 83 {
        &PRIMES_21[..4]
    } else if bits <= 104 {
        &PRIMES_21[..5]
    } else {
        &PRIMES_21[..6]
    }
}

/// Nearest integer (ties-to-even) for a finite `binary64` with `|x| <= 2^53`.
///
/// Uses a single hardware rounding instruction (`roundsd`/`frintn`) under `std`
/// instead of libm `round()`, and exact IEEE-754 binade rounding under `no_std`.
/// Both [`ozaki2_dot`] and [`ozaki2_gemm`] call this helper so `1 x k x 1`
/// remains bit-for-bit identical across both entry points.
#[inline(always)]
fn round_to_i64_finite(x: f64) -> i64 {
    #[cfg(feature = "std")]
    {
        x.round_ties_even() as i64
    }
    #[cfg(not(feature = "std"))]
    {
        const TWO52: f64 = 4_503_599_627_370_496.0; // 2^52
        if x.abs() >= TWO52 {
            x as i64
        } else if x >= 0.0 {
            ((x + TWO52) - TWO52) as i64
        } else {
            ((x - TWO52) + TWO52) as i64
        }
    }
}

/// Exact integer inner product for one Ozaki-II chunk (`ck <= MAX_CRT_CHUNK`).
///
/// Since `|ai|, |bi| <= 2^53` and `ck <= 2^15`, the exact sum satisfies
/// `|sum ai * bi| <= 2^121 << 2^127 = i128::MAX < M / 2`. Direct 4-way unrolled
/// `i128` accumulation yields the exact same integer as 6-prime CRT lifting in
/// [`ozaki2_gemm`] for shape `1 x k x 1`, without per-element modular reductions.
#[inline]
fn chunk_dot_i128(xs: &[f64], ys: &[f64], inv_x: f64, inv_y: f64) -> i128 {
    debug_assert_eq!(xs.len(), ys.len());
    debug_assert!(xs.len() <= MAX_CRT_CHUNK);
    let n = xs.len();
    let mut s0: i128 = 0;
    let mut s1: i128 = 0;
    let mut s2: i128 = 0;
    let mut s3: i128 = 0;
    let mut i = 0usize;
    while i + 4 <= n {
        let a0 = round_to_i64_finite(xs[i] * inv_x) as i128;
        let b0 = round_to_i64_finite(ys[i] * inv_y) as i128;
        let a1 = round_to_i64_finite(xs[i + 1] * inv_x) as i128;
        let b1 = round_to_i64_finite(ys[i + 1] * inv_y) as i128;
        let a2 = round_to_i64_finite(xs[i + 2] * inv_x) as i128;
        let b2 = round_to_i64_finite(ys[i + 2] * inv_y) as i128;
        let a3 = round_to_i64_finite(xs[i + 3] * inv_x) as i128;
        let b3 = round_to_i64_finite(ys[i + 3] * inv_y) as i128;
        s0 += a0 * b0;
        s1 += a1 * b1;
        s2 += a2 * b2;
        s3 += a3 * b3;
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        let ai = round_to_i64_finite(xs[i] * inv_x) as i128;
        let bi = round_to_i64_finite(ys[i] * inv_y) as i128;
        sum += ai * bi;
        i += 1;
    }
    sum
}

#[inline]
fn reduce_i64_mod_const<const P: i64>(src: &[i64], dst: &mut [u32]) {
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        let r = v % P;
        *d = (if r < 0 { r + P } else { r }) as u32;
    }
}

#[inline]
fn reduce_i64_slice_mod(src: &[i64], dst: &mut [u32], p: u64) {
    match p {
        2_097_143 => reduce_i64_mod_const::<2_097_143>(src, dst),
        2_097_133 => reduce_i64_mod_const::<2_097_133>(src, dst),
        2_097_131 => reduce_i64_mod_const::<2_097_131>(src, dst),
        2_097_097 => reduce_i64_mod_const::<2_097_097>(src, dst),
        2_097_091 => reduce_i64_mod_const::<2_097_091>(src, dst),
        2_097_083 => reduce_i64_mod_const::<2_097_083>(src, dst),
        _ => {
            let pi = p as i64;
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = v.rem_euclid(pi) as u32;
            }
        }
    }
}

/// Smallest power of two `>= x` for positive finite `x` (returns `1.0` for zero).
///
/// Using exact power-of-two row/column scales eliminates all float division and
/// unscaling rounding errors in Ozaki Scheme II. The biased exponent is floored
/// at [`SIGMA`]: `2^SIGMA / 2^(e-1023)` is finite only for `e >= SIGMA`, where it
/// is at most `2^1023`. With `SIGMA = 53` that floor is `2^-970`. A floor of
/// `2^-997` (biased exponent 26) still overflows, because `2^53 / 2^-997 = 2^1050`.
/// Normals whose natural ceiling already has biased exponent `>= SIGMA`
/// (`x >= 2^-970`) are unchanged, and raising the floor keeps the result `>= x`.
#[inline]
fn pow2_ceil_scale(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 1.0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let mut target_exp = if frac == 0 { exp } else { (exp + 1).min(2046) };
    let min_exp = SIGMA as i32;
    if target_exp < min_exp {
        target_exp = min_exp;
    }
    f64::from_bits((target_exp as u64) << 52)
}

/// SOTA Ozaki Scheme II general binary64 matrix product `C = A * B`, writing
/// directly into caller-provided output slices.
///
/// `a` is row-major `m x k`, `b` is row-major `k x n`, and `out_val` is
/// row-major `m x n`. When `mode` is [`OzakiMode::Certified`] and `out_bound`
/// is `Some(buf)`, writes entrywise outward-rounded absolute error bounds into
/// `buf`. Returns the maximum number of covering prime moduli used per chunk.
#[allow(clippy::too_many_arguments)]
pub fn ozaki2_gemm_into(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
    out_val: &mut [f64],
    mut out_bound: Option<&mut [f64]>,
) -> usize {
    assert_eq!(a.len(), m * k, "ozaki2_gemm_into: a.len() != m * k");
    assert_eq!(b.len(), k * n, "ozaki2_gemm_into: b.len() != k * n");
    assert_eq!(
        out_val.len(),
        m * n,
        "ozaki2_gemm_into: out_val.len() != m * n"
    );
    if let Some(ref ob) = out_bound {
        assert_eq!(
            ob.len(),
            m * n,
            "ozaki2_gemm_into: out_bound.len() != m * n"
        );
    }

    if m == 0 || n == 0 || k == 0 {
        out_val.fill(0.0);
        if matches!(mode, OzakiMode::Certified)
            && let Some(ref mut ob) = out_bound
        {
            ob.fill(0.0);
        }
        return 0;
    }

    let mut row_scale = vec![1.0_f64; m];
    let mut col_max = vec![0.0_f64; n];
    let mut row_nonfinite = vec![false; m];
    let mut col_nonfinite = vec![false; n];
    let mut any_nonfinite = false;

    for i in 0..m {
        let mut s = 0.0_f64;
        let arow = &a[i * k..(i + 1) * k];
        for &v in arow {
            if !v.is_finite() {
                row_nonfinite[i] = true;
                any_nonfinite = true;
            } else {
                s = s.max(v.abs());
            }
        }
        if s > 0.0 {
            row_scale[i] = pow2_ceil_scale(s);
        }
    }
    for t in 0..k {
        let brow = &b[t * n..(t + 1) * n];
        for j in 0..n {
            let v = brow[j];
            if !v.is_finite() {
                col_nonfinite[j] = true;
                any_nonfinite = true;
            } else {
                col_max[j] = col_max[j].max(v.abs());
            }
        }
    }
    let mut col_scale = vec![1.0_f64; n];
    for j in 0..n {
        col_scale[j] = if col_max[j] > 0.0 {
            pow2_ceil_scale(col_max[j])
        } else {
            1.0
        };
    }

    let scale = (1u128 << SIGMA) as f64;
    let num_chunks = k.div_ceil(MAX_CRT_CHUNK);
    let certified = matches!(mode, OzakiMode::Certified);
    let mut comp = if num_chunks > 1 {
        out_val.fill(0.0);
        if certified && let Some(ref mut ob) = out_bound {
            ob.fill(0.0);
        }
        vec![0.0_f64; m * n]
    } else {
        Vec::new()
    };
    let mut total_moduli = 0usize;

    let u = unit_roundoff();
    let per_term = ((2.0 * u).next_up() + (u * u).next_up()).next_up();

    // Pad to a multiple of 16 so the AVX-512 panel (NR=16) and the AVX2
    // panel (NR=8) both see aligned rows. A wider tile from
    // `default_cpu_profile` only increases that multiple. It does not
    // retile the SIMD bodies, and a portable build (NR=8) stays at 16.
    let profile_nr = crate::tuned_profiles::default_cpu_profile().ozaki_nr as usize;
    let align = if profile_nr > 16 { profile_nr } else { 16 };
    debug_assert!(align.is_power_of_two());
    let n_pad = (n + align - 1) & !(align - 1);
    let mut inv_col = vec![0.0_f64; n];
    for j in 0..n {
        if !col_nonfinite[j] {
            inv_col[j] = scale / col_scale[j];
        }
    }

    for chunk_start in (0..k).step_by(MAX_CRT_CHUNK) {
        let chunk_end = (chunk_start + MAX_CRT_CHUNK).min(k);
        let ck = chunk_end - chunk_start;

        // Flat scaled integer buffers:
        // - a_int is m x ck (row-major i64; |entry| <= 2^53 << i64::MAX)
        // - b_int is ck x n_pad (row-major i64, padded to multiple of 16 columns)
        let mut a_int = vec![0i64; m * ck];
        let mut b_int = vec![0i64; ck * n_pad];

        for i in 0..m {
            if row_nonfinite[i] {
                continue;
            }
            let inv_s = scale / row_scale[i];
            let arow = &a[i * k + chunk_start..i * k + chunk_end];
            let dst = &mut a_int[i * ck..(i + 1) * ck];
            for (dt, &v) in arow.iter().enumerate() {
                dst[dt] = round_to_i64_finite(v * inv_s);
            }
        }
        for (dt, t) in (chunk_start..chunk_end).enumerate() {
            let brow = &b[t * n..(t + 1) * n];
            let dst = &mut b_int[dt * n_pad..dt * n_pad + n];
            for j in 0..n {
                dst[j] = if col_nonfinite[j] {
                    0
                } else {
                    round_to_i64_finite(brow[j] * inv_col[j])
                };
            }
        }

        let bits = 2 * SIGMA + log2_ceil(ck.max(1) as u128) + 2;
        let primes = cover_primes_21(bits);
        let n_primes = primes.len();
        total_moduli = total_moduli.max(n_primes);

        // Compute modular residue matrices: residues[r * m * n + i * n + j].
        let mut residues = vec![0u32; n_primes * m * n];
        let mut left_mod = vec![0u32; m * ck];
        let mut right_mod = vec![0u32; ck * n_pad];
        let mut b_pack = vec![0u32; ck * n_pad];

        for (r, &p) in primes.iter().enumerate() {
            reduce_i64_slice_mod(&a_int, &mut left_mod, p);
            reduce_i64_slice_mod(&b_int, &mut right_mod, p);

            let out_block = &mut residues[r * m * n..(r + 1) * m * n];
            matmul_mod_u32_simd(
                &left_mod,
                &right_mod,
                &mut b_pack,
                m,
                ck,
                n,
                n_pad,
                p,
                out_block,
            );
        }

        // Division-free CRT reconstruction (0 <= acc < mod_prod < 2^126, so
        // acc + coeff * mi < 2 * mod_prod < 2^127 = i128::MAX -> single branchless
        // conditional subtraction replaces expensive 128-bit __modti3!).
        let conv = (ck as f64 * per_term).next_up();
        let single_chunk = num_chunks == 1;
        for i in 0..m {
            if row_nonfinite[i] {
                continue;
            }
            let rs_i = row_scale[i];
            for j in 0..n {
                if col_nonfinite[j] {
                    continue;
                }
                let idx = i * n + j;
                let mut rem_acc = [0u64; 6];
                for r in 0..n_primes {
                    rem_acc[r] = residues[r * m * n + idx] as u64;
                }
                let cint = crt_signed(&rem_acc, n_primes);
                let unit = div_pow2_nearest(cint, 2 * SIGMA);
                let prod = (unit * rs_i) * col_scale[j];
                if single_chunk {
                    // `+ 0.0` canonicalizes -0.0 -> +0.0 identically to `two_sum(0.0, prod)`.
                    out_val[idx] = prod + 0.0;
                } else {
                    let (s, e) = two_sum(out_val[idx], prod);
                    out_val[idx] = s;
                    comp[idx] += e;
                }

                if certified && let Some(ref mut bmat) = out_bound {
                    let outer = (rs_i * col_scale[j]).next_up();
                    let abs_conv = (conv * outer).next_up();
                    let round =
                        (((3.0 * u).next_up()) * ((prod.abs() + abs_conv).next_up())).next_up();
                    let chunk_b = (abs_conv + round).next_up();
                    if single_chunk {
                        bmat[idx] = (0.0_f64 + chunk_b).next_up();
                    } else {
                        bmat[idx] = (bmat[idx] + chunk_b).next_up();
                    }
                }
            }
        }
    }

    // Finalize multi-chunk compensation and preserve IEEE-754 non-finite entries.
    if any_nonfinite || num_chunks > 1 {
        for i in 0..m {
            for j in 0..n {
                let idx = i * n + j;
                if row_nonfinite[i] || col_nonfinite[j] {
                    let mut acc = 0.0_f64;
                    for t in 0..k {
                        acc += a[i * k + t] * b[t * n + j];
                    }
                    out_val[idx] = acc;
                    if certified && let Some(ref mut bmat) = out_bound {
                        bmat[idx] = if acc.is_nan() {
                            f64::NAN
                        } else {
                            f64::INFINITY
                        };
                    }
                } else if num_chunks > 1 {
                    let sum = out_val[idx] + comp[idx];
                    out_val[idx] = sum;
                    if certified && let Some(ref mut bmat) = out_bound {
                        let sum_round = ((u * sum.abs()).next_up() * (num_chunks as f64)).next_up();
                        bmat[idx] = (bmat[idx] + sum_round).next_up();
                    }
                }
            }
        }
    }

    total_moduli
}

/// SOTA Ozaki Scheme II general binary64 matrix product `C = A * B` for
/// column-major `A` (`m x k`), `B` (`k x n`), and `out_val` (`m x n`).
///
/// Exploits the zero-copy transpose identity `(A * B)^T = B^T * A^T` so
/// column-major inputs (e.g. Eigen, LAPACK, Fortran) never allocate or copy
/// into row-major temporaries.
#[allow(clippy::too_many_arguments)]
pub fn ozaki2_gemm_into_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
    out_val_cm: &mut [f64],
    out_bound_cm: Option<&mut [f64]>,
) -> usize {
    assert_eq!(
        a_cm.len(),
        m * k,
        "ozaki2_gemm_into_colmajor: a_cm.len() != m * k"
    );
    assert_eq!(
        b_cm.len(),
        k * n,
        "ozaki2_gemm_into_colmajor: b_cm.len() != k * n"
    );
    assert_eq!(
        out_val_cm.len(),
        m * n,
        "ozaki2_gemm_into_colmajor: out_val_cm.len() != m * n"
    );
    if let Some(ref ob) = out_bound_cm {
        assert_eq!(
            ob.len(),
            m * n,
            "ozaki2_gemm_into_colmajor: out_bound_cm.len() != m * n"
        );
    }
    ozaki2_gemm_into(b_cm, a_cm, n, k, m, mode, out_val_cm, out_bound_cm)
}

/// SOTA Ozaki Scheme II general binary64 matrix product `C = A * B` on
/// column-major inputs `a_cm` (`m x k`) and `b_cm` (`k x n`), returning
/// column-major `value` (and optional `abs_bound`) of shape `m x n`.
pub fn ozaki2_gemm_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
) -> OzakiGemm {
    let mut value = vec![0.0_f64; m * n];
    let mut abs_bound = matches!(mode, OzakiMode::Certified).then(|| vec![0.0_f64; m * n]);
    let moduli = ozaki2_gemm_into_colmajor(
        a_cm,
        b_cm,
        m,
        k,
        n,
        mode,
        &mut value,
        abs_bound.as_deref_mut(),
    );
    OzakiGemm {
        value,
        abs_bound,
        m,
        n,
        moduli,
        sigma: SIGMA,
    }
}

/// SOTA Ozaki Scheme II general binary64 matrix product `C = A * B`.
///
/// `a` is row-major `m x k`, `b` is row-major `k x n`.
/// Uses panel-packed contiguous B tiles and 8x16 AVX-512F / 4x8 AVX2 modular
/// accumulation kernels with zero inner-loop divisions/modulos.
pub fn ozaki2_gemm(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
) -> OzakiGemm {
    let mut value = vec![0.0_f64; m * n];
    let mut abs_bound = matches!(mode, OzakiMode::Certified).then(|| vec![0.0_f64; m * n]);
    let moduli = ozaki2_gemm_into(a, b, m, k, n, mode, &mut value, abs_bound.as_deref_mut());
    OzakiGemm {
        value,
        abs_bound,
        m,
        n,
        moduli,
        sigma: SIGMA,
    }
}

/// Const-divisor modular reduction of `u64` accumulators by any of [`PRIMES_21`].
#[inline]
fn reduce_u64_mod_const<const P: u64>(src: &[u64], dst: &mut [u32]) {
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = (v % P) as u32;
    }
}

#[inline]
fn reduce_u64_slice_mod(src: &[u64], dst: &mut [u32], p: u64) {
    match p {
        2_097_143 => reduce_u64_mod_const::<2_097_143>(src, dst),
        2_097_133 => reduce_u64_mod_const::<2_097_133>(src, dst),
        2_097_131 => reduce_u64_mod_const::<2_097_131>(src, dst),
        2_097_097 => reduce_u64_mod_const::<2_097_097>(src, dst),
        2_097_091 => reduce_u64_mod_const::<2_097_091>(src, dst),
        2_097_083 => reduce_u64_mod_const::<2_097_083>(src, dst),
        _ => {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = (v % p) as u32;
            }
        }
    }
}

/// Pack `b` (`ck x n_pad`, row-major) into contiguous `ck x NR` column panels
/// so inner-loop loads walk sequentially through L1d without power-of-two stride
/// set-associativity conflicts.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline]
fn pack_b_panels<const NR: usize>(
    b: &[u32],
    ck: usize,
    n: usize,
    n_pad: usize,
    b_pack: &mut [u32],
) {
    let n_panels = n.div_ceil(NR);
    for p_idx in 0..n_panels {
        let j0 = p_idx * NR;
        let dst_panel = &mut b_pack[p_idx * ck * NR..(p_idx + 1) * ck * NR];
        for t in 0..ck {
            let src_off = t * n_pad + j0;
            let dst_off = t * NR;
            dst_panel[dst_off..dst_off + NR].copy_from_slice(&b[src_off..src_off + NR]);
        }
    }
}

/// SIMD-accelerated modular matrix product `C = (A * B) mod p` for 21-bit primes.
///
/// `a` is row-major `m x ck` (`u32 < p`), `b` is row-major `ck x n_pad` (`u32 < p`,
/// `n_pad` a multiple of 16). Because `ck <= 32_768` and `p < 2^21`, every inner
/// product satisfies `ck * (p-1)^2 < 2^57 << 2^64`, so the entire `k`-loop runs
/// in pure 64-bit SIMD (`_mm512_mul_epu32` / `_mm256_mul_epu32`) with zero
/// inner-loop divisions and zero `u128` arithmetic.
#[allow(clippy::too_many_arguments)]
fn matmul_mod_u32_simd(
    a: &[u32],
    b: &[u32],
    b_pack: &mut [u32],
    m: usize,
    ck: usize,
    n: usize,
    n_pad: usize,
    p: u64,
    out: &mut [u32],
) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            let n_panels = n.div_ceil(16);
            let b_panel = &mut b_pack[..n_panels * ck * 16];
            pack_b_panels::<16>(b, ck, n, n_pad, b_panel);
            let b_ref: &[u32] = b_panel;

            #[cfg(feature = "par")]
            {
                use rayon::prelude::*;
                if m * n * ck >= 65_536 && m >= 16 {
                    out.par_chunks_mut(8 * n)
                        .enumerate()
                        .for_each(|(bi, out_strip)| {
                            let i0 = bi * 8;
                            let rows = (m - i0).min(8);
                            // Safety: runtime check confirmed AVX-512F.
                            unsafe {
                                compute_row_strip_avx512(a, b_ref, i0, rows, ck, n, p, out_strip);
                            }
                        });
                    return;
                }
            }

            let mut i0 = 0usize;
            while i0 < m {
                let rows = (m - i0).min(8);
                // Safety: runtime check confirmed AVX-512F.
                unsafe {
                    compute_row_strip_avx512(
                        a,
                        b_ref,
                        i0,
                        rows,
                        ck,
                        n,
                        p,
                        &mut out[i0 * n..(i0 + rows) * n],
                    );
                }
                i0 += rows;
            }
            return;
        }

        if std::is_x86_feature_detected!("avx2") {
            let n_panels = n.div_ceil(8);
            let b_panel = &mut b_pack[..n_panels * ck * 8];
            pack_b_panels::<8>(b, ck, n, n_pad, b_panel);
            let b_ref: &[u32] = b_panel;

            #[cfg(feature = "par")]
            {
                use rayon::prelude::*;
                if m * n * ck >= 65_536 && m >= 8 {
                    out.par_chunks_mut(4 * n)
                        .enumerate()
                        .for_each(|(bi, out_strip)| {
                            let i0 = bi * 4;
                            let rows = (m - i0).min(4);
                            // Safety: runtime check confirmed AVX2.
                            unsafe {
                                compute_row_strip_avx2(a, b_ref, i0, rows, ck, n, p, out_strip);
                            }
                        });
                    return;
                }
            }

            let mut i0 = 0usize;
            while i0 < m {
                let rows = (m - i0).min(4);
                // Safety: runtime check confirmed AVX2.
                unsafe {
                    compute_row_strip_avx2(
                        a,
                        b_ref,
                        i0,
                        rows,
                        ck,
                        n,
                        p,
                        &mut out[i0 * n..(i0 + rows) * n],
                    );
                }
                i0 += rows;
            }
            return;
        }
    }

    let _ = b_pack;

    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        if m * n * ck >= 65_536 && m >= 8 {
            out.par_chunks_mut(4 * n)
                .enumerate()
                .for_each(|(bi, out_strip)| {
                    let i0 = bi * 4;
                    let rows = (m - i0).min(4);
                    compute_row_strip_u64_scalar(a, b, i0, rows, ck, n, n_pad, p, out_strip);
                });
            return;
        }
    }

    let mut i0 = 0usize;
    while i0 < m {
        let rows = (m - i0).min(4);
        compute_row_strip_u64_scalar(
            a,
            b,
            i0,
            rows,
            ck,
            n,
            n_pad,
            p,
            &mut out[i0 * n..(i0 + rows) * n],
        );
        i0 += rows;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn compute_row_strip_avx512(
    a: &[u32],
    b_pack: &[u32],
    i0: usize,
    rows: usize,
    ck: usize,
    n: usize,
    p: u64,
    out_strip: &mut [u32],
) {
    let mut r = 0usize;
    if rows == 8 {
        compute_row_strip_8x16_avx512(a, b_pack, i0, ck, n, p, out_strip);
        return;
    }
    if rows >= 4 {
        compute_row_strip_4x16_avx512(a, b_pack, i0, ck, n, p, &mut out_strip[..4 * n]);
        r = 4;
    }
    while r < rows {
        compute_row_strip_1x16_avx512(
            a,
            b_pack,
            i0 + r,
            ck,
            n,
            p,
            &mut out_strip[r * n..(r + 1) * n],
        );
        r += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn compute_row_strip_8x16_avx512(
    a: &[u32],
    b_pack: &[u32],
    i0: usize,
    ck: usize,
    n: usize,
    p: u64,
    out_strip: &mut [u32],
) {
    use core::arch::x86_64::*;

    let a0 = a.as_ptr().add(i0 * ck);
    let a1 = a.as_ptr().add((i0 + 1) * ck);
    let a2 = a.as_ptr().add((i0 + 2) * ck);
    let a3 = a.as_ptr().add((i0 + 3) * ck);
    let a4 = a.as_ptr().add((i0 + 4) * ck);
    let a5 = a.as_ptr().add((i0 + 5) * ck);
    let a6 = a.as_ptr().add((i0 + 6) * ck);
    let a7 = a.as_ptr().add((i0 + 7) * ck);
    let bp = b_pack.as_ptr();
    let n_panels = n.div_ceil(16);

    let mut tmp = [[0u64; 16]; 8];
    for p_idx in 0..n_panels {
        let j = p_idx * 16;
        let mut c0_lo = _mm512_setzero_si512();
        let mut c0_hi = _mm512_setzero_si512();
        let mut c1_lo = _mm512_setzero_si512();
        let mut c1_hi = _mm512_setzero_si512();
        let mut c2_lo = _mm512_setzero_si512();
        let mut c2_hi = _mm512_setzero_si512();
        let mut c3_lo = _mm512_setzero_si512();
        let mut c3_hi = _mm512_setzero_si512();
        let mut c4_lo = _mm512_setzero_si512();
        let mut c4_hi = _mm512_setzero_si512();
        let mut c5_lo = _mm512_setzero_si512();
        let mut c5_hi = _mm512_setzero_si512();
        let mut c6_lo = _mm512_setzero_si512();
        let mut c6_hi = _mm512_setzero_si512();
        let mut c7_lo = _mm512_setzero_si512();
        let mut c7_hi = _mm512_setzero_si512();

        let mut b_ptr = bp.add(p_idx * ck * 16);
        for t in 0..ck {
            let vb_lo = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b_ptr as *const _));
            let vb_hi = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b_ptr.add(8) as *const _));
            b_ptr = b_ptr.add(16);

            let va0 = _mm512_set1_epi64(*a0.add(t) as i64);
            let va1 = _mm512_set1_epi64(*a1.add(t) as i64);
            let va2 = _mm512_set1_epi64(*a2.add(t) as i64);
            let va3 = _mm512_set1_epi64(*a3.add(t) as i64);

            c0_lo = _mm512_add_epi64(c0_lo, _mm512_mul_epu32(va0, vb_lo));
            c0_hi = _mm512_add_epi64(c0_hi, _mm512_mul_epu32(va0, vb_hi));
            c1_lo = _mm512_add_epi64(c1_lo, _mm512_mul_epu32(va1, vb_lo));
            c1_hi = _mm512_add_epi64(c1_hi, _mm512_mul_epu32(va1, vb_hi));
            c2_lo = _mm512_add_epi64(c2_lo, _mm512_mul_epu32(va2, vb_lo));
            c2_hi = _mm512_add_epi64(c2_hi, _mm512_mul_epu32(va2, vb_hi));
            c3_lo = _mm512_add_epi64(c3_lo, _mm512_mul_epu32(va3, vb_lo));
            c3_hi = _mm512_add_epi64(c3_hi, _mm512_mul_epu32(va3, vb_hi));

            let va4 = _mm512_set1_epi64(*a4.add(t) as i64);
            let va5 = _mm512_set1_epi64(*a5.add(t) as i64);
            let va6 = _mm512_set1_epi64(*a6.add(t) as i64);
            let va7 = _mm512_set1_epi64(*a7.add(t) as i64);

            c4_lo = _mm512_add_epi64(c4_lo, _mm512_mul_epu32(va4, vb_lo));
            c4_hi = _mm512_add_epi64(c4_hi, _mm512_mul_epu32(va4, vb_hi));
            c5_lo = _mm512_add_epi64(c5_lo, _mm512_mul_epu32(va5, vb_lo));
            c5_hi = _mm512_add_epi64(c5_hi, _mm512_mul_epu32(va5, vb_hi));
            c6_lo = _mm512_add_epi64(c6_lo, _mm512_mul_epu32(va6, vb_lo));
            c6_hi = _mm512_add_epi64(c6_hi, _mm512_mul_epu32(va6, vb_hi));
            c7_lo = _mm512_add_epi64(c7_lo, _mm512_mul_epu32(va7, vb_lo));
            c7_hi = _mm512_add_epi64(c7_hi, _mm512_mul_epu32(va7, vb_hi));
        }

        _mm512_storeu_si512(tmp[0].as_mut_ptr() as *mut _, c0_lo);
        _mm512_storeu_si512(tmp[0].as_mut_ptr().add(8) as *mut _, c0_hi);
        _mm512_storeu_si512(tmp[1].as_mut_ptr() as *mut _, c1_lo);
        _mm512_storeu_si512(tmp[1].as_mut_ptr().add(8) as *mut _, c1_hi);
        _mm512_storeu_si512(tmp[2].as_mut_ptr() as *mut _, c2_lo);
        _mm512_storeu_si512(tmp[2].as_mut_ptr().add(8) as *mut _, c2_hi);
        _mm512_storeu_si512(tmp[3].as_mut_ptr() as *mut _, c3_lo);
        _mm512_storeu_si512(tmp[3].as_mut_ptr().add(8) as *mut _, c3_hi);
        _mm512_storeu_si512(tmp[4].as_mut_ptr() as *mut _, c4_lo);
        _mm512_storeu_si512(tmp[4].as_mut_ptr().add(8) as *mut _, c4_hi);
        _mm512_storeu_si512(tmp[5].as_mut_ptr() as *mut _, c5_lo);
        _mm512_storeu_si512(tmp[5].as_mut_ptr().add(8) as *mut _, c5_hi);
        _mm512_storeu_si512(tmp[6].as_mut_ptr() as *mut _, c6_lo);
        _mm512_storeu_si512(tmp[6].as_mut_ptr().add(8) as *mut _, c6_hi);
        _mm512_storeu_si512(tmp[7].as_mut_ptr() as *mut _, c7_lo);
        _mm512_storeu_si512(tmp[7].as_mut_ptr().add(8) as *mut _, c7_hi);

        let cols = (n - j).min(16);
        for r in 0..8 {
            let dst = &mut out_strip[r * n + j..r * n + j + cols];
            reduce_u64_slice_mod(&tmp[r][..cols], dst, p);
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn compute_row_strip_4x16_avx512(
    a: &[u32],
    b_pack: &[u32],
    i0: usize,
    ck: usize,
    n: usize,
    p: u64,
    out_strip: &mut [u32],
) {
    use core::arch::x86_64::*;

    let a0 = a.as_ptr().add(i0 * ck);
    let a1 = a.as_ptr().add((i0 + 1) * ck);
    let a2 = a.as_ptr().add((i0 + 2) * ck);
    let a3 = a.as_ptr().add((i0 + 3) * ck);
    let bp = b_pack.as_ptr();
    let n_panels = n.div_ceil(16);

    let mut tmp = [[0u64; 16]; 4];
    for p_idx in 0..n_panels {
        let j = p_idx * 16;
        let mut c0_lo = _mm512_setzero_si512();
        let mut c0_hi = _mm512_setzero_si512();
        let mut c1_lo = _mm512_setzero_si512();
        let mut c1_hi = _mm512_setzero_si512();
        let mut c2_lo = _mm512_setzero_si512();
        let mut c2_hi = _mm512_setzero_si512();
        let mut c3_lo = _mm512_setzero_si512();
        let mut c3_hi = _mm512_setzero_si512();

        let mut b_ptr = bp.add(p_idx * ck * 16);
        for t in 0..ck {
            let vb_lo = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b_ptr as *const _));
            let vb_hi = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b_ptr.add(8) as *const _));
            b_ptr = b_ptr.add(16);

            let va0 = _mm512_set1_epi64(*a0.add(t) as i64);
            let va1 = _mm512_set1_epi64(*a1.add(t) as i64);
            let va2 = _mm512_set1_epi64(*a2.add(t) as i64);
            let va3 = _mm512_set1_epi64(*a3.add(t) as i64);

            c0_lo = _mm512_add_epi64(c0_lo, _mm512_mul_epu32(va0, vb_lo));
            c0_hi = _mm512_add_epi64(c0_hi, _mm512_mul_epu32(va0, vb_hi));
            c1_lo = _mm512_add_epi64(c1_lo, _mm512_mul_epu32(va1, vb_lo));
            c1_hi = _mm512_add_epi64(c1_hi, _mm512_mul_epu32(va1, vb_hi));
            c2_lo = _mm512_add_epi64(c2_lo, _mm512_mul_epu32(va2, vb_lo));
            c2_hi = _mm512_add_epi64(c2_hi, _mm512_mul_epu32(va2, vb_hi));
            c3_lo = _mm512_add_epi64(c3_lo, _mm512_mul_epu32(va3, vb_lo));
            c3_hi = _mm512_add_epi64(c3_hi, _mm512_mul_epu32(va3, vb_hi));
        }

        _mm512_storeu_si512(tmp[0].as_mut_ptr() as *mut _, c0_lo);
        _mm512_storeu_si512(tmp[0].as_mut_ptr().add(8) as *mut _, c0_hi);
        _mm512_storeu_si512(tmp[1].as_mut_ptr() as *mut _, c1_lo);
        _mm512_storeu_si512(tmp[1].as_mut_ptr().add(8) as *mut _, c1_hi);
        _mm512_storeu_si512(tmp[2].as_mut_ptr() as *mut _, c2_lo);
        _mm512_storeu_si512(tmp[2].as_mut_ptr().add(8) as *mut _, c2_hi);
        _mm512_storeu_si512(tmp[3].as_mut_ptr() as *mut _, c3_lo);
        _mm512_storeu_si512(tmp[3].as_mut_ptr().add(8) as *mut _, c3_hi);

        let cols = (n - j).min(16);
        for r in 0..4 {
            let dst = &mut out_strip[r * n + j..r * n + j + cols];
            reduce_u64_slice_mod(&tmp[r][..cols], dst, p);
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn compute_row_strip_1x16_avx512(
    a: &[u32],
    b_pack: &[u32],
    i0: usize,
    ck: usize,
    n: usize,
    p: u64,
    out_row: &mut [u32],
) {
    use core::arch::x86_64::*;

    let a0 = a.as_ptr().add(i0 * ck);
    let bp = b_pack.as_ptr();
    let n_panels = n.div_ceil(16);

    let mut tmp = [0u64; 16];
    for p_idx in 0..n_panels {
        let j = p_idx * 16;
        let mut c0_lo = _mm512_setzero_si512();
        let mut c0_hi = _mm512_setzero_si512();

        let mut b_ptr = bp.add(p_idx * ck * 16);
        for t in 0..ck {
            let vb_lo = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b_ptr as *const _));
            let vb_hi = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b_ptr.add(8) as *const _));
            b_ptr = b_ptr.add(16);

            let va0 = _mm512_set1_epi64(*a0.add(t) as i64);
            c0_lo = _mm512_add_epi64(c0_lo, _mm512_mul_epu32(va0, vb_lo));
            c0_hi = _mm512_add_epi64(c0_hi, _mm512_mul_epu32(va0, vb_hi));
        }

        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut _, c0_lo);
        _mm512_storeu_si512(tmp.as_mut_ptr().add(8) as *mut _, c0_hi);

        let cols = (n - j).min(16);
        reduce_u64_slice_mod(&tmp[..cols], &mut out_row[j..j + cols], p);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn compute_row_strip_avx2(
    a: &[u32],
    b_pack: &[u32],
    i0: usize,
    rows: usize,
    ck: usize,
    n: usize,
    p: u64,
    out_strip: &mut [u32],
) {
    if rows == 4 {
        compute_row_strip_4x8_avx2(a, b_pack, i0, ck, n, p, out_strip);
        return;
    }
    for r in 0..rows {
        compute_row_strip_1x8_avx2(
            a,
            b_pack,
            i0 + r,
            ck,
            n,
            p,
            &mut out_strip[r * n..(r + 1) * n],
        );
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn compute_row_strip_4x8_avx2(
    a: &[u32],
    b_pack: &[u32],
    i0: usize,
    ck: usize,
    n: usize,
    p: u64,
    out_strip: &mut [u32],
) {
    use core::arch::x86_64::*;

    let a0 = a.as_ptr().add(i0 * ck);
    let a1 = a.as_ptr().add((i0 + 1) * ck);
    let a2 = a.as_ptr().add((i0 + 2) * ck);
    let a3 = a.as_ptr().add((i0 + 3) * ck);
    let bp = b_pack.as_ptr();
    let n_panels = n.div_ceil(8);

    let mut tmp = [[0u64; 8]; 4];
    for p_idx in 0..n_panels {
        let j = p_idx * 8;
        let mut c0_lo = _mm256_setzero_si256();
        let mut c0_hi = _mm256_setzero_si256();
        let mut c1_lo = _mm256_setzero_si256();
        let mut c1_hi = _mm256_setzero_si256();
        let mut c2_lo = _mm256_setzero_si256();
        let mut c2_hi = _mm256_setzero_si256();
        let mut c3_lo = _mm256_setzero_si256();
        let mut c3_hi = _mm256_setzero_si256();

        let mut b_ptr = bp.add(p_idx * ck * 8);
        for t in 0..ck {
            let vb_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(b_ptr as *const _));
            let vb_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(b_ptr.add(4) as *const _));
            b_ptr = b_ptr.add(8);

            let va0 = _mm256_set1_epi64x(*a0.add(t) as i64);
            let va1 = _mm256_set1_epi64x(*a1.add(t) as i64);
            let va2 = _mm256_set1_epi64x(*a2.add(t) as i64);
            let va3 = _mm256_set1_epi64x(*a3.add(t) as i64);

            c0_lo = _mm256_add_epi64(c0_lo, _mm256_mul_epu32(va0, vb_lo));
            c0_hi = _mm256_add_epi64(c0_hi, _mm256_mul_epu32(va0, vb_hi));
            c1_lo = _mm256_add_epi64(c1_lo, _mm256_mul_epu32(va1, vb_lo));
            c1_hi = _mm256_add_epi64(c1_hi, _mm256_mul_epu32(va1, vb_hi));
            c2_lo = _mm256_add_epi64(c2_lo, _mm256_mul_epu32(va2, vb_lo));
            c2_hi = _mm256_add_epi64(c2_hi, _mm256_mul_epu32(va2, vb_hi));
            c3_lo = _mm256_add_epi64(c3_lo, _mm256_mul_epu32(va3, vb_lo));
            c3_hi = _mm256_add_epi64(c3_hi, _mm256_mul_epu32(va3, vb_hi));
        }

        _mm256_storeu_si256(tmp[0].as_mut_ptr() as *mut _, c0_lo);
        _mm256_storeu_si256(tmp[0].as_mut_ptr().add(4) as *mut _, c0_hi);
        _mm256_storeu_si256(tmp[1].as_mut_ptr() as *mut _, c1_lo);
        _mm256_storeu_si256(tmp[1].as_mut_ptr().add(4) as *mut _, c1_hi);
        _mm256_storeu_si256(tmp[2].as_mut_ptr() as *mut _, c2_lo);
        _mm256_storeu_si256(tmp[2].as_mut_ptr().add(4) as *mut _, c2_hi);
        _mm256_storeu_si256(tmp[3].as_mut_ptr() as *mut _, c3_lo);
        _mm256_storeu_si256(tmp[3].as_mut_ptr().add(4) as *mut _, c3_hi);

        let cols = (n - j).min(8);
        for r in 0..4 {
            let dst = &mut out_strip[r * n + j..r * n + j + cols];
            reduce_u64_slice_mod(&tmp[r][..cols], dst, p);
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn compute_row_strip_1x8_avx2(
    a: &[u32],
    b_pack: &[u32],
    i0: usize,
    ck: usize,
    n: usize,
    p: u64,
    out_row: &mut [u32],
) {
    use core::arch::x86_64::*;

    let a0 = a.as_ptr().add(i0 * ck);
    let bp = b_pack.as_ptr();
    let n_panels = n.div_ceil(8);

    let mut tmp = [0u64; 8];
    for p_idx in 0..n_panels {
        let j = p_idx * 8;
        let mut c0_lo = _mm256_setzero_si256();
        let mut c0_hi = _mm256_setzero_si256();

        let mut b_ptr = bp.add(p_idx * ck * 8);
        for t in 0..ck {
            let vb_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(b_ptr as *const _));
            let vb_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(b_ptr.add(4) as *const _));
            b_ptr = b_ptr.add(8);

            let va0 = _mm256_set1_epi64x(*a0.add(t) as i64);
            c0_lo = _mm256_add_epi64(c0_lo, _mm256_mul_epu32(va0, vb_lo));
            c0_hi = _mm256_add_epi64(c0_hi, _mm256_mul_epu32(va0, vb_hi));
        }

        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut _, c0_lo);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(4) as *mut _, c0_hi);

        let cols = (n - j).min(8);
        reduce_u64_slice_mod(&tmp[..cols], &mut out_row[j..j + cols], p);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_row_strip_u64_scalar(
    a: &[u32],
    b: &[u32],
    i0: usize,
    rows: usize,
    ck: usize,
    n: usize,
    n_pad: usize,
    p: u64,
    out_strip: &mut [u32],
) {
    let mut stack_acc = [0u64; 1024];
    let mut heap_acc = Vec::new();
    let acc: &mut [u64] = if rows * n <= stack_acc.len() {
        &mut stack_acc[..rows * n]
    } else {
        heap_acc.resize(rows * n, 0u64);
        &mut heap_acc[..]
    };
    for r in 0..rows {
        let ar = &a[(i0 + r) * ck..(i0 + r + 1) * ck];
        let a_out = &mut acc[r * n..(r + 1) * n];
        for t in 0..ck {
            let va = ar[t] as u64;
            let brow = &b[t * n_pad..t * n_pad + n];
            for j in 0..n {
                a_out[j] += va * (brow[j] as u64);
            }
        }
        let dst = &mut out_strip[r * n..(r + 1) * n];
        reduce_u64_slice_mod(a_out, dst, p);
    }
}

/// Ozaki Scheme II inner product of two binary64 slices.
///
/// Returns `(value, optional_abs_bound, num_moduli)`.
///
/// No heap allocation. Finite inputs with a positive scale on both sides match
/// [`ozaki2_gemm`] for shape `1 x n x 1` bit for bit, including the certified
/// bound and the modulus count. A non-finite entry uses the same direct
/// binary64 dot and `NAN` / `INFINITY` bound as the GEMM. If either slice is
/// entirely finite and zero, the product is exact: `(0.0, Some(0.0), 0)` in
/// certified mode (a tighter certificate than the GEMM's chunk bound).
pub fn ozaki2_dot(x: &[f64], y: &[f64], mode: OzakiMode) -> (f64, Option<f64>, usize) {
    assert_eq!(x.len(), y.len(), "ozaki2_dot: slice lengths differ");
    let k = x.len();
    if k == 0 {
        return (0.0, matches!(mode, OzakiMode::Certified).then_some(0.0), 0);
    }

    let mut rx = 0.0_f64;
    let mut ry = 0.0_f64;
    let mut nonfinite = false;
    for (&xv, &yv) in x.iter().zip(y) {
        if xv.is_finite() {
            rx = rx.max(xv.abs());
        } else {
            nonfinite = true;
        }
        if yv.is_finite() {
            ry = ry.max(yv.abs());
        } else {
            nonfinite = true;
        }
    }

    if nonfinite {
        let mut acc = 0.0_f64;
        for (&xv, &yv) in x.iter().zip(y) {
            acc += xv * yv;
        }
        let bound = matches!(mode, OzakiMode::Certified).then_some(if acc.is_nan() {
            f64::NAN
        } else {
            f64::INFINITY
        });
        return (acc, bound, moduli_for_len(k));
    }

    if rx == 0.0 || ry == 0.0 {
        return (0.0, matches!(mode, OzakiMode::Certified).then_some(0.0), 0);
    }

    // Both scales are the power-of-two ceiling of the finite maximum.
    // A zero vector already returned above, so each maximum is positive.
    // `ozaki2_gemm` uses the same ceiling on every nonzero column.
    let row_scale = pow2_ceil_scale(rx);
    let col_scale = pow2_ceil_scale(ry);
    let scale = (1u128 << SIGMA) as f64;
    let inv_x = scale / row_scale;
    let inv_y = scale / col_scale;

    let u = unit_roundoff();
    let per_term = ((2.0 * u).next_up() + (u * u).next_up()).next_up();
    let num_chunks = k.div_ceil(MAX_CRT_CHUNK);

    // Fast path: single chunk (`k <= MAX_CRT_CHUNK`, e.g. n = 14 in CHILL+ / Steinhardt).
    // Direct exact `i128` accumulation gives the exact same integer as 6-prime CRT
    // lifting in `ozaki2_gemm(1, k, 1)` without modular reductions or `two_sum`.
    if num_chunks == 1 {
        let bits = 2 * SIGMA + log2_ceil(k.max(1) as u128) + 2;
        let n_primes = cover_primes_21(bits).len();
        let cint = chunk_dot_i128(x, y, inv_x, inv_y);
        let unit = div_pow2_nearest(cint, 2 * SIGMA);
        let prod = (unit * row_scale) * col_scale;
        let value = prod + 0.0;
        let bound = matches!(mode, OzakiMode::Certified).then(|| {
            let conv = (k as f64 * per_term).next_up();
            let outer = (row_scale * col_scale).next_up();
            let abs_conv = (conv * outer).next_up();
            let round = (((3.0 * u).next_up()) * ((prod.abs() + abs_conv).next_up())).next_up();
            let chunk_b = (abs_conv + round).next_up();
            (0.0_f64 + chunk_b).next_up()
        });
        return (value, bound, n_primes);
    }

    let mut value = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut bound = matches!(mode, OzakiMode::Certified).then_some(0.0_f64);
    let mut total_moduli = 0usize;

    let mut chunk_start = 0usize;
    while chunk_start < k {
        let chunk_end = (chunk_start + MAX_CRT_CHUNK).min(k);
        let ck = chunk_end - chunk_start;
        let xs = &x[chunk_start..chunk_end];
        let ys = &y[chunk_start..chunk_end];
        let bits = 2 * SIGMA + log2_ceil(ck.max(1) as u128) + 2;
        let n_primes = cover_primes_21(bits).len();
        total_moduli = total_moduli.max(n_primes);
        let cint = chunk_dot_i128(xs, ys, inv_x, inv_y);
        let unit = div_pow2_nearest(cint, 2 * SIGMA);
        let prod = (unit * row_scale) * col_scale;
        let (s, e) = two_sum(value, prod);
        value = s;
        comp += e;

        if let Some(bmat) = bound.as_mut() {
            let conv = (ck as f64 * per_term).next_up();
            let outer = (row_scale * col_scale).next_up();
            let abs_conv = (conv * outer).next_up();
            let round = (((3.0 * u).next_up()) * ((prod.abs() + abs_conv).next_up())).next_up();
            let chunk_b = (abs_conv + round).next_up();
            *bmat = (*bmat + chunk_b).next_up();
        }
        chunk_start = chunk_end;
    }

    let sum = value + comp;
    value = sum;
    if let Some(bmat) = bound.as_mut() {
        let sum_round = ((u * sum.abs()).next_up() * (num_chunks as f64)).next_up();
        *bmat = (*bmat + sum_round).next_up();
    }

    (value, bound, total_moduli)
}

/// Nearest binary64 value of `n / 2^shift`, ties to even.
fn div_pow2_nearest(n: i128, shift: u32) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let neg = n < 0;
    let value = div_pow2_u128(n.unsigned_abs(), shift);
    if neg { -value } else { value }
}

fn div_pow2_u128(mag: u128, shift: u32) -> f64 {
    if mag == 0 {
        return 0.0;
    }
    let bitlen = 128 - mag.leading_zeros();
    let top = bitlen - 1;
    let mut exp = top as i32 - shift as i32;
    let drop = top as i32 - 52;
    let mut sig = if drop > 0 {
        let main = mag >> (drop as u32);
        let round_bit = ((mag >> (drop as u32 - 1)) & 1) == 1;
        let sticky = drop > 1 && (mag & ((1u128 << (drop as u32 - 1)) - 1)) != 0;
        let mut kept = main & ((1u128 << 53) - 1);
        if round_bit && (sticky || (kept & 1) == 1) {
            kept += 1;
        }
        kept
    } else {
        mag << ((-drop) as u32)
    };
    if sig >= 1u128 << 53 {
        sig >>= 1;
        exp += 1;
    }
    let biased = exp + 1023;
    if biased <= 0 {
        return 0.0;
    }
    if biased >= 2047 {
        return f64::INFINITY;
    }
    let mut bits = (sig as u64) & ((1u64 << 52) - 1);
    bits |= (biased as u64) << 52;
    f64::from_bits(bits)
}

#[inline]
fn log2_ceil(n: u128) -> u32 {
    if n <= 1 {
        return 0;
    }
    u128::BITS - (n - 1).leading_zeros()
}

fn mod_inv_i128(a: i128, m: i128) -> i128 {
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m, a.rem_euclid(m));
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    assert_eq!(r, 1, "mod_inv_i128: modulus not coprime");
    t.rem_euclid(m)
}

// ============================================================================
// Exact Integer & INT8 Ozaki-II Gram Kernels (for u16 data matrices X^T X)
// ============================================================================

/// Pairwise-coprime INT8-range moduli from Ozaki, Uchino & Imamura (arXiv:2504.08009).
pub const OZAKI_II_INT8_MODULI: [u32; 16] = [
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191,
];

/// Largest integer `2^53` such that every non-negative integer `<= 2^53` is exact in `f64`.
pub const F64_EXACT_INTEGER_MAX: u64 = 1_u64 << 53;

/// Error returned when an integer Gram product cannot be formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OzakiError {
    /// Input slice length is not a multiple of the column count.
    Shape,
    /// The product of the INT8 moduli does not cover the maximum possible entry.
    Range,
}

impl core::fmt::Display for OzakiError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => write!(f, "input matrix length is not a multiple of n"),
            Self::Range => write!(
                f,
                "Ozaki-II INT8 moduli cannot cover the integer Gram range"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for OzakiError {}

/// Returns `true` when every `u64` value converts to `f64` with zero rounding.
#[inline]
pub fn u64_values_fit_f64(values: &[u64]) -> bool {
    values.iter().all(|&v| v <= F64_EXACT_INTEGER_MAX)
}

/// Direct exact `u64` upper-triangular Gram `G = X^T X` and column sums for `u16` rows.
pub fn gram_upper_u64(rows: &[u16], cols: usize) -> (Vec<u64>, Vec<u64>) {
    let mut gram = vec![0_u64; cols * cols];
    let mut mean = vec![0_u64; cols];
    if cols == 0 {
        return (gram, mean);
    }
    for row in rows.chunks(cols) {
        for (i, &di) in row.iter().enumerate() {
            let xi = u64::from(di);
            mean[i] += xi;
            let base = i * cols;
            for (j, &dj) in row.iter().enumerate().skip(i) {
                gram[base + j] += xi * u64::from(dj);
            }
        }
    }
    (gram, mean)
}

/// Scalar `f64` upper-triangular rank-1 Gram.
pub fn gram_upper_f64(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    let mut gram = vec![0.0_f64; cols * cols];
    let mut mean = vec![0.0_f64; cols];
    if cols == 0 {
        return (gram, mean);
    }
    for row in rows.chunks(cols) {
        for (i, &di) in row.iter().enumerate() {
            let xi = f64::from(di);
            mean[i] += xi;
            let base = i * cols;
            for (j, &dj) in row.iter().enumerate().skip(i) {
                gram[base + j] += xi * f64::from(dj);
            }
        }
    }
    (gram, mean)
}

/// Scalar `f32` upper-triangular rank-1 Gram (mixed-precision reference).
pub fn gram_upper_f32(rows: &[u16], cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gram = vec![0.0_f32; cols * cols];
    let mut mean = vec![0.0_f32; cols];
    if cols == 0 {
        return (gram, mean);
    }
    for row in rows.chunks(cols) {
        for (i, &di) in row.iter().enumerate() {
            let xi = f32::from(di);
            mean[i] += xi;
            let base = i * cols;
            for (j, &dj) in row.iter().enumerate().skip(i) {
                gram[base + j] += xi * f32::from(dj);
            }
        }
    }
    (gram, mean)
}

/// SIMD-accelerated `f64` upper-triangular Gram (AVX-512F -> AVX2+FMA -> scalar).
pub fn gram_upper_f64_simd(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    if cols == 0 {
        return (Vec::new(), Vec::new());
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return unsafe { gram_upper_f64_avx512(rows, cols) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { gram_upper_f64_avx2(rows, cols) };
        }
    }
    gram_upper_f64(rows, cols)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn gram_upper_f64_avx512(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    use core::arch::x86_64::{_mm512_fmadd_pd, _mm512_loadu_pd, _mm512_set1_pd, _mm512_storeu_pd};
    let mut gram = vec![0.0_f64; cols * cols];
    let mut mean = vec![0.0_f64; cols];
    let mut row_f = vec![0.0_f64; cols];
    for row in rows.chunks(cols) {
        row_f.fill(0.0);
        for (slot, &d) in row_f.iter_mut().zip(row) {
            *slot = f64::from(d);
        }
        for (m, &v) in mean.iter_mut().zip(&row_f) {
            *m += v;
        }
        for i in 0..cols {
            let xi = row_f[i];
            let bcast = _mm512_set1_pd(xi);
            let base = i * cols;
            let mut j = i;
            while j + 8 <= cols {
                unsafe {
                    let acc = _mm512_loadu_pd(gram.as_ptr().add(base + j));
                    let rhs = _mm512_loadu_pd(row_f.as_ptr().add(j));
                    _mm512_storeu_pd(
                        gram.as_mut_ptr().add(base + j),
                        _mm512_fmadd_pd(bcast, rhs, acc),
                    );
                }
                j += 8;
            }
            while j < cols {
                gram[base + j] = xi.mul_add(row_f[j], gram[base + j]);
                j += 1;
            }
        }
    }
    (gram, mean)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn gram_upper_f64_avx2(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    use core::arch::x86_64::{_mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};
    let mut gram = vec![0.0_f64; cols * cols];
    let mut mean = vec![0.0_f64; cols];
    let mut row_f = vec![0.0_f64; cols];
    for row in rows.chunks(cols) {
        row_f.fill(0.0);
        for (slot, &d) in row_f.iter_mut().zip(row) {
            *slot = f64::from(d);
        }
        for (m, &v) in mean.iter_mut().zip(&row_f) {
            *m += v;
        }
        for i in 0..cols {
            let xi = row_f[i];
            let bcast = _mm256_set1_pd(xi);
            let base = i * cols;
            let mut j = i;
            while j + 4 <= cols {
                unsafe {
                    let acc = _mm256_loadu_pd(gram.as_ptr().add(base + j));
                    let rhs = _mm256_loadu_pd(row_f.as_ptr().add(j));
                    _mm256_storeu_pd(
                        gram.as_mut_ptr().add(base + j),
                        _mm256_fmadd_pd(bcast, rhs, acc),
                    );
                }
                j += 4;
            }
            while j < cols {
                gram[base + j] = xi.mul_add(row_f[j], gram[base + j]);
                j += 1;
            }
        }
    }
    (gram, mean)
}

/// Exact Ozaki Scheme II INT8-modulus CRT upper-triangular Gram `G = X^T X`.
pub fn gram_upper_ozaki_ii(rows: &[u16], cols: usize) -> Result<(Vec<u64>, Vec<u64>), OzakiError> {
    if cols == 0 {
        return if rows.is_empty() {
            Ok((Vec::new(), Vec::new()))
        } else {
            Err(OzakiError::Shape)
        };
    }
    if !rows.len().is_multiple_of(cols) {
        return Err(OzakiError::Shape);
    }
    let n_rows = rows.len() / cols;
    let max_val = rows.iter().copied().max().unwrap_or(0) as u128;
    let bound = (n_rows as u128) * max_val * max_val;

    // Select minimal prefix of pairwise-coprime INT8 moduli covering `bound + 1`.
    let mut mod_prod: u128 = 1;
    let mut k_mod = 0usize;
    for &m in &OZAKI_II_INT8_MODULI {
        if let Some(next) = mod_prod.checked_mul(u128::from(m)) {
            mod_prod = next;
            k_mod += 1;
            if mod_prod > bound {
                break;
            }
        } else {
            break;
        }
    }
    if mod_prod <= bound {
        return Err(OzakiError::Range);
    }

    let mods = &OZAKI_II_INT8_MODULI[..k_mod];
    let mut res_gram = vec![0_u32; k_mod * cols * cols];
    let mut mean = vec![0_u64; cols];

    // Accumulate column sums once. x^2 >= x for u16, so a wrapping
    // mean implies the diagonal Gram entry does not fit in u64 either.
    for row in rows.chunks_exact(cols) {
        for (i, &d) in row.iter().enumerate() {
            mean[i] = mean[i].checked_add(u64::from(d)).ok_or(OzakiError::Range)?;
        }
    }

    // Per-modulus INT8 residue accumulation. Each addend is < 2^16, and
    // n_rows * (m - 1)^2 < 2^80, so u128 stays exact where u64 would wrap
    // and CRT would return Ok of the low 64 bits.
    let mut row_mod = vec![0_u32; cols];
    let mut acc_u128 = vec![0_u128; cols * cols];
    for (r, &m) in mods.iter().enumerate() {
        acc_u128.fill(0);
        for row in rows.chunks_exact(cols) {
            for (dst, &d) in row_mod.iter_mut().zip(row) {
                *dst = u32::from(d) % m;
            }
            for i in 0..cols {
                let xi = u128::from(row_mod[i]);
                let base = i * cols;
                for j in i..cols {
                    acc_u128[base + j] += xi * u128::from(row_mod[j]);
                }
            }
        }
        let dst_block = &mut res_gram[r * cols * cols..(r + 1) * cols * cols];
        let mu = u128::from(m);
        for i in 0..cols {
            let base = i * cols;
            for j in i..cols {
                dst_block[base + j] = (acc_u128[base + j] % mu) as u32;
            }
        }
    }

    // Precompute CRT weights for `mods`.
    let mut weights = Vec::with_capacity(k_mod);
    for &m in mods {
        let mi = mod_prod / u128::from(m);
        let inv = mod_inv_i128((mi % u128::from(m)) as i128, i128::from(m)) as u128;
        weights.push((mi, inv, u128::from(m)));
    }

    let mut gram = vec![0_u64; cols * cols];
    for i in 0..cols {
        let base = i * cols;
        for j in i..cols {
            let mut sum: u128 = 0;
            for (r, &(mi, inv, mu)) in weights.iter().enumerate() {
                let rem = u128::from(res_gram[r * cols * cols + base + j]);
                let coeff = (rem * inv) % mu;
                sum = (sum + coeff * mi) % mod_prod;
            }
            gram[base + j] = u64::try_from(sum).map_err(|_| OzakiError::Range)?;
        }
    }

    Ok((gram, mean))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;

    #[test]
    fn ozaki2_gemm_matches_exact_oracle_and_certifies_bound() {
        let m = 9;
        let k = 17;
        let n = 7;
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                a[i * k + t] = ((i * 13 + t * 7) as f64 - 40.0) * 0.137;
            }
        }
        for t in 0..k {
            for j in 0..n {
                b[t * n + j] = ((t as isize * 11 - j as isize * 5) as f64) * 0.211;
            }
        }
        let g = ozaki2_gemm(&a, &b, m, k, n, OzakiMode::Certified);
        let bounds = g.abs_bound.as_ref().unwrap();
        for i in 0..m {
            let arow = &a[i * k..(i + 1) * k];
            for j in 0..n {
                let bcol: Vec<f64> = (0..k).map(|t| b[t * n + j]).collect();
                let exact = exact_dot_f64(arow, &bcol);
                let got = g.value[i * n + j];
                let bnd = bounds[i * n + j];
                assert!(
                    (got - exact).abs() <= bnd,
                    "({i},{j}): |{got} - {exact}| = {} > {bnd}",
                    (got - exact).abs()
                );
            }
        }
    }

    #[test]
    fn ozaki2_dot_survives_cancellation() {
        // Exact power-of-two scaling eliminates division error; condition ~1e8
        // is recovered within the certified bound and exact when within 2^52 grid.
        let x = [1.0e8, 1.0, -1.0e8];
        let y = [1.0e8, 2.5, 1.0e8];
        let (val, bnd, _) = ozaki2_dot(&x, &y, OzakiMode::Certified);
        let bound = bnd.unwrap();
        assert!(bound.is_finite());
        assert!((val - 2.5).abs() <= bound, "|{val} - 2.5| > {bound}");
        // Power-of-two magnitudes: 2^26 * 2^26 = 2^52 cancels identically!
        let xp = [(1u64 << 26) as f64, 1.0, -((1u64 << 26) as f64)];
        let yp = [(1u64 << 26) as f64, 2.5, (1u64 << 26) as f64];
        let (vp, bp, _) = ozaki2_dot(&xp, &yp, OzakiMode::Certified);
        assert_eq!(vp, 2.5);
        assert!((vp - 2.5).abs() <= bp.unwrap());
    }

    #[test]
    fn gram_upper_ozaki_ii_matches_exact_u64() {
        let cols = 12;
        let rows: Vec<u16> = (0..(50 * cols))
            .map(|i| ((i * 37 + 11) % 251) as u16)
            .collect();
        let (g_u64, m_u64) = gram_upper_u64(&rows, cols);
        let (g_oz, m_oz) = gram_upper_ozaki_ii(&rows, cols).unwrap();
        let (g_simd, m_simd) = gram_upper_f64_simd(&rows, cols);
        assert_eq!(g_oz, g_u64);
        assert_eq!(m_oz, m_u64);
        for (a, b) in g_simd.iter().zip(&g_u64) {
            assert_eq!(*a, *b as f64);
        }
        for (a, b) in m_simd.iter().zip(&m_u64) {
            assert_eq!(*a, *b as f64);
        }
    }

    fn assert_dot_bits(x: &[f64], y: &[f64], mode: OzakiMode) {
        let (val, bnd, mods) = ozaki2_dot(x, y, mode);
        let g = ozaki2_gemm(x, y, 1, x.len(), 1, mode);
        assert_eq!(
            val.to_bits(),
            g.value[0].to_bits(),
            "value n={} mode={mode:?}",
            x.len()
        );
        assert_eq!(
            bnd.map(f64::to_bits),
            g.abs_bound.as_ref().map(|b| b[0].to_bits()),
            "bound n={} mode={mode:?}",
            x.len()
        );
        assert_eq!(mods, g.moduli, "moduli n={} mode={mode:?}", x.len());
    }

    /// Nonempty all-zero inputs take the exact-zero fast path: value matches
    /// GEMM, the certificate is 0 (tighter than GEMM's chunk bound), moduli is 0.
    fn assert_zero_fast_path(x: &[f64], y: &[f64]) {
        for mode in [OzakiMode::Accurate, OzakiMode::Certified] {
            let (val, bnd, mods) = ozaki2_dot(x, y, mode);
            assert_eq!(val.to_bits(), 0.0_f64.to_bits());
            assert_eq!(mods, 0);
            let g = ozaki2_gemm(x, y, 1, x.len(), 1, mode);
            assert_eq!(g.value[0].to_bits(), 0.0_f64.to_bits());
            match mode {
                OzakiMode::Accurate => assert_eq!(bnd, None),
                OzakiMode::Certified => {
                    let dot_b = bnd.unwrap();
                    let gemm_b = g.abs_bound.unwrap()[0];
                    assert_eq!(dot_b.to_bits(), 0.0_f64.to_bits());
                    assert!(dot_b <= gemm_b);
                }
            }
        }
    }

    #[test]
    fn crt_prefix_inverses_are_modular_identities() {
        for n in 1..=6 {
            let table = &super::CRT_PREFIX[n - 1];
            let primes = &super::PRIMES_21[..n];
            let mut prod = 1i128;
            for &prime in primes {
                prod *= i128::from(prime);
            }
            assert_eq!(table.mod_prod, prod);
            assert!(prod < (1_i128 << 126));
            for (i, &prime) in primes.iter().enumerate() {
                let p = i128::from(prime);
                let (mi, inv) = table.weights[i];
                assert_eq!(mi, prod / p);
                assert_eq!((mi.rem_euclid(p) * i128::from(inv)).rem_euclid(p), 1);
            }
            for slot in &table.weights[n..] {
                assert_eq!(*slot, (0i128, 0u64));
            }
        }
    }

    #[test]
    fn ozaki2_dot_matches_gemm_shapes_edges() {
        let lengths = [0usize, 1, 7, 14, 64, 500, MAX_CRT_CHUNK, MAX_CRT_CHUNK + 1];
        let scales = [
            (1.0, 1.0),
            (0.01, 0.02),
            (1.0e6, 1.0e-4),
            (0.01, 1.0),
            (1.0e-310, 2.0),
        ];
        for &n in &lengths {
            if n == 0 {
                assert_dot_bits(&[], &[], OzakiMode::Certified);
                assert_dot_bits(&[], &[], OzakiMode::Accurate);
                continue;
            }
            let used = if n > 500 { &scales[..1] } else { &scales };
            for &(sx, sy) in used {
                let x: Vec<f64> = (0..n).map(|i| ((i * 3) as f64 - 8.0) * sx).collect();
                let y: Vec<f64> = (0..n).map(|i| ((i * 5) as f64 - 11.0) * sy).collect();
                assert_dot_bits(&x, &y, OzakiMode::Certified);
                assert_dot_bits(&x, &y, OzakiMode::Accurate);
            }
            let zeros = vec![0.0; n];
            let ones = vec![1.0; n];
            if n <= 500 {
                let neg_zeros = vec![-0.0; n];
                assert_zero_fast_path(&zeros, &ones);
                assert_zero_fast_path(&ones, &zeros);
                assert_zero_fast_path(&zeros, &zeros);
                assert_zero_fast_path(&neg_zeros, &ones);
            } else {
                let (val, bnd, mods) = ozaki2_dot(&zeros, &ones, OzakiMode::Certified);
                assert_eq!(val.to_bits(), 0.0_f64.to_bits());
                assert_eq!(bnd, Some(0.0));
                assert_eq!(mods, 0);
            }
        }

        for &n in &[1usize, 7, 14] {
            for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for on_x in [true, false] {
                    let mut x = vec![0.5; n];
                    let mut y = vec![-1.25; n];
                    if on_x {
                        x[n / 2] = bad;
                    } else {
                        y[n / 2] = bad;
                    }
                    assert_dot_bits(&x, &y, OzakiMode::Certified);
                    assert_dot_bits(&x, &y, OzakiMode::Accurate);
                }
            }
        }
        // inf * 0 is a NaN in the direct dot; must not take the all-zero fast path.
        assert_dot_bits(&[f64::INFINITY, 1.0], &[0.0, 2.0], OzakiMode::Certified);
        assert_dot_bits(&[0.0, f64::NAN], &[0.0, 0.0], OzakiMode::Certified);
    }

    fn assert_certified_dot(x: &[f64], y: &[f64]) {
        let (v_xy, b_xy, m_xy) = ozaki2_dot(x, y, OzakiMode::Certified);
        let (v_yx, b_yx, m_yx) = ozaki2_dot(y, x, OzakiMode::Certified);
        assert!(v_xy.is_finite() && v_yx.is_finite(), "non-finite value");
        let bound_xy = b_xy.expect("certified bound");
        let bound_yx = b_yx.expect("certified bound");
        assert!(
            bound_xy.is_finite() && !bound_xy.is_nan(),
            "bound {bound_xy}"
        );
        assert!(
            bound_yx.is_finite() && !bound_yx.is_nan(),
            "bound {bound_yx}"
        );
        assert_eq!(v_xy.to_bits(), v_yx.to_bits(), "ozaki2_dot symmetry");
        assert_eq!(bound_xy.to_bits(), bound_yx.to_bits(), "bound symmetry");
        assert_eq!(m_xy, m_yx, "moduli symmetry");
        let exact = exact_dot_f64(x, y);
        assert!(
            (v_xy - exact).abs() <= bound_xy,
            "|{v_xy} - {exact}| > {bound_xy}"
        );
        assert_dot_bits(x, y, OzakiMode::Certified);
        let g = ozaki2_gemm(x, y, 1, x.len(), 1, OzakiMode::Certified);
        assert_eq!(v_xy.to_bits(), g.value[0].to_bits());
        assert_eq!(bound_xy.to_bits(), g.abs_bound.unwrap()[0].to_bits());
    }

    #[test]
    fn ozaki2_dot_symmetric_on_tiny_and_mixed_scales() {
        let tiny_x = [1.0e-8, -2.0e-8, 0.5e-8, 3.0e-8];
        let tiny_y = [4.0e-8, 1.0e-8, -1.5e-8, 2.0e-8];
        assert_certified_dot(&tiny_x, &tiny_y);

        let mixed_x = [1.0e-8, -2.0e-8, 3.0e-8];
        let mixed_y = [1.0e8, -0.5e8, 2.0e8];
        assert_certified_dot(&mixed_x, &mixed_y);
    }

    #[test]
    fn ozaki2_subnormal_inputs_stay_finite() {
        let sub = [1.0e-310, -1.0e-310, 2.0e-310];
        let also_sub = [1.0e-310, 3.0e-310, -1.0e-310];
        assert_certified_dot(&sub, &also_sub);

        // A subnormal times a normal is representable. The old 2^-1022 scale
        // made 2^SIGMA / scale overflow, so the product collapsed to 0 and
        // fell outside the certificate.
        let ones = [1.0, -1.0, 1.0];
        assert_certified_dot(&sub, &ones);

        let floor = f64::from_bits((SIGMA as u64) << 52);
        assert_eq!(pow2_ceil_scale(1.0e-310).to_bits(), floor.to_bits());
        assert!(pow2_ceil_scale(1.0e-310) >= 1.0e-310);
        let scale = (1u128 << SIGMA) as f64;
        assert!((scale / floor).is_finite());
        let one_binade_below = f64::from_bits(((SIGMA as u64) - 1) << 52);
        assert!(!(scale / one_binade_below).is_finite());
        // Normals at or above 2^-970, including 1e-8, keep their natural ceiling.
        assert_eq!(pow2_ceil_scale(floor).to_bits(), floor.to_bits());
        assert_eq!(pow2_ceil_scale(1.0).to_bits(), 1.0_f64.to_bits());
        let two_m26 = f64::from_bits((1023u64 - 26) << 52);
        assert_eq!(pow2_ceil_scale(1.0e-8).to_bits(), two_m26.to_bits());
    }

    #[test]
    fn ozaki2_gemm_colmajor_matches_rowmajor() {
        let (m, k, n) = (5usize, 9usize, 4usize);
        let mut a_rm = vec![0.0; m * k];
        let mut b_rm = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                a_rm[i * k + t] = ((i * 11 + t * 7 + 1) as f64).sin() * 1.5;
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_rm[t * n + j] = ((t * 5 + j * 13 + 2) as f64).cos() * 0.75;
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
        for mode in [OzakiMode::Accurate, OzakiMode::Certified] {
            let rm = ozaki2_gemm(&a_rm, &b_rm, m, k, n, mode);
            let cm = ozaki2_gemm_colmajor(&a_cm, &b_cm, m, k, n, mode);
            for i in 0..m {
                for j in 0..n {
                    assert_eq!(
                        cm.value[j * m + i].to_bits(),
                        rm.value[i * n + j].to_bits(),
                        "ozaki2_gemm_colmajor value mismatch at ({i},{j}) {mode:?}"
                    );
                    if let (Some(cb), Some(rb)) = (&cm.abs_bound, &rm.abs_bound) {
                        assert_eq!(
                            cb[j * m + i].to_bits(),
                            rb[i * n + j].to_bits(),
                            "ozaki2_gemm_colmajor bound mismatch at ({i},{j}) {mode:?}"
                        );
                    }
                }
            }
        }
    }
}
