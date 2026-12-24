// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Correctly rounded dense residuals for finite binary64 inputs.

use crate::cert::{decode_f64, round_dyadic_limbs};
use alloc::{vec, vec::Vec};

pub(crate) const FULL_LIMBS: usize = 67;
pub(crate) const FULL_BASE: i32 = -2148;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseResidualError {
    Shape,
    NonFinite,
}

impl core::fmt::Display for DenseResidualError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible dense residual buffers or dimensions"),
            Self::NonFinite => f.write_str("exact dense residual requires finite inputs"),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Dyadic {
    mant: i64,
    exp: i32,
}

impl Dyadic {
    #[inline]
    fn from_f64(x: f64) -> Self {
        let (neg, m, e) = decode_f64(x);
        let tz = m.trailing_zeros();
        let m = m.checked_shr(tz).unwrap_or_default() as i64;
        Self {
            mant: if neg { -m } else { m },
            exp: e + tz as i32,
        }
    }

    #[inline]
    fn upper(self) -> i32 {
        self.exp + (64 - self.mant.unsigned_abs().leading_zeros()) as i32
    }
}

/// Add a signed 128-bit term with a nonnegative bit shift modulo the limb width.
/// Returning the low limbs avoids sign-extension work when no carry/borrow propagates.
#[inline]
pub(crate) fn add_shifted<const N: usize>(acc: &mut [u64; N], term: i128, shift: usize) {
    let start = shift / 64;
    let r = shift % 64;
    let lo = term as u64;
    let hi = (term >> 64) as u64;
    let sign = if term < 0 { u64::MAX } else { 0 };
    let mut carry = false;
    for (j, dst) in acc.iter_mut().skip(start).enumerate() {
        let word = if r == 0 {
            match j {
                0 => lo,
                1 => hi,
                _ => sign,
            }
        } else {
            match j {
                0 => lo << r,
                1 => (hi << r) | (lo >> (64 - r)),
                2 => (sign << r) | (hi >> (64 - r)),
                _ => sign,
            }
        };
        if j >= if r == 0 { 2 } else { 3 } && carry == (sign != 0) {
            break;
        }
        let (s, c1) = dst.overflowing_add(word);
        let (s, c2) = s.overflowing_add(u64::from(carry));
        *dst = s;
        carry = c1 || c2;
    }
}

#[inline]
pub(crate) fn round_signed<const N: usize>(mut acc: [u64; N], base: i32) -> f64 {
    let neg = acc[N - 1] >> 63 != 0;
    if neg {
        let mut carry = true;
        for dst in &mut acc {
            (*dst, carry) = (!*dst).overflowing_add(u64::from(carry));
        }
    }
    round_dyadic_limbs(&acc, base, neg)
}

/// Shift a signed product into the full-range lattice. Sign-extension is
/// explicit, so no floating-point operation precedes the final rounding.
#[cold]
fn finish_wide<const N: usize>(prod: [u64; N], base: i32, c: Dyadic) -> f64 {
    let shift = (base - FULL_BASE) as usize;
    let upper = if prod[N - 1] >> 63 != 0 { u64::MAX } else { 0 };
    let word = |j: usize| prod.get(j).copied().unwrap_or(upper);
    let mut acc = [0; FULL_LIMBS];
    let r = shift % 64;
    for (j, dst) in acc.iter_mut().skip(shift / 64).enumerate() {
        *dst = word(j) << r;
        if r != 0 && j != 0 {
            *dst |= word(j - 1) >> (64 - r);
        }
    }
    add_shifted(&mut acc, i128::from(c.mant), (c.exp - FULL_BASE) as usize);
    round_signed(acc, FULL_BASE)
}

#[inline]
fn finish<const N: usize>(mut prod: [u64; N], base: i32, c: Dyadic) -> f64 {
    if c.mant == 0 {
        return round_signed(prod, base);
    }
    // The plan reserves one bit besides the sign. Summing two values that
    // each fit in that smaller envelope cannot overflow the signed width.
    if N == FULL_LIMBS || (c.exp >= base && c.upper() - base <= (N * 64 - 2) as i32) {
        add_shifted(&mut prod, i128::from(c.mant), (c.exp - base) as usize);
        round_signed(prod, base)
    } else {
        finish_wide(prod, base, c)
    }
}

#[inline]
fn finish_opt<const N: usize>(prod: [u64; N], base: i32, c: Option<f64>) -> f64 {
    match c {
        Some(val) => finish(prod, base, Dyadic::from_f64(val)),
        None => round_signed(prod, base),
    }
}

#[inline]
fn dot_residual<const N: usize>(a: &[Dyadic], b: &[Dyadic], base: i32, c: Option<f64>) -> f64 {
    let mut prod = [0; N];
    for (&x, &y) in a.iter().zip(b) {
        if x.mant != 0 && y.mant != 0 {
            let shift = (x.exp + y.exp - base) as usize;
            let term = -(i128::from(x.mant) * i128::from(y.mant));
            add_shifted(&mut prod, term, shift);
        }
    }
    finish_opt(prod, base, c)
}

#[inline]
fn dot_residual_i128(a: &[Dyadic], b: &[Dyadic], base: i32, c: Option<f64>) -> f64 {
    let mut prod = 0_i128;
    for (&x, &y) in a.iter().zip(b) {
        if x.mant != 0 && y.mant != 0 {
            let shift = (x.exp + y.exp - base) as u32;
            prod -= (i128::from(x.mant) * i128::from(y.mant)) << shift;
        }
    }
    finish_opt([prod as u64, (prod >> 64) as u64], base, c)
}

// Find a product-only lattice and upper bound using matching contraction
// coordinates. For each surviving t, every product is a multiple of
// 2^(min_A(t)+min_B(t)) and is strictly below 2^(upper_A(t)+upper_B(t)).
fn lattice(a: &[Dyadic], b_transposed: &[Dyadic], k: usize, n: usize) -> Option<(i32, i32)> {
    let mut b_bounds = vec![(i32::MAX, i32::MIN); k];
    for row in b_transposed.chunks_exact(k).take(n) {
        for (x, (lo, hi)) in row.iter().zip(&mut b_bounds) {
            if x.mant != 0 {
                *lo = (*lo).min(x.exp);
                *hi = (*hi).max(x.upper());
            }
        }
    }
    let mut a_bounds = vec![(i32::MAX, i32::MIN); k];
    for row in a.chunks_exact(k) {
        for (x, (lo, hi)) in row.iter().zip(&mut a_bounds) {
            if x.mant != 0 {
                *lo = (*lo).min(x.exp);
                *hi = (*hi).max(x.upper());
            }
        }
    }
    let mut base = i32::MAX;
    let mut upper = i32::MIN;
    let mut active = 0_usize;
    for ((al, ah), (bl, bh)) in a_bounds.into_iter().zip(b_bounds) {
        if al != i32::MAX && bl != i32::MAX {
            base = base.min(al + bl);
            upper = upper.max(ah + bh);
            active += 1;
        }
    }
    if active == 0 {
        None
    } else {
        let log2_ceil = (usize::BITS - (active - 1).leading_zeros()) as i32;
        Some((base, upper + log2_ceil - base))
    }
}

// In the loop, D stores redundant signed coefficients in base 2^64.
// One term touches at most three coefficients; carry propagation is deferred
// until the entire contraction has been accumulated.
#[inline(always)]
fn deferred_add<const N: usize>(d: &mut [i128; N], term: i128, shift: usize) {
    let i = shift / 64;
    let r = (shift % 64) as u32;
    let lo = term as u64;
    let hi = (term >> 64) as i64;
    if r == 0 {
        d[i] += i128::from(lo);
        if i + 1 < N {
            d[i + 1] += i128::from(hi);
        }
    } else {
        d[i] += i128::from(lo << r);
        if i + 1 < N {
            d[i + 1] += i128::from(((hi as u64) << r) | (lo >> (64 - r)));
        }
        if i + 2 < N {
            d[i + 2] += i128::from(hi >> (64 - r));
        }
    }
}

#[inline]
fn normalize<const N: usize>(d: [i128; N]) -> [u64; N] {
    // Each digit has magnitude < k * 2^64. The addressable size of a
    // nonempty f64 input implies k <= isize::MAX / 8. Signed i128 therefore
    // has ample room for each coefficient and the last normalization carry.
    let mut words = [0; N];
    let mut carry = 0;
    for (word, digit) in words.iter_mut().zip(d) {
        let summed = digit + carry;
        *word = summed as u64;
        carry = summed >> 64;
    }
    words
}

#[inline]
fn dot_deferred<const N: usize>(a: &[Dyadic], b: &[Dyadic], base: i32, c: Option<f64>) -> f64 {
    let mut d = [0; N];
    for (&x, &y) in a.iter().zip(b) {
        if x.mant != 0 && y.mant != 0 {
            deferred_add(
                &mut d,
                -(i128::from(x.mant) * i128::from(y.mant)),
                (x.exp + y.exp - base) as usize,
            );
        }
    }
    finish_opt(normalize(d), base, c)
}

struct PackedRow {
    start: usize,
    end: usize,
    lo: i32,
    hi: i32,
}

#[derive(Default)]
struct SparseRowScratch {
    s2: Vec<[i128; 2]>,
    s3: Vec<[i128; 3]>,
    s4: Vec<[i128; 4]>,
    s5: Vec<[i128; 5]>,
    s6: Vec<[i128; 6]>,
    sfull: Vec<[i128; FULL_LIMBS]>,
}

#[allow(clippy::too_many_arguments)]
fn packed_row_kernel<const N: usize>(
    a: &[Dyadic],
    row: &[PackedRow],
    values: &[(usize, Dyadic)],
    c: Option<&[f64]>,
    out: &mut [f64],
    base: i32,
    sums: &mut Vec<[i128; N]>,
) {
    sums.clear();
    sums.resize(out.len(), [0; N]);
    for (&x, r) in a.iter().zip(row) {
        if x.mant != 0 {
            for &(j, y) in &values[r.start..r.end] {
                deferred_add(
                    &mut sums[j],
                    -(i128::from(x.mant) * i128::from(y.mant)),
                    (x.exp + y.exp - base) as usize,
                );
            }
        }
    }
    if let Some(cr) = c {
        for ((dst, &d), &x) in out.iter_mut().zip(sums.iter()).zip(cr) {
            *dst = finish(normalize(d), base, Dyadic::from_f64(x));
        }
    } else {
        for (dst, &d) in out.iter_mut().zip(sums.iter()) {
            *dst = round_signed(normalize(d), base);
        }
    }
}

/// `true` when live products are above 55% of the dense contraction.
///
/// `active * 20 > dense * 11` is that cutoff. A half-dense `96 x 768 x 96`
/// tile (about 25% of the products live) stays under it and takes the packed
/// outer product; a fully dense tile does not.
pub(crate) fn sparse_live_fraction_exceeds_cutoff(active: u128, dense_work: u128) -> bool {
    active.saturating_mul(20) > dense_work.saturating_mul(11)
}

#[allow(clippy::too_many_arguments)]
fn sparse_residual(
    a: &[Dyadic],
    b: &[f64],
    c: Option<&[f64]>,
    out: &mut [f64],
    k: usize,
    n: usize,
    col_support: &[usize],
    force: bool,
) -> bool {
    // Capped arithmetic only selects an implementation. It does not enter
    // any numerical error or overflow proof.
    let work = (a.len() as u128) * (n as u128);
    let mut active_products = 0_u128;
    let mut nnz_b = 0;
    for (t, br) in b.chunks_exact(n).enumerate() {
        if col_support[t] == 0 {
            continue;
        }
        let nz = br.iter().filter(|x| x.to_bits() << 1 != 0).count();
        nnz_b += nz;
        active_products += (col_support[t] as u128) * (nz as u128);
        if !force && sparse_live_fraction_exceeds_cutoff(active_products, work) {
            return false;
        }
    }
    let mut rows = Vec::with_capacity(k);
    let mut values = Vec::with_capacity(nnz_b);
    for (t, br) in b.chunks_exact(n).enumerate() {
        let start = values.len();
        let mut lo = i32::MAX;
        let mut hi = i32::MIN;
        if col_support[t] != 0 {
            for (j, &x) in br.iter().enumerate() {
                if x.to_bits() << 1 != 0 {
                    let y = Dyadic::from_f64(x);
                    lo = lo.min(y.exp);
                    hi = hi.max(y.upper());
                    values.push((j, y));
                }
            }
        }
        rows.push(PackedRow {
            start,
            end: values.len(),
            lo,
            hi,
        });
    }
    let row = |scratch: &mut SparseRowScratch, i: usize, out: &mut [f64]| {
        let ar = &a[i * k..(i + 1) * k];
        let cr = c.map(|cs| &cs[i * n..(i + 1) * n]);
        let mut lo = i32::MAX;
        let mut hi = i32::MIN;
        let mut active = 0_usize;
        for (&x, st) in ar.iter().zip(&rows) {
            if x.mant != 0 && st.start != st.end {
                lo = lo.min(x.exp + st.lo);
                hi = hi.max(x.upper() + st.hi);
                active += 1;
            }
        }
        if active == 0 {
            if let Some(cr) = cr {
                for (dst, &x) in out.iter_mut().zip(cr) {
                    *dst = if x.to_bits() << 1 == 0 { 0.0 } else { x };
                }
            } else {
                out.fill(0.0);
            }
            return;
        }
        let log_count = (usize::BITS - (active - 1).leading_zeros()) as i32;
        match hi + log_count - lo {
            ..=126 => packed_row_kernel::<2>(ar, &rows, &values, cr, out, lo, &mut scratch.s2),
            127..=190 => packed_row_kernel::<3>(ar, &rows, &values, cr, out, lo, &mut scratch.s3),
            191..=254 => packed_row_kernel::<4>(ar, &rows, &values, cr, out, lo, &mut scratch.s4),
            255..=318 => packed_row_kernel::<5>(ar, &rows, &values, cr, out, lo, &mut scratch.s5),
            319..=382 => packed_row_kernel::<6>(ar, &rows, &values, cr, out, lo, &mut scratch.s6),
            _ => packed_row_kernel::<FULL_LIMBS>(
                ar,
                &rows,
                &values,
                cr,
                out,
                FULL_BASE,
                &mut scratch.sfull,
            ),
        }
    };
    for_rows_with_scratch(out, n, SparseRowScratch::default, row);
    true
}

fn for_rows(out: &mut [f64], n: usize, row: impl Fn(usize, &mut [f64]) + Sync) {
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        if out.len() / n > 1 && rayon::current_num_threads() > 1 {
            out.par_chunks_mut(n)
                .enumerate()
                .for_each(|(i, r)| row(i, r));
            return;
        }
    }
    for (i, r) in out.chunks_exact_mut(n).enumerate() {
        row(i, r);
    }
}

fn for_rows_with_scratch<S>(
    out: &mut [f64],
    n: usize,
    init: impl Fn() -> S + Sync + Send,
    row: impl Fn(&mut S, usize, &mut [f64]) + Sync,
) {
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        if out.len() / n > 1 && rayon::current_num_threads() > 1 {
            out.par_chunks_mut(n)
                .enumerate()
                .for_each_init(init, |scratch, (i, r)| row(scratch, i, r));
            return;
        }
    }
    let mut scratch = init();
    for (i, r) in out.chunks_exact_mut(n).enumerate() {
        row(&mut scratch, i, r);
    }
}

fn residual_rows_kernel(
    a: &[Dyadic],
    bt: &[Dyadic],
    c: Option<&[f64]>,
    out: &mut [f64],
    (k, n): (usize, usize),
    base: i32,
    kernel: impl Fn(&[Dyadic], &[Dyadic], i32, Option<f64>) -> f64 + Sync,
) {
    for_rows(out, n, |i, dest| {
        let a_row = &a[i * k..(i + 1) * k];
        if let Some(cs) = c {
            let c_row = &cs[i * n..(i + 1) * n];
            for ((value, b), &c_val) in dest.iter_mut().zip(bt.chunks_exact(k)).zip(c_row) {
                *value = kernel(a_row, b, base, Some(c_val));
            }
        } else {
            for (value, b) in dest.iter_mut().zip(bt.chunks_exact(k)) {
                *value = kernel(a_row, b, base, None);
            }
        }
    });
}

fn residual_rows(
    a: &[Dyadic],
    bt: &[Dyadic],
    c: Option<&[f64]>,
    out: &mut [f64],
    shape: (usize, usize),
    plan: (i32, i32),
) {
    let (base, magnitude_bits) = plan;
    match magnitude_bits {
        ..=126 => residual_rows_kernel(a, bt, c, out, shape, base, dot_residual_i128),
        127..=190 => residual_rows_kernel(a, bt, c, out, shape, base, dot_deferred::<3>),
        191..=254 => residual_rows_kernel(a, bt, c, out, shape, base, dot_deferred::<4>),
        255..=318 => residual_rows_kernel(a, bt, c, out, shape, base, dot_deferred::<5>),
        319..=382 => residual_rows_kernel(a, bt, c, out, shape, base, dot_deferred::<6>),
        _ => residual_rows_kernel(a, bt, c, out, shape, FULL_BASE, dot_residual::<FULL_LIMBS>),
    }
}

/// Which exact residual engine `gemm_exact_residual_engine` must run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactResidualEngine {
    /// Sparse outer product when the support heuristic says it is cheaper, otherwise deferred-carry dense limbs.
    Auto,
    /// Always the deferred-carry radix-`2^64` dense dot.
    DeferredDense,
    /// Always the packed sparse outer product.
    SparseOuter,
}

/// Compute `C - A*B` with a single binary64 nearest-even rounding at each output.
///
/// Row-major sizes are `A: (m,k)`, `B: (k,n)`, and `C/out: (m,n)`.
/// Nonfinite inputs or incompatible sizes return an error without writing
/// `out`. Exact zero is canonical +0; gradual underflow and overflow follow
/// nearest-even (including -0 for a tiny negative nonzero result).
///
/// The accumulator represents the product without rounding; a wide exponent
/// in C is handled at the point of addition and does not widen the product
/// path. The full signed fallback accommodates every finite product and
/// `usize::MAX` terms on targets with at most 64-bit `usize`: each |ab| < 2^2048,
/// so the result magnitude is below 2^2112 at base 2^-2148.
pub fn gemm_exact_residual(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    gemm_exact_residual_engine(a, b, c, m, k, n, out, ExactResidualEngine::Auto)
}

/// Compute column-major `C - A*B` with a single binary64 nearest-even rounding
/// at each output.
///
/// Column-major sizes are `A: (m,k)`, `B: (k,n)`, and `C/out: (m,n)`.
/// Uses the zero-copy transpose identity `(C - A*B)^T = C^T - B^T * A^T` so
/// column-major inputs (e.g. Eigen, LAPACK, Fortran) avoid all intermediate copies.
pub fn gemm_exact_residual_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    c_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out_cm: &mut [f64],
) -> Result<(), DenseResidualError> {
    gemm_exact_residual(b_cm, a_cm, c_cm, n, k, m, out_cm)
}

#[allow(clippy::too_many_arguments)]
fn gemm_exact_core(
    a: &[f64],
    b: &[f64],
    c: Option<&[f64]>,
    negate_a: bool,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    engine: ExactResidualEngine,
) -> Result<(), DenseResidualError> {
    let mn = m.checked_mul(n).ok_or(DenseResidualError::Shape)?;
    if m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
        || out.len() != mn
        || c.is_some_and(|cs| cs.len() != mn)
    {
        return Err(DenseResidualError::Shape);
    }
    if !a.iter().chain(b).all(|x| x.is_finite())
        || c.is_some_and(|cs| !cs.iter().all(|x| x.is_finite()))
    {
        return Err(DenseResidualError::NonFinite);
    }
    if out.is_empty() {
        return Ok(());
    }
    let copy_c = |out: &mut [f64]| {
        if let Some(cs) = c {
            for (dest, &x) in out.iter_mut().zip(cs) {
                *dest = if x.to_bits() << 1 == 0 { 0.0 } else { x };
            }
        } else {
            out.fill(0.0);
        }
    };
    if k == 0 {
        copy_c(out);
        return Ok(());
    }
    let a: Vec<Dyadic> = if negate_a {
        a.iter().map(|&x| Dyadic::from_f64(-x)).collect()
    } else {
        a.iter().map(|&x| Dyadic::from_f64(x)).collect()
    };
    // A wholly dense input is a cheap rejection, not a prepass over B twice.
    let mut support = vec![0_usize; k];
    for ar in a.chunks_exact(k) {
        for (x, v) in ar.iter().zip(&mut support) {
            *v += usize::from(x.mant != 0);
        }
    }
    let force_sparse = engine == ExactResidualEngine::SparseOuter;
    let allow_sparse = force_sparse || engine == ExactResidualEngine::Auto;
    if allow_sparse
        && (force_sparse
            || support.iter().any(|&v| v != m)
            || b.iter().any(|v| v.to_bits() << 1 == 0))
        && sparse_residual(&a, b, c, out, k, n, &support, force_sparse)
    {
        return Ok(());
    }
    let mut bt = vec![Dyadic::default(); b.len()];
    for (t, row) in b.chunks_exact(n).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            bt[j * k + t] = Dyadic::from_f64(value);
        }
    }
    if let Some(plan) = lattice(&a, &bt, k, n) {
        residual_rows(&a, &bt, c, out, (k, n), plan);
    } else {
        copy_c(out);
    }
    Ok(())
}

/// Same contract as [`gemm_exact_residual`], with an explicit dense or sparse engine.
#[allow(clippy::too_many_arguments)]
pub fn gemm_exact_residual_engine(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    engine: ExactResidualEngine,
) -> Result<(), DenseResidualError> {
    gemm_exact_core(a, b, Some(c), false, m, k, n, out, engine)
}

/// Compute `A * B` directly into `out` with single nearest-even rounding and no
/// temporary negated-`A` or zero-`C` buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_exact_product_engine(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    engine: ExactResidualEngine,
) -> Result<(), DenseResidualError> {
    gemm_exact_core(a, b, None, true, m, k, n, out, engine)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recurrence<const N: usize>() {
        let mut seed = 0x40ac397a_86def9c1_u64;
        let mut r = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..50 {
            let mut direct = [0; N];
            let mut deferred = [0; N];
            for _ in 0..257 {
                let a = ((r() as i64) >> 11) as i128;
                let b = ((r() as i64) >> 11) as i128;
                let sh = (r() as usize) % (64 * N);
                // Some test terms extend past the destination width. Compare
                // modulo 2^(64*N); the live numerical plan excludes overflow.
                add_shifted(&mut direct, a * b, sh);
                deferred_add(&mut deferred, a * b, sh);
            }
            assert_eq!(normalize(deferred), direct);
        }
    }

    #[test]
    fn sparse_cutoff_keeps_quarter_density_and_rejects_dense() {
        let dense = 96u128 * 768 * 96;
        assert!(
            !sparse_live_fraction_exceeds_cutoff(dense / 4, dense),
            "25% live products take the packed outer product"
        );
        assert!(
            !sparse_live_fraction_exceeds_cutoff(dense / 2, dense),
            "50% is still under the 55% gate"
        );
        assert!(
            sparse_live_fraction_exceeds_cutoff(dense * 56 / 100, dense),
            "above 55% stays on deferred limbs"
        );
        assert!(sparse_live_fraction_exceeds_cutoff(dense, dense));
    }

    #[test]
    fn deferred_coefficients_match_per_term_carries() {
        recurrence::<2>();
        recurrence::<3>();
        recurrence::<4>();
        recurrence::<5>();
        recurrence::<6>();
        recurrence::<FULL_LIMBS>();
    }

    fn assert_product(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) {
        let c = vec![0.0; m * n];
        for engine in [
            ExactResidualEngine::Auto,
            ExactResidualEngine::DeferredDense,
            ExactResidualEngine::SparseOuter,
        ] {
            let mut out = vec![0.0; m * n];
            gemm_exact_residual_engine(a, b, &c, m, k, n, &mut out, engine).unwrap();
            for i in 0..m {
                for j in 0..n {
                    let col: Vec<f64> = (0..k).map(|t| b[t * n + j]).collect();
                    let ab = crate::cert::exact_dot_f64(&a[i * k..(i + 1) * k], &col);
                    let want = if ab == 0.0 { 0.0 } else { -ab };
                    assert_eq!(
                        out[i * n + j].to_bits(),
                        want.to_bits(),
                        "{engine:?} {i},{j}"
                    );
                }
            }
        }
    }

    #[test]
    fn residual_matches_exact_dot_on_random_cancellation_subnormal_and_sparse_panels() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        let (m, k, n) = (6, 17, 5);
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for x in a.iter_mut().chain(b.iter_mut()) {
            let bits = next();
            let mag = ((bits >> 12) % 50) as i32 - 20;
            let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
            *x = sign * crate::siam::ldexp_f64(((bits >> 1) % 1000) as f64 / 7.0, mag);
        }
        assert_product(&a, &b, m, k, n);

        // Adversarial cancellation: identical pairs with opposite signs.
        let k = 8;
        let mut a = vec![0.0; k];
        let mut b = vec![0.0; k];
        for t in 0..k / 2 {
            let v = crate::siam::ldexp_f64((t as f64) + 1.0, 40 - t as i32);
            a[2 * t] = v;
            a[2 * t + 1] = v;
            b[2 * t] = v;
            b[2 * t + 1] = -v;
        }
        assert_product(&a, &b, 1, k, 1);

        // Subnormal products.
        let a = [
            crate::siam::ldexp_f64(1.0, -1070),
            crate::siam::ldexp_f64(-1.0, -1060),
            0.0,
        ];
        let b = [
            crate::siam::ldexp_f64(1.0, -10),
            crate::siam::ldexp_f64(1.0, -20),
            1.0,
        ];
        assert_product(&a, &b, 1, 3, 1);

        // Sparse LU-like panel: strict lower triangle of A, upper of B, many structural zeros.
        let (m, k, n) = (9, 12, 7);
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..=i.min(k - 1) {
                a[i * k + t] = ((i + 1) as f64) * crate::siam::ldexp_f64(1.0, (t as i32) - 8);
            }
        }
        for t in 0..k {
            for j in t.min(n - 1)..n {
                b[t * n + j] = ((j + 3) as f64) * crate::siam::ldexp_f64(1.0, 4 - (t as i32));
            }
        }
        assert_product(&a, &b, m, k, n);
    }

    #[test]
    fn gemm_exact_residual_colmajor_is_bit_identical_to_rowmajor() {
        let (m, k, n) = (5usize, 11usize, 4usize);
        let mut a_rm = vec![0.0; m * k];
        let mut b_rm = vec![0.0; k * n];
        let mut c_rm = vec![0.0; m * n];
        for i in 0..m {
            for t in 0..k {
                a_rm[i * k + t] = ((i * 7 + t * 3 + 1) as f64) * 0.125;
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_rm[t * n + j] = (((t as isize) * 5 - (j as isize) * 2) as f64) * 0.25;
            }
        }
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for t in 0..k {
                    s += a_rm[i * k + t] * b_rm[t * n + j];
                }
                c_rm[i * n + j] = s + 1.0e-12 * ((i + j + 1) as f64);
            }
        }
        let mut a_cm = vec![0.0; m * k];
        let mut b_cm = vec![0.0; k * n];
        let mut c_cm = vec![0.0; m * n];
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
        for i in 0..m {
            for j in 0..n {
                c_cm[j * m + i] = c_rm[i * n + j];
            }
        }
        let mut out_rm = vec![0.0; m * n];
        let mut out_cm = vec![0.0; m * n];
        gemm_exact_residual(&a_rm, &b_rm, &c_rm, m, k, n, &mut out_rm).unwrap();
        gemm_exact_residual_colmajor(&a_cm, &b_cm, &c_cm, m, k, n, &mut out_cm).unwrap();
        for i in 0..m {
            for j in 0..n {
                assert_eq!(
                    out_cm[j * m + i].to_bits(),
                    out_rm[i * n + j].to_bits(),
                    "colmajor residual mismatch at ({i},{j})"
                );
            }
        }
    }
}
