// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Goal-certified posterior error intervals for SPD linear systems (`K >= D > 0`).
//!
//! Given a symmetric positive-definite covariance matrix `K` bounded below in
//! Loewner order by a known diagonal noise floor `D = diag(d_1, ..., d_n) > 0`,
//! right-hand sides `B = [y, k_*1, ..., k_*q]`, and approximate solves `X`
//! produced by any preconditioner (for example a coarse Ozaki-II Cholesky
//! factor), define the exact residual `R = B - K X`, the quadratic form
//! `T = B^T X + X^T B - X^T K X`, and the residual Gram upper bound
//! `U = R^T D^{-1} R`.
//!
//! In exact arithmetic:
//! `B^T K^{-1} B = T + Z`, where `Z = R^T K^{-1} R` satisfies `0 <= Z <= U`.
//! Writing `Z = U^{1/2} S U^{1/2}` with `0 <= S <= I`, the extreme eigenvalues
//! of `(a b^T + b a^T) / 2` yield the sharp entrywise Loewner interval:
//! - Posterior mean `y^T K^{-1} k_*j`: centered at `T_{0,j} + U_{0,j} / 2` with
//!   half-width `sqrt(U_{0,0} * U_{j,j}) / 2` (half as wide as plain residual
//!   Cauchy--Schwarz `sqrt(U_{0,0} * U_{j,j})`).
//! - Posterior variance `k_{**,j} - k_*j^T K^{-1} k_*j`: lies in
//!   `[k_{**,j} - T_{j,j} - U_{j,j}, k_{**,j} - T_{j,j}]` (width `U_{j,j}`).
//!
//! Here `R = B - K X` is evaluated via [`crate::exact::gemm_exact_residual`]
//! (one nearest-even rounding of the exact residual). The returned center and
//! half-width are an outward enclosure of the sharp interval. Each nonzero
//! residual entry is widened by one ulp before it
//! enters `T` or `U`. Exact zeros stay zero. Products, sums, reciprocals, and
//! square roots then round away from the interior. A NaN bound becomes
//! [`GoalCertError::NonFinite`]. An infinite width is returned and stays unfinished.

use crate::eft::{dot2, gemv_dot2_colmajor};
use crate::exact::{DenseResidualError, gemm_exact_residual, gemm_exact_residual_colmajor};
use alloc::{vec, vec::Vec};

/// Errors returned by [`goal_cert_gp_posterior`] and [`goal_cert_pcg_refine`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GoalCertError {
    /// Matrix or vector dimension mismatch.
    Shape,
    /// Non-positive or non-finite noise diagonal entry `d_i <= 0`.
    InvalidNoiseFloor,
    /// Non-finite matrix, RHS, or iterate entry.
    NonFinite,
    /// Lower-triangular coarse factor has a non-positive or non-finite diagonal
    /// pivot. `idx` is the 0-based column of the first such pivot.
    PivotBreakdown(usize),
}

impl core::fmt::Display for GoalCertError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible dimensions for goal-certified posterior"),
            Self::InvalidNoiseFloor => {
                f.write_str("noise floor diagonal must be strictly positive and finite")
            }
            Self::NonFinite => f.write_str("goal-certified posterior requires finite inputs"),
            Self::PivotBreakdown(idx) => f.write_fmt(format_args!(
                "coarse factor pivot breakdown at column {idx}"
            )),
        }
    }
}

/// Posterior enclosure returned by [`goal_cert_gp_posterior`].
///
/// Same value as [`GoalCertResult`]. The name is the one used by the
/// goal-certified PCG driver.
pub type GoalCertGpBounds = GoalCertResult;

/// Selective PCG refinement of a coarse factor, stopped by the Loewner rule.
#[derive(Clone, Debug)]
pub struct GoalCertRefineResult {
    /// Outward posterior bounds at the refined iterate.
    pub bounds: GoalCertGpBounds,
    /// Preconditioned CG steps actually performed.
    pub rounds_used: usize,
    /// Active-column updates across those rounds (retired columns are not counted).
    pub column_updates: usize,
    /// Every query meets `(tau_mu, tau_var)`.
    pub converged: bool,
}

/// Certified posterior mean and variance enclosures for `q` held-out query columns.
#[derive(Clone, Debug)]
pub struct GoalCertResult {
    /// Number of query columns `q = cols(B) - 1`.
    pub num_queries: usize,
    /// Outward midpoint of the sharp mean interval for query `j`.
    pub mean_center: Vec<f64>,
    /// Outward half-width of that mean interval.
    pub mean_half_width: Vec<f64>,
    /// Outward lower endpoint of the variance interval for query `j`.
    pub var_lo: Vec<f64>,
    /// Outward upper endpoint of the variance interval for query `j`.
    pub var_hi: Vec<f64>,
    /// Outward width of the variance interval for query `j`.
    pub var_width: Vec<f64>,
    /// Single-rounding residual matrix `R = B - K X` (`n x (q + 1)`, row-major).
    pub residual: Vec<f64>,
    /// Upper bound on `U_{c,c} = sum_i R_{i,c}^2 / d_i` for all `q + 1` columns.
    pub u_diag: Vec<f64>,
}

impl GoalCertResult {
    /// Worst mean half-width across all query outputs.
    #[must_use]
    pub fn max_mean_half_width(&self) -> f64 {
        let mut acc = 0.0f64;
        for &w in &self.mean_half_width {
            if w.is_nan() {
                return w;
            }
            if w > acc {
                acc = w;
            }
        }
        acc
    }

    /// Worst variance interval width across all query outputs.
    #[must_use]
    pub fn max_var_width(&self) -> f64 {
        let mut acc = 0.0f64;
        for &w in &self.var_width {
            if w.is_nan() {
                return w;
            }
            if w > acc {
                acc = w;
            }
        }
        acc
    }

    /// Indices `j in 0..num_queries` whose mean or variance interval still exceeds
    /// `(mean_tol, var_tol)` and therefore require selective PCG refinement.
    /// A non-finite width is unfinished.
    #[must_use]
    pub fn unfinished_queries(&self, mean_tol: f64, var_tol: f64) -> Vec<usize> {
        let mut out = Vec::new();
        for j in 0..self.num_queries {
            let mean_open =
                !(self.mean_half_width[j].is_finite() && self.mean_half_width[j] <= mean_tol);
            let var_open = !(self.var_width[j].is_finite() && self.var_width[j] <= var_tol);
            if mean_open || var_open {
                out.push(j);
            }
        }
        out
    }
}

#[inline]
fn eval_bounds_from_cols<'a>(
    m_rhs: usize,
    noise_floor: &[f64],
    k_star_diag: &[f64],
    b_col: impl Fn(usize) -> &'a [f64],
    x_col: impl Fn(usize) -> &'a [f64],
    r_col: impl Fn(usize) -> &'a [f64],
) -> Result<GoalCertResult, GoalCertError> {
    let q = m_rhs - 1;
    let mut u_diag = vec![0.0f64; m_rhs];
    for (c, slot) in u_diag.iter_mut().enumerate().take(m_rhs) {
        *slot = gram_up(r_col(c), noise_floor);
    }

    let mut mean_center = Vec::with_capacity(q);
    let mut mean_half_width = Vec::with_capacity(q);
    let mut var_lo = Vec::with_capacity(q);
    let mut var_hi = Vec::with_capacity(q);
    let mut var_width = Vec::with_capacity(q);

    let b0 = b_col(0);
    let x0 = x_col(0);
    let r0 = r_col(0);

    for (j, &kss) in k_star_diag.iter().enumerate().take(q) {
        let col = j + 1;
        let bc = b_col(col);
        let xc = x_col(col);
        let rc = r_col(col);
        let t_0j = half_b(sum_b(
            sum_b(dot_bounds(b0, xc), dot_xr(x0, rc)),
            sum_b(dot_bounds(bc, x0), dot_xr(xc, r0)),
        ));
        let u_0j = cross_bounds(r0, rc, noise_floor);
        let u_jj = u_diag[col];
        let t_jj = sum_b(dot_bounds(bc, xc), dot_xr(xc, rc));
        let rad = radius_up(u_diag[0], u_jj);
        let mean_lo = add_down(add_down(t_0j.0, half_down(u_0j.0)), -rad);
        let mean_hi = add_up(add_up(t_0j.1, half_up(u_0j.1)), rad);
        let (center, half) = enclose(mean_lo, mean_hi);
        let v_hi = add_up(kss, -t_jj.0);
        let v_lo = add_down(add_down(kss, -t_jj.1), -u_jj);
        let width = add_up(v_hi, -v_lo);
        mean_center.push(center);
        mean_half_width.push(half);
        var_lo.push(v_lo);
        var_hi.push(v_hi);
        var_width.push(width);
    }
    if mean_center.iter().any(|v| v.is_nan())
        || mean_half_width.iter().any(|v| v.is_nan())
        || var_lo.iter().any(|v| v.is_nan())
        || var_hi.iter().any(|v| v.is_nan())
        || var_width.iter().any(|v| v.is_nan())
        || u_diag.iter().any(|v| v.is_nan())
    {
        return Err(GoalCertError::NonFinite);
    }

    Ok(GoalCertResult {
        num_queries: q,
        mean_center,
        mean_half_width,
        var_lo,
        var_hi,
        var_width,
        residual: Vec::new(),
        u_diag,
    })
}

/// Evaluate an outward enclosure of the sharp Loewner posterior bounds for an
/// approximate solve `X ~ K^{-1} B` under `K >= diag(noise_floor) > 0`.
///
/// Layouts (all row-major):
/// - `k_mat`: `n x n` symmetric covariance matrix `K`
/// - `b_mat`: `n x m_rhs` RHS matrix `[y, k_*1, ..., k_*q]` (`m_rhs = q + 1 >= 2`)
/// - `x_mat`: `n x m_rhs` approximate solution matrix `X`
/// - `noise_floor`: length-`n` strictly positive diagonal lower bound `d_i`
/// - `k_star_diag`: length-`q` prior query self-covariances `k_{**,j}`
pub fn goal_cert_gp_posterior(
    k_mat: &[f64],
    b_mat: &[f64],
    x_mat: &[f64],
    noise_floor: &[f64],
    k_star_diag: &[f64],
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertResult, GoalCertError> {
    if n == 0 || m_rhs < 2 {
        return Err(GoalCertError::Shape);
    }
    let q = m_rhs - 1;
    let Some(nn) = n.checked_mul(n) else {
        return Err(GoalCertError::Shape);
    };
    let Some(nm) = n.checked_mul(m_rhs) else {
        return Err(GoalCertError::Shape);
    };
    if k_mat.len() != nn
        || b_mat.len() != nm
        || x_mat.len() != nm
        || noise_floor.len() != n
        || k_star_diag.len() != q
    {
        return Err(GoalCertError::Shape);
    }
    if noise_floor.iter().any(|&d| !d.is_finite() || d <= 0.0) {
        return Err(GoalCertError::InvalidNoiseFloor);
    }
    if k_star_diag.iter().any(|&v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }

    // 1. Exact single-rounding residual R = B - K X (row-major n x m_rhs).
    let mut residual = vec![0.0f64; nm];
    gemm_exact_residual(k_mat, x_mat, b_mat, n, n, m_rhs, &mut residual).map_err(|e| match e {
        DenseResidualError::Shape => GoalCertError::Shape,
        DenseResidualError::NonFinite => GoalCertError::NonFinite,
    })?;

    // Column slices of B, X, and the single-rounded residual.
    // T_{a,b} = 0.5 * ((B_a^T X_b + X_a^T R_b) + (B_b^T X_a + X_b^T R_a)),
    // with every product and sum rounded outward and every nonzero r widened.
    let mut b_cols = vec![vec![0.0f64; n]; m_rhs];
    let mut x_cols = vec![vec![0.0f64; n]; m_rhs];
    let mut r_cols = vec![vec![0.0f64; n]; m_rhs];
    for i in 0..n {
        let row_off = i * m_rhs;
        for c in 0..m_rhs {
            let bij = b_mat[row_off + c];
            let xij = x_mat[row_off + c];
            let rij = residual[row_off + c];
            if !bij.is_finite() || !xij.is_finite() || !rij.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            b_cols[c][i] = bij;
            x_cols[c][i] = xij;
            r_cols[c][i] = rij;
        }
    }

    let mut res = eval_bounds_from_cols(
        m_rhs,
        noise_floor,
        k_star_diag,
        |c| &b_cols[c],
        |c| &x_cols[c],
        |c| &r_cols[c],
    )?;
    res.residual = residual;
    Ok(res)
}

/// Evaluate an outward enclosure of the sharp Loewner posterior bounds for
/// **column-major** `K`, `B`, and `X` without any transpose or column-copy overhead.
///
/// Layouts (all column-major):
/// - `k_mat_cm`: `n x n` symmetric covariance matrix `K`
/// - `b_mat_cm`: `n x m_rhs` RHS matrix `[y, k_*1, ..., k_*q]` (`m_rhs = q + 1 >= 2`)
/// - `x_mat_cm`: `n x m_rhs` approximate solution matrix `X`
/// - `noise_floor`: length-`n` strictly positive diagonal lower bound `d_i`
/// - `k_star_diag`: length-`q` prior query self-covariances `k_{**,j}`
///
/// The returned `GoalCertResult::residual` is column-major `n x m_rhs`.
pub fn goal_cert_gp_posterior_colmajor(
    k_mat_cm: &[f64],
    b_mat_cm: &[f64],
    x_mat_cm: &[f64],
    noise_floor: &[f64],
    k_star_diag: &[f64],
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertResult, GoalCertError> {
    if n == 0 || m_rhs < 2 {
        return Err(GoalCertError::Shape);
    }
    let q = m_rhs - 1;
    let Some(nn) = n.checked_mul(n) else {
        return Err(GoalCertError::Shape);
    };
    let Some(nm) = n.checked_mul(m_rhs) else {
        return Err(GoalCertError::Shape);
    };
    if k_mat_cm.len() != nn
        || b_mat_cm.len() != nm
        || x_mat_cm.len() != nm
        || noise_floor.len() != n
        || k_star_diag.len() != q
    {
        return Err(GoalCertError::Shape);
    }
    if noise_floor.iter().any(|&d| !d.is_finite() || d <= 0.0) {
        return Err(GoalCertError::InvalidNoiseFloor);
    }
    if k_star_diag.iter().any(|&v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }

    // 1. Exact single-rounding column-major residual R = B - K X via transpose duality.
    let mut residual_cm = vec![0.0f64; nm];
    gemm_exact_residual_colmajor(k_mat_cm, x_mat_cm, b_mat_cm, n, n, m_rhs, &mut residual_cm)
        .map_err(|e| match e {
            DenseResidualError::Shape => GoalCertError::Shape,
            DenseResidualError::NonFinite => GoalCertError::NonFinite,
        })?;
    if residual_cm.iter().any(|v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }

    // 2. Borrow contiguous columns directly (zero transpose copies!).
    let mut res = eval_bounds_from_cols(
        m_rhs,
        noise_floor,
        k_star_diag,
        |c| &b_mat_cm[c * n..(c + 1) * n],
        |c| &x_mat_cm[c * n..(c + 1) * n],
        |c| &residual_cm[c * n..(c + 1) * n],
    )?;
    res.residual = residual_cm;
    Ok(res)
}

#[inline]
fn sqrt_nonneg(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    crate::siam::sqrt_f64(x)
}

// Outward rounding of the sharp Loewner interval. A nonzero residual entry
// is widened by one ulp first. An exact zero stays zero, so a zero column
// keeps a zero width when the collective subnormal mass flushes to zero.
#[inline(always)]
fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}
#[inline(always)]
fn next_down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x < 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bp = s - a;
    let ap = s - bp;
    let db = b - bp;
    let da = a - ap;
    (s, da + db)
}
#[inline(always)]
fn add_up(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !a.is_finite() || !b.is_finite() {
        let s = a + b;
        return if s == f64::NEG_INFINITY { -f64::MAX } else { s };
    }
    let (s, e) = two_sum(a, b);
    if s == f64::INFINITY {
        return s;
    }
    if s == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    if e > 0.0 { next_up(s) } else { s }
}
#[inline(always)]
fn add_down(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !a.is_finite() || !b.is_finite() {
        let s = a + b;
        return if s == f64::INFINITY { f64::MAX } else { s };
    }
    let (s, e) = two_sum(a, b);
    if s == f64::INFINITY {
        return f64::MAX;
    }
    if s == f64::NEG_INFINITY {
        return s;
    }
    if e < 0.0 { next_down(s) } else { s }
}
#[inline(always)]
fn product_residual_trusted(a: f64, b: f64) -> bool {
    if a == 0.0 || b == 0.0 {
        return true;
    }
    if !a.is_normal() || !b.is_normal() {
        return false;
    }
    let ea = floor_log2(a.abs());
    let eb = floor_log2(b.abs());
    ea + eb >= -970
}
#[inline(always)]
fn mul_up(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let p = a * b;
    if p == f64::INFINITY {
        return p;
    }
    if p == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    let e = crate::eft::fma_f64(a, b, -p);
    // A flushed residual is not the exact product error. next_up(p)
    // still bounds a finite correctly rounded product.
    if e > 0.0 || (e == 0.0 && !product_residual_trusted(a, b)) {
        next_up(p)
    } else {
        p
    }
}
#[inline(always)]
fn mul_down(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let p = a * b;
    if p == f64::INFINITY {
        return f64::MAX;
    }
    if p == f64::NEG_INFINITY {
        return p;
    }
    let e = crate::eft::fma_f64(a, b, -p);
    if e < 0.0 || (e == 0.0 && !product_residual_trusted(a, b)) {
        next_down(p)
    } else {
        p
    }
}
fn sqrt_is_upper(y: f64, x: f64) -> bool {
    if !y.is_finite() {
        return y > 0.0;
    }
    if y <= 0.0 {
        return false;
    }
    let ey = floor_log2(y);
    let mut k = -ey;
    if k.saturating_mul(2) > 1022 {
        k = 511;
    } else if k.saturating_mul(2) < -1022 {
        k = -511;
    }
    let z = y * pow2(k);
    let xs = x * pow2(k.saturating_mul(2));
    if !z.is_finite() || !xs.is_finite() || z <= 0.0 || xs <= 0.0 {
        return false;
    }
    let ez = floor_log2(z);
    let exs = floor_log2(xs);
    // Keep the scaled square inside the band where no_std FMA matches IEEE.
    if !(-479..=479).contains(&ez) || !(-479..=479).contains(&exs) {
        return false;
    }
    crate::eft::fma_f64(z, z, -xs) >= 0.0
}
fn sqrt_up(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut y = sqrt_nonneg(x);
    if y <= 0.0 || y.is_nan() {
        y = x;
    }
    // A correctly rounded square root is at most 1 ulp low. The scaled
    // Newton seed is brought into that range. A flushed residual is not proof.
    for _ in 0..4 {
        if !y.is_finite() {
            return f64::INFINITY;
        }
        if sqrt_is_upper(y, x) {
            return y;
        }
        y = next_up(y);
    }
    f64::INFINITY
}
#[inline(always)]
fn half_up(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let p = x * 0.5;
    if p + p == x { p } else { next_up(p) }
}
#[inline(always)]
fn half_down(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let p = x * 0.5;
    if p + p == x { p } else { next_down(p) }
}
#[inline(always)]
fn reciprocal_fma_trusted(_d: f64, _inv: f64) -> bool {
    // Both std hardware FMA and no_std software_fma compute the exact IEEE-754
    // fused multiply-add across the entire binary64 exponent range.
    true
}
#[inline(always)]
fn inv_up(d: f64) -> f64 {
    let inv = 1.0 / d;
    if !inv.is_finite() {
        return f64::INFINITY;
    }
    let err = crate::eft::fma_f64(d, inv, -1.0);
    if !reciprocal_fma_trusted(d, inv) || err < 0.0 {
        next_up(inv)
    } else {
        inv
    }
}
#[inline(always)]
fn inv_down(d: f64) -> f64 {
    let inv = 1.0 / d;
    if !inv.is_finite() {
        // The real reciprocal is finite and strictly past the largest
        // finite float, so +inf is not a lower bound.
        return if d > 0.0 { f64::MAX } else { f64::NEG_INFINITY };
    }
    let err = crate::eft::fma_f64(d, inv, -1.0);
    if !reciprocal_fma_trusted(d, inv) || err > 0.0 {
        next_down(inv)
    } else {
        inv
    }
}
#[inline(always)]
fn floor_log2(x: f64) -> i32 {
    let b = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    let exp = ((b >> 52) & 0x7ff) as i32;
    let frac = b & ((1u64 << 52) - 1);
    if exp == 0 {
        if frac == 0 {
            return i32::MIN / 4;
        }
        return 63 - (frac.leading_zeros() as i32) - 1074;
    }
    exp - 1023
}
fn pow2(exp: i32) -> f64 {
    if exp > 1023 {
        return f64::INFINITY;
    }
    if exp < -1074 {
        return 0.0;
    }
    if exp >= -1022 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else {
        // subnormal 2^exp = 1 << (exp+1074) in the fraction field
        f64::from_bits(1u64 << (exp + 1074))
    }
}
fn zero_residual_u_up(zeros: u64, d_min: f64) -> f64 {
    if zeros == 0 || !d_min.is_finite() || d_min <= 0.0 {
        return 0.0;
    }
    let z_bits = 63 - zeros.leading_zeros() as i32;
    let d_exp = floor_log2(d_min);
    let exp = z_bits + 1 - 2150 - d_exp;
    if exp > 1023 {
        return f64::INFINITY;
    }
    if exp < -1074 {
        return 0.0;
    }
    pow2(exp)
}
#[inline(always)]
fn widen_rn(v: f64) -> (f64, f64) {
    if v == 0.0 {
        return (0.0, 0.0);
    }
    if !v.is_finite() {
        return (v, v);
    }
    (next_down(v), next_up(v))
}
#[inline(always)]
fn prod_bounds(a: f64, b: f64) -> (f64, f64) {
    (mul_down(a, b), mul_up(a, b))
}
#[inline(always)]
fn scale_interval(lo: f64, hi: f64, inv_lo: f64, inv_hi: f64) -> (f64, f64) {
    if lo == 0.0 && hi == 0.0 {
        return (0.0, 0.0);
    }
    let thi = if hi >= 0.0 {
        if inv_hi.is_finite() {
            mul_up(hi, inv_hi)
        } else if hi > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    } else if inv_lo.is_finite() {
        mul_up(hi, inv_lo)
    } else {
        0.0
    };
    let tlo = if lo >= 0.0 {
        if inv_lo.is_finite() {
            mul_down(lo, inv_lo)
        } else if lo > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    } else if inv_hi.is_finite() {
        mul_down(lo, inv_hi)
    } else {
        f64::NEG_INFINITY
    };
    (tlo, thi)
}
#[inline(always)]
fn term_up_interval(lo: f64, hi: f64, d: f64) -> f64 {
    let a = mul_up(lo, lo);
    let b = mul_up(hi, hi);
    let sq = if a > b { a } else { b };
    if sq == 0.0 {
        return 0.0;
    }
    if !sq.is_finite() {
        return f64::INFINITY;
    }
    let inv = inv_up(d);
    if !inv.is_finite() {
        return f64::INFINITY;
    }
    mul_up(sq, inv)
}
#[inline(always)]
fn gram_up_impl(r: &[f64], d: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut zeros = 0u64;
    let mut d_min = f64::INFINITY;
    for i in 0..r.len() {
        if r[i] == 0.0 {
            zeros += 1;
            if d[i] < d_min {
                d_min = d[i];
            }
            continue;
        }
        let (lo, hi) = widen_rn(r[i]);
        s = add_up(s, term_up_interval(lo, hi, d[i]));
    }
    if zeros > 0 {
        s = add_up(s, zero_residual_u_up(zeros, d_min));
    }
    s
}
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn gram_up_fma(r: &[f64], d: &[f64]) -> f64 {
    gram_up_impl(r, d)
}
#[inline]
fn gram_up(r: &[f64], d: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { gram_up_fma(r, d) };
    }
    gram_up_impl(r, d)
}
#[inline(always)]
fn cross_bounds_impl(r0: &[f64], r1: &[f64], d: &[f64]) -> (f64, f64) {
    let mut lo = 0.0;
    let mut hi = 0.0;
    for i in 0..r0.len() {
        let (a0, b0) = widen_rn(r0[i]);
        let (a1, b1) = widen_rn(r1[i]);
        let mut plo = f64::INFINITY;
        let mut phi = f64::NEG_INFINITY;
        for &x in &[a0, b0] {
            for &y in &[a1, b1] {
                let (p0, p1) = prod_bounds(x, y);
                if p0 < plo {
                    plo = p0;
                }
                if p1 > phi {
                    phi = p1;
                }
            }
        }
        let (tlo, thi) = scale_interval(plo, phi, inv_down(d[i]), inv_up(d[i]));
        lo = add_down(lo, tlo);
        hi = add_up(hi, thi);
    }
    (lo, hi)
}
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn cross_bounds_fma(r0: &[f64], r1: &[f64], d: &[f64]) -> (f64, f64) {
    cross_bounds_impl(r0, r1, d)
}
#[inline]
fn cross_bounds(r0: &[f64], r1: &[f64], d: &[f64]) -> (f64, f64) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { cross_bounds_fma(r0, r1, d) };
    }
    cross_bounds_impl(r0, r1, d)
}
#[inline(always)]
fn dot_bounds_impl(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut lo = 0.0;
    let mut hi = 0.0;
    for i in 0..a.len() {
        let (plo, phi) = prod_bounds(a[i], b[i]);
        lo = add_down(lo, plo);
        hi = add_up(hi, phi);
    }
    (lo, hi)
}
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn dot_bounds_fma(a: &[f64], b: &[f64]) -> (f64, f64) {
    dot_bounds_impl(a, b)
}
#[inline]
fn dot_bounds(a: &[f64], b: &[f64]) -> (f64, f64) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { dot_bounds_fma(a, b) };
    }
    dot_bounds_impl(a, b)
}
#[inline(always)]
fn dot_xr_impl(x: &[f64], r: &[f64]) -> (f64, f64) {
    let mut lo = 0.0;
    let mut hi = 0.0;
    for i in 0..x.len() {
        let (a, b) = widen_rn(r[i]);
        let (p0, p1) = prod_bounds(x[i], a);
        let (q0, q1) = prod_bounds(x[i], b);
        let plo = if p0 < q0 { p0 } else { q0 };
        let phi = if p1 > q1 { p1 } else { q1 };
        lo = add_down(lo, plo);
        hi = add_up(hi, phi);
    }
    (lo, hi)
}
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn dot_xr_fma(x: &[f64], r: &[f64]) -> (f64, f64) {
    dot_xr_impl(x, r)
}
#[inline]
fn dot_xr(x: &[f64], r: &[f64]) -> (f64, f64) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { dot_xr_fma(x, r) };
    }
    dot_xr_impl(x, r)
}
fn sum_b(x: (f64, f64), y: (f64, f64)) -> (f64, f64) {
    (add_down(x.0, y.0), add_up(x.1, y.1))
}
fn half_b(x: (f64, f64)) -> (f64, f64) {
    (half_down(x.0), half_up(x.1))
}
fn radius_up(u00: f64, ujj: f64) -> f64 {
    if u00.is_nan() || ujj.is_nan() {
        return f64::NAN;
    }
    if u00 <= 0.0 || ujj <= 0.0 {
        return 0.0;
    }
    if !u00.is_finite() || !ujj.is_finite() {
        return f64::INFINITY;
    }
    half_up(mul_up(sqrt_up(u00), sqrt_up(ujj)))
}
fn enclose(lo: f64, hi: f64) -> (f64, f64) {
    if lo.is_nan() || hi.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, f64::INFINITY);
    }
    // midpoint stays finite when lo + hi overflows.
    let mid = lo.midpoint(hi);
    let d1 = add_up(mid, -lo);
    let d2 = add_up(hi, -mid);
    let half = if d1 > d2 { d1 } else { d2 };
    (mid, if half < 0.0 { 0.0 } else { half })
}
/// Active columns for one selective PCG round.
///
/// Query column `j + 1` stays active while its mean half-width or variance
/// width exceeds the tolerance. Column 0 (the training residual that sets
/// `U_00`) stays active while any mean half-width still exceeds `tau_mu`, and
/// retires once only variance widths remain.
fn selective_active(bounds: &GoalCertResult, tau_mu: f64, tau_var: f64) -> Vec<bool> {
    let mut active = vec![false; bounds.num_queries + 1];
    let mut any_mean = false;
    for j in 0..bounds.num_queries {
        let mean_open =
            !(bounds.mean_half_width[j].is_finite() && bounds.mean_half_width[j] <= tau_mu);
        let var_open = !(bounds.var_width[j].is_finite() && bounds.var_width[j] <= tau_var);
        if mean_open {
            any_mean = true;
        }
        active[j + 1] = mean_open || var_open;
    }
    active[0] = any_mean;
    active
}

fn column_dot(a: &[f64], b: &[f64], n: usize, m: usize, col: usize) -> f64 {
    let mut acc = 0.0;
    for i in 0..n {
        acc += a[i * m + col] * b[i * m + col];
    }
    acc
}

/// Apply `M^{-1} = (L L^T)^{-1}` to the active columns of a row-major RHS.
fn llt_apply(
    l_mat: &[f64],
    rhs: &[f64],
    n: usize,
    m: usize,
    active: &[bool],
    out: &mut [f64],
) -> Result<(), GoalCertError> {
    let mut b_col = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut x = vec![0.0; n];
    for col in 0..m {
        if !active[col] {
            continue;
        }
        for i in 0..n {
            b_col[i] = rhs[i * m + col];
        }
        for i in 0..n {
            let mut sum = b_col[i];
            for j in 0..i {
                sum -= l_mat[i * n + j] * z[j];
            }
            let piv = l_mat[i * n + i];
            if !piv.is_finite() || piv <= 0.0 {
                return Err(GoalCertError::PivotBreakdown(i));
            }
            if !sum.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            z[i] = sum / piv;
        }
        for i in (0..n).rev() {
            let mut sum = z[i];
            for j in (i + 1)..n {
                sum -= l_mat[j * n + i] * x[j];
            }
            let piv = l_mat[i * n + i];
            x[i] = sum / piv;
            if !x[i].is_finite() {
                return Err(GoalCertError::NonFinite);
            }
        }
        for i in 0..n {
            out[i * m + col] = x[i];
        }
    }
    Ok(())
}

fn matvec_active(k_mat: &[f64], p: &[f64], q: &mut [f64], n: usize, m: usize, active: &[bool]) {
    for i in 0..n {
        let k_row = &k_mat[i * n..(i + 1) * n];
        for col in 0..m {
            if !active[col] {
                q[i * m + col] = 0.0;
                continue;
            }
            let mut sum = 0.0;
            for t in 0..n {
                sum += k_row[t] * p[t * m + col];
            }
            q[i * m + col] = sum;
        }
    }
}

fn first_pivot_breakdown(l_mat: &[f64], n: usize) -> Result<(), GoalCertError> {
    for i in 0..n {
        let piv = l_mat[i * n + i];
        if !piv.is_finite() || piv <= 0.0 {
            return Err(GoalCertError::PivotBreakdown(i));
        }
    }
    if l_mat.iter().any(|v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }
    Ok(())
}

/// Goal-certified preconditioned CG on the unfinished posterior columns.
///
/// `L` is the lower-triangular factor of a coarse SPD preconditioner (not
/// necessarily a factor of `K`). A non-positive or non-finite diagonal pivot
/// returns [`GoalCertError::PivotBreakdown`] and does not run PCG.
///
/// `sigma2` is the per-row Loewner floor `D = diag(sigma2)` with every entry
/// strictly positive and at most the diagonal noise that was added to `K`.
/// The exact residual `R = B - K X` is recomputed with
/// [`gemm_exact_residual`] before each stopping decision. A column is updated
/// only while it is unfinished; column 0 is updated only while some mean
/// half-width still exceeds `tau_mu`.
#[allow(clippy::too_many_arguments)]
pub fn goal_cert_pcg_refine(
    k_mat: &[f64],
    sigma2: &[f64],
    l_mat: &[f64],
    b_mat: &[f64],
    k_star_star: &[f64],
    tau_mu: f64,
    tau_var: f64,
    max_rounds: usize,
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertRefineResult, GoalCertError> {
    if n == 0 || m_rhs < 2 {
        return Err(GoalCertError::Shape);
    }
    let Some(nn) = n.checked_mul(n) else {
        return Err(GoalCertError::Shape);
    };
    let Some(nm) = n.checked_mul(m_rhs) else {
        return Err(GoalCertError::Shape);
    };
    if k_mat.len() != nn
        || l_mat.len() != nn
        || b_mat.len() != nm
        || sigma2.len() != n
        || k_star_star.len() != m_rhs - 1
    {
        return Err(GoalCertError::Shape);
    }
    if !tau_mu.is_finite() || !tau_var.is_finite() || tau_mu < 0.0 || tau_var < 0.0 {
        return Err(GoalCertError::NonFinite);
    }
    first_pivot_breakdown(l_mat, n)?;

    let mut x = vec![0.0; nm];
    let all_on = vec![true; m_rhs];
    llt_apply(l_mat, b_mat, n, m_rhs, &all_on, &mut x)?;

    let mut p = vec![0.0; nm];
    let mut z = vec![0.0; nm];
    let mut q_mat = vec![0.0; nm];
    let mut working_r = vec![0.0; nm];
    let mut rz = vec![0.0; m_rhs];
    let mut have_dir = vec![false; m_rhs];
    let mut rounds_used = 0usize;
    let mut column_updates = 0usize;

    let refined = loop {
        let cert = goal_cert_gp_posterior(k_mat, b_mat, &x, sigma2, k_star_star, n, m_rhs)?;
        let active = selective_active(&cert, tau_mu, tau_var);
        let n_active = active.iter().filter(|flag| **flag).count();
        if n_active == 0 {
            break GoalCertRefineResult {
                bounds: cert,
                rounds_used,
                column_updates,
                converged: true,
            };
        }
        if rounds_used >= max_rounds {
            break GoalCertRefineResult {
                bounds: cert,
                rounds_used,
                column_updates,
                converged: false,
            };
        }
        let mut need_init = vec![false; m_rhs];
        let mut any_init = false;
        for col in 0..m_rhs {
            if active[col] && !have_dir[col] {
                need_init[col] = true;
                any_init = true;
                for i in 0..n {
                    working_r[i * m_rhs + col] = cert.residual[i * m_rhs + col];
                }
            }
        }
        if any_init {
            llt_apply(l_mat, &working_r, n, m_rhs, &need_init, &mut z)?;
            for col in 0..m_rhs {
                if !need_init[col] {
                    continue;
                }
                for i in 0..n {
                    p[i * m_rhs + col] = z[i * m_rhs + col];
                }
                rz[col] = column_dot(&working_r, &z, n, m_rhs, col);
                have_dir[col] = true;
            }
        }

        matvec_active(k_mat, &p, &mut q_mat, n, m_rhs, &active);
        for col in 0..m_rhs {
            if !active[col] {
                continue;
            }
            let pq = column_dot(&p, &q_mat, n, m_rhs, col);
            let alpha = if pq > 0.0 && rz[col].is_finite() {
                rz[col] / pq
            } else {
                0.0
            };
            if !alpha.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            for i in 0..n {
                let idx = i * m_rhs + col;
                x[idx] += alpha * p[idx];
                working_r[idx] -= alpha * q_mat[idx];
            }
            column_updates += 1;
        }
        llt_apply(l_mat, &working_r, n, m_rhs, &active, &mut z)?;
        for col in 0..m_rhs {
            if !active[col] {
                continue;
            }
            let rz_new = column_dot(&working_r, &z, n, m_rhs, col);
            let beta = if rz[col] != 0.0 && rz[col].is_finite() {
                rz_new / rz[col]
            } else {
                0.0
            };
            if !beta.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            for i in 0..n {
                let idx = i * m_rhs + col;
                p[idx] = z[idx] + beta * p[idx];
            }
            rz[col] = rz_new;
        }
        rounds_used += 1;
    };
    Ok(refined)
}

/// Apply `M^{-1} = (L L^T)^{-1}` to the active columns of a **column-major** RHS,
/// where `l_mat_cm` is column-major lower triangular (`L(i, j)` at `j * n + i`).
/// Both forward (AXPY) and backward (SIMD `dot2`) triangular solves operate with
/// 100% unit-stride contiguous memory access.
fn llt_apply_cm(
    l_mat_cm: &[f64],
    rhs_cm: &[f64],
    n: usize,
    m: usize,
    active: &[bool],
    out_cm: &mut [f64],
) -> Result<(), GoalCertError> {
    let mut z = vec![0.0; n];
    for col in 0..m {
        if !active[col] {
            continue;
        }
        z.copy_from_slice(&rhs_cm[col * n..(col + 1) * n]);
        for j in 0..n {
            let piv = l_mat_cm[j * n + j];
            if !piv.is_finite() || piv <= 0.0 {
                return Err(GoalCertError::PivotBreakdown(j));
            }
            if !z[j].is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            let zj = z[j] / piv;
            if !zj.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            z[j] = zj;
            let l_sub = &l_mat_cm[j * n + j + 1..(j + 1) * n];
            for (zi, &lij) in z[j + 1..].iter_mut().zip(l_sub.iter()) {
                *zi -= lij * zj;
            }
        }
        let x_col = &mut out_cm[col * n..(col + 1) * n];
        for i in (0..n).rev() {
            let l_sub = &l_mat_cm[i * n + i + 1..(i + 1) * n];
            let dot = dot2(l_sub, &x_col[i + 1..n]);
            let piv = l_mat_cm[i * n + i];
            let xi = (z[i] - dot) / piv;
            if !xi.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            x_col[i] = xi;
        }
    }
    Ok(())
}

fn matvec_active_cm(
    k_mat_cm: &[f64],
    p_cm: &[f64],
    q_cm: &mut [f64],
    n: usize,
    m: usize,
    active: &[bool],
) {
    for col in 0..m {
        let q_col = &mut q_cm[col * n..(col + 1) * n];
        if !active[col] {
            q_col.fill(0.0);
            continue;
        }
        let p_col = &p_cm[col * n..(col + 1) * n];
        gemv_dot2_colmajor(k_mat_cm, n, n, p_col, q_col);
    }
}

/// Goal-certified preconditioned CG on **column-major** `K`, `L`, and `B`
/// without any row-major transpose or column-copy overhead.
///
/// Uses unit-stride column-major triangular solves, SIMD `dot2` inner products,
/// cache-blocked column-major `gemv_dot2_colmajor` for `K * p`, and zero-copy
/// [`goal_cert_gp_posterior_colmajor`] certificates.
#[allow(clippy::too_many_arguments)]
pub fn goal_cert_pcg_refine_colmajor(
    k_mat_cm: &[f64],
    sigma2: &[f64],
    l_mat_cm: &[f64],
    b_mat_cm: &[f64],
    k_star_star: &[f64],
    tau_mu: f64,
    tau_var: f64,
    max_rounds: usize,
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertRefineResult, GoalCertError> {
    if n == 0 || m_rhs < 2 {
        return Err(GoalCertError::Shape);
    }
    let Some(nn) = n.checked_mul(n) else {
        return Err(GoalCertError::Shape);
    };
    let Some(nm) = n.checked_mul(m_rhs) else {
        return Err(GoalCertError::Shape);
    };
    if k_mat_cm.len() != nn
        || l_mat_cm.len() != nn
        || b_mat_cm.len() != nm
        || sigma2.len() != n
        || k_star_star.len() != m_rhs - 1
    {
        return Err(GoalCertError::Shape);
    }
    if !tau_mu.is_finite() || !tau_var.is_finite() || tau_mu < 0.0 || tau_var < 0.0 {
        return Err(GoalCertError::NonFinite);
    }
    first_pivot_breakdown(l_mat_cm, n)?;

    let mut x = vec![0.0; nm];
    let all_on = vec![true; m_rhs];
    llt_apply_cm(l_mat_cm, b_mat_cm, n, m_rhs, &all_on, &mut x)?;

    let mut p = vec![0.0; nm];
    let mut z = vec![0.0; nm];
    let mut q_mat = vec![0.0; nm];
    let mut working_r = vec![0.0; nm];
    let mut rz = vec![0.0; m_rhs];
    let mut have_dir = vec![false; m_rhs];
    let mut rounds_used = 0usize;
    let mut column_updates = 0usize;

    let refined = loop {
        let cert =
            goal_cert_gp_posterior_colmajor(k_mat_cm, b_mat_cm, &x, sigma2, k_star_star, n, m_rhs)?;
        let active = selective_active(&cert, tau_mu, tau_var);
        let n_active = active.iter().filter(|flag| **flag).count();
        if n_active == 0 {
            break GoalCertRefineResult {
                bounds: cert,
                rounds_used,
                column_updates,
                converged: true,
            };
        }
        if rounds_used >= max_rounds {
            break GoalCertRefineResult {
                bounds: cert,
                rounds_used,
                column_updates,
                converged: false,
            };
        }
        let mut need_init = vec![false; m_rhs];
        let mut any_init = false;
        for col in 0..m_rhs {
            if active[col] && !have_dir[col] {
                need_init[col] = true;
                any_init = true;
                working_r[col * n..(col + 1) * n]
                    .copy_from_slice(&cert.residual[col * n..(col + 1) * n]);
            }
        }
        if any_init {
            llt_apply_cm(l_mat_cm, &working_r, n, m_rhs, &need_init, &mut z)?;
            for col in 0..m_rhs {
                if !need_init[col] {
                    continue;
                }
                let r_col = &working_r[col * n..(col + 1) * n];
                let z_col = &z[col * n..(col + 1) * n];
                p[col * n..(col + 1) * n].copy_from_slice(z_col);
                rz[col] = dot2(r_col, z_col);
                have_dir[col] = true;
            }
        }

        matvec_active_cm(k_mat_cm, &p, &mut q_mat, n, m_rhs, &active);
        for col in 0..m_rhs {
            if !active[col] {
                continue;
            }
            let p_col = &p[col * n..(col + 1) * n];
            let q_col = &q_mat[col * n..(col + 1) * n];
            let pq = dot2(p_col, q_col);
            let alpha = if pq > 0.0 && rz[col].is_finite() {
                rz[col] / pq
            } else {
                0.0
            };
            if !alpha.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            let x_col = &mut x[col * n..(col + 1) * n];
            let r_col = &mut working_r[col * n..(col + 1) * n];
            for i in 0..n {
                x_col[i] += alpha * p_col[i];
                r_col[i] -= alpha * q_col[i];
            }
            column_updates += 1;
        }
        llt_apply_cm(l_mat_cm, &working_r, n, m_rhs, &active, &mut z)?;
        for col in 0..m_rhs {
            if !active[col] {
                continue;
            }
            let r_col = &working_r[col * n..(col + 1) * n];
            let z_col = &z[col * n..(col + 1) * n];
            let rz_new = dot2(r_col, z_col);
            let beta = if rz[col] != 0.0 && rz[col].is_finite() {
                rz_new / rz[col]
            } else {
                0.0
            };
            if !beta.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            let p_col = &mut p[col * n..(col + 1) * n];
            for i in 0..n {
                p_col[i] = z_col[i] + beta * p_col[i];
            }
            rz[col] = rz_new;
        }
        rounds_used += 1;
    };
    Ok(refined)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cholesky_lower(a: &[f64], n: usize) -> Vec<f64> {
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = a[i * n + j];
                for k in 0..j {
                    s -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    l[i * n + j] = sqrt_nonneg(s);
                } else {
                    l[i * n + j] = s / l[j * n + j];
                }
            }
        }
        l
    }

    fn chol_solve_col(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut z = vec![0.0; n];
        for i in 0..n {
            let mut s = b[i];
            for j in 0..i {
                s -= l[i * n + j] * z[j];
            }
            z[i] = s / l[i * n + i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = z[i];
            for j in (i + 1)..n {
                s -= l[j * n + i] * x[j];
            }
            x[i] = s / l[i * n + i];
        }
        x
    }

    #[test]
    fn loewner_interval_encloses_exact_posterior_and_halves_cauchy_schwarz() {
        // Construct a well-defined SPD RBF kernel + noise diagonal D = 1e-3 * I.
        let n = 12usize;
        let q = 3usize;
        let m_rhs = q + 1;
        let noise = 1.0e-3;
        let mut k_mat = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (i as f64 - j as f64) * 0.35;
                let base = (-0.5 * d * d).exp();
                k_mat[i * n + j] = if i == j { base + noise } else { base };
            }
        }
        let l = cholesky_lower(&k_mat, n);

        // Build RHS B = [y, k_*1, k_*2, k_*3] and prior self-covariances.
        let mut b_mat = vec![0.0; n * m_rhs];
        let mut k_star_diag = vec![0.0; q];
        for i in 0..n {
            b_mat[i * m_rhs] = ((i as f64) * 0.7).sin();
            for j in 0..q {
                let qx = 0.25 + (j as f64) * 1.4;
                let d = (i as f64) * 0.35 - qx;
                b_mat[i * m_rhs + (j + 1)] = (-0.5 * d * d).exp();
            }
        }
        for kss in k_star_diag.iter_mut().take(q) {
            *kss = 1.0 + noise;
        }

        // Exact solution X_true = K^{-1} B, and deliberately perturbed X_approx.
        let mut x_true = vec![0.0; n * m_rhs];
        let mut x_approx = vec![0.0; n * m_rhs];
        for c in 0..m_rhs {
            let b_col: Vec<f64> = (0..n).map(|i| b_mat[i * m_rhs + c]).collect();
            let x_col = chol_solve_col(&l, &b_col, n);
            for i in 0..n {
                x_true[i * m_rhs + c] = x_col[i];
                let perturb = 1.0e-4 * (((i * 7 + c * 13) % 11) as f64 - 5.0);
                x_approx[i * m_rhs + c] = x_col[i] + perturb;
            }
        }

        let noise_floor = vec![noise; n];
        let cert = goal_cert_gp_posterior(
            &k_mat,
            &b_mat,
            &x_approx,
            &noise_floor,
            &k_star_diag,
            n,
            m_rhs,
        )
        .expect("certificate must succeed");

        for (j, &k_diag) in k_star_diag.iter().enumerate().take(q) {
            let col = j + 1;
            let exact_mean: f64 = (0..n)
                .map(|i| b_mat[i * m_rhs] * x_true[i * m_rhs + col])
                .sum();
            let exact_var: f64 = k_diag
                - (0..n)
                    .map(|i| b_mat[i * m_rhs + col] * x_true[i * m_rhs + col])
                    .sum::<f64>();

            assert!(
                (exact_mean - cert.mean_center[j]).abs() <= cert.mean_half_width[j] * (1.0 + 1e-12),
                "query {j}: exact_mean={exact_mean} outside [{}, {}]",
                cert.mean_center[j] - cert.mean_half_width[j],
                cert.mean_center[j] + cert.mean_half_width[j]
            );
            assert!(
                exact_var >= cert.var_lo[j] - 1e-13 && exact_var <= cert.var_hi[j] + 1e-13,
                "query {j}: exact_var={exact_var} outside [{}, {}]",
                cert.var_lo[j],
                cert.var_hi[j]
            );
        }

        // Exact solve must collapse intervals to machine zero and mark 0 unfinished queries.
        let cert_exact = goal_cert_gp_posterior(
            &k_mat,
            &b_mat,
            &x_true,
            &noise_floor,
            &k_star_diag,
            n,
            m_rhs,
        )
        .expect("exact certificate must succeed");
        assert!(cert_exact.max_mean_half_width() < 1e-12);
        assert!(cert_exact.max_var_width() < 1e-12);
        assert!(cert_exact.unfinished_queries(1e-9, 1e-9).is_empty());
    }

    fn next_u(rng: &mut u64) -> f64 {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        ((*rng >> 11) as i64 - (1_i64 << 52)) as f64 / ((1_u64 << 52) as f64)
    }

    /// 4-atom joint energy-force SE kernel on inverse-distance descriptors.
    /// `n_cfg` configurations, 13 outputs each (1 energy + 12 forces).
    fn build_four_atom(n_cfg: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = n_cfg * 13;
        let d = 12usize;
        let n_pairs = 6usize;
        let pair_a = [0usize, 0, 0, 1, 1, 2];
        let pair_b = [1usize, 2, 3, 2, 3, 3];
        let sigma_f2 = 2.5;
        let inv_l2 = 1.0 / (0.65 * 0.65);
        let jitter_e = 1.0e-6;
        let jitter_f = 1.0e-5;
        let eq = [
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [0.9, 1.56, 0.0],
            [0.9, 0.52, 1.47],
        ];
        let mut rng = 0x517C_C1B7_2722_0A95_u64 ^ (n as u64);
        let mut u_desc = vec![0.0; n_cfg * n_pairs];
        let mut jac = vec![0.0; n_cfg * n_pairs * d];
        for c in 0..n_cfg {
            let mut pos = [[0.0; 3]; 4];
            for a in 0..4 {
                for q in 0..3 {
                    pos[a][q] = eq[a][q] + 0.22 * next_u(&mut rng);
                }
            }
            for p in 0..n_pairs {
                let (a, b) = (pair_a[p], pair_b[p]);
                let dx = pos[a][0] - pos[b][0];
                let dy = pos[a][1] - pos[b][1];
                let dz = pos[a][2] - pos[b][2];
                let r2 = dx * dx + dy * dy + dz * dz;
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r / r2;
                u_desc[c * n_pairs + p] = inv_r;
                let joff = (c * n_pairs + p) * d;
                jac[joff + 3 * a] = -dx * inv_r3;
                jac[joff + 3 * a + 1] = -dy * inv_r3;
                jac[joff + 3 * a + 2] = -dz * inv_r3;
                jac[joff + 3 * b] = dx * inv_r3;
                jac[joff + 3 * b + 1] = dy * inv_r3;
                jac[joff + 3 * b + 2] = dz * inv_r3;
            }
        }
        let mut y = vec![0.0; n];
        for (i, y_i) in y.iter_mut().enumerate() {
            let sign = if i & 1 == 1 { 1.0 } else { -1.0 };
            *y_i = 0.5 * next_u(&mut rng) + 0.1 * sign / (1.0 + 0.01 * (i as f64));
        }
        let mut k_mat = vec![0.0; n * n];
        for ci in 0..n_cfg {
            for cj in 0..=ci {
                let ui = &u_desc[ci * n_pairs..(ci + 1) * n_pairs];
                let uj = &u_desc[cj * n_pairs..(cj + 1) * n_pairs];
                let ji = &jac[ci * n_pairs * d..(ci + 1) * n_pairs * d];
                let jj = &jac[cj * n_pairs * d..(cj + 1) * n_pairs * d];
                let mut du = [0.0; 6];
                let mut d2 = 0.0;
                for p in 0..n_pairs {
                    du[p] = ui[p] - uj[p];
                    d2 += du[p] * du[p];
                }
                let kee = sigma_f2 * (-0.5 * inv_l2 * d2).exp();
                let ri0 = ci * 13;
                let rj0 = cj * 13;
                k_mat[ri0 * n + rj0] = kee;
                k_mat[rj0 * n + ri0] = kee;
                let mut g_u = [0.0; 6];
                for p in 0..n_pairs {
                    g_u[p] = kee * inv_l2 * du[p];
                }
                for dim in 0..d {
                    let mut vj = 0.0;
                    let mut vi = 0.0;
                    for p in 0..n_pairs {
                        vj += g_u[p] * jj[p * d + dim];
                        vi -= g_u[p] * ji[p * d + dim];
                    }
                    k_mat[ri0 * n + (rj0 + 1 + dim)] = vj;
                    k_mat[(rj0 + 1 + dim) * n + ri0] = vj;
                    if ci != cj {
                        k_mat[(ri0 + 1 + dim) * n + rj0] = vi;
                        k_mat[rj0 * n + (ri0 + 1 + dim)] = vi;
                    }
                }
                let mut h_jj = [[0.0; 12]; 6];
                for p in 0..n_pairs {
                    for dj in 0..d {
                        let mut dot = 0.0;
                        for q in 0..n_pairs {
                            dot += du[q] * jj[q * d + dj];
                        }
                        h_jj[p][dj] = kee * inv_l2 * (jj[p * d + dj] - inv_l2 * du[p] * dot);
                    }
                }
                for di in 0..d {
                    for dj in 0..d {
                        let mut v = 0.0;
                        for p in 0..n_pairs {
                            v += ji[p * d + di] * h_jj[p][dj];
                        }
                        k_mat[(ri0 + 1 + di) * n + (rj0 + 1 + dj)] = v;
                        if ci != cj {
                            k_mat[(rj0 + 1 + dj) * n + (ri0 + 1 + di)] = v;
                        }
                    }
                }
            }
        }
        let mut noise = vec![0.0; n];
        for i in 0..n {
            let jtr = if i % 13 == 0 { jitter_e } else { jitter_f };
            noise[i] = jtr;
            k_mat[i * n + i] += jtr;
        }
        for i in 0..n {
            for j in 0..i {
                let v = 0.5 * (k_mat[i * n + j] + k_mat[j * n + i]);
                k_mat[i * n + j] = v;
                k_mat[j * n + i] = v;
            }
        }
        (k_mat, y, noise)
    }

    #[test]
    fn four_atom_selective_pcg_encloses_and_skips_certified_columns() {
        let n_train_cfg = 5usize;
        let n = n_train_cfg * 13;
        let q_real = 13usize;
        let (k_all, y_all, noise_all) = build_four_atom(n_train_cfg + 1);
        let n_all = (n_train_cfg + 1) * 13;
        let mut k_train = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k_train[i * n + j] = k_all[i * n_all + j];
            }
        }
        let y: Vec<f64> = y_all[..n].to_vec();
        let sigma2: Vec<f64> = noise_all[..n].to_vec();
        for i in 0..n {
            assert!(
                sigma2[i] > 0.0 && sigma2[i] <= k_train[i * n + i],
                "Loewner floor must be the injected jitter and cannot exceed K_ii"
            );
        }
        let mut k_star_star = vec![0.0; q_real + 1];
        for q in 0..q_real {
            k_star_star[q] = k_all[(n + q) * n_all + (n + q)];
        }
        k_star_star[q_real] = 1.0;
        let m_rhs = q_real + 2;
        let mut b_mat = vec![0.0; n * m_rhs];
        for i in 0..n {
            b_mat[i * m_rhs] = y[i];
            for q in 0..q_real {
                b_mat[i * m_rhs + 1 + q] = k_all[i * n_all + (n + q)];
            }
        }

        let l_exact = cholesky_lower(&k_train, n);
        for i in 0..n {
            assert!(
                l_exact[i * n + i] > 0.0,
                "training covariance pivot {i} failed"
            );
        }
        let mut l_coarse = l_exact.clone();
        for v in &mut l_coarse {
            *v *= 0.5;
        }

        let mut broken = l_coarse.clone();
        broken[4 * n + 4] = 0.0;
        let err = goal_cert_pcg_refine(
            &k_train,
            &sigma2,
            &broken,
            &b_mat,
            &k_star_star,
            1e-6,
            1e-8,
            4,
            n,
            m_rhs,
        )
        .expect_err("zero pivot must be refused");
        assert_eq!(err, GoalCertError::PivotBreakdown(4));
        broken[4 * n + 4] = f64::NAN;
        let err = goal_cert_pcg_refine(
            &k_train,
            &sigma2,
            &broken,
            &b_mat,
            &k_star_star,
            1e-6,
            1e-8,
            4,
            n,
            m_rhs,
        )
        .expect_err("non-finite pivot must be refused");
        assert_eq!(err, GoalCertError::PivotBreakdown(4));

        let mut x_coarse = vec![0.0; n * m_rhs];
        for c in 0..m_rhs {
            let b_col: Vec<f64> = (0..n).map(|i| b_mat[i * m_rhs + c]).collect();
            let x_col = chol_solve_col(&l_coarse, &b_col, n);
            for i in 0..n {
                x_coarse[i * m_rhs + c] = x_col[i];
            }
        }
        let initial =
            goal_cert_gp_posterior(&k_train, &b_mat, &x_coarse, &sigma2, &k_star_star, n, m_rhs)
                .expect("initial certificate");
        assert!(
            initial.mean_half_width[..q_real].iter().any(|h| *h > 1e-6),
            "coarse factor must leave a real query unfinished"
        );
        assert!(initial.mean_half_width[q_real] < 1e-12);
        assert!(initial.var_width[q_real] < 1e-18);

        let tau_mu = 1.0e-6;
        let tau_var = 1.0e-8;
        let refined = goal_cert_pcg_refine(
            &k_train,
            &sigma2,
            &l_coarse,
            &b_mat,
            &k_star_star,
            tau_mu,
            tau_var,
            6,
            n,
            m_rhs,
        )
        .expect("selective refine");
        assert!(refined.converged);
        assert!(refined.rounds_used >= 1);
        assert!(refined.column_updates >= 1);
        assert!(
            refined.column_updates < refined.rounds_used * m_rhs,
            "already-certified zero query was updated: updates={} rounds={} m={}",
            refined.column_updates,
            refined.rounds_used,
            m_rhs
        );
        assert!(refined.bounds.max_mean_half_width() < tau_mu);
        assert!(refined.bounds.max_var_width() < tau_var);
        assert!(refined.bounds.max_mean_half_width() < initial.max_mean_half_width());
        assert!(
            refined
                .bounds
                .unfinished_queries(tau_mu, tau_var)
                .is_empty()
        );

        let mut x_ref = vec![0.0; n * m_rhs];
        for c in 0..m_rhs {
            let b_col: Vec<f64> = (0..n).map(|i| b_mat[i * m_rhs + c]).collect();
            let x_col = chol_solve_col(&l_exact, &b_col, n);
            for i in 0..n {
                x_ref[i * m_rhs + c] = x_col[i];
            }
        }
        for _ in 0..2 {
            let mut r = vec![0.0; n * m_rhs];
            for i in 0..n {
                for c in 0..m_rhs {
                    let mut s = 0.0;
                    for t in 0..n {
                        s += k_train[i * n + t] * x_ref[t * m_rhs + c];
                    }
                    r[i * m_rhs + c] = b_mat[i * m_rhs + c] - s;
                }
            }
            for c in 0..m_rhs {
                let r_col: Vec<f64> = (0..n).map(|i| r[i * m_rhs + c]).collect();
                let dx = chol_solve_col(&l_exact, &r_col, n);
                for i in 0..n {
                    x_ref[i * m_rhs + c] += dx[i];
                }
            }
        }
        for (j, &k_ss) in k_star_star.iter().enumerate() {
            let col = j + 1;
            let exact_mean: f64 = (0..n)
                .map(|i| b_mat[i * m_rhs] * x_ref[i * m_rhs + col])
                .sum();
            let exact_var: f64 = k_ss
                - (0..n)
                    .map(|i| b_mat[i * m_rhs + col] * x_ref[i * m_rhs + col])
                    .sum::<f64>();
            let half = refined.bounds.mean_half_width[j];
            let center = refined.bounds.mean_center[j];
            assert!(
                (exact_mean - center).abs() <= half * (1.0 + 1e-8) + 1e-8,
                "query {j}: exact_mean={exact_mean} center={center} half={half}"
            );
            assert!(
                exact_var >= refined.bounds.var_lo[j] - 1e-8
                    && exact_var <= refined.bounds.var_hi[j] + 1e-8,
                "query {j}: exact_var={exact_var} outside [{}, {}]",
                refined.bounds.var_lo[j],
                refined.bounds.var_hi[j]
            );
        }
    }

    #[test]
    fn outward_enclosure_covers_rounding_counterexamples() {
        let tie_x = -2.0f64.powi(-53);
        let tie =
            goal_cert_gp_posterior(&[1.0], &[1.0, 1.0], &[tie_x, tie_x], &[1.0], &[2.0], 1, 2)
                .expect("tie certificate");
        let tie_lo = tie.mean_center[0] - tie.mean_half_width[0];
        let tie_hi = tie.mean_center[0] + tie.mean_half_width[0];
        assert!(tie_lo <= 1.0 && 1.0 <= tie_hi, "tie upper {tie_hi}");
        assert!(tie.var_lo[0] <= 1.0 && 1.0 <= tie.var_hi[0]);

        let small = 1.0e-100;
        let under =
            goal_cert_gp_posterior(&[1.0], &[small, small], &[0.0, 0.0], &[1.0], &[1.0], 1, 2)
                .expect("underflow certificate");
        assert!(under.mean_half_width[0] > 0.0);
        let u_lo = under.mean_center[0] - under.mean_half_width[0];
        let u_hi = under.mean_center[0] + under.mean_half_width[0];
        let truth = small * small;
        assert!(u_lo <= truth && truth <= u_hi);

        let c = f64::from_bits(0x3fe0_0000_0000_0001);
        let b = [1.0, 1.0, c, c];
        let x = b;
        let var_case =
            goal_cert_gp_posterior(&[1.0, 0.0, 0.0, 1.0], &b, &x, &[1.0, 1.0], &[2.0], 2, 2)
                .expect("variance certificate");
        let below = f64::from_bits(0.75f64.to_bits() - 1);
        assert!(var_case.var_lo[0] <= below);
        assert!(var_case.var_hi[0] >= 0.75);
        assert!(var_case.var_width[0] > 0.0);

        let poison = goal_cert_gp_posterior(
            &[1.0, 0.0, 0.0, 1.0],
            &[0.0, 0.0, 1.0, 1.0],
            &[0.0, 0.0, 0.0, 0.0],
            &[1.0e-320, 1.0],
            &[1.0],
            2,
            2,
        )
        .expect("subnormal floor must not clamp the Gram to zero");
        assert!(poison.u_diag[0].is_finite() && poison.u_diag[0] >= 1.0);
        assert!(poison.mean_half_width[0].is_finite() && poison.mean_half_width[0] > 0.0);

        let zero = goal_cert_gp_posterior(&[1.0], &[0.0, 0.0], &[0.0, 0.0], &[1.0], &[1.0], 1, 2)
            .expect("zero column");
        assert_eq!(zero.mean_half_width[0], 0.0);
        assert_eq!(zero.var_width[0], 0.0);
        assert_eq!(zero.var_lo[0], 1.0);
        assert_eq!(zero.var_hi[0], 1.0);

        let mut nan_bounds = zero.clone();
        nan_bounds.mean_half_width[0] = f64::NAN;
        assert!(nan_bounds.max_mean_half_width().is_nan());
        assert_eq!(nan_bounds.unfinished_queries(1.0e-9, 1.0e-9), vec![0]);
    }

    #[test]
    fn goal_cert_colmajor_matches_rowmajor_posterior_and_pcg() {
        let n = 6usize;
        let q = 3usize;
        let m_rhs = q + 1;
        let mut k_rm = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (i as f64 - j as f64) * 0.45;
                k_rm[i * n + j] = (-0.5 * d * d).exp() + if i == j { 0.05 } else { 0.0 };
            }
        }
        let mut b_rm = vec![0.0; n * m_rhs];
        for i in 0..n {
            b_rm[i * m_rhs] = ((i + 1) as f64 * 0.7).sin();
            for j in 0..q {
                let d = (i as f64 - (j as f64 + 0.35)) * 0.45;
                b_rm[i * m_rhs + (j + 1)] = (-0.5 * d * d).exp();
            }
        }
        let k_star = vec![1.05; q];
        let noise = vec![0.05; n];

        let l_rm = cholesky_lower(&k_rm, n);
        // Perturbed preconditioner L_coarse so PCG performs >0 refinement rounds.
        let mut k_coarse = k_rm.clone();
        for i in 0..n {
            k_coarse[i * n + i] += 0.25;
        }
        let l_coarse_rm = cholesky_lower(&k_coarse, n);

        let mut x_approx_rm = vec![0.0; n * m_rhs];
        for c in 0..m_rhs {
            let b_col: Vec<f64> = (0..n).map(|i| b_rm[i * m_rhs + c]).collect();
            let x_col = chol_solve_col(&l_rm, &b_col, n);
            for i in 0..n {
                x_approx_rm[i * m_rhs + c] = x_col[i] + 1.0e-3 * ((i + c) as f64 - 2.0);
            }
        }

        let transpose = |src: &[f64], rows: usize, cols: usize| {
            let mut dst = vec![0.0; rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    dst[j * rows + i] = src[i * cols + j];
                }
            }
            dst
        };
        let k_cm = transpose(&k_rm, n, n);
        let b_cm = transpose(&b_rm, n, m_rhs);
        let x_cm = transpose(&x_approx_rm, n, m_rhs);
        let l_coarse_cm = transpose(&l_coarse_rm, n, n);

        let cert_rm =
            goal_cert_gp_posterior(&k_rm, &b_rm, &x_approx_rm, &noise, &k_star, n, m_rhs).unwrap();
        let cert_cm =
            goal_cert_gp_posterior_colmajor(&k_cm, &b_cm, &x_cm, &noise, &k_star, n, m_rhs)
                .unwrap();
        for j in 0..q {
            assert_eq!(
                cert_cm.mean_center[j].to_bits(),
                cert_rm.mean_center[j].to_bits()
            );
            assert_eq!(
                cert_cm.mean_half_width[j].to_bits(),
                cert_rm.mean_half_width[j].to_bits()
            );
            assert_eq!(cert_cm.var_lo[j].to_bits(), cert_rm.var_lo[j].to_bits());
            assert_eq!(cert_cm.var_hi[j].to_bits(), cert_rm.var_hi[j].to_bits());
            assert_eq!(
                cert_cm.var_width[j].to_bits(),
                cert_rm.var_width[j].to_bits()
            );
        }

        let ref_rm = goal_cert_pcg_refine(
            &k_rm,
            &noise,
            &l_coarse_rm,
            &b_rm,
            &k_star,
            1.0e-10,
            1.0e-10,
            24,
            n,
            m_rhs,
        )
        .unwrap();
        let ref_cm = goal_cert_pcg_refine_colmajor(
            &k_cm,
            &noise,
            &l_coarse_cm,
            &b_cm,
            &k_star,
            1.0e-10,
            1.0e-10,
            24,
            n,
            m_rhs,
        )
        .unwrap();
        assert!(ref_rm.converged && ref_cm.converged);
        assert!(ref_cm.rounds_used > 0);
        for j in 0..q {
            assert!((ref_cm.bounds.mean_center[j] - ref_rm.bounds.mean_center[j]).abs() < 1.0e-9);
            assert!(ref_cm.bounds.mean_half_width[j] <= 1.0e-10);
            assert!(ref_cm.bounds.var_width[j] <= 1.0e-10);
            assert!((ref_cm.bounds.var_lo[j] - ref_rm.bounds.var_lo[j]).abs() < 1.0e-9);
            assert!((ref_cm.bounds.var_hi[j] - ref_rm.bounds.var_hi[j]).abs() < 1.0e-9);
        }
    }
}
