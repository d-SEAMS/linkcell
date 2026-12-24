// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Frame norms, covariance, Kabsch alignment, RMSD, and distances.
//!
//! Covariance is an Ogita–Rump–Oishi `Sum2` (SIAM J. Sci. Comput. 2005,
//! <https://doi.org/10.1137/030601818>) over the nine products, widened to
//! AVX-512F chains so the TwoSum latency is hidden (Collange, Defour,
//! Graillat, Iakymchuk, Parallel Computing 2015,
//! <https://doi.org/10.1016/j.parco.2015.09.001>). Width-3 norms and pair
//! distances square and add in eight-wide registers, then take the square
//! root from the AVX-512F reciprocal estimate `VRSQRT14PD` plus two Newton
//! steps. That estimate is what beats a scalar hypot: on this microarchitecture
//! the IEEE square-root unit does not get faster as the vector widens.
//! RMSD sums those squares in eight independent chains and takes one square
//! root. Squares that would overflow or underflow use Blue's power-of-two
//! scaling (ACM TOMS 1978, <https://doi.org/10.1145/355769.355771>) with the
//! safe band of [`crate::blue_norm2`], and those lanes match `blue_norm2` bit
//! for bit. The 3×3 alignment uses the Kabsch determinant-sign guard (Acta
//! Cryst. A 1976 and 1978, <https://doi.org/10.1107/S0567739476001873>,
//! <https://doi.org/10.1107/S0567739478001680>) on a Jacobi eigen-decomposition
//! of `HᵀH`, which is the right-singular side of the SVD.

#![allow(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop)]

use crate::eft::Sum2;
use crate::siam::{NORM_SAFE_MAX, NORM_SAFE_MIN, blue_norm2, ldexp_f64};

#[derive(Clone, Copy)]
struct Acc {
    sum: f64,
    comp: f64,
}

impl Acc {
    const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    #[inline(always)]
    fn add_prod(&mut self, a: f64, b: f64) {
        let h = a * b;
        let r = a.mul_add(b, -h);
        let s = self.sum + h;
        let z = s - self.sum;
        let q = (self.sum - (s - z)) + (h - z);
        self.sum = s;
        self.comp += q + r;
    }

    #[inline(always)]
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    fn merge_parts(&mut self, hi: f64, lo: f64) {
        let s = self.sum + hi;
        let z = s - self.sum;
        let e = (self.sum - (s - z)) + (hi - z);
        self.sum = s;
        self.comp += e + lo;
    }

    #[inline(always)]
    fn value(self) -> f64 {
        self.sum + self.comp
    }
}

fn flat_rows(rows: &[[f64; 3]]) -> &[f64] {
    // A slice of `[f64; 3]` is a contiguous `f64` block.
    unsafe { core::slice::from_raw_parts(rows.as_ptr().cast::<f64>(), rows.len() * 3) }
}

fn in_band(max_abs: f64) -> bool {
    max_abs == 0.0 || (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&max_abs)
}

fn frexp_exp(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    let exp_raw = ((bits >> 52) & 0x7ff) as i32;
    if exp_raw == 0 {
        let norm = x.abs() * f64::from_bits(0x4350_0000_0000_0000);
        let e2 = ((norm.to_bits() >> 52) & 0x7ff) as i32;
        (e2 - 1022) - 54
    } else {
        exp_raw - 1022
    }
}

/// Unweighted RMSD `sqrt(mean_i |a_i - b_i|^2)`. Empty input is `0`.
///
/// Inside the Blue band the squares are summed in eight AVX-512 chains.
/// A difference outside that band is scaled before the sum and scaled back
/// after the root, so a separation of `1e200` stays finite.
#[must_use]
pub fn rmsd3(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let n = a.len();
    assert_eq!(b.len(), n, "rmsd3: frame lengths differ");
    if n == 0 {
        return 0.0;
    }
    let (max_abs, acc) = sumsq_diff(flat_rows(a), flat_rows(b));
    if acc.raw_sum().is_finite() && acc.raw_comp().is_finite() && in_band(max_abs) {
        return (acc.value().max(0.0) / n as f64).sqrt();
    }
    // The sum of squares of a 1e200 separation is not a finite f64. Scale,
    // take the root, then scale back, which is the RMSD itself.
    rmsd_scaled(a, b)
}

/// Weighted covariance `H[j][k] = sum_i w_i (a_i[j] - c_a[j]) (b_i[k] - c_b[k])`.
///
/// Pass zero centres for the uncentered product `sum_i w_i a_i[j] b_i[k]`.
#[must_use]
pub fn covariance3(
    a: &[[f64; 3]],
    b: &[[f64; 3]],
    w: &[f64],
    center_a: [f64; 3],
    center_b: [f64; 3],
) -> [[f64; 3]; 3] {
    let n = a.len();
    assert_eq!(b.len(), n, "covariance3: frame lengths differ");
    assert_eq!(w.len(), n, "covariance3: weight length differs");
    if n == 0 {
        return [[0.0; 3]; 3];
    }
    covariance_dispatch(a, b, w, center_a, center_b)
}

/// Result of a weighted Kabsch fit of `mobile` onto `reference`.
///
/// `rotation` is the row-form matrix used as
/// `moved = (mobile - center_mobile) * rotation + center_reference`.
/// It is `None` when the covariance has rank 0 or rank 1 under the supplied
/// tolerances: the axial spin is not chosen. `singular` is descending.
/// `rmsd` is the unweighted root-mean-square distance after that rigid motion.
#[derive(Clone, Debug)]
pub struct RigidFit {
    pub rotation: Option<[[f64; 3]; 3]>,
    pub singular: [f64; 3],
    pub rmsd: f64,
}

/// Weighted Kabsch superposition.
///
/// `moved` receives the superimposed mobile coordinates and must have the
/// same length as the frames. Weights are used as given (a library that
/// normalises them first keeps that normalisation).
pub fn kabsch3(
    reference: &[[f64; 3]],
    mobile: &[[f64; 3]],
    w: &[f64],
    moved: &mut [[f64; 3]],
    rank0_tol: f64,
    axis_tol: f64,
) -> RigidFit {
    let n = reference.len();
    assert_eq!(mobile.len(), n, "kabsch3: frame lengths differ");
    assert_eq!(w.len(), n, "kabsch3: weight length differs");
    assert_eq!(moved.len(), n, "kabsch3: output length differs");
    if n == 0 {
        return RigidFit {
            rotation: None,
            singular: [0.0; 3],
            rmsd: 0.0,
        };
    }
    let (cr, cm) = centroids(reference, mobile, w);
    let mut translate = |src: &[[f64; 3]], shift: [f64; 3]| {
        for (dst, p) in moved.iter_mut().zip(src.iter()) {
            *dst = [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]];
        }
    };
    if n < 2 {
        let shift = [cr[0] - cm[0], cr[1] - cm[1], cr[2] - cm[2]];
        translate(mobile, shift);
        return RigidFit {
            rotation: None,
            singular: [0.0; 3],
            rmsd: rmsd3(moved, reference),
        };
    }
    let h = covariance3(reference, mobile, w, cr, cm);
    let (rot, singular) = kabsch_rotation(&h, rank0_tol, axis_tol);
    let Some(rot) = rot else {
        let shift = [cr[0] - cm[0], cr[1] - cm[1], cr[2] - cm[2]];
        translate(mobile, shift);
        return RigidFit {
            rotation: None,
            singular,
            rmsd: rmsd3(moved, reference),
        };
    };
    for i in 0..n {
        let p = mobile[i];
        let d = [p[0] - cm[0], p[1] - cm[1], p[2] - cm[2]];
        let mut o = [0.0; 3];
        for k in 0..3 {
            o[k] = (d[0] * rot[0][k] + d[1] * rot[1][k]) + d[2] * rot[2][k] + cr[k];
        }
        moved[i] = o;
    }
    RigidFit {
        rotation: Some(rot),
        singular,
        rmsd: rmsd3(moved, reference),
    }
}

/// Euclidean norms of contiguous width-3 rows.
///
/// Rows outside the Blue band match [`blue_norm2`] bit for bit. A safe-band
/// row is the reciprocal-square-root estimate of an eight-wide sum of squares,
/// refined by two Newton steps, and stays within a few ulps. This is the
/// batched kernel behind [`crate::blue_norm2_rows`] when `cols == 3`.
pub fn norm2_rows3(data: &[f64], rows: usize, out: &mut [f64]) {
    assert_eq!(data.len(), rows * 3, "norm2_rows3: data length differs");
    assert_eq!(out.len(), rows, "norm2_rows3: output length differs");
    if rows == 0 {
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if rows >= 8
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512dq")
    {
        // Safety: the runtime check confirmed AVX-512F and AVX-512DQ.
        unsafe { norm2_rows3_avx512(data, rows, out) };
        return;
    }
    for r in 0..rows {
        out[r] = blue_norm2(&data[r * 3..r * 3 + 3]);
    }
}

fn sumsq_diff(a: &[f64], b: &[f64]) -> (f64, Sum2) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() >= 8
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512dq")
    {
        // Safety: the runtime check confirmed AVX-512F and AVX-512DQ.
        return unsafe { sumsq_diff_avx512(a, b) };
    }
    let mut acc = Sum2::new();
    let mut maxv = 0.0f64;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        let ad = d.abs();
        if ad > maxv {
            maxv = ad;
        }
        acc.add_prod(d, d);
    }
    (maxv, acc)
}

fn rmsd_scaled(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let mut maxv = 0.0f64;
    let mut nan = false;
    let mut inf = false;
    for i in 0..a.len() {
        for k in 0..3 {
            let d = a[i][k] - b[i][k];
            if d.is_nan() {
                nan = true;
            } else if d.is_infinite() {
                inf = true;
            } else if d.abs() > maxv {
                maxv = d.abs();
            }
        }
    }
    if nan {
        return f64::NAN;
    }
    if inf {
        return f64::INFINITY;
    }
    if maxv == 0.0 {
        return 0.0;
    }
    let exp = frexp_exp(maxv);
    let mut acc = Acc::new();
    for i in 0..a.len() {
        for k in 0..3 {
            let d = ldexp_f64(a[i][k] - b[i][k], -exp);
            acc.add_prod(d, d);
        }
    }
    let n = a.len() as f64;
    ldexp_f64((acc.value().max(0.0) / n).sqrt(), exp)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn sumsq_diff_avx512(a: &[f64], b: &[f64]) -> (f64, Sum2) {
    use core::arch::x86_64::{
        _mm512_add_pd, _mm512_andnot_pd, _mm512_cmp_pd_mask, _mm512_fmadd_pd, _mm512_loadu_pd,
        _mm512_max_pd, _mm512_reduce_add_pd, _mm512_reduce_max_pd, _mm512_set1_pd,
        _mm512_setzero_pd, _mm512_sub_pd,
    };
    // Eight independent chains. A single `sum += d * d` does not vectorise,
    // because that would change the addition order. The running maximum
    // decides the Blue fallback and rides along in the same loads.
    const UNORD_Q: i32 = 0x03;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut p = [_mm512_setzero_pd(); 8];
    let mut m = _mm512_setzero_pd();
    let sign = _mm512_set1_pd(-0.0);
    let mut nan = 0u8;
    let mut i = 0usize;
    while i + 64 <= n {
        for k in 0..8 {
            let d = _mm512_sub_pd(
                _mm512_loadu_pd(ap.add(i + 8 * k)),
                _mm512_loadu_pd(bp.add(i + 8 * k)),
            );
            m = _mm512_max_pd(m, _mm512_andnot_pd(sign, d));
            nan |= _mm512_cmp_pd_mask::<UNORD_Q>(d, d);
            p[k] = _mm512_fmadd_pd(d, d, p[k]);
        }
        i += 64;
    }
    while i + 8 <= n {
        let d = _mm512_sub_pd(_mm512_loadu_pd(ap.add(i)), _mm512_loadu_pd(bp.add(i)));
        m = _mm512_max_pd(m, _mm512_andnot_pd(sign, d));
        nan |= _mm512_cmp_pd_mask::<UNORD_Q>(d, d);
        p[0] = _mm512_fmadd_pd(d, d, p[0]);
        i += 8;
    }
    let mut s = p[0];
    for k in 1..8 {
        s = _mm512_add_pd(s, p[k]);
    }
    let mut sum = _mm512_reduce_add_pd(s);
    let mut maxv = _mm512_reduce_max_pd(m);
    while i < n {
        let d = unsafe { *ap.add(i) } - unsafe { *bp.add(i) };
        if d.is_nan() {
            nan = 1;
        }
        let ad = d.abs();
        if ad > maxv {
            maxv = ad;
        }
        sum += d * d;
        i += 1;
    }
    if nan != 0 {
        maxv = f64::NAN;
    }
    (maxv, Sum2::from_parts(sum, 0.0))
}

fn centroids(a: &[[f64; 3]], b: &[[f64; 3]], w: &[f64]) -> ([f64; 3], [f64; 3]) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: the runtime check confirmed FMA, so `mul_add` is one instruction.
        return unsafe { centroids_fma(a, b, w) };
    }
    centroids_scalar(a, b, w)
}

fn centroids_scalar(a: &[[f64; 3]], b: &[[f64; 3]], w: &[f64]) -> ([f64; 3], [f64; 3]) {
    let mut ca = [Acc::new(); 3];
    let mut cb = [Acc::new(); 3];
    for i in 0..a.len() {
        let wi = w[i];
        for k in 0..3 {
            ca[k].add_prod(wi, a[i][k]);
            cb[k].add_prod(wi, b[i][k]);
        }
    }
    (
        [ca[0].value(), ca[1].value(), ca[2].value()],
        [cb[0].value(), cb[1].value(), cb[2].value()],
    )
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
unsafe fn centroids_fma(a: &[[f64; 3]], b: &[[f64; 3]], w: &[f64]) -> ([f64; 3], [f64; 3]) {
    // The loop lives in this function so `mul_add` is `vfmadd`, not a libm call.
    let mut ca = [Acc::new(); 3];
    let mut cb = [Acc::new(); 3];
    for i in 0..a.len() {
        let wi = w[i];
        for k in 0..3 {
            ca[k].add_prod(wi, a[i][k]);
            cb[k].add_prod(wi, b[i][k]);
        }
    }
    (
        [ca[0].value(), ca[1].value(), ca[2].value()],
        [cb[0].value(), cb[1].value(), cb[2].value()],
    )
}

fn covariance_dispatch(
    a: &[[f64; 3]],
    b: &[[f64; 3]],
    w: &[f64],
    ca: [f64; 3],
    cb: [f64; 3],
) -> [[f64; 3]; 3] {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
        // Safety: the runtime check confirmed AVX-512F.
        return unsafe { covariance_avx512(a, b, w, ca, cb) };
    }
    covariance_scalar(a, b, w, ca, cb)
}

fn covariance_scalar(
    a: &[[f64; 3]],
    b: &[[f64; 3]],
    w: &[f64],
    ca: [f64; 3],
    cb: [f64; 3],
) -> [[f64; 3]; 3] {
    let mut acc = [[Acc::new(); 3]; 3];
    for i in 0..a.len() {
        let wi = w[i];
        let ai = [a[i][0] - ca[0], a[i][1] - ca[1], a[i][2] - ca[2]];
        let bi = [b[i][0] - cb[0], b[i][1] - cb[1], b[i][2] - cb[2]];
        for j in 0..3 {
            let left = wi * ai[j];
            for k in 0..3 {
                acc[j][k].add_prod(left, bi[k]);
            }
        }
    }
    let mut h = [[0.0; 3]; 3];
    for j in 0..3 {
        for k in 0..3 {
            h[j][k] = acc[j][k].value();
        }
    }
    h
}

fn kabsch_rotation(
    h: &[[f64; 3]; 3],
    rank0_tol: f64,
    axis_tol: f64,
) -> (Option<[[f64; 3]; 3]>, [f64; 3]) {
    let mut g = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            g[i][j] = h[0][i] * h[0][j] + h[1][i] * h[1][j] + h[2][i] * h[2][j];
        }
    }
    let (eval, evec) = jacobi_sym3(g);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| eval[j].total_cmp(&eval[i]));
    let singular = [
        eval[order[0]].max(0.0).sqrt(),
        eval[order[1]].max(0.0).sqrt(),
        eval[order[2]].max(0.0).sqrt(),
    ];
    if singular[0] <= rank0_tol || singular[1] <= axis_tol * singular[0] {
        return (None, singular);
    }
    let mut v = [[0.0; 3]; 3];
    for col in 0..3 {
        for row in 0..3 {
            v[row][col] = evec[row][order[col]];
        }
        let nrm = (v[0][col] * v[0][col] + v[1][col] * v[1][col] + v[2][col] * v[2][col]).sqrt();
        if nrm > 0.0 {
            for row in 0..3 {
                v[row][col] /= nrm;
            }
        }
    }
    let apply = |col: usize| -> [f64; 3] {
        [
            h[0][0] * v[0][col] + h[0][1] * v[1][col] + h[0][2] * v[2][col],
            h[1][0] * v[0][col] + h[1][1] * v[1][col] + h[1][2] * v[2][col],
            h[2][0] * v[0][col] + h[2][1] * v[1][col] + h[2][2] * v[2][col],
        ]
    };
    let unit = |vec: [f64; 3]| -> [f64; 3] {
        let nrm = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
        if nrm == 0.0 {
            vec
        } else {
            [vec[0] / nrm, vec[1] / nrm, vec[2] / nrm]
        }
    };
    let u0 = unit(apply(0));
    let raw1 = apply(1);
    let proj = u0[0] * raw1[0] + u0[1] * raw1[1] + u0[2] * raw1[2];
    let u1 = unit([
        raw1[0] - proj * u0[0],
        raw1[1] - proj * u0[1],
        raw1[2] - proj * u0[2],
    ]);
    let mut u2 = [
        u0[1] * u1[2] - u0[2] * u1[1],
        u0[2] * u1[0] - u0[0] * u1[2],
        u0[0] * u1[1] - u0[1] * u1[0],
    ];
    // Prefer the SVD column when the third singular value is resolved, and
    // keep the cross product for a planar frame where that column is noise.
    if singular[2] > 1e-14 * singular[0] {
        let raw2 = unit(apply(2));
        let sign = raw2[0] * u2[0] + raw2[1] * u2[1] + raw2[2] * u2[2];
        if sign < 0.0 {
            u2 = [-u2[0], -u2[1], -u2[2]];
        }
    }
    let mut u = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];
    let mut column = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            column[r][c] = u[r][0] * v[c][0] + u[r][1] * v[c][1] + u[r][2] * v[c][2];
        }
    }
    if det3(&column) < 0.0 {
        for r in 0..3 {
            u[r][2] = -u[r][2];
        }
        for r in 0..3 {
            for c in 0..3 {
                column[r][c] = u[r][0] * v[c][0] + u[r][1] * v[c][1] + u[r][2] * v[c][2];
            }
        }
    }
    let row = [
        [column[0][0], column[1][0], column[2][0]],
        [column[0][1], column[1][1], column[2][1]],
        [column[0][2], column[1][2], column[2][2]],
    ];
    (Some(row), singular)
}

fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Symmetric 3×3 Jacobi. Returns eigenvalues and eigenvectors in columns.
fn jacobi_sym3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            let app = a[p][p];
            let aqq = a[q][q];
            if apq == 0.0 || apq.abs() <= f64::EPSILON * (app.abs() + aqq.abs()) {
                continue;
            }
            let tau = (aqq - app) / (2.0 * apq);
            let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let mut old_p = [0.0; 3];
            let mut old_q = [0.0; 3];
            for r in 0..3 {
                old_p[r] = a[r][p];
                old_q[r] = a[r][q];
            }
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            for r in 0..3 {
                if r == p || r == q {
                    continue;
                }
                let np = c * old_p[r] - s * old_q[r];
                let nq = s * old_p[r] + c * old_q[r];
                a[r][p] = np;
                a[p][r] = np;
                a[r][q] = nq;
                a[q][r] = nq;
            }
            for r in 0..3 {
                let vp = v[r][p];
                let vq = v[r][q];
                v[r][p] = c * vp - s * vq;
                v[r][q] = s * vp + c * vq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn deinterleave3(
    a0: core::arch::x86_64::__m512d,
    a1: core::arch::x86_64::__m512d,
    a2: core::arch::x86_64::__m512d,
) -> (
    core::arch::x86_64::__m512d,
    core::arch::x86_64::__m512d,
    core::arch::x86_64::__m512d,
) {
    use core::arch::x86_64::{_mm512_permutex2var_pd, _mm512_setr_epi64};
    let tmpx = _mm512_permutex2var_pd(a0, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), a1);
    let x = _mm512_permutex2var_pd(tmpx, _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 10, 13), a2);
    let tmpy = _mm512_permutex2var_pd(a0, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), a1);
    let y = _mm512_permutex2var_pd(tmpy, _mm512_setr_epi64(0, 1, 2, 3, 4, 8, 11, 14), a2);
    let tmpz = _mm512_permutex2var_pd(a0, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), a1);
    let z = _mm512_permutex2var_pd(tmpz, _mm512_setr_epi64(0, 1, 2, 3, 4, 9, 12, 15), a2);
    (x, y, z)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(never)]
#[cold]
fn repair_norm3(x: f64, y: f64, z: f64) -> f64 {
    blue_norm2(&[x, y, z])
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn special3(x: f64, y: f64, z: f64) -> bool {
    let maxv = x.abs().max(y.abs()).max(z.abs());
    !x.is_finite() || !y.is_finite() || !z.is_finite() || !in_band(maxv)
}

/// Square root of `x*x + y*y + z*z` for eight lanes.
///
/// `VRSQRT14PD` plus two Newton steps. A zero sum stays zero. Callers that
/// see a non-finite lane, or a lane outside the Blue band, overwrite it.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hypot8(
    x: core::arch::x86_64::__m512d,
    y: core::arch::x86_64::__m512d,
    z: core::arch::x86_64::__m512d,
) -> core::arch::x86_64::__m512d {
    use core::arch::x86_64::{
        _mm512_cmpeq_pd_mask, _mm512_fmadd_pd, _mm512_fnmadd_pd, _mm512_mask_blend_pd,
        _mm512_mul_pd, _mm512_rsqrt14_pd, _mm512_set1_pd, _mm512_setzero_pd,
    };
    let sum = _mm512_fmadd_pd(x, x, _mm512_fmadd_pd(y, y, _mm512_mul_pd(z, z)));
    let zero = _mm512_setzero_pd();
    let half = _mm512_set1_pd(0.5);
    let three = _mm512_set1_pd(1.5);
    let mut r = _mm512_rsqrt14_pd(sum);
    for _ in 0..2 {
        let rr = _mm512_mul_pd(r, r);
        let h = _mm512_fnmadd_pd(_mm512_mul_pd(half, sum), rr, three);
        r = _mm512_mul_pd(r, h);
    }
    let s = _mm512_mul_pd(r, sum);
    let zmask = _mm512_cmpeq_pd_mask(sum, zero);
    _mm512_mask_blend_pd(zmask, s, zero)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn norm2_rows3_avx512(data: &[f64], rows: usize, out: &mut [f64]) {
    use core::arch::x86_64::{
        _mm512_andnot_pd, _mm512_cmp_pd_mask, _mm512_loadu_pd, _mm512_max_pd, _mm512_reduce_max_pd,
        _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
    };
    const UNORD_Q: i32 = 0x03;
    let ptr = data.as_ptr();
    let dst = out.as_mut_ptr();
    let sign = _mm512_set1_pd(-0.0);
    let mut m = _mm512_setzero_pd();
    let mut nan = 0u8;
    let mut i = 0usize;
    while i + 8 <= rows {
        let base = ptr.add(i * 3);
        let (x, y, z) = deinterleave3(
            _mm512_loadu_pd(base),
            _mm512_loadu_pd(base.add(8)),
            _mm512_loadu_pd(base.add(16)),
        );
        let ax = _mm512_andnot_pd(sign, x);
        let ay = _mm512_andnot_pd(sign, y);
        let az = _mm512_andnot_pd(sign, z);
        m = _mm512_max_pd(m, _mm512_max_pd(ax, _mm512_max_pd(ay, az)));
        nan |= _mm512_cmp_pd_mask::<UNORD_Q>(x, x);
        nan |= _mm512_cmp_pd_mask::<UNORD_Q>(y, y);
        nan |= _mm512_cmp_pd_mask::<UNORD_Q>(z, z);
        _mm512_storeu_pd(dst.add(i), hypot8(x, y, z));
        i += 8;
    }
    let mut maxv = _mm512_reduce_max_pd(m);
    while i < rows {
        let x = *ptr.add(i * 3);
        let y = *ptr.add(i * 3 + 1);
        let z = *ptr.add(i * 3 + 2);
        if x.is_nan() || y.is_nan() || z.is_nan() {
            nan = 1;
        }
        let ad = x.abs().max(y.abs()).max(z.abs());
        if ad > maxv {
            maxv = ad;
        }
        *dst.add(i) = (x * x + y * y + z * z).sqrt();
        i += 1;
    }
    if nan != 0 || !maxv.is_finite() || !in_band(maxv) {
        for r in 0..rows {
            let x = *ptr.add(r * 3);
            let y = *ptr.add(r * 3 + 1);
            let z = *ptr.add(r * 3 + 2);
            if special3(x, y, z) {
                *dst.add(r) = repair_norm3(x, y, z);
            }
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn covariance_avx512(
    a: &[[f64; 3]],
    b: &[[f64; 3]],
    w: &[f64],
    ca: [f64; 3],
    cb: [f64; 3],
) -> [[f64; 3]; 3] {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd,
        _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };
    #[inline(always)]
    unsafe fn prod(p: &mut __m512d, c: &mut __m512d, left: __m512d, right: __m512d) {
        let h = _mm512_mul_pd(left, right);
        let r = _mm512_fmsub_pd(left, right, h);
        let s = _mm512_add_pd(*p, h);
        let z = _mm512_sub_pd(s, *p);
        let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(s, z)), _mm512_sub_pd(h, z));
        *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
        *p = s;
    }
    let n = a.len();
    let mut p = [_mm512_setzero_pd(); 9];
    let mut c = [_mm512_setzero_pd(); 9];
    let ap = a.as_ptr().cast::<f64>();
    let bp = b.as_ptr().cast::<f64>();
    let cax = _mm512_set1_pd(ca[0]);
    let cay = _mm512_set1_pd(ca[1]);
    let caz = _mm512_set1_pd(ca[2]);
    let cbx = _mm512_set1_pd(cb[0]);
    let cby = _mm512_set1_pd(cb[1]);
    let cbz = _mm512_set1_pd(cb[2]);
    let mut i = 0usize;
    while i + 8 <= n {
        let (ax, ay, az) = deinterleave3(
            _mm512_loadu_pd(ap.add(i * 3)),
            _mm512_loadu_pd(ap.add(i * 3 + 8)),
            _mm512_loadu_pd(ap.add(i * 3 + 16)),
        );
        let (bx, by, bz) = deinterleave3(
            _mm512_loadu_pd(bp.add(i * 3)),
            _mm512_loadu_pd(bp.add(i * 3 + 8)),
            _mm512_loadu_pd(bp.add(i * 3 + 16)),
        );
        let ax = _mm512_sub_pd(ax, cax);
        let ay = _mm512_sub_pd(ay, cay);
        let az = _mm512_sub_pd(az, caz);
        let bx = _mm512_sub_pd(bx, cbx);
        let by = _mm512_sub_pd(by, cby);
        let bz = _mm512_sub_pd(bz, cbz);
        let wv = _mm512_loadu_pd(w.as_ptr().add(i));
        let tx = _mm512_mul_pd(wv, ax);
        let ty = _mm512_mul_pd(wv, ay);
        let tz = _mm512_mul_pd(wv, az);
        prod(&mut p[0], &mut c[0], tx, bx);
        prod(&mut p[1], &mut c[1], tx, by);
        prod(&mut p[2], &mut c[2], tx, bz);
        prod(&mut p[3], &mut c[3], ty, bx);
        prod(&mut p[4], &mut c[4], ty, by);
        prod(&mut p[5], &mut c[5], ty, bz);
        prod(&mut p[6], &mut c[6], tz, bx);
        prod(&mut p[7], &mut c[7], tz, by);
        prod(&mut p[8], &mut c[8], tz, bz);
        i += 8;
    }
    let mut acc = [[Acc::new(); 3]; 3];
    let mut ps = [0.0f64; 8];
    let mut cs = [0.0f64; 8];
    for t in 0..9 {
        _mm512_storeu_pd(ps.as_mut_ptr(), p[t]);
        _mm512_storeu_pd(cs.as_mut_ptr(), c[t]);
        let cell = &mut acc[t / 3][t % 3];
        for k in 0..8 {
            cell.merge_parts(ps[k], cs[k]);
        }
    }
    while i < n {
        let wi = w[i];
        let ai = [a[i][0] - ca[0], a[i][1] - ca[1], a[i][2] - ca[2]];
        let bi = [b[i][0] - cb[0], b[i][1] - cb[1], b[i][2] - cb[2]];
        for j in 0..3 {
            let left = wi * ai[j];
            for k in 0..3 {
                acc[j][k].add_prod(left, bi[k]);
            }
        }
        i += 1;
    }
    let mut h = [[0.0; 3]; 3];
    for j in 0..3 {
        for k in 0..3 {
            h[j][k] = acc[j][k].value();
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repro::ReproAcc;
    use alloc::vec;
    use alloc::vec::Vec;

    fn cloud(n: usize, seed: u64) -> Vec<[f64; 3]> {
        let mut s = seed;
        let mut r = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 10.0 - 5.0
        };
        (0..n).map(|_| [r(), r(), r()]).collect()
    }

    #[test]
    fn width3_rows_match_blue_norm2_bits() {
        let mut data = Vec::new();
        for i in 0..40 {
            let scale = match i {
                5 => 1e200,
                6 => 1e-200,
                7 => 0.0,
                8 => 1e100,
                10 => 1e-100,
                _ => 1.0,
            };
            data.extend_from_slice(&[
                scale * (i as f64).sin(),
                scale * (i as f64).cos(),
                scale * 0.5,
            ]);
        }
        data[3 * 9] = f64::NAN;
        let rows = data.len() / 3;
        let mut out = vec![0.0; rows];
        norm2_rows3(&data, rows, &mut out);
        for r in 0..rows {
            let row = &data[r * 3..r * 3 + 3];
            let reference = blue_norm2(row);
            let special = row
                .iter()
                .any(|v| !v.is_finite() || !(v.abs() == 0.0 || in_band(v.abs())));
            if special || reference == 0.0 {
                assert_eq!(out[r].to_bits(), reference.to_bits(), "row {r}");
            } else {
                let rel = (out[r] - reference).abs() / reference;
                assert!(rel <= 4.0 * f64::EPSILON, "row {r} rel {rel}");
            }
        }
    }

    #[test]
    fn rmsd_of_huge_coordinates_matches_scaled_reference() {
        let a = [[1e200, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let b = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let got = rmsd3(&a, &b);
        let expect = 1e200 / 2.0f64.sqrt();
        assert!(got.is_finite());
        assert!((got - expect).abs() / expect < 1e-12, "got {got}");
    }

    #[test]
    fn rmsd_of_ordinary_frames_stays_near_the_exact_sum() {
        let a = cloud(300, 21);
        let b = cloud(300, 22);
        let mut acc = ReproAcc::new();
        for i in 0..a.len() {
            for k in 0..3 {
                let d = a[i][k] - b[i][k];
                acc.add_prod(d, d);
            }
        }
        let reference = (acc.finalize().max(0.0) / a.len() as f64).sqrt();
        let got = rmsd3(&a, &b);
        let rel = (got - reference).abs() / reference;
        assert!(rel <= 1e-12, "rel {rel} got {got} ref {reference}");
    }

    #[test]
    fn covariance_matches_repro_accumulator() {
        let a = cloud(33, 8);
        let b = cloud(33, 9);
        let w: Vec<f64> = (0..33).map(|i| 0.2 + (i as f64) * 0.01).collect();
        let h = covariance3(&a, &b, &w, [0.0; 3], [0.0; 3]);
        for j in 0..3 {
            for k in 0..3 {
                let mut acc = ReproAcc::new();
                for i in 0..a.len() {
                    acc.add_prod(w[i] * a[i][j], b[i][k]);
                }
                let exact = acc.finalize();
                let err = (h[j][k] - exact).abs();
                let scale = exact.abs().max(1.0);
                assert!(
                    err <= scale * 8.0 * f64::EPSILON,
                    "H[{j}][{k}] got {} exact {exact} err {err}",
                    h[j][k]
                );
            }
        }
    }

    #[test]
    fn kabsch_recovers_a_right_handed_rotation() {
        let reference = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.4, 0.7],
        ];
        // 90 degrees about z, then a translation: (x, y, z) -> (-y, x, z) + (1, 2, 3).
        let mobile: Vec<[f64; 3]> = reference
            .iter()
            .map(|p| [-p[1] + 1.0, p[0] + 2.0, p[2] + 3.0])
            .collect();
        let w = [0.2; 5];
        let mut moved = [[0.0; 3]; 5];
        let fit = kabsch3(&reference, &mobile, &w, &mut moved, 1e-12, 1e-8);
        let rot = fit.rotation.expect("full rank");
        assert!(fit.rmsd < 1e-12, "rmsd {}", fit.rmsd);
        let det = det3(&[
            [rot[0][0], rot[1][0], rot[2][0]],
            [rot[0][1], rot[1][1], rot[2][1]],
            [rot[0][2], rot[1][2], rot[2][2]],
        ]);
        assert!((det - 1.0).abs() < 1e-9, "det {det}");
        for (got, want) in moved.iter().zip(reference.iter()) {
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn kabsch_leaves_a_collinear_frame_without_a_rotation() {
        let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let mobile = [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]];
        let w = [1.0 / 3.0; 3];
        let mut moved = [[0.0; 3]; 3];
        let fit = kabsch3(&reference, &mobile, &w, &mut moved, 1e-12, 1e-8);
        assert!(fit.rotation.is_none());
        assert!(fit.singular[1] <= 1e-8 * fit.singular[0]);
    }

    #[test]
    fn four_chain_norm_stays_inside_the_blue_band_contract() {
        let v: Vec<f64> = (0..257).map(|i| ((i as f64) * 0.37).sin() * 3.5).collect();
        let got = blue_norm2(&v);
        let mut acc = ReproAcc::new();
        for &x in &v {
            acc.add_prod(x, x);
        }
        let reference = acc.finalize().max(0.0).sqrt();
        let rel = (got - reference).abs() / reference;
        assert!(
            rel <= 4.0 * f64::EPSILON,
            "rel {rel} got {got} ref {reference}"
        );
    }
}
