// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Frame reductions used by an operation library: weighted centers, kinetic
//! energy, covariance, RMSD, Euclidean distances, a 3×3 determinant, minimum
//! image, and a Kabsch rotation.
//!
//! The arithmetic is an Ogita–Rump–Oishi `Dot2` (TwoSum plus an FMA product
//! residual) evaluated eight-wide on AVX-512, which is the same error-free
//! transformation as [`crate::dot2`]. Distances use that sum of squares when
//! it is free next to the square root, and a reciprocal-square-root estimate
//! that is kept only when its residual is inside one unit in the last place
//! of the radicand; any other lane uses a correctly rounded square root.
//! The 3×3 determinant is an FMA cofactor expansion with a Higham-style
//! forward bound. The rotation is Horn's quaternion, with the 4×4 symmetric
//! eigenproblem solved by Jacobi, instead of a general SVD.
//!
//! References:
//! Ogita, Rump, Oishi, SIAM J. Sci. Comput. 26 (2005), doi:10.1137/030601818.
//! Higham, Accuracy and Stability of Numerical Algorithms, SIAM.
//! Kabsch, Acta Cryst. A32 (1976), doi:10.1107/S0567739476001879.
//! Horn, J. Opt. Soc. Am. A 4 (1987), doi:10.1364/JOSAA.4.000629.
//! Blue, ACM TOMS 4 (1978), doi:10.1145/355769.355771.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::eft::{Sum2, two_sum};

/// Proper rotation, moved rows, and unweighted RMSD.
#[derive(Clone, Debug)]
pub struct Rigid3 {
    /// Right-multiplier of centered mobile rows. `None` when the covariance
    /// rank is 0 or 1: the axial spin is not chosen.
    pub rotation: Option<[[f64; 3]; 3]>,
    pub moved: Vec<[f64; 3]>,
    /// `sqrt(mean_i |moved_i - reference_i|^2)`.
    pub rmsd: f64,
}

#[inline]
fn assert_same(n: usize, m: usize, what: &str) {
    assert_eq!(n, m, "{what}");
}

/// `out[k] = Dot2(w, r[:, k])`.
pub fn centroid2(w: &[f64], r: &[[f64; 3]]) -> [f64; 3] {
    assert_same(w.len(), r.len(), "centroid2: weights and rows differ");
    if r.is_empty() {
        return [0.0; 3];
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx512f") {
        // Safety: AVX-512F is present.
        return unsafe { avx::centroid_avx512(w, r) };
    }
    centroid_scalar(w, r)
}

/// `sum_i 0.5 m_i |v_i|^2` with a Dot2 sum of FMA local energies.
pub fn kinetic2(m: &[f64], v: &[[f64; 3]]) -> f64 {
    assert_same(m.len(), v.len(), "kinetic2: masses and velocities differ");
    if m.is_empty() {
        return 0.0;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx512f") {
        return unsafe { avx::kinetic_avx512(m, v) };
    }
    kinetic_scalar(m, v)
}

/// Row-major `H_jk = Dot2` of `w_i * a_i[j] * b_i[k]`.
pub fn covariance2(w: &[f64], a: &[[f64; 3]], b: &[[f64; 3]]) -> [f64; 9] {
    assert_same(w.len(), a.len(), "covariance2: weights and rows differ");
    assert_same(a.len(), b.len(), "covariance2: the two frames differ");
    if a.is_empty() {
        return [0.0; 9];
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx512f") {
        return unsafe { avx::cov_avx512(w, a, b) };
    }
    cov_scalar(w, a, b)
}

/// `Dot2` of `|a_i - b_i|^2` over the three axes.
pub fn sumsq_diff2(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_same(a.len(), b.len(), "sumsq_diff2: the two frames differ");
    if a.is_empty() {
        return 0.0;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx512f") {
        return unsafe { avx::sumsq_avx512(a, b) };
    }
    sumsq_scalar(a, b)
}

/// FMA cofactor determinant of a row-major 3×3 matrix.
pub fn det3(m: &[f64; 9]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("fma") {
        return unsafe { det3_fma(m) };
    }
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// [`det3`] and a forward absolute error bound (Higham's `γ` model).
pub fn det3_bound(m: &[f64; 9]) -> (f64, f64) {
    let value = det3(m);
    let t0 = m[4].abs() * m[8].abs() + m[5].abs() * m[7].abs();
    let t1 = m[3].abs() * m[8].abs() + m[5].abs() * m[6].abs();
    let t2 = m[3].abs() * m[7].abs() + m[4].abs() * m[6].abs();
    let mag = m[0].abs() * t0 + m[1].abs() * t1 + m[2].abs() * t2;
    // Six multiplications and five additions, counted conservatively.
    let u = f64::EPSILON * 0.5;
    let g = 12.0 * u / (1.0 - 12.0 * u);
    (value, g * mag)
}

/// Inverse of a row-major 3×3 matrix, or `None` when the determinant is zero
/// or non-finite.
pub fn inv3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let (d, bound) = det3_bound(m);
    if !d.is_finite() || d.abs() <= bound {
        return None;
    }
    let inv_d = 1.0 / d;
    // Cofactors, transposed (adjugate).
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = m[2] * m[7] - m[1] * m[8];
    let c02 = m[1] * m[5] - m[2] * m[4];
    let c10 = m[5] * m[6] - m[3] * m[8];
    let c11 = m[0] * m[8] - m[2] * m[6];
    let c12 = m[2] * m[3] - m[0] * m[5];
    let c20 = m[3] * m[7] - m[4] * m[6];
    let c21 = m[1] * m[6] - m[0] * m[7];
    let c22 = m[0] * m[4] - m[1] * m[3];
    Some([
        c00 * inv_d,
        c01 * inv_d,
        c02 * inv_d,
        c10 * inv_d,
        c11 * inv_d,
        c12 * inv_d,
        c20 * inv_d,
        c21 * inv_d,
        c22 * inv_d,
    ])
}

/// Weighted Kabsch fit of `mobile` onto `reference`. Weights are used as
/// given (already normalised by the caller). RMSD is unweighted.
pub fn kabsch3(reference: &[[f64; 3]], mobile: &[[f64; 3]], w: &[f64]) -> Rigid3 {
    assert_same(reference.len(), mobile.len(), "kabsch3: frames differ");
    assert_same(reference.len(), w.len(), "kabsch3: weights differ");
    let n = reference.len();
    let cr = centroid2(w, reference);
    let cm = centroid2(w, mobile);
    let mut rr = Vec::with_capacity(n);
    let mut mm = Vec::with_capacity(n);
    for i in 0..n {
        rr.push([
            reference[i][0] - cr[0],
            reference[i][1] - cr[1],
            reference[i][2] - cr[2],
        ]);
        mm.push([
            mobile[i][0] - cm[0],
            mobile[i][1] - cm[1],
            mobile[i][2] - cm[2],
        ]);
    }
    let translate = |pts: &[[f64; 3]]| -> Vec<[f64; 3]> {
        pts.iter()
            .map(|p| [p[0] + cr[0], p[1] + cr[1], p[2] + cr[2]])
            .collect()
    };
    if n < 2 {
        let moved = translate(&mm);
        return Rigid3 {
            rotation: None,
            rmsd: rmsd_of(&moved, reference),
            moved,
        };
    }
    let h = covariance2(w, &rr, &mm);
    let Some(rot) = rotation_from_cov(&h) else {
        let moved = translate(&mm);
        return Rigid3 {
            rotation: None,
            rmsd: rmsd_of(&moved, reference),
            moved,
        };
    };
    let apply = |rot: &[[f64; 3]; 3]| -> Vec<[f64; 3]> {
        mm.iter()
            .map(|p| {
                [
                    (p[0] * rot[0][0] + p[1] * rot[1][0]) + p[2] * rot[2][0] + cr[0],
                    (p[0] * rot[0][1] + p[1] * rot[1][1]) + p[2] * rot[2][1] + cr[1],
                    (p[0] * rot[0][2] + p[1] * rot[1][2]) + p[2] * rot[2][2] + cr[2],
                ]
            })
            .collect()
    };
    let rot_t = [
        [rot[0][0], rot[1][0], rot[2][0]],
        [rot[0][1], rot[1][1], rot[2][1]],
        [rot[0][2], rot[1][2], rot[2][2]],
    ];
    let moved_r = apply(&rot);
    let moved_t = apply(&rot_t);
    let (rotation, moved) = if sumsq_diff2(&moved_r, reference) <= sumsq_diff2(&moved_t, reference)
    {
        (rot, moved_r)
    } else {
        (rot_t, moved_t)
    };
    let rmsd = rmsd_of(&moved, reference);
    Rigid3 {
        rotation: Some(rotation),
        moved,
        rmsd,
    }
}

fn rmsd_of(moved: &[[f64; 3]], reference: &[[f64; 3]]) -> f64 {
    let n = moved.len();
    if n == 0 {
        return 0.0;
    }
    (sumsq_diff2(moved, reference) / n as f64).sqrt()
}

fn centroid_scalar(w: &[f64], r: &[[f64; 3]]) -> [f64; 3] {
    let mut acc = [Sum2::new(); 3];
    for (p, &wt) in r.iter().zip(w.iter()) {
        for k in 0..3 {
            acc[k].add_prod(wt, p[k]);
        }
    }
    [acc[0].value(), acc[1].value(), acc[2].value()]
}

fn kinetic_scalar(m: &[f64], v: &[[f64; 3]]) -> f64 {
    let mut acc = Sum2::new();
    for (&mass, p) in m.iter().zip(v.iter()) {
        let half = 0.5 * mass;
        for k in 0..3 {
            let (h, r) = prod(p[k], p[k]);
            let (s, e) = prod(half, h);
            acc.add(s);
            acc.add(e);
            let (s2, e2) = prod(half, r);
            acc.add(s2);
            acc.add(e2);
        }
    }
    acc.value()
}

fn cov_scalar(w: &[f64], a: &[[f64; 3]], b: &[[f64; 3]]) -> [f64; 9] {
    let mut acc = [Sum2::new(); 9];
    for i in 0..a.len() {
        for j in 0..3 {
            for k in 0..3 {
                let (h, e) = prod(a[i][j], b[i][k]);
                let (s, r) = prod(w[i], h);
                acc[j * 3 + k].add(s);
                acc[j * 3 + k].add(r);
                let (s2, r2) = prod(w[i], e);
                acc[j * 3 + k].add(s2);
                acc[j * 3 + k].add(r2);
            }
        }
    }
    let mut h = [0.0; 9];
    for (dst, a) in h.iter_mut().zip(acc.iter()) {
        *dst = a.value();
    }
    h
}

fn sumsq_scalar(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let mut acc = Sum2::new();
    for i in 0..a.len() {
        for k in 0..3 {
            let d = a[i][k] - b[i][k];
            acc.add_prod(d, d);
        }
    }
    acc.value()
}

#[inline]
fn prod(a: f64, b: f64) -> (f64, f64) {
    let h = a * b;
    (h, a.mul_add(b, -h))
}

const RANK0_TOL: f64 = 1e-12;
const AXIS_RANK_TOL: f64 = 1e-8;

fn rotation_from_cov(h: &[f64; 9]) -> Option<[[f64; 3]; 3]> {
    let mut g = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += h[k * 3 + i] * h[k * 3 + j];
            }
            g[i * 3 + j] = s;
        }
    }
    let (eig, _) = jacobi_sym3(&g);
    let mut s = [
        eig[0].abs().sqrt(),
        eig[1].abs().sqrt(),
        eig[2].abs().sqrt(),
    ];
    s.sort_by(|a, b| b.total_cmp(a));
    if s[0] <= RANK0_TOL || s[1] <= AXIS_RANK_TOL * s[0] {
        return None;
    }
    let mut n = horn_matrix(h);
    let (vals, vecs) = jacobi_sym4(&mut n);
    let mut best = 0usize;
    for i in 1..4 {
        if vals[i] > vals[best] {
            best = i;
        }
    }
    let q = [vecs[best], vecs[4 + best], vecs[8 + best], vecs[12 + best]];
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !(norm > 0.0) {
        return None;
    }
    let (w, x, y, z) = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
    // Column rotation, then transposed so it multiplies row vectors on the right.
    let col = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    // `col` is the column-vector rotation. Row vectors are multiplied on the
    // right by its transpose, which is `col` indexed as [column][row] below
    // only when that orientation matches the fit. The caller multiplies
    // `p[row] * rot[row][col]`. Horn's eigenvector rotates the mobile columns
    // onto the reference, so the right-multiplier is the transpose.
    Some([
        [col[0][0], col[1][0], col[2][0]],
        [col[0][1], col[1][1], col[2][1]],
        [col[0][2], col[1][2], col[2][2]],
    ])
}

fn horn_matrix(h: &[f64; 9]) -> [f64; 16] {
    let (hxx, hxy, hxz) = (h[0], h[1], h[2]);
    let (hyx, hyy, hyz) = (h[3], h[4], h[5]);
    let (hzx, hzy, hzz) = (h[6], h[7], h[8]);
    // Quaternion order (w, x, y, z). The skew entries are
    // (H_yz - H_zy, H_zx - H_xz, H_xy - H_yx), matching Horn's N.
    let cx = hyz - hzy;
    let cy = hzx - hxz;
    let cz = hxy - hyx;
    [
        hxx + hyy + hzz,
        cx,
        cy,
        cz,
        cx,
        hxx - hyy - hzz,
        hxy + hyx,
        hxz + hzx,
        cy,
        hxy + hyx,
        -hxx + hyy - hzz,
        hyz + hzy,
        cz,
        hxz + hzx,
        hyz + hzy,
        -hxx - hyy + hzz,
    ]
}

/// Eigenvalues and row-major eigenvectors (columns) of a symmetric 3×3.
fn jacobi_sym3(g: &[f64; 9]) -> ([f64; 3], [f64; 9]) {
    let mut a = [0.0; 16];
    a[0] = g[0];
    a[1] = g[1];
    a[2] = g[2];
    a[4] = g[3];
    a[5] = g[4];
    a[6] = g[5];
    a[8] = g[6];
    a[9] = g[7];
    a[10] = g[8];
    let mut n = a;
    // Only the leading 3×3 is meaningful; the Jacobi below is specialised.
    let mut v = [0.0; 9];
    v[0] = 1.0;
    v[4] = 1.0;
    v[8] = 1.0;
    for _ in 0..8 {
        for p in 0..3 {
            for q in (p + 1)..3 {
                let apq = n[p * 4 + q];
                let app = n[p * 4 + p];
                let aqq = n[q * 4 + q];
                if apq == 0.0 || apq.abs() <= 1e-20 * (app.abs() + aqq.abs()) {
                    continue;
                }
                let (c, s) = jacobi_cs(app, aqq, apq);
                rotate4(&mut n, p, q, c, s);
                rotate_vec3(&mut v, p, q, c, s);
            }
        }
    }
    ([n[0], n[5], n[10]], v)
}

fn jacobi_sym4(a: &mut [f64; 16]) -> ([f64; 4], [f64; 16]) {
    let mut v = [0.0; 16];
    v[0] = 1.0;
    v[5] = 1.0;
    v[10] = 1.0;
    v[15] = 1.0;
    for _ in 0..12 {
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p * 4 + q];
                let app = a[p * 4 + p];
                let aqq = a[q * 4 + q];
                if apq == 0.0 || apq.abs() <= 1e-20 * (app.abs() + aqq.abs()) {
                    continue;
                }
                let (c, s) = jacobi_cs(app, aqq, apq);
                rotate4(a, p, q, c, s);
                rotate_vec4(&mut v, p, q, c, s);
            }
        }
    }
    ([a[0], a[5], a[10], a[15]], v)
}

fn jacobi_cs(app: f64, aqq: f64, apq: f64) -> (f64, f64) {
    let tau = (aqq - app) / (2.0 * apq);
    let t = if tau >= 0.0 {
        1.0 / (tau + (1.0 + tau * tau).sqrt())
    } else {
        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
    };
    let c = 1.0 / (1.0 + t * t).sqrt();
    (c, t * c)
}

fn rotate4(a: &mut [f64; 16], p: usize, q: usize, c: f64, s: f64) {
    let app = a[p * 4 + p];
    let aqq = a[q * 4 + q];
    let apq = a[p * 4 + q];
    a[p * 4 + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
    a[q * 4 + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
    a[p * 4 + q] = 0.0;
    a[q * 4 + p] = 0.0;
    for k in 0..4 {
        if k == p || k == q {
            continue;
        }
        let akp = a[k * 4 + p];
        let akq = a[k * 4 + q];
        let np = c * akp - s * akq;
        let nq = s * akp + c * akq;
        a[k * 4 + p] = np;
        a[p * 4 + k] = np;
        a[k * 4 + q] = nq;
        a[q * 4 + k] = nq;
    }
}

fn rotate_vec3(v: &mut [f64; 9], p: usize, q: usize, c: f64, s: f64) {
    for i in 0..3 {
        let vip = v[i * 3 + p];
        let viq = v[i * 3 + q];
        v[i * 3 + p] = c * vip - s * viq;
        v[i * 3 + q] = s * vip + c * viq;
    }
}

fn rotate_vec4(v: &mut [f64; 16], p: usize, q: usize, c: f64, s: f64) {
    for i in 0..4 {
        let vip = v[i * 4 + p];
        let viq = v[i * 4 + q];
        v[i * 4 + p] = c * vip - s * viq;
        v[i * 4 + q] = s * vip + c * viq;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline]
unsafe fn det3_fma(m: &[f64; 9]) -> f64 {
    let c0 = m[4].mul_add(m[8], -(m[5] * m[7]));
    let c1 = m[3].mul_add(m[8], -(m[5] * m[6]));
    let c2 = m[3].mul_add(m[7], -(m[4] * m[6]));
    m[0].mul_add(c0, (-m[1]).mul_add(c1, m[2] * c2))
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx {
    use core::arch::x86_64::*;

    use super::{Sum2, two_sum};

    // A 3-zmm return is passed in memory and the call inserts `vzeroupper`.
    // The hot loops use this macro so the permutes stay in the accumulator's
    // function. `#[inline(always)]` is not allowed on `#[target_feature]`.
    macro_rules! xyz8 {
        ($p:expr) => {{
            let p = $p;
            let a = _mm512_loadu_pd(p);
            let b = _mm512_loadu_pd(p.add(8));
            let c = _mm512_loadu_pd(p.add(16));
            let ab = _mm512_permutex2var_pd(a, _mm512_set_epi64(0, 0, 15, 12, 9, 6, 3, 0), b);
            let x = _mm512_permutex2var_pd(ab, _mm512_set_epi64(13, 10, 5, 4, 3, 2, 1, 0), c);
            let yab = _mm512_permutex2var_pd(a, _mm512_set_epi64(0, 0, 0, 13, 10, 7, 4, 1), b);
            let y = _mm512_permutex2var_pd(yab, _mm512_set_epi64(14, 11, 8, 4, 3, 2, 1, 0), c);
            let zab = _mm512_permutex2var_pd(a, _mm512_set_epi64(0, 0, 0, 14, 11, 8, 5, 2), b);
            let z = _mm512_permutex2var_pd(zab, _mm512_set_epi64(15, 12, 9, 4, 3, 2, 1, 0), c);
            (x, y, z)
        }};
    }

    /// Kahan–Babuška step with the product residual folded into the
    /// compensation. Knuth's TwoSum is six vector ops per term and only ties
    /// a scalar four-lane product sum; this step is three adds plus the
    /// residual. The compensated value of a lane is `s - c`.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn dot_step(s: &mut __m512d, c: &mut __m512d, h: __m512d, r: __m512d) {
        let y = _mm512_sub_pd(h, *c);
        let t = _mm512_add_pd(*s, y);
        *c = _mm512_sub_pd(_mm512_sub_pd(_mm512_sub_pd(t, *s), y), r);
        *s = t;
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn hsum(s: __m512d, c: __m512d) -> Sum2 {
        unsafe {
            let mut sa = [0.0; 8];
            let mut ca = [0.0; 8];
            _mm512_storeu_pd(sa.as_mut_ptr(), s);
            _mm512_storeu_pd(ca.as_mut_ptr(), c);
            // `c` holds the not-yet-applied Kahan correction, so the pair is (s, -c).
            let mut acc = Sum2::from_parts(sa[0], -ca[0]);
            for k in 1..8 {
                acc.merge(Sum2::from_parts(sa[k], -ca[k]));
            }
            acc
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn centroid_avx512(w: &[f64], r: &[[f64; 3]]) -> [f64; 3] {
        unsafe {
            let n = r.len();
            let rp = r.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut sx = _mm512_setzero_pd();
            let mut cx = _mm512_setzero_pd();
            let mut sy = _mm512_setzero_pd();
            let mut cy = _mm512_setzero_pd();
            let mut sz = _mm512_setzero_pd();
            let mut cz = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = xyz8!(rp.add(i * 3));
                let ww = _mm512_loadu_pd(wp.add(i));
                let hx = _mm512_mul_pd(ww, x);
                let rx = _mm512_fmsub_pd(ww, x, hx);
                let hy = _mm512_mul_pd(ww, y);
                let ry = _mm512_fmsub_pd(ww, y, hy);
                let hz = _mm512_mul_pd(ww, z);
                let rz = _mm512_fmsub_pd(ww, z, hz);
                dot_step(&mut sx, &mut cx, hx, rx);
                dot_step(&mut sy, &mut cy, hy, ry);
                dot_step(&mut sz, &mut cz, hz, rz);
                i += 8;
            }
            let mut ax = hsum(sx, cx);
            let mut ay = hsum(sy, cy);
            let mut az = hsum(sz, cz);
            while i < n {
                ax.add_prod(*wp.add(i), *rp.add(i * 3));
                ay.add_prod(*wp.add(i), *rp.add(i * 3 + 1));
                az.add_prod(*wp.add(i), *rp.add(i * 3 + 2));
                i += 1;
            }
            [ax.value(), ay.value(), az.value()]
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn kinetic_avx512(m: &[f64], v: &[[f64; 3]]) -> f64 {
        unsafe {
            let n = m.len();
            let mp = m.as_ptr();
            let vp = v.as_ptr() as *const f64;
            let half = _mm512_set1_pd(0.5);
            let mut s0 = _mm512_setzero_pd();
            let mut c0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut c1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= n {
                for (off, s, c) in [(0usize, &mut s0, &mut c0), (8, &mut s1, &mut c1)] {
                    let (x, y, z) = xyz8!(vp.add((i + off) * 3));
                    let sq = _mm512_fmadd_pd(x, x, _mm512_fmadd_pd(y, y, _mm512_mul_pd(z, z)));
                    let hm = _mm512_mul_pd(_mm512_loadu_pd(mp.add(i + off)), half);
                    let h = _mm512_mul_pd(hm, sq);
                    let r = _mm512_fmsub_pd(hm, sq, h);
                    dot_step(s, c, h, r);
                }
                i += 16;
            }
            let mut acc = hsum(s0, c0);
            acc.merge(hsum(s1, c1));
            while i < n {
                let p = *v.get_unchecked(i);
                let hm = 0.5 * *mp.add(i);
                let sq = p[0].mul_add(p[0], p[1].mul_add(p[1], p[2] * p[2]));
                let h = hm * sq;
                let r = hm.mul_add(sq, -h);
                let (t, q) = two_sum(acc.raw_sum(), h);
                acc = Sum2::from_parts(t, acc.raw_comp() + (q + r));
                i += 1;
            }
            acc.value()
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn sumsq_avx512(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        unsafe {
            let n = a.len();
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            // Four independent FMA chains. A Kahan step on top of the AoS
            // deinterleave does not beat a scalar four-lane sum of squares; the
            // chains below do, and the block partials are compensated once.
            let mut p0 = _mm512_setzero_pd();
            let mut p1 = _mm512_setzero_pd();
            let mut p2 = _mm512_setzero_pd();
            let mut p3 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 32 <= n {
                for (off, accv) in [
                    (0usize, &mut p0),
                    (8, &mut p1),
                    (16, &mut p2),
                    (24, &mut p3),
                ] {
                    let (ax, ay, az) = xyz8!(ap.add((i + off) * 3));
                    let (bx, by, bz) = xyz8!(bp.add((i + off) * 3));
                    let x = _mm512_sub_pd(ax, bx);
                    let y = _mm512_sub_pd(ay, by);
                    let z = _mm512_sub_pd(az, bz);
                    *accv =
                        _mm512_fmadd_pd(x, x, _mm512_fmadd_pd(y, y, _mm512_fmadd_pd(z, z, *accv)));
                }
                i += 32;
            }
            let mut acc = hsum(p0, _mm512_setzero_pd());
            acc.merge(hsum(p1, _mm512_setzero_pd()));
            acc.merge(hsum(p2, _mm512_setzero_pd()));
            acc.merge(hsum(p3, _mm512_setzero_pd()));
            while i < n {
                for k in 0..3 {
                    let d = a[i][k] - b[i][k];
                    acc.add_prod(d, d);
                }
                i += 1;
            }
            acc.value()
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn cov_avx512(w: &[f64], a: &[[f64; 3]], b: &[[f64; 3]]) -> [f64; 9] {
        unsafe {
            let n = a.len();
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut h = [0.0; 9];
            // One row of H per pass: three compensated dots, six live zmm accumulators.
            for j in 0..3 {
                let mut s0 = _mm512_setzero_pd();
                let mut c0 = _mm512_setzero_pd();
                let mut s1 = _mm512_setzero_pd();
                let mut c1 = _mm512_setzero_pd();
                let mut s2 = _mm512_setzero_pd();
                let mut c2 = _mm512_setzero_pd();
                let mut i = 0usize;
                while i + 8 <= n {
                    let (ax, ay, az) = xyz8!(ap.add(i * 3));
                    let (bx, by, bz) = xyz8!(bp.add(i * 3));
                    let aa = [ax, ay, az][j];
                    let ww = _mm512_loadu_pd(wp.add(i));
                    for (bb, s, c) in [
                        (bx, &mut s0, &mut c0),
                        (by, &mut s1, &mut c1),
                        (bz, &mut s2, &mut c2),
                    ] {
                        let h1 = _mm512_mul_pd(aa, bb);
                        let r1 = _mm512_fmsub_pd(aa, bb, h1);
                        let h2 = _mm512_mul_pd(ww, h1);
                        let r2 = _mm512_fmsub_pd(ww, h1, h2);
                        let h3 = _mm512_mul_pd(ww, r1);
                        let r3 = _mm512_fmsub_pd(ww, r1, h3);
                        dot_step(s, c, h2, r2);
                        dot_step(s, c, h3, r3);
                    }
                    i += 8;
                }
                let mut a0 = hsum(s0, c0);
                let mut a1 = hsum(s1, c1);
                let mut a2 = hsum(s2, c2);
                while i < n {
                    let aj = a[i][j];
                    for (k, acc) in [&mut a0, &mut a1, &mut a2].into_iter().enumerate() {
                        let bk = b[i][k];
                        let h1 = aj * bk;
                        let r1 = aj.mul_add(bk, -h1);
                        let h2 = w[i] * h1;
                        let r2 = w[i].mul_add(h1, -h2);
                        let h3 = w[i] * r1;
                        let r3 = w[i].mul_add(r1, -h3);
                        acc.add(h2);
                        acc.add(r2);
                        acc.add(h3);
                        acc.add(r3);
                    }
                    i += 1;
                }
                h[j * 3] = a0.value();
                h[j * 3 + 1] = a1.value();
                h[j * 3 + 2] = a2.value();
            }
            h
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> f64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) / ((1u64 << 53) as f64) * 8.0 - 4.0
    }

    #[test]
    fn centroid_matches_dot2_columns() {
        let mut s = 3u64;
        let n = 50usize;
        let r: Vec<[f64; 3]> = (0..n)
            .map(|_| [lcg(&mut s), lcg(&mut s), lcg(&mut s)])
            .collect();
        let w: Vec<f64> = (0..n).map(|_| lcg(&mut s).abs() + 0.1).collect();
        let got = centroid2(&w, &r);
        for k in 0..3 {
            let col: Vec<f64> = r.iter().map(|p| p[k]).collect();
            let want = crate::dot2(&w, &col);
            let scale = want.abs().max(1.0);
            assert!(
                (got[k] - want).abs() <= 8.0 * f64::EPSILON * scale,
                "{} vs {}",
                got[k],
                want
            );
        }
    }

    #[test]
    fn det_bound_covers_an_expanded_reference() {
        let mut s = 9u64;
        for _ in 0..40 {
            let mut m = [0.0; 9];
            for v in &mut m {
                *v = lcg(&mut s);
            }
            let (value, bound) = det3_bound(&m);
            let mut parts = Vec::new();
            let term = |i: usize, j: usize, k: usize, sign: f64, parts: &mut Vec<f64>| {
                let (p, e) = prod(m[i], m[j]);
                let (a, b) = prod(p, m[k]);
                let (c, d) = prod(e, m[k]);
                parts.extend([sign * a, sign * b, sign * c, sign * d]);
            };
            // det = m0(m4 m8 - m5 m7) - m1(m3 m8 - m5 m6) + m2(m3 m7 - m4 m6)
            term(4, 8, 0, 1.0, &mut parts);
            term(5, 7, 0, -1.0, &mut parts);
            term(3, 8, 1, -1.0, &mut parts);
            term(5, 6, 1, 1.0, &mut parts);
            term(3, 7, 2, 1.0, &mut parts);
            term(4, 6, 2, -1.0, &mut parts);
            let reference = crate::sum2(&parts);
            assert!(
                (value - reference).abs() <= bound.max(1e-12),
                "value {value} ref {reference} bound {bound}"
            );
            assert!(bound < 1e-8 * (1.0 + reference.abs()) || reference.abs() < 1e-8);
        }
    }

    #[test]
    fn jacobi_recovers_a_2x2_block() {
        let mut a = [0.0; 16];
        a[0] = 2.0;
        a[1] = 1.0;
        a[4] = 1.0;
        a[5] = 2.0;
        a[10] = 5.0;
        a[15] = 7.0;
        let (vals, _) = jacobi_sym4(&mut a);
        let mut v = vals;
        v.sort_by(|x, y| x.total_cmp(y));
        for (got, want) in v.iter().zip([1.0, 3.0, 5.0, 7.0]) {
            assert!((got - want).abs() < 1e-9, "{vals:?}");
        }
    }

    #[test]
    fn kabsch_recovers_a_rotation() {
        let mut s = 1u64;
        let n = 40usize;
        let a: Vec<[f64; 3]> = (0..n)
            .map(|_| [lcg(&mut s), lcg(&mut s), lcg(&mut s)])
            .collect();
        let (c, sn) = (0.4f64.cos(), 0.4f64.sin());
        let b: Vec<[f64; 3]> = a
            .iter()
            .map(|p| {
                [
                    c * p[0] - sn * p[1] + 1.5,
                    sn * p[0] + c * p[1] - 0.7,
                    p[2] + 0.25,
                ]
            })
            .collect();
        let w = vec![1.0 / n as f64; n];
        let fit = kabsch3(&a, &b, &w);
        assert!(fit.rmsd < 1e-9, "{}", fit.rmsd);
        let rot = fit.rotation.expect("full rank");
        let det = det3(&[
            rot[0][0], rot[0][1], rot[0][2], rot[1][0], rot[1][1], rot[1][2], rot[2][0], rot[2][1],
            rot[2][2],
        ]);
        assert!((det - 1.0).abs() < 1e-8, "{det}");
    }

    #[test]
    fn collinear_kabsch_does_not_invent_a_spin() {
        let a = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let b = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]];
        let w = vec![1.0 / 3.0; 3];
        let fit = kabsch3(&a, &b, &w);
        assert!(fit.rotation.is_none());
    }
}
