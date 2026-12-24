//! Compensated frame kernels for operation libraries.
//!
//! Reductions use Ogita--Rump--Oishi error-free transformations.
//! On AVX-512F the loops are vectorized. Alignment uses Horn's quaternion.

use crate::eft::{Sum2, two_prod_fma, two_sum};
use crate::repro::ReproAcc;

/// One packed coordinate row.
pub type Row = [f64; 3];

#[inline(always)]
fn have_avx512() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static CACHE: AtomicU8 = AtomicU8::new(0);
        let c = CACHE.load(Ordering::Relaxed);
        if c != 0 {
            return c == 2;
        }
        let yes = std::is_x86_feature_detected!("avx512f");
        CACHE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
        yes
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

/// Sum of a slice with Sum2.
#[inline]
pub fn frame_sum(x: &[f64]) -> f64 {
    let n = x.len();
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        return unsafe { avx::mean(x) };
    }
    short_sum(x)
}

fn short_sum(x: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        unsafe {
            let n = x.len();
            let p = x.as_ptr();
            let mut s0 = _mm_setzero_pd();
            let mut c0 = _mm_setzero_pd();
            let mut s1 = _mm_setzero_pd();
            let mut c1 = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= n {
                let a0 = _mm_loadu_pd(p.add(i));
                let a1 = _mm_loadu_pd(p.add(i + 2));
                let t0 = _mm_add_pd(s0, a0);
                let b0 = _mm_sub_pd(t0, s0);
                let e0 = _mm_add_pd(_mm_sub_pd(s0, _mm_sub_pd(t0, b0)), _mm_sub_pd(a0, b0));
                c0 = _mm_add_pd(c0, e0);
                s0 = t0;
                let t1 = _mm_add_pd(s1, a1);
                let b1 = _mm_sub_pd(t1, s1);
                let e1 = _mm_add_pd(_mm_sub_pd(s1, _mm_sub_pd(t1, b1)), _mm_sub_pd(a1, b1));
                c1 = _mm_add_pd(c1, e1);
                s1 = t1;
                i += 4;
            }
            if i + 2 <= n {
                let a0 = _mm_loadu_pd(p.add(i));
                let t0 = _mm_add_pd(s0, a0);
                let b0 = _mm_sub_pd(t0, s0);
                let e0 = _mm_add_pd(_mm_sub_pd(s0, _mm_sub_pd(t0, b0)), _mm_sub_pd(a0, b0));
                c0 = _mm_add_pd(c0, e0);
                s0 = t0;
                i += 2;
            }
            let t = _mm_add_pd(s0, s1);
            let b = _mm_sub_pd(t, s0);
            let e = _mm_add_pd(_mm_sub_pd(s0, _mm_sub_pd(t, b)), _mm_sub_pd(s1, b));
            let c = _mm_add_pd(_mm_add_pd(c0, c1), e);
            let hi = _mm_unpackhi_pd(t, t);
            let hc = _mm_unpackhi_pd(c, c);
            let u = _mm_add_pd(t, hi);
            let bb = _mm_sub_pd(u, t);
            let ee = _mm_add_pd(_mm_sub_pd(t, _mm_sub_pd(u, bb)), _mm_sub_pd(hi, bb));
            let cc = _mm_add_pd(_mm_add_pd(c, hc), ee);
            let mut acc = Sum2::from_parts(_mm_cvtsd_f64(u), _mm_cvtsd_f64(cc));
            while i < n {
                acc.add(x[i]);
                i += 1;
            }
            acc.value()
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        crate::eft::sum2(x)
    }
}

/// Mean of a slice with Sum2.
#[inline]
pub fn frame_mean(x: &[f64]) -> f64 {
    frame_sum(x) / x.len() as f64
}

/// Weighted centroid of packed rows, `sum_i w_i r_i`.
#[inline]
pub fn frame_centroid(r: &[Row], w: &[f64]) -> Row {
    let n = r.len().min(w.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if r.len() == w.len() && n >= 8 && have_avx512() {
        return unsafe { avx::centroid(r, w) };
    }
    let mut acc = [Sum2::new(); 3];
    for i in 0..n {
        for d in 0..3 {
            acc[d].add_prod(w[i], r[i][d]);
        }
    }
    [acc[0].value(), acc[1].value(), acc[2].value()]
}

/// Weighted covariance `H[j][k] = sum_i w_i a_i[j] b_i[k]`.
#[inline]
pub fn frame_covariance(a: &[Row], b: &[Row], w: &[f64]) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len()).min(w.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == n && b.len() == n && w.len() == n && n >= 8 && have_avx512() {
        return unsafe { avx::covariance(a, b, w) };
    }
    let mut acc = [[Sum2::new(); 3]; 3];
    for i in 0..n {
        for j in 0..3 {
            let (wa, wa_e) = two_prod_fma(w[i], a[i][j]);
            for k in 0..3 {
                acc[j][k].add_prod(wa, b[i][k]);
                acc[j][k].add(wa_e * b[i][k]);
            }
        }
    }
    let mut out = [[0.0; 3]; 3];
    for j in 0..3 {
        for k in 0..3 {
            out[j][k] = acc[j][k].value();
        }
    }
    out
}

/// Sum of squared differences `sum_i |a_i - b_i|^2`, compensated.
#[inline]
pub fn frame_sqdist(a: &[Row], b: &[Row]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == b.len() && n >= 1 && have_avx512() {
        return unsafe { avx::sqdist(a, b) };
    }
    let mut acc = Sum2::new();
    for i in 0..n {
        for d in 0..3 {
            let (dh, de) = two_sum(a[i][d], -b[i][d]);
            acc.add_prod(dh, dh);
            acc.add(2.0 * dh * de);
        }
    }
    acc.value()
}

/// Kinetic energy `sum_i 0.5 m_i |v_i|^2`.
///
/// Each term is the IEEE product of the halved mass and the squared speed,
/// and the terms are accumulated with Sum2.
#[inline]
pub fn frame_kinetic(m: &[f64], v: &[Row]) -> f64 {
    let n = m.len().min(v.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if m.len() == v.len() && n >= 8 && have_avx512() {
        return unsafe { avx::kinetic(m, v) };
    }
    let mut acc = Sum2::new();
    for i in 0..n {
        let q = (v[i][0] * v[i][0] + v[i][1] * v[i][1]) + v[i][2] * v[i][2];
        acc.add_prod(0.5 * m[i], q);
    }
    acc.value()
}

pub fn horn_matrix(h: &[[f64; 3]; 3]) -> [[f64; 4]; 4] {
    let sxx = h[0][0];
    let sxy = h[0][1];
    let sxz = h[0][2];
    let syx = h[1][0];
    let syy = h[1][1];
    let syz = h[1][2];
    let szx = h[2][0];
    let szy = h[2][1];
    let szz = h[2][2];
    [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
}

/// Largest eigenpair of Horn's matrix.
///
/// The characteristic polynomial of Horn's matrix is formed with
/// Faddeev–LeVerrier and its largest root is found by Newton iteration
/// (Theobald, Acta Cryst. A 2005). The eigenvector is recovered from the
/// null space of the shifted matrix.
pub fn horn_eigen(h: &[[f64; 3]; 3]) -> (f64, [f64; 4]) {
    let k = horn_matrix(h);
    let mut prev = [[0.0f64; 4]; 4];
    for i in 0..4 {
        prev[i][i] = 1.0;
    }
    let mut coef = [0.0f64; 4];
    for j in 1..=4 {
        let mut km = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for col in 0..4 {
                let mut acc = 0.0;
                for t in 0..4 {
                    acc += k[r][t] * prev[t][col];
                }
                km[r][col] = acc;
            }
        }
        let tr = km[0][0] + km[1][1] + km[2][2] + km[3][3];
        let cj = -tr / j as f64;
        coef[j - 1] = cj;
        for r in 0..4 {
            for col in 0..4 {
                prev[r][col] = km[r][col] + if r == col { cj } else { 0.0 };
            }
        }
    }
    let poly = |x: f64| (((x + coef[0]) * x + coef[1]) * x + coef[2]) * x + coef[3];
    let dpoly = |x: f64| ((4.0 * x + 3.0 * coef[0]) * x + 2.0 * coef[1]) * x + coef[2];
    let mut bound = 0.0f64;
    for i in 0..4 {
        let mut row = 0.0;
        for j in 0..4 {
            row += k[i][j].abs();
        }
        bound = bound.max(row);
    }
    let mut lam = bound;
    for _ in 0..40 {
        let d = dpoly(lam);
        if d == 0.0 {
            break;
        }
        let step = poly(lam) / d;
        lam -= step;
        if step.abs() <= 4e-16 * bound.max(1e-300) {
            break;
        }
    }
    // Null vector of K - λ I: the column of the adjugate with largest norm.
    let mut m = k;
    for i in 0..4 {
        m[i][i] -= lam;
    }
    let mut best = [1.0f64, 0.0, 0.0, 0.0];
    let mut best_n = -1.0;
    for col in 0..4 {
        let mut cand = [0.0f64; 4];
        for row in 0..4 {
            // minor deleting row and col
            let mut minor = [[0.0f64; 3]; 3];
            let mut ri = 0;
            for r in 0..4 {
                if r == row {
                    continue;
                }
                let mut ci = 0;
                for c in 0..4 {
                    if c == col {
                        continue;
                    }
                    minor[ri][ci] = m[r][c];
                    ci += 1;
                }
                ri += 1;
            }
            let det = minor[0][0] * (minor[1][1] * minor[2][2] - minor[1][2] * minor[2][1])
                - minor[0][1] * (minor[1][0] * minor[2][2] - minor[1][2] * minor[2][0])
                + minor[0][2] * (minor[1][0] * minor[2][1] - minor[1][1] * minor[2][0]);
            let sign = if (row + col) % 2 == 0 { 1.0 } else { -1.0 };
            cand[row] = sign * det;
        }
        let nrm = cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2] + cand[3] * cand[3];
        if nrm > best_n {
            best_n = nrm;
            best = cand;
        }
    }
    if best_n <= 0.0 {
        return (lam, [1.0, 0.0, 0.0, 0.0]);
    }
    let inv = 1.0 / best_n.sqrt();
    for x in best.iter_mut() {
        *x *= inv;
    }
    if best[0] < 0.0 {
        for x in best.iter_mut() {
            *x = -*x;
        }
    }
    (lam, best)
}

/// Rotation matrix of a unit quaternion, row form `p @ R`.
pub fn quaternion_rotation(q: [f64; 4]) -> [[f64; 3]; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}

/// Result of one Kabsch alignment.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameAlign {
    pub rotation: [[f64; 3]; 3],
    pub lambda: f64,
}

pub fn frame_kabsch_rotation(h: &[[f64; 3]; 3]) -> FrameAlign {
    let (lambda, q) = horn_eigen(h);
    FrameAlign {
        rotation: quaternion_rotation(q),
        lambda,
    }
}

/// Singular values of a 3x3 matrix, descending, from the eigenvalues of H^T H.
pub fn frame_singular_values(h: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut g = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += h[k][i] * h[k][j];
            }
            g[i][j] = acc;
        }
    }
    // Symmetric 3x3 eigenvalues via the characteristic cubic.
    let p1 = g[0][1] * g[0][1] + g[0][2] * g[0][2] + g[1][2] * g[1][2];
    let q = (g[0][0] + g[1][1] + g[2][2]) / 3.0;
    let p2 = (g[0][0] - q) * (g[0][0] - q)
        + (g[1][1] - q) * (g[1][1] - q)
        + (g[2][2] - q) * (g[2][2] - q)
        + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    let mut ev = [g[0][0], g[1][1], g[2][2]];
    if p > 0.0 {
        let mut b = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                b[i][j] = (g[i][j] - if i == j { q } else { 0.0 }) / p;
            }
        }
        let r = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
            - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
            + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
        let r = r * 0.5;
        let phi = if r <= -1.0 {
            core::f64::consts::PI / 3.0
        } else if r >= 1.0 {
            0.0
        } else {
            r.acos() / 3.0
        };
        let e1 = q + 2.0 * p * phi.cos();
        let e3 = q + 2.0 * p * (phi + 2.0 * core::f64::consts::PI / 3.0).cos();
        let e2 = 3.0 * q - e1 - e3;
        ev = [e1, e2, e3];
    }
    let mut s = [
        ev[0].max(0.0).sqrt(),
        ev[1].max(0.0).sqrt(),
        ev[2].max(0.0).sqrt(),
    ];
    s.sort_by(|a, b| b.total_cmp(a));
    s
}

/// Weighted covariance of rows centered on `ca` and `cb`.
#[inline]
pub fn frame_centered_covariance(
    a: &[Row],
    b: &[Row],
    w: &[f64],
    ca: Row,
    cb: Row,
) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len()).min(w.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == n && b.len() == n && w.len() == n && n >= 8 && have_avx512() {
        return unsafe { avx::centered_cov(a, b, w, ca, cb, n) };
    }
    centered_cov_scalar(a, b, w, ca, cb, n)
}

/// Apply a row-form rotation to centered rows and shift by `cr`.
pub fn frame_rotate(m: &[Row], rot: &[[f64; 3]; 3], cm: Row, cr: Row, out: &mut [Row]) {
    let n = m.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        unsafe { avx::rotate(m, rot, cm, cr, out, n) };
        return;
    }
    for i in 0..n {
        let p = [m[i][0] - cm[0], m[i][1] - cm[1], m[i][2] - cm[2]];
        for k in 0..3 {
            out[i][k] = (p[0] * rot[0][k] + p[1] * rot[1][k]) + p[2] * rot[2][k] + cr[k];
        }
    }
}

/// Kabsch alignment of `mobile` onto `reference`.
///
/// Returns the rotation matrix in row form and the RMSD.
pub fn frame_kabsch(
    reference: &[Row],
    mobile: &[Row],
    w: &[f64],
) -> ([[f64; 3]; 3], f64, Row, Row) {
    let n = reference.len().min(mobile.len()).min(w.len());
    let cr = frame_centroid(&reference[..n], &w[..n]);
    let cm = frame_centroid(&mobile[..n], &w[..n]);
    let h;
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        h = unsafe { avx::centered_cov(reference, mobile, w, cr, cm, n) };
    } else {
        h = centered_cov_scalar(reference, mobile, w, cr, cm, n);
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        h = centered_cov_scalar(reference, mobile, w, cr, cm, n);
    }
    let al = frame_kabsch_rotation(&h);
    let rot = al.rotation;
    // Theobald: the RMSD follows from the largest eigenvalue of Horn's matrix.
    let mut e0 = 0.0;
    for i in 0..n {
        let pa = [
            reference[i][0] - cr[0],
            reference[i][1] - cr[1],
            reference[i][2] - cr[2],
        ];
        let pb = [
            mobile[i][0] - cm[0],
            mobile[i][1] - cm[1],
            mobile[i][2] - cm[2],
        ];
        e0 += w[i]
            * (pa[0] * pa[0]
                + pa[1] * pa[1]
                + pa[2] * pa[2]
                + pb[0] * pb[0]
                + pb[1] * pb[1]
                + pb[2] * pb[2]);
    }
    let rmsd = (e0 - 2.0 * al.lambda).max(0.0).sqrt();
    (rot, rmsd, cr, cm)
}

fn centered_cov_scalar(
    a: &[Row],
    b: &[Row],
    w: &[f64],
    ca: Row,
    cb: Row,
    n: usize,
) -> [[f64; 3]; 3] {
    let mut acc = [[Sum2::new(); 3]; 3];
    for i in 0..n {
        for j in 0..3 {
            let (wa, we) = two_prod_fma(w[i], a[i][j] - ca[j]);
            for k in 0..3 {
                let bb = b[i][k] - cb[k];
                acc[j][k].add_prod(wa, bb);
                acc[j][k].add(we * bb);
            }
        }
    }
    let mut out = [[0.0; 3]; 3];
    for j in 0..3 {
        for k in 0..3 {
            out[j][k] = acc[j][k].value();
        }
    }
    out
}

/// Exactly rounded sum.
pub fn frame_exact_sum(x: &[f64]) -> f64 {
    crate::repro::repro_sum(x)
}

/// Exactly rounded mean.
pub fn frame_exact_mean(x: &[f64]) -> f64 {
    crate::repro::repro_sum(x) / x.len() as f64
}

/// Exactly rounded weighted centroid.
pub fn frame_exact_centroid(r: &[Row], w: &[f64]) -> Row {
    let n = r.len().min(w.len());
    let mut out = [0.0; 3];
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        if let Some(c) = unsafe { avx::exact_centroid(r, w, n) } {
            return c;
        }
    }
    for d in 0..3 {
        let mut acc = ReproAcc::new();
        let mut i = 0;
        while i < n {
            let end = (i + 64).min(n);
            let mut xs = [0.0; 64];
            for k in i..end {
                xs[k - i] = r[k][d];
            }
            acc.add_dot_slice(&w[i..end], &xs[..end - i]);
            i = end;
        }
        out[d] = acc.finalize();
    }
    out
}

mod certlane {
    const U: f64 = f64::EPSILON * 0.5;
    const TWO_U: f64 = 2.0 * U;
    const BUMP: f64 = 16.0 * U;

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
        -next_up(-x)
    }

    #[inline(always)]
    fn bad(x: f64) -> u64 {
        let b = x.to_bits();
        let exp = b & 0x7ff0_0000_0000_0000;
        let frac = b & 0x000f_ffff_ffff_ffff;
        u64::from((exp == 0 && frac != 0) || exp == 0x7ff0_0000_0000_0000)
    }

    pub(super) struct Run {
        sum: f64,
        comp: f64,
        sigma: f64,
        flags: u64,
    }

    impl Run {
        pub(super) fn new() -> Self {
            Run {
                sum: 0.0,
                comp: 0.0,
                sigma: 0.0,
                flags: 0,
            }
        }
        #[inline(always)]
        pub(super) fn push(&mut self, x: f64) {
            let (a, b) = if self.sum.abs() >= x.abs() {
                (self.sum, x)
            } else {
                (x, self.sum)
            };
            let t = a + b;
            let delta = (a - t) + b;
            let c_new = self.comp + delta;
            let scale = self.comp.abs() + delta.abs();
            let incr = TWO_U * scale;
            self.sigma += incr;
            self.sigma += self.sigma * BUMP;
            self.flags |= bad(x)
                | bad(t)
                | bad(delta)
                | bad(c_new)
                | u64::from(scale != 0.0 && incr == 0.0)
                | u64::from(!self.sigma.is_finite());
            self.comp = c_new;
            self.sum = t;
        }
        #[inline(always)]
        pub(super) fn absorb(&mut self, o: Run) {
            self.flags |= o.flags;
            self.inject(o.sigma);
            self.push(o.sum);
            self.push(o.comp);
        }
        #[inline(always)]
        pub(super) fn inject(&mut self, g: f64) {
            if g == 0.0 {
                return;
            }
            if !(g > 0.0) || g.is_subnormal() {
                self.flags |= 1;
                return;
            }
            self.sigma += g;
            self.sigma += self.sigma * BUMP;
            if !self.sigma.is_finite() || self.sigma < g {
                self.flags |= 1;
            }
        }
        #[inline(always)]
        pub(super) fn finish(self) -> Option<f64> {
            if self.flags != 0 || !self.sigma.is_finite() {
                return None;
            }
            let (a, b) = if self.sum.abs() >= self.comp.abs() {
                (self.sum, self.comp)
            } else {
                (self.comp, self.sum)
            };
            if (a != 0.0 && !a.is_normal()) || (b != 0.0 && !b.is_normal()) {
                return None;
            }
            let result = a + b;
            if !(result == 0.0 || result.is_normal()) {
                return None;
            }
            let delta = (a - result) + b;
            if !(delta == 0.0 || delta.is_normal()) {
                return None;
            }
            if result == 0.0 {
                return if self.sigma == 0.0 && delta == 0.0 {
                    Some(0.0)
                } else {
                    None
                };
            }
            let up = next_up(result);
            let down = next_down(result);
            if !up.is_finite() || !down.is_finite() {
                return None;
            }
            let gap = ((up - result) * 0.5).min((result - down) * 0.5);
            let raw = delta.abs() + self.sigma;
            let err = if raw == 0.0 { 0.0 } else { next_up(raw) };
            if err < gap { Some(result) } else { None }
        }
        #[inline(always)]
        pub(super) fn prod(&mut self, a: f64, b: f64) {
            self.flags |= bad(a) | bad(b);
            let hi = a * b;
            let lo = a.mul_add(b, -hi);
            self.flags |= bad(hi) | bad(lo);
            self.push(hi);
            if lo != 0.0 {
                self.push(lo);
            }
        }
        #[inline(always)]
        pub(super) fn prod3(&mut self, a: f64, b: f64, c: f64) {
            let hi = a * b;
            let lo = a.mul_add(b, -hi);
            let h1 = hi * c;
            let l1 = hi.mul_add(c, -h1);
            self.flags |= bad(a) | bad(b) | bad(c) | bad(hi) | bad(lo);
            self.push(h1);
            if l1 != 0.0 {
                self.push(l1);
            }
            if lo != 0.0 {
                let h2 = lo * c;
                let l2 = lo.mul_add(c, -h2);
                self.flags |= bad(h2) | bad(l2);
                self.push(h2);
                if l2 != 0.0 {
                    self.push(l2);
                }
            }
        }
    }
}

/// Exactly rounded sum of the products of three factors.
fn exact_dot3_tile(buf: &mut [f64], a: f64, b: f64, c: f64, k: &mut usize) {
    let (hi, lo) = two_prod_fma(a, b);
    let (h1, l1) = two_prod_fma(hi, c);
    buf[*k] = h1;
    buf[*k + 1] = l1;
    *k += 2;
    let (h2, l2) = two_prod_fma(lo, c);
    buf[*k] = h2;
    buf[*k + 1] = l2;
    *k += 2;
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod certavx {
    use core::arch::x86_64::*;

    const U: f64 = f64::EPSILON * 0.5;

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn flag(x: __m512d, flags: &mut __m512i) {
        unsafe { badv(x, flags) }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn foldrun(
        sum: __m512d,
        comp: __m512d,
        sigma: __m512d,
    ) -> super::certlane::Run {
        unsafe {
            let mut sa = [0.0; 8];
            let mut ca = [0.0; 8];
            let mut ga = [0.0; 8];
            _mm512_storeu_pd(sa.as_mut_ptr(), sum);
            _mm512_storeu_pd(ca.as_mut_ptr(), comp);
            _mm512_storeu_pd(ga.as_mut_ptr(), sigma);
            let mut run = super::certlane::Run::new();
            for k in 0..8 {
                run.inject(ga[k]);
                run.push(sa[k]);
                run.push(ca[k]);
            }
            run
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn badv(x: __m512d, flags: &mut __m512i) {
        let b = _mm512_castpd_si512(x);
        let abs = _mm512_and_si512(b, _mm512_set1_epi64(0x7fff_ffff_ffff_ffff));
        let exp = _mm512_and_si512(b, _mm512_set1_epi64(0x7ff0_0000_0000_0000));
        // subnormal or inf/nan
        let zero = _mm512_setzero_si512();
        let is_sub = _mm512_cmpeq_epi64_mask(exp, zero);
        let nz = _mm512_cmpneq_epi64_mask(abs, zero);
        let is_inf = _mm512_cmpeq_epi64_mask(exp, _mm512_set1_epi64(0x7ff0_0000_0000_0000));
        let m = (is_sub & nz) | is_inf;
        *flags = _mm512_mask_or_epi64(*flags, m, *flags, _mm512_set1_epi64(1));
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn push(
        sum: &mut __m512d,
        comp: &mut __m512d,
        sigma: &mut __m512d,
        flags: &mut __m512i,
        x: __m512d,
    ) {
        unsafe {
            let abs = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff);
            let sa = _mm512_and_pd(*sum, _mm512_castsi512_pd(abs));
            let xa = _mm512_and_pd(x, _mm512_castsi512_pd(abs));
            let ge = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(sa, xa);
            let a = _mm512_mask_blend_pd(ge, x, *sum);
            let b = _mm512_mask_blend_pd(ge, *sum, x);
            let t = _mm512_add_pd(a, b);
            let delta = _mm512_add_pd(_mm512_sub_pd(a, t), b);
            let c_new = _mm512_add_pd(*comp, delta);
            let scale = _mm512_add_pd(_mm512_abs_pd(*comp), _mm512_abs_pd(delta));
            let incr = _mm512_mul_pd(_mm512_set1_pd(2.0 * U), scale);
            *sigma = _mm512_add_pd(*sigma, incr);
            *sigma = _mm512_fmadd_pd(*sigma, _mm512_set1_pd(16.0 * U), *sigma);
            badv(x, flags);
            badv(t, flags);
            badv(delta, flags);
            badv(c_new, flags);
            *comp = c_new;
            *sum = t;
        }
    }
}

/// Exactly rounded weighted covariance.
pub fn frame_exact_covariance(a: &[Row], b: &[Row], w: &[f64]) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len()).min(w.len());
    let mut out = [[0.0; 3]; 3];
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        if let Some(h) = unsafe { avx::exact_covariance(a, b, w, n) } {
            return h;
        }
    }
    for j in 0..3 {
        for k in 0..3 {
            let mut acc = ReproAcc::new();
            let mut i = 0;
            while i < n {
                let end = (i + 64).min(n);
                let mut buf = [0.0; 256];
                let mut m = 0;
                for t in i..end {
                    exact_dot3_tile(&mut buf, w[t], a[t][j], b[t][k], &mut m);
                }
                acc.add_slice(&buf[..m]);
                i = end;
            }
            out[j][k] = acc.finalize();
        }
    }
    out
}

/// Exactly rounded kinetic energy of the IEEE terms `0.5 m_i |v_i|^2`.
pub fn frame_exact_kinetic(m: &[f64], v: &[Row]) -> f64 {
    let n = m.len().min(v.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        if let Some(x) = unsafe { avx::exact_kinetic(m, v, n) } {
            return x;
        }
    }
    let mut acc = ReproAcc::new();
    let mut i = 0;
    while i < n {
        let end = (i + 64).min(n);
        let mut buf = [0.0; 768];
        let mut k = 0;
        for t in i..end {
            let hm = 0.5 * m[t];
            for d in 0..3 {
                exact_dot3_tile(&mut buf, hm, v[t][d], v[t][d], &mut k);
            }
        }
        acc.add_slice(&buf[..k]);
        i = end;
    }
    acc.finalize()
}

/// Exactly rounded sum of squared differences.
pub fn frame_exact_sqdist(a: &[Row], b: &[Row]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        if let Some(x) = unsafe { avx::exact_sqdist(a, b, n) } {
            return x;
        }
    }
    let mut acc = ReproAcc::new();
    let mut i = 0;
    while i < n {
        let end = (i + 64).min(n);
        let mut xs = [0.0; 192];
        let mut ys = [0.0; 192];
        let mut k = 0;
        for j in i..end {
            for d in 0..3 {
                let diff = a[j][d] - b[j][d];
                xs[k] = diff;
                ys[k] = diff;
                k += 1;
            }
        }
        acc.add_dot_slice(&xs[..k], &ys[..k]);
        i = end;
    }
    acc.finalize()
}

#[allow(dead_code)]
fn _keep_repro(x: f64) -> f64 {
    let mut a = ReproAcc::new();
    a.add(x);
    a.finalize()
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]

mod avx {
    use super::*;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn load8(p: *const f64) -> (__m512d, __m512d, __m512d) {
        unsafe {
            let v0 = _mm512_loadu_pd(p);
            let v1 = _mm512_loadu_pd(p.add(8));
            let v2 = _mm512_loadu_pd(p.add(16));
            let x01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), v1);
            let x = _mm512_mask_permutexvar_pd(
                x01,
                0b1100_0000,
                _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 2, 5),
                v2,
            );
            let y01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), v1);
            let y = _mm512_mask_permutexvar_pd(
                y01,
                0b1110_0000,
                _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 3, 6),
                v2,
            );
            let z01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), v1);
            let z = _mm512_mask_permutexvar_pd(
                z01,
                0b1110_0000,
                _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 4, 7),
                v2,
            );
            (x, y, z)
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn fold(s: __m512d, c: __m512d) -> Sum2 {
        // Pairwise compensated reduction inside the vector.
        let mut s = s;
        let mut c = c;
        let s1 = _mm512_shuffle_f64x2::<0b01_00_11_10>(s, s);
        let c1 = _mm512_shuffle_f64x2::<0b01_00_11_10>(c, c);
        let t = _mm512_add_pd(s, s1);
        let bb = _mm512_sub_pd(t, s);
        let e = _mm512_add_pd(
            _mm512_sub_pd(s, _mm512_sub_pd(t, bb)),
            _mm512_sub_pd(s1, bb),
        );
        s = t;
        c = _mm512_add_pd(_mm512_add_pd(c, c1), e);
        let s2 = _mm512_shuffle_f64x2::<0b10_11_00_01>(s, s);
        let c2 = _mm512_shuffle_f64x2::<0b10_11_00_01>(c, c);
        let t = _mm512_add_pd(s, s2);
        let bb = _mm512_sub_pd(t, s);
        let e = _mm512_add_pd(
            _mm512_sub_pd(s, _mm512_sub_pd(t, bb)),
            _mm512_sub_pd(s2, bb),
        );
        s = t;
        c = _mm512_add_pd(_mm512_add_pd(c, c2), e);
        let s3 = _mm512_permute_pd::<0b01_01_01_01>(s);
        let c3 = _mm512_permute_pd::<0b01_01_01_01>(c);
        let t = _mm512_add_pd(s, s3);
        let bb = _mm512_sub_pd(t, s);
        let e = _mm512_add_pd(
            _mm512_sub_pd(s, _mm512_sub_pd(t, bb)),
            _mm512_sub_pd(s3, bb),
        );
        s = t;
        c = _mm512_add_pd(_mm512_add_pd(c, c3), e);
        Sum2::from_parts(_mm512_cvtsd_f64(s), _mm512_cvtsd_f64(c))
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn step_prod(s: &mut __m512d, c: &mut __m512d, a: __m512d, b: __m512d) {
        let h = _mm512_mul_pd(a, b);
        let e = _mm512_fmsub_pd(a, b, h);
        let t = _mm512_add_pd(*s, h);
        let z = _mm512_sub_pd(t, *s);
        let q = _mm512_add_pd(_mm512_sub_pd(*s, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
        *c = _mm512_add_pd(*c, _mm512_add_pd(q, e));
        *s = t;
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn mean(x: &[f64]) -> f64 {
        unsafe {
            let n = x.len();
            let p = x.as_ptr();
            let mut s0 = _mm512_setzero_pd();
            let mut c0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut c1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= n {
                let a = _mm512_loadu_pd(p.add(i));
                let b = _mm512_loadu_pd(p.add(i + 8));
                step_add(&mut s0, &mut c0, a);
                step_add(&mut s1, &mut c1, b);
                i += 16;
            }
            if i + 8 <= n {
                let a = _mm512_loadu_pd(p.add(i));
                step_add(&mut s0, &mut c0, a);
                i += 8;
            }
            if i < n {
                let mask = ((1u16 << (n - i)) - 1) as u8;
                let a = _mm512_maskz_loadu_pd(mask, p.add(i));
                step_add(&mut s0, &mut c0, a);
            }
            let tt = _mm512_add_pd(s0, s1);
            let bb = _mm512_sub_pd(tt, s0);
            let ee = _mm512_add_pd(
                _mm512_sub_pd(s0, _mm512_sub_pd(tt, bb)),
                _mm512_sub_pd(s1, bb),
            );
            let cc = _mm512_add_pd(_mm512_add_pd(c0, c1), ee);
            fold(tt, cc).value()
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn step_add(s: &mut __m512d, c: &mut __m512d, a: __m512d) {
        let t = _mm512_add_pd(*s, a);
        let bb = _mm512_sub_pd(t, *s);
        let e = _mm512_add_pd(
            _mm512_sub_pd(*s, _mm512_sub_pd(t, bb)),
            _mm512_sub_pd(a, bb),
        );
        *c = _mm512_add_pd(*c, e);
        *s = t;
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn centroid(r: &[[f64; 3]], w: &[f64]) -> [f64; 3] {
        unsafe {
            let n = r.len();
            let rp = r.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut s0 = _mm512_setzero_pd();
            let mut c0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut c1 = _mm512_setzero_pd();
            let mut s2 = _mm512_setzero_pd();
            let mut c2 = _mm512_setzero_pd();
            let i0 = _mm512_setr_epi64(0, 0, 0, 1, 1, 1, 2, 2);
            let i1 = _mm512_setr_epi64(2, 3, 3, 3, 4, 4, 4, 5);
            let i2 = _mm512_setr_epi64(5, 5, 6, 6, 6, 7, 7, 7);
            let mut i = 0usize;
            while i + 8 <= n {
                let ww = _mm512_loadu_pd(wp.add(i));
                let w0 = _mm512_permutexvar_pd(i0, ww);
                let w1 = _mm512_permutexvar_pd(i1, ww);
                let w2 = _mm512_permutexvar_pd(i2, ww);
                step_prod(&mut s0, &mut c0, w0, _mm512_loadu_pd(rp.add(3 * i)));
                step_prod(&mut s1, &mut c1, w1, _mm512_loadu_pd(rp.add(3 * i + 8)));
                step_prod(&mut s2, &mut c2, w2, _mm512_loadu_pd(rp.add(3 * i + 16)));
                i += 8;
            }
            // Gather the three coordinate lanes of the AoS accumulators.
            let (sx0, sy0, sz0) = deint(s0, s1, s2);
            let (cx0, cy0, cz0) = deint(c0, c1, c2);
            let mut acc = [fold(sx0, cx0), fold(sy0, cy0), fold(sz0, cz0)];
            while i < n {
                for d in 0..3 {
                    acc[d].add_prod(w[i], r[i][d]);
                }
                i += 1;
            }
            [acc[0].value(), acc[1].value(), acc[2].value()]
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn deint(v0: __m512d, v1: __m512d, v2: __m512d) -> (__m512d, __m512d, __m512d) {
        let x01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), v1);
        let x = _mm512_mask_permutexvar_pd(
            x01,
            0b1100_0000,
            _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 2, 5),
            v2,
        );
        let y01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), v1);
        let y = _mm512_mask_permutexvar_pd(
            y01,
            0b1110_0000,
            _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 3, 6),
            v2,
        );
        let z01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), v1);
        let z = _mm512_mask_permutexvar_pd(
            z01,
            0b1110_0000,
            _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 4, 7),
            v2,
        );
        (x, y, z)
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn centered_cov(
        a: &[[f64; 3]],
        b: &[[f64; 3]],
        w: &[f64],
        ca: [f64; 3],
        cb: [f64; 3],
        n: usize,
    ) -> [[f64; 3]; 3] {
        unsafe {
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut s = [[_mm512_setzero_pd(); 3]; 3];
            let mut c = [[_mm512_setzero_pd(); 3]; 3];
            let mut i = 0usize;
            while i + 8 <= n {
                let (ax, ay, az) = load8(ap.add(3 * i));
                let (bx, by, bz) = load8(bp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                let aa = [
                    _mm512_sub_pd(ax, _mm512_set1_pd(ca[0])),
                    _mm512_sub_pd(ay, _mm512_set1_pd(ca[1])),
                    _mm512_sub_pd(az, _mm512_set1_pd(ca[2])),
                ];
                let bb = [
                    _mm512_sub_pd(bx, _mm512_set1_pd(cb[0])),
                    _mm512_sub_pd(by, _mm512_set1_pd(cb[1])),
                    _mm512_sub_pd(bz, _mm512_set1_pd(cb[2])),
                ];
                for j in 0..3 {
                    let wa = _mm512_mul_pd(ww, aa[j]);
                    let wa_e = _mm512_fmsub_pd(ww, aa[j], wa);
                    for k in 0..3 {
                        let h = _mm512_mul_pd(wa, bb[k]);
                        let e = _mm512_fmadd_pd(wa_e, bb[k], _mm512_fmsub_pd(wa, bb[k], h));
                        let t = _mm512_add_pd(s[j][k], h);
                        let z = _mm512_sub_pd(t, s[j][k]);
                        let q = _mm512_add_pd(
                            _mm512_sub_pd(s[j][k], _mm512_sub_pd(t, z)),
                            _mm512_sub_pd(h, z),
                        );
                        c[j][k] = _mm512_add_pd(c[j][k], _mm512_add_pd(q, e));
                        s[j][k] = t;
                    }
                }
                i += 8;
            }
            let mut out = [[0.0; 3]; 3];
            for j in 0..3 {
                for k in 0..3 {
                    let mut acc = fold(s[j][k], c[j][k]);
                    let mut t = i;
                    while t < n {
                        let da = a[t][j] - ca[j];
                        let db = b[t][k] - cb[k];
                        let (wa, wa_e) = two_prod_fma(w[t], da);
                        acc.add_prod(wa, db);
                        acc.add(wa_e * db);
                        t += 1;
                    }
                    out[j][k] = acc.value();
                }
            }
            out
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn covariance(a: &[[f64; 3]], b: &[[f64; 3]], w: &[f64]) -> [[f64; 3]; 3] {
        unsafe {
            let n = a.len();
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut s = [[_mm512_setzero_pd(); 3]; 3];
            let mut c = [[_mm512_setzero_pd(); 3]; 3];
            let mut i = 0usize;
            while i + 8 <= n {
                let (ax, ay, az) = load8(ap.add(3 * i));
                let (bx, by, bz) = load8(bp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                let aa = [ax, ay, az];
                let bb = [bx, by, bz];
                for j in 0..3 {
                    let wa = _mm512_mul_pd(ww, aa[j]);
                    let wa_e = _mm512_fmsub_pd(ww, aa[j], wa);
                    for k in 0..3 {
                        let h = _mm512_mul_pd(wa, bb[k]);
                        let e = _mm512_fmadd_pd(wa_e, bb[k], _mm512_fmsub_pd(wa, bb[k], h));
                        let t = _mm512_add_pd(s[j][k], h);
                        let z = _mm512_sub_pd(t, s[j][k]);
                        let q = _mm512_add_pd(
                            _mm512_sub_pd(s[j][k], _mm512_sub_pd(t, z)),
                            _mm512_sub_pd(h, z),
                        );
                        c[j][k] = _mm512_add_pd(c[j][k], _mm512_add_pd(q, e));
                        s[j][k] = t;
                    }
                }
                i += 8;
            }
            let mut out = [[0.0; 3]; 3];
            for j in 0..3 {
                for k in 0..3 {
                    let mut acc = fold(s[j][k], c[j][k]);
                    let mut t = i;
                    while t < n {
                        let (wa, wa_e) = two_prod_fma(w[t], a[t][j]);
                        acc.add_prod(wa, b[t][k]);
                        acc.add(wa_e * b[t][k]);
                        t += 1;
                    }
                    out[j][k] = acc.value();
                }
            }
            out
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn sqdist(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        unsafe {
            let m = 3 * a.len();
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let mut s0 = _mm512_setzero_pd();
            let mut c0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut c1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= m {
                let d0 = _mm512_sub_pd(_mm512_loadu_pd(ap.add(i)), _mm512_loadu_pd(bp.add(i)));
                let d1 = _mm512_sub_pd(
                    _mm512_loadu_pd(ap.add(i + 8)),
                    _mm512_loadu_pd(bp.add(i + 8)),
                );
                step_prod(&mut s0, &mut c0, d0, d0);
                step_prod(&mut s1, &mut c1, d1, d1);
                i += 16;
            }
            if i + 8 <= m {
                let d0 = _mm512_sub_pd(_mm512_loadu_pd(ap.add(i)), _mm512_loadu_pd(bp.add(i)));
                step_prod(&mut s0, &mut c0, d0, d0);
                i += 8;
            }
            if i < m {
                let rem = m - i;
                let mask = ((1u16 << rem) - 1) as u8;
                let d0 = _mm512_sub_pd(
                    _mm512_maskz_loadu_pd(mask, ap.add(i)),
                    _mm512_maskz_loadu_pd(mask, bp.add(i)),
                );
                step_prod(&mut s0, &mut c0, d0, d0);
            }
            let mut acc = fold(s0, c0);
            acc.merge(fold(s1, c1));
            acc.value()
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn kinetic(m: &[f64], v: &[[f64; 3]]) -> f64 {
        unsafe {
            let n = m.len();
            let vp = v.as_ptr() as *const f64;
            let mp = m.as_ptr();
            let half = _mm512_set1_pd(0.5);
            let mut s0 = _mm512_setzero_pd();
            let mut c0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut c1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= n {
                let (x0, y0, z0) = load8(vp.add(3 * i));
                let (x1, y1, z1) = load8(vp.add(3 * i + 24));
                let w0 = _mm512_mul_pd(half, _mm512_loadu_pd(mp.add(i)));
                let w1 = _mm512_mul_pd(half, _mm512_loadu_pd(mp.add(i + 8)));
                let q0 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(x0, x0), _mm512_mul_pd(y0, y0)),
                    _mm512_mul_pd(z0, z0),
                );
                let q1 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(x1, x1), _mm512_mul_pd(y1, y1)),
                    _mm512_mul_pd(z1, z1),
                );
                step_prod(&mut s0, &mut c0, w0, q0);
                step_prod(&mut s1, &mut c1, w1, q1);
                i += 16;
            }
            if i + 8 <= n {
                let (x0, y0, z0) = load8(vp.add(3 * i));
                let w0 = _mm512_mul_pd(half, _mm512_loadu_pd(mp.add(i)));
                let q0 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(x0, x0), _mm512_mul_pd(y0, y0)),
                    _mm512_mul_pd(z0, z0),
                );
                step_prod(&mut s0, &mut c0, w0, q0);
                i += 8;
            }
            let mut acc = fold(s0, c0);
            acc.merge(fold(s1, c1));
            while i < n {
                let q = (v[i][0] * v[i][0] + v[i][1] * v[i][1]) + v[i][2] * v[i][2];
                acc.add_prod(0.5 * m[i], q);
                i += 1;
            }
            acc.value()
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn store8(p: *mut f64, x: __m512d, y: __m512d, z: __m512d) {
        unsafe {
            let a = _mm512_permutex2var_pd(x, _mm512_setr_epi64(0, 8, 0, 1, 9, 0, 2, 10), y);
            let a = _mm512_mask_permutexvar_pd(
                a,
                0b0010_0100,
                _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 0, 0),
                z,
            );
            let b = _mm512_permutex2var_pd(x, _mm512_setr_epi64(0, 3, 11, 0, 4, 12, 0, 5), y);
            let b = _mm512_mask_permutexvar_pd(
                b,
                0b0100_1001,
                _mm512_setr_epi64(2, 0, 0, 3, 0, 0, 4, 0),
                z,
            );
            let c = _mm512_permutex2var_pd(x, _mm512_setr_epi64(13, 0, 6, 14, 0, 7, 15, 0), y);
            let c = _mm512_mask_permutexvar_pd(
                c,
                0b1001_0010,
                _mm512_setr_epi64(0, 5, 0, 0, 6, 0, 0, 7),
                z,
            );
            _mm512_storeu_pd(p, a);
            _mm512_storeu_pd(p.add(8), b);
            _mm512_storeu_pd(p.add(16), c);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn rotate(
        m: &[[f64; 3]],
        rot: &[[f64; 3]; 3],
        cm: [f64; 3],
        cr: [f64; 3],
        out: &mut [[f64; 3]],
        n: usize,
    ) {
        unsafe {
            let mp = m.as_ptr() as *const f64;
            let op = out.as_mut_ptr() as *mut f64;
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(mp.add(3 * i));
                let px = _mm512_sub_pd(x, _mm512_set1_pd(cm[0]));
                let py = _mm512_sub_pd(y, _mm512_set1_pd(cm[1]));
                let pz = _mm512_sub_pd(z, _mm512_set1_pd(cm[2]));
                let mut o = [_mm512_setzero_pd(); 3];
                for k in 0..3 {
                    let t0 = _mm512_mul_pd(px, _mm512_set1_pd(rot[0][k]));
                    let t1 = _mm512_fmadd_pd(py, _mm512_set1_pd(rot[1][k]), t0);
                    let t2 = _mm512_fmadd_pd(pz, _mm512_set1_pd(rot[2][k]), t1);
                    o[k] = _mm512_add_pd(t2, _mm512_set1_pd(cr[k]));
                }
                store8(op.add(3 * i), o[0], o[1], o[2]);
                i += 8;
            }
            while i < n {
                let p = [m[i][0] - cm[0], m[i][1] - cm[1], m[i][2] - cm[2]];
                for k in 0..3 {
                    out[i][k] = (p[0] * rot[0][k] + p[1] * rot[1][k]) + p[2] * rot[2][k] + cr[k];
                }
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exact_centroid(r: &[[f64; 3]], w: &[f64], n: usize) -> Option<[f64; 3]> {
        unsafe {
            let rp = r.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut sum = [_mm512_setzero_pd(); 3];
            let mut comp = [_mm512_setzero_pd(); 3];
            let mut sig = [_mm512_setzero_pd(); 3];
            let mut flags = _mm512_setzero_si512();
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(rp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                certavx::flag(ww, &mut flags);
                let xs = [x, y, z];
                for d in 0..3 {
                    let hi = _mm512_mul_pd(ww, xs[d]);
                    let lo = _mm512_fmsub_pd(ww, xs[d], hi);
                    certavx::flag(xs[d], &mut flags);
                    certavx::flag(hi, &mut flags);
                    certavx::flag(lo, &mut flags);
                    certavx::push(&mut sum[d], &mut comp[d], &mut sig[d], &mut flags, hi);
                    certavx::push(&mut sum[d], &mut comp[d], &mut sig[d], &mut flags, lo);
                }
                i += 8;
            }
            if _mm512_test_epi64_mask(flags, flags) != 0 {
                return None;
            }
            let mut out = [0.0; 3];
            for d in 0..3 {
                let mut run = certavx::foldrun(sum[d], comp[d], sig[d]);
                let mut t = i;
                while t < n {
                    run.prod(w[t], r[t][d]);
                    t += 1;
                }
                out[d] = run.finish()?;
            }
            Some(out)
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exact_covariance(
        a: &[[f64; 3]],
        b: &[[f64; 3]],
        w: &[f64],
        n: usize,
    ) -> Option<[[f64; 3]; 3]> {
        unsafe {
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut sum = [[_mm512_setzero_pd(); 3]; 3];
            let mut comp = [[_mm512_setzero_pd(); 3]; 3];
            let mut sig = [[_mm512_setzero_pd(); 3]; 3];
            let mut flags = _mm512_setzero_si512();
            let mut i = 0usize;
            while i + 8 <= n {
                let (ax, ay, az) = load8(ap.add(3 * i));
                let (bx, by, bz) = load8(bp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                let aa = [ax, ay, az];
                let bb = [bx, by, bz];
                certavx::flag(ww, &mut flags);
                for j in 0..3 {
                    let hi = _mm512_mul_pd(ww, aa[j]);
                    let lo = _mm512_fmsub_pd(ww, aa[j], hi);
                    certavx::flag(aa[j], &mut flags);
                    certavx::flag(hi, &mut flags);
                    certavx::flag(lo, &mut flags);
                    for k in 0..3 {
                        let h1 = _mm512_mul_pd(hi, bb[k]);
                        let l1 = _mm512_fmsub_pd(hi, bb[k], h1);
                        let h2 = _mm512_mul_pd(lo, bb[k]);
                        let l2 = _mm512_fmsub_pd(lo, bb[k], h2);
                        certavx::flag(bb[k], &mut flags);
                        certavx::flag(h2, &mut flags);
                        certavx::flag(l2, &mut flags);
                        certavx::push(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            h1,
                        );
                        certavx::push(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            l1,
                        );
                        certavx::push(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            h2,
                        );
                        certavx::push(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            l2,
                        );
                    }
                }
                i += 8;
            }
            if _mm512_test_epi64_mask(flags, flags) != 0 {
                return None;
            }
            let mut out = [[0.0; 3]; 3];
            for j in 0..3 {
                for k in 0..3 {
                    let mut run = certavx::foldrun(sum[j][k], comp[j][k], sig[j][k]);
                    let mut t = i;
                    while t < n {
                        run.prod3(w[t], a[t][j], b[t][k]);
                        t += 1;
                    }
                    out[j][k] = run.finish()?;
                }
            }
            Some(out)
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exact_kinetic(m: &[f64], v: &[[f64; 3]], n: usize) -> Option<f64> {
        unsafe {
            let vp = v.as_ptr() as *const f64;
            let mp = m.as_ptr();
            let half = _mm512_set1_pd(0.5);
            let mut sum = [_mm512_setzero_pd(); 3];
            let mut comp = [_mm512_setzero_pd(); 3];
            let mut sig = [_mm512_setzero_pd(); 3];
            let mut flags = _mm512_setzero_si512();
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(vp.add(3 * i));
                let ww = _mm512_mul_pd(half, _mm512_loadu_pd(mp.add(i)));
                certavx::flag(ww, &mut flags);
                let xs = [x, y, z];
                for d in 0..3 {
                    let hi = _mm512_mul_pd(ww, xs[d]);
                    let lo = _mm512_fmsub_pd(ww, xs[d], hi);
                    let h1 = _mm512_mul_pd(hi, xs[d]);
                    let l1 = _mm512_fmsub_pd(hi, xs[d], h1);
                    let h2 = _mm512_mul_pd(lo, xs[d]);
                    let l2 = _mm512_fmsub_pd(lo, xs[d], h2);
                    certavx::flag(xs[d], &mut flags);
                    certavx::flag(hi, &mut flags);
                    certavx::flag(lo, &mut flags);
                    certavx::flag(h2, &mut flags);
                    certavx::flag(l2, &mut flags);
                    certavx::push(&mut sum[d], &mut comp[d], &mut sig[d], &mut flags, h1);
                    certavx::push(&mut sum[d], &mut comp[d], &mut sig[d], &mut flags, l1);
                    certavx::push(&mut sum[d], &mut comp[d], &mut sig[d], &mut flags, h2);
                    certavx::push(&mut sum[d], &mut comp[d], &mut sig[d], &mut flags, l2);
                }
                i += 8;
            }
            if _mm512_test_epi64_mask(flags, flags) != 0 {
                return None;
            }
            let mut run = certavx::foldrun(sum[0], comp[0], sig[0]);
            for d in 1..3 {
                let o = certavx::foldrun(sum[d], comp[d], sig[d]);
                run.absorb(o);
            }
            while i < n {
                let hm = 0.5 * m[i];
                for d in 0..3 {
                    run.prod3(hm, v[i][d], v[i][d]);
                }
                i += 1;
            }
            run.finish()
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exact_sqdist(a: &[[f64; 3]], b: &[[f64; 3]], n: usize) -> Option<f64> {
        unsafe {
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let mut sum = _mm512_setzero_pd();
            let mut comp = _mm512_setzero_pd();
            let mut sig = _mm512_setzero_pd();
            let mut flags = _mm512_setzero_si512();
            let m = 3 * n;
            let mut i = 0usize;
            while i + 8 <= m {
                let da = _mm512_loadu_pd(ap.add(i));
                let db = _mm512_loadu_pd(bp.add(i));
                let d = _mm512_sub_pd(da, db);
                let hi = _mm512_mul_pd(d, d);
                let lo = _mm512_fmsub_pd(d, d, hi);
                certavx::flag(da, &mut flags);
                certavx::flag(db, &mut flags);
                certavx::flag(d, &mut flags);
                certavx::flag(hi, &mut flags);
                certavx::flag(lo, &mut flags);
                certavx::push(&mut sum, &mut comp, &mut sig, &mut flags, hi);
                certavx::push(&mut sum, &mut comp, &mut sig, &mut flags, lo);
                i += 8;
            }
            if _mm512_test_epi64_mask(flags, flags) != 0 {
                return None;
            }
            let mut run = certavx::foldrun(sum, comp, sig);
            while i < m {
                let d = *ap.add(i) - *bp.add(i);
                run.prod(d, d);
                i += 1;
            }
            run.finish()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cloud(n: usize, seed: u64) -> Vec<Row> {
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
    fn frame_sum_keeps_the_cancelled_low_bits() {
        let x = [1e16, 1.0, 1.0, -1e16, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(frame_sum(&x), 2.0);
        let y = [1e16, 1.0, 1.0, 0.0];
        assert_eq!(frame_sum(&y), 1e16 + 2.0);
    }

    #[test]
    fn horn_rotation_recovers_a_known_rotation() {
        let a = cloud(40, 5);
        let (c, s) = (0.4f64.cos(), 0.4f64.sin());
        let b: Vec<Row> = a
            .iter()
            .map(|p| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])
            .collect();
        let w = vec![1.0 / 40.0; 40];
        let (rot, rmsd, _, _) = frame_kabsch(&a, &b, &w);
        assert!(rmsd < 1e-12, "{}", rmsd);
        let det = rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
            - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
            + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0]);
        assert!((det - 1.0).abs() < 1e-12);
    }

    #[test]
    fn frame_exact_reductions_round_the_exact_sum() {
        let r = cloud(40, 9);
        let w = vec![0.025; 40];
        let c = frame_exact_centroid(&r, &w);
        for d in 0..3 {
            let col: Vec<f64> = r.iter().map(|p| p[d]).collect();
            assert_eq!(c[d].to_bits(), crate::repro::repro_dot(&w, &col).to_bits());
        }
        let flat: Vec<f64> = r.iter().flatten().copied().collect();
        assert_eq!(
            frame_exact_sum(&flat).to_bits(),
            crate::repro::repro_sum(&flat).to_bits()
        );
    }

    #[test]
    fn frame_kernels_match_small_values() {
        let r = [[1.0, 2.0, 3.0]; 16];
        let w = [0.0625; 16];
        assert_eq!(frame_centroid(&r, &w), [1.0, 2.0, 3.0]);
        let h = frame_covariance(&r, &r, &w);
        assert_eq!(h[0][0], 1.0);
        assert_eq!(h[0][2], 3.0);
        assert_eq!(frame_sqdist(&r, &r), 0.0);
        assert_eq!(frame_kinetic(&[2.0; 16], &r), 224.0);
    }
}
