//! Batch distance and wrap arithmetic for linkcell and minimage.
//!
//! `open_dist2_many` is the open squared Euclidean distance from one point
//! to packed rows. `wrap_many` is the fractional minimum-image wrap of
//! packed differences. Both keep the plain rounded products of the
//! libraries that call them, eight lanes at a time on AVX-512F.

/// Open squared Euclidean distances from `p` to each row of `qs`.
///
/// `out[k] = |qs[k] - p|^2`, with `(dx*dx + dy*dy) + dz*dz`.
#[inline]
pub fn open_dist2_many(p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
    let n = qs.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::open_dist2_many(p, &qs[..n], &mut out[..n]) };
        return;
    }
    for k in 0..n {
        let x = qs[k][0] - p[0];
        let y = qs[k][1] - p[1];
        let z = qs[k][2] - p[2];
        out[k] = (x * x + y * y) + z * z;
    }
}

/// Open Euclidean distance matrix of packed rows, `n x n` row-major.
///
/// `out[i*n + j] = |r[i] - r[j]|`.
#[inline]
pub fn open_pair_distances(r: &[[f64; 3]], out: &mut [f64]) {
    let n = r.len();
    assert_eq!(out.len(), n * n);
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 16 && n < 1024 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::open_pair_distances_sym(r, out) };
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::open_pair_distances(r, out) };
        return;
    }
    for i in 0..n {
        for j in 0..n {
            let x = r[i][0] - r[j][0];
            let y = r[i][1] - r[j][1];
            let z = r[i][2] - r[j][2];
            out[i * n + j] = ((x * x + y * y) + z * z).sqrt();
        }
    }
}

/// Squared orthorhombic minimum-image distances for packed pair lists.
#[inline]
pub fn dist2_ortho_pairs(l: [f64; 3], ps: &[[f64; 3]], qs: &[[f64; 3]], out: &mut [f64]) {
    let n = ps.len().min(qs.len()).min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::dist2_ortho_pairs(l, &ps[..n], &qs[..n], &mut out[..n]) };
        return;
    }
    for k in 0..n {
        let d = [
            qs[k][0] - ps[k][0],
            qs[k][1] - ps[k][1],
            qs[k][2] - ps[k][2],
        ];
        out[k] = dist2_ortho_one(l, d);
    }
}

/// Squared general-cell minimum-image distances for packed pair lists.
#[inline]
pub fn dist2_wrap_pairs(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) {
    let n = ps.len().min(qs.len()).min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::dist2_wrap_pairs(h, hinv, &ps[..n], &qs[..n], &mut out[..n]) };
        return;
    }
    for k in 0..n {
        let d = [
            qs[k][0] - ps[k][0],
            qs[k][1] - ps[k][1],
            qs[k][2] - ps[k][2],
        ];
        let w = wrap_one(h, hinv, d);
        out[k] = (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2];
    }
}

/// Orthorhombic minimum-image wrap of packed differences.
///
/// Each axis is folded into [-L/2, L/2) the way minimage folds one
/// difference: one neighbouring image by two selects, and farther images
/// by d - L floor(d / L + 1/2) followed by the same two selects.
#[inline]
pub fn wrap_ortho_many(l: [f64; 3], diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
    let n = diffs.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::wrap_ortho_many(l, &diffs[..n], &mut out[..n]) };
        return;
    }
    for i in 0..n {
        out[i] = wrap_ortho_one(l, diffs[i]);
    }
}

/// Squared orthorhombic minimum-image distances from p to each row of qs.
#[inline]
pub fn dist2_ortho_many(l: [f64; 3], p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
    let n = qs.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::dist2_ortho_many(l, p, &qs[..n], &mut out[..n]) };
        return;
    }
    for k in 0..n {
        let d = [qs[k][0] - p[0], qs[k][1] - p[1], qs[k][2] - p[2]];
        out[k] = dist2_ortho_one(l, d);
    }
}

/// Squared minimum-image distances from p to each row of qs in a
/// general cell. h holds the lattice vectors as columns.
#[inline]
pub fn dist2_wrap_many(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    p: [f64; 3],
    qs: &[[f64; 3]],
    out: &mut [f64],
) {
    let n = qs.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::dist2_wrap_many(h, hinv, p, &qs[..n], &mut out[..n]) };
        return;
    }
    for k in 0..n {
        let d = [qs[k][0] - p[0], qs[k][1] - p[1], qs[k][2] - p[2]];
        let w = wrap_one(h, hinv, d);
        out[k] = (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2];
    }
}

#[inline(always)]
fn floor_fast(x: f64) -> f64 {
    if x.abs() < 4503599627370496.0 {
        let t = x as i64 as f64;
        if t > x { t - 1.0 } else { t }
    } else {
        x
    }
}

#[inline(always)]
fn wrap_axis(d: f64, length: f64, far: bool) -> f64 {
    let half = 0.5 * length;
    if far {
        let w = d - length * floor_fast(d / length + 0.5);
        let w = if w < -half { w + length } else { w };
        if w >= half { w - length } else { w }
    } else {
        let w = d + if d < -half { length } else { 0.0 };
        w - if w >= half { length } else { 0.0 }
    }
}

#[inline(always)]
fn wrap_ortho_one(l: [f64; 3], d: [f64; 3]) -> [f64; 3] {
    let far = (d[0].abs() >= l[0]) | (d[1].abs() >= l[1]) | (d[2].abs() >= l[2]);
    if far {
        [
            wrap_axis(d[0], l[0], d[0].abs() >= l[0]),
            wrap_axis(d[1], l[1], d[1].abs() >= l[1]),
            wrap_axis(d[2], l[2], d[2].abs() >= l[2]),
        ]
    } else {
        [
            wrap_axis(d[0], l[0], false),
            wrap_axis(d[1], l[1], false),
            wrap_axis(d[2], l[2], false),
        ]
    }
}

#[inline(always)]
fn dist2_ortho_one(l: [f64; 3], d: [f64; 3]) -> f64 {
    let a = [d[0].abs(), d[1].abs(), d[2].abs()];
    let b = [l[0] - a[0], l[1] - a[1], l[2] - a[2]];
    if (b[0] < 0.0) | (b[1] < 0.0) | (b[2] < 0.0) {
        let w = [
            wrap_axis(d[0], l[0], d[0].abs() >= l[0]),
            wrap_axis(d[1], l[1], d[1].abs() >= l[1]),
            wrap_axis(d[2], l[2], d[2].abs() >= l[2]),
        ];
        return (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2];
    }
    let mut w = [0.0; 3];
    for k in 0..3 {
        w[k] = if b[k] < a[k] { b[k] } else { a[k] };
    }
    (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]
}

/// Fractional minimum-image wrap of packed differences.
///
/// `h` holds the lattice vectors as columns and `hinv` is its inverse.
/// Each fractional coordinate is reduced by the integer nearest to it, with
/// halves rounded away from zero, which is the engine wrap.
#[inline]
pub fn wrap_many(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    diffs: &[[f64; 3]],
    out: &mut [[f64; 3]],
) {
    let n = diffs.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F.
        unsafe { avx::wrap_many(h, hinv, &diffs[..n], &mut out[..n]) };
        return;
    }
    for i in 0..n {
        out[i] = wrap_one(h, hinv, diffs[i]);
    }
}

#[inline(always)]
fn round_away(x: f64) -> f64 {
    if x.abs() < 4503599627370496.0 {
        let t = x + 0.499_999_999_999_999_94_f64.copysign(x);
        t as i64 as f64
    } else {
        x
    }
}

#[inline(always)]
fn wrap_one(h: &[[f64; 3]; 3], hinv: &[[f64; 3]; 3], d: [f64; 3]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for k in 0..3 {
        let f = (hinv[0][k] * d[0] + hinv[1][k] * d[1]) + hinv[2][k] * d[2];
        s[k] = f - round_away(f);
    }
    [
        (h[0][0] * s[0] + h[1][0] * s[1]) + h[2][0] * s[2],
        (h[0][1] * s[0] + h[1][1] * s[1]) + h[2][1] * s[2],
        (h[0][2] * s[0] + h[1][2] * s[1]) + h[2][2] * s[2],
    ]
}

#[inline(always)]
fn have_avx512() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx {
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
    #[inline]
    unsafe fn round_away(x: __m512d) -> __m512d {
        {
            let signed = _mm512_castsi512_pd(_mm512_or_si512(
                _mm512_castpd_si512(_mm512_set1_pd(0.499_999_999_999_999_94)),
                _mm512_and_si512(
                    _mm512_castpd_si512(_mm512_set1_pd(-0.0)),
                    _mm512_castpd_si512(x),
                ),
            ));
            _mm512_roundscale_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm512_add_pd(
                x, signed,
            ))
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn wrap_ortho_many(l: [f64; 3], diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
        unsafe {
            let n = diffs.len();
            let dp = diffs.as_ptr() as *const f64;
            let op = out.as_mut_ptr() as *mut f64;
            let lv = [
                _mm512_set1_pd(l[0]),
                _mm512_set1_pd(l[1]),
                _mm512_set1_pd(l[2]),
            ];
            let rv = [
                _mm512_set1_pd(1.0 / l[0]),
                _mm512_set1_pd(1.0 / l[1]),
                _mm512_set1_pd(1.0 / l[2]),
            ];
            let hv = [
                _mm512_mul_pd(lv[0], _mm512_set1_pd(0.5)),
                _mm512_mul_pd(lv[1], _mm512_set1_pd(0.5)),
                _mm512_mul_pd(lv[2], _mm512_set1_pd(0.5)),
            ];
            let zero = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(dp.add(3 * i));
                let d = [x, y, z];
                let mut w = d;
                for k in 0..3 {
                    let q = _mm512_add_pd(_mm512_mul_pd(d[k], rv[k]), _mm512_set1_pd(0.5));
                    let fl =
                        _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(q);
                    let mut t = _mm512_sub_pd(d[k], _mm512_mul_pd(lv[k], fl));
                    let nh = _mm512_sub_pd(zero, hv[k]);
                    let up = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(t, nh);
                    t = _mm512_add_pd(t, _mm512_maskz_mov_pd(up, lv[k]));
                    let down = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(t, hv[k]);
                    t = _mm512_sub_pd(t, _mm512_maskz_mov_pd(down, lv[k]));
                    w[k] = _mm512_add_pd(t, zero);
                }
                store8(op.add(3 * i), w[0], w[1], w[2]);
                i += 8;
            }
            while i < n {
                out[i] = super::wrap_ortho_one(l, diffs[i]);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn dist2_ortho_many(
        l: [f64; 3],
        p: [f64; 3],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        unsafe {
            let n = qs.len();
            let qp = qs.as_ptr() as *const f64;
            let pv = [
                _mm512_set1_pd(p[0]),
                _mm512_set1_pd(p[1]),
                _mm512_set1_pd(p[2]),
            ];
            let lv = [
                _mm512_set1_pd(l[0]),
                _mm512_set1_pd(l[1]),
                _mm512_set1_pd(l[2]),
            ];
            let rv = [
                _mm512_set1_pd(1.0 / l[0]),
                _mm512_set1_pd(1.0 / l[1]),
                _mm512_set1_pd(1.0 / l[2]),
            ];
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(qp.add(3 * i));
                let d = [
                    _mm512_sub_pd(x, pv[0]),
                    _mm512_sub_pd(y, pv[1]),
                    _mm512_sub_pd(z, pv[2]),
                ];
                let mut w = d;
                for k in 0..3 {
                    let ax = _mm512_abs_pd(d[k]);
                    let nimg = round_away(_mm512_mul_pd(ax, rv[k]));
                    w[k] = _mm512_sub_pd(ax, _mm512_mul_pd(lv[k], nimg));
                }
                let s = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(w[0], w[0]), _mm512_mul_pd(w[1], w[1])),
                    _mm512_mul_pd(w[2], w[2]),
                );
                _mm512_storeu_pd(out.as_mut_ptr().add(i), s);
                i += 8;
            }
            while i < n {
                let d = [qs[i][0] - p[0], qs[i][1] - p[1], qs[i][2] - p[2]];
                out[i] = super::dist2_ortho_one(l, d);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn dist2_wrap_many(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        p: [f64; 3],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        unsafe {
            let n = qs.len();
            let qp = qs.as_ptr() as *const f64;
            let px = _mm512_set1_pd(p[0]);
            let py = _mm512_set1_pd(p[1]);
            let pz = _mm512_set1_pd(p[2]);
            let i00 = _mm512_set1_pd(hinv[0][0]);
            let i10 = _mm512_set1_pd(hinv[1][0]);
            let i20 = _mm512_set1_pd(hinv[2][0]);
            let i01 = _mm512_set1_pd(hinv[0][1]);
            let i11 = _mm512_set1_pd(hinv[1][1]);
            let i21 = _mm512_set1_pd(hinv[2][1]);
            let i02 = _mm512_set1_pd(hinv[0][2]);
            let i12 = _mm512_set1_pd(hinv[1][2]);
            let i22 = _mm512_set1_pd(hinv[2][2]);
            let h00 = _mm512_set1_pd(h[0][0]);
            let h10 = _mm512_set1_pd(h[1][0]);
            let h20 = _mm512_set1_pd(h[2][0]);
            let h01 = _mm512_set1_pd(h[0][1]);
            let h11 = _mm512_set1_pd(h[1][1]);
            let h21 = _mm512_set1_pd(h[2][1]);
            let h02 = _mm512_set1_pd(h[0][2]);
            let h12 = _mm512_set1_pd(h[1][2]);
            let h22 = _mm512_set1_pd(h[2][2]);
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(qp.add(3 * i));
                let x = _mm512_sub_pd(x, px);
                let y = _mm512_sub_pd(y, py);
                let z = _mm512_sub_pd(z, pz);
                let f0 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(x, i00), _mm512_mul_pd(y, i10)),
                    _mm512_mul_pd(z, i20),
                );
                let f1 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(x, i01), _mm512_mul_pd(y, i11)),
                    _mm512_mul_pd(z, i21),
                );
                let f2 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(x, i02), _mm512_mul_pd(y, i12)),
                    _mm512_mul_pd(z, i22),
                );
                let f0 = _mm512_sub_pd(f0, round_away(f0));
                let f1 = _mm512_sub_pd(f1, round_away(f1));
                let f2 = _mm512_sub_pd(f2, round_away(f2));
                let o0 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(f0, h00), _mm512_mul_pd(f1, h10)),
                    _mm512_mul_pd(f2, h20),
                );
                let o1 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(f0, h01), _mm512_mul_pd(f1, h11)),
                    _mm512_mul_pd(f2, h21),
                );
                let o2 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(f0, h02), _mm512_mul_pd(f1, h12)),
                    _mm512_mul_pd(f2, h22),
                );
                let s = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(o0, o0), _mm512_mul_pd(o1, o1)),
                    _mm512_mul_pd(o2, o2),
                );
                _mm512_storeu_pd(out.as_mut_ptr().add(i), s);
                i += 8;
            }
            while i < n {
                let d = [qs[i][0] - p[0], qs[i][1] - p[1], qs[i][2] - p[2]];
                let w = super::wrap_one(h, hinv, d);
                out[i] = (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2];
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn dist2_ortho_pairs(
        l: [f64; 3],
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        unsafe {
            let n = qs.len();
            let qp = qs.as_ptr() as *const f64;
            let pp = ps.as_ptr() as *const f64;
            let lv = [
                _mm512_set1_pd(l[0]),
                _mm512_set1_pd(l[1]),
                _mm512_set1_pd(l[2]),
            ];
            let rv = [
                _mm512_set1_pd(1.0 / l[0]),
                _mm512_set1_pd(1.0 / l[1]),
                _mm512_set1_pd(1.0 / l[2]),
            ];
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(qp.add(3 * i));
                let (px, py, pz) = load8(pp.add(3 * i));
                let d = [
                    _mm512_sub_pd(x, px),
                    _mm512_sub_pd(y, py),
                    _mm512_sub_pd(z, pz),
                ];
                let mut w = d;
                for k in 0..3 {
                    let ax = _mm512_abs_pd(d[k]);
                    let nimg = round_away(_mm512_mul_pd(ax, rv[k]));
                    w[k] = _mm512_sub_pd(ax, _mm512_mul_pd(lv[k], nimg));
                }
                let s = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(w[0], w[0]), _mm512_mul_pd(w[1], w[1])),
                    _mm512_mul_pd(w[2], w[2]),
                );
                _mm512_storeu_pd(out.as_mut_ptr().add(i), s);
                i += 8;
            }
            while i < n {
                let d = [
                    qs[i][0] - ps[i][0],
                    qs[i][1] - ps[i][1],
                    qs[i][2] - ps[i][2],
                ];
                out[i] = super::dist2_ortho_one(l, d);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn dist2_wrap_pairs(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        unsafe {
            let n = qs.len();
            let qp = qs.as_ptr() as *const f64;
            let pp = ps.as_ptr() as *const f64;
            let inv = [
                [
                    _mm512_set1_pd(hinv[0][0]),
                    _mm512_set1_pd(hinv[1][0]),
                    _mm512_set1_pd(hinv[2][0]),
                ],
                [
                    _mm512_set1_pd(hinv[0][1]),
                    _mm512_set1_pd(hinv[1][1]),
                    _mm512_set1_pd(hinv[2][1]),
                ],
                [
                    _mm512_set1_pd(hinv[0][2]),
                    _mm512_set1_pd(hinv[1][2]),
                    _mm512_set1_pd(hinv[2][2]),
                ],
            ];
            let hh = [
                [
                    _mm512_set1_pd(h[0][0]),
                    _mm512_set1_pd(h[1][0]),
                    _mm512_set1_pd(h[2][0]),
                ],
                [
                    _mm512_set1_pd(h[0][1]),
                    _mm512_set1_pd(h[1][1]),
                    _mm512_set1_pd(h[2][1]),
                ],
                [
                    _mm512_set1_pd(h[0][2]),
                    _mm512_set1_pd(h[1][2]),
                    _mm512_set1_pd(h[2][2]),
                ],
            ];
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(qp.add(3 * i));
                let (px, py, pz) = load8(pp.add(3 * i));
                let (o0, o1, o2) = wrap8(
                    &inv,
                    &hh,
                    _mm512_sub_pd(x, px),
                    _mm512_sub_pd(y, py),
                    _mm512_sub_pd(z, pz),
                );
                let s = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(o0, o0), _mm512_mul_pd(o1, o1)),
                    _mm512_mul_pd(o2, o2),
                );
                _mm512_storeu_pd(out.as_mut_ptr().add(i), s);
                i += 8;
            }
            while i < n {
                let d = [
                    qs[i][0] - ps[i][0],
                    qs[i][1] - ps[i][1],
                    qs[i][2] - ps[i][2],
                ];
                let w = super::wrap_one(h, hinv, d);
                out[i] = (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2];
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn open_dist2_many(p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
        unsafe {
            let n = qs.len();
            let qp = qs.as_ptr() as *const f64;
            let px = _mm512_set1_pd(p[0]);
            let py = _mm512_set1_pd(p[1]);
            let pz = _mm512_set1_pd(p[2]);
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(qp.add(3 * i));
                let dx = _mm512_sub_pd(x, px);
                let dy = _mm512_sub_pd(y, py);
                let dz = _mm512_sub_pd(z, pz);
                let s = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                    _mm512_mul_pd(dz, dz),
                );
                _mm512_storeu_pd(out.as_mut_ptr().add(i), s);
                i += 8;
            }
            while i < n {
                let dx = qs[i][0] - p[0];
                let dy = qs[i][1] - p[1];
                let dz = qs[i][2] - p[2];
                out[i] = (dx * dx + dy * dy) + dz * dz;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn open_pair_distances(r: &[[f64; 3]], out: &mut [f64]) {
        unsafe {
            let n = r.len();
            let rp = r.as_ptr() as *const f64;
            let op = out.as_mut_ptr();
            let np = (n + 7) & !7;
            let mut stack = core::mem::MaybeUninit::<[f64; 3 * 256]>::uninit();
            let mut heap;
            let (xp, yp, zp): (*mut f64, *mut f64, *mut f64) = if np <= 256 {
                let b = stack.as_mut_ptr() as *mut f64;
                (b, b.add(np), b.add(2 * np))
            } else {
                heap = alloc::vec![0.0f64; 3 * np];
                let b = heap.as_mut_ptr();
                (b, b.add(np), b.add(2 * np))
            };
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(rp.add(3 * i));
                _mm512_storeu_pd(xp.add(i), x);
                _mm512_storeu_pd(yp.add(i), y);
                _mm512_storeu_pd(zp.add(i), z);
                i += 8;
            }
            while i < n {
                *xp.add(i) = r[i][0];
                *yp.add(i) = r[i][1];
                *zp.add(i) = r[i][2];
                i += 1;
            }
            while i < np {
                *xp.add(i) = 0.0;
                *yp.add(i) = 0.0;
                *zp.add(i) = 0.0;
                i += 1;
            }
            let mut i = 0usize;
            while i + 4 <= n {
                let mut xs = [_mm512_setzero_pd(); 4];
                let mut ys = [_mm512_setzero_pd(); 4];
                let mut zs = [_mm512_setzero_pd(); 4];
                for q in 0..4 {
                    xs[q] = _mm512_set1_pd(*xp.add(i + q));
                    ys[q] = _mm512_set1_pd(*yp.add(i + q));
                    zs[q] = _mm512_set1_pd(*zp.add(i + q));
                }
                let mut j = 0usize;
                while j + 8 <= n {
                    let x = _mm512_loadu_pd(xp.add(j));
                    let y = _mm512_loadu_pd(yp.add(j));
                    let z = _mm512_loadu_pd(zp.add(j));
                    for q in 0..4 {
                        let dx = _mm512_sub_pd(xs[q], x);
                        let dy = _mm512_sub_pd(ys[q], y);
                        let dz = _mm512_sub_pd(zs[q], z);
                        let s = _mm512_add_pd(
                            _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                            _mm512_mul_pd(dz, dz),
                        );
                        _mm512_storeu_pd(op.add((i + q) * n + j), _mm512_sqrt_pd(s));
                    }
                    j += 8;
                }
                if j < n {
                    let mask = ((1u16 << (n - j)) - 1) as u8;
                    let x = _mm512_loadu_pd(xp.add(j));
                    let y = _mm512_loadu_pd(yp.add(j));
                    let z = _mm512_loadu_pd(zp.add(j));
                    for q in 0..4 {
                        let dx = _mm512_sub_pd(xs[q], x);
                        let dy = _mm512_sub_pd(ys[q], y);
                        let dz = _mm512_sub_pd(zs[q], z);
                        let s = _mm512_add_pd(
                            _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                            _mm512_mul_pd(dz, dz),
                        );
                        _mm512_mask_storeu_pd(op.add((i + q) * n + j), mask, _mm512_sqrt_pd(s));
                    }
                }
                i += 4;
            }
            while i < n {
                let x0 = _mm512_set1_pd(*xp.add(i));
                let y0 = _mm512_set1_pd(*yp.add(i));
                let z0 = _mm512_set1_pd(*zp.add(i));
                let mut j = 0usize;
                while j < n {
                    let dx = _mm512_sub_pd(x0, _mm512_loadu_pd(xp.add(j)));
                    let dy = _mm512_sub_pd(y0, _mm512_loadu_pd(yp.add(j)));
                    let dz = _mm512_sub_pd(z0, _mm512_loadu_pd(zp.add(j)));
                    let s = _mm512_add_pd(
                        _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                        _mm512_mul_pd(dz, dz),
                    );
                    let d = _mm512_sqrt_pd(s);
                    if j + 8 <= n {
                        _mm512_storeu_pd(op.add(i * n + j), d);
                    } else {
                        let mask = ((1u16 << (n - j)) - 1) as u8;
                        _mm512_mask_storeu_pd(op.add(i * n + j), mask, d);
                    }
                    j += 8;
                }
                i += 1;
            }
        }
    }

    /// Transpose an 8x8 block of f64 held as eight rows.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn transpose8(r: [__m512d; 8]) -> [__m512d; 8] {
        let t0 = _mm512_unpacklo_pd(r[0], r[1]);
        let t1 = _mm512_unpackhi_pd(r[0], r[1]);
        let t2 = _mm512_unpacklo_pd(r[2], r[3]);
        let t3 = _mm512_unpackhi_pd(r[2], r[3]);
        let t4 = _mm512_unpacklo_pd(r[4], r[5]);
        let t5 = _mm512_unpackhi_pd(r[4], r[5]);
        let t6 = _mm512_unpacklo_pd(r[6], r[7]);
        let t7 = _mm512_unpackhi_pd(r[6], r[7]);
        let u0 = _mm512_shuffle_f64x2::<0x88>(t0, t2);
        let u1 = _mm512_shuffle_f64x2::<0x88>(t1, t3);
        let u2 = _mm512_shuffle_f64x2::<0xDD>(t0, t2);
        let u3 = _mm512_shuffle_f64x2::<0xDD>(t1, t3);
        let u4 = _mm512_shuffle_f64x2::<0x88>(t4, t6);
        let u5 = _mm512_shuffle_f64x2::<0x88>(t5, t7);
        let u6 = _mm512_shuffle_f64x2::<0xDD>(t4, t6);
        let u7 = _mm512_shuffle_f64x2::<0xDD>(t5, t7);
        [
            _mm512_shuffle_f64x2::<0x88>(u0, u4),
            _mm512_shuffle_f64x2::<0x88>(u1, u5),
            _mm512_shuffle_f64x2::<0x88>(u2, u6),
            _mm512_shuffle_f64x2::<0x88>(u3, u7),
            _mm512_shuffle_f64x2::<0xDD>(u0, u4),
            _mm512_shuffle_f64x2::<0xDD>(u1, u5),
            _mm512_shuffle_f64x2::<0xDD>(u2, u6),
            _mm512_shuffle_f64x2::<0xDD>(u3, u7),
        ]
    }

    /// Upper triangle of 8x8 tiles, mirrored through a register transpose.
    /// The distance of (i, j) and (j, i) is the same rounded expression.
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn open_pair_distances_sym(r: &[[f64; 3]], out: &mut [f64]) {
        unsafe {
            let n = r.len();
            let rp = r.as_ptr() as *const f64;
            let op = out.as_mut_ptr();
            let np = (n + 7) & !7;
            let mut stack = core::mem::MaybeUninit::<[f64; 3 * 1024]>::uninit();
            let b = stack.as_mut_ptr() as *mut f64;
            let (xp, yp, zp) = (b, b.add(np), b.add(2 * np));
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(rp.add(3 * i));
                _mm512_storeu_pd(xp.add(i), x);
                _mm512_storeu_pd(yp.add(i), y);
                _mm512_storeu_pd(zp.add(i), z);
                i += 8;
            }
            while i < n {
                *xp.add(i) = r[i][0];
                *yp.add(i) = r[i][1];
                *zp.add(i) = r[i][2];
                i += 1;
            }
            while i < np {
                *xp.add(i) = 0.0;
                *yp.add(i) = 0.0;
                *zp.add(i) = 0.0;
                i += 1;
            }
            let mut bi = 0usize;
            while bi < n {
                let mut bj = bi;
                while bj < n {
                    let xv = _mm512_loadu_pd(xp.add(bj));
                    let yv = _mm512_loadu_pd(yp.add(bj));
                    let zv = _mm512_loadu_pd(zp.add(bj));
                    let mut rows = [_mm512_setzero_pd(); 8];
                    for q in 0..8 {
                        let dx = _mm512_sub_pd(_mm512_set1_pd(*xp.add(bi + q)), xv);
                        let dy = _mm512_sub_pd(_mm512_set1_pd(*yp.add(bi + q)), yv);
                        let dz = _mm512_sub_pd(_mm512_set1_pd(*zp.add(bi + q)), zv);
                        let s = _mm512_add_pd(
                            _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                            _mm512_mul_pd(dz, dz),
                        );
                        rows[q] = _mm512_sqrt_pd(s);
                    }
                    let mcol = if bj + 8 <= n {
                        0xffu8
                    } else {
                        ((1u16 << (n - bj)) - 1) as u8
                    };
                    for q in 0..8 {
                        if bi + q < n {
                            _mm512_mask_storeu_pd(op.add((bi + q) * n + bj), mcol, rows[q]);
                        }
                    }
                    if bj != bi {
                        let t = transpose8(rows);
                        let mrow = if bi + 8 <= n {
                            0xffu8
                        } else {
                            ((1u16 << (n - bi)) - 1) as u8
                        };
                        for q in 0..8 {
                            if bj + q < n {
                                _mm512_mask_storeu_pd(op.add((bj + q) * n + bi), mrow, t[q]);
                            }
                        }
                    }
                    bj += 8;
                }
                bi += 8;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn wrap_many(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        diffs: &[[f64; 3]],
        out: &mut [[f64; 3]],
    ) {
        unsafe {
            let n = diffs.len();
            let dp = diffs.as_ptr() as *const f64;
            let op = out.as_mut_ptr() as *mut f64;
            let inv = [
                [
                    _mm512_set1_pd(hinv[0][0]),
                    _mm512_set1_pd(hinv[1][0]),
                    _mm512_set1_pd(hinv[2][0]),
                ],
                [
                    _mm512_set1_pd(hinv[0][1]),
                    _mm512_set1_pd(hinv[1][1]),
                    _mm512_set1_pd(hinv[2][1]),
                ],
                [
                    _mm512_set1_pd(hinv[0][2]),
                    _mm512_set1_pd(hinv[1][2]),
                    _mm512_set1_pd(hinv[2][2]),
                ],
            ];
            let hh = [
                [
                    _mm512_set1_pd(h[0][0]),
                    _mm512_set1_pd(h[1][0]),
                    _mm512_set1_pd(h[2][0]),
                ],
                [
                    _mm512_set1_pd(h[0][1]),
                    _mm512_set1_pd(h[1][1]),
                    _mm512_set1_pd(h[2][1]),
                ],
                [
                    _mm512_set1_pd(h[0][2]),
                    _mm512_set1_pd(h[1][2]),
                    _mm512_set1_pd(h[2][2]),
                ],
            ];
            let mut i = 0usize;
            while i + 16 <= n {
                let (x0, y0, z0) = load8(dp.add(3 * i));
                let (x1, y1, z1) = load8(dp.add(3 * i + 24));
                let (a0, a1, a2) = wrap8(&inv, &hh, x0, y0, z0);
                let (b0, b1, b2) = wrap8(&inv, &hh, x1, y1, z1);
                store8(op.add(3 * i), a0, a1, a2);
                store8(op.add(3 * i + 24), b0, b1, b2);
                i += 16;
            }
            while i + 8 <= n {
                let (x, y, z) = load8(dp.add(3 * i));
                let (a0, a1, a2) = wrap8(&inv, &hh, x, y, z);
                store8(op.add(3 * i), a0, a1, a2);
                i += 8;
            }
            if i < n {
                let m = n - i;
                let mut tmp = [0.0f64; 24];
                let q = dp.add(3 * i);
                let mut t = 0usize;
                while t < 3 * m {
                    tmp[t] = *q.add(t);
                    t += 1;
                }
                let (x, y, z) = load8(tmp.as_ptr());
                let (a0, a1, a2) = wrap8(&inv, &hh, x, y, z);
                store8(tmp.as_mut_ptr(), a0, a1, a2);
                let o = op.add(3 * i);
                let mut t = 0usize;
                while t < 3 * m {
                    *o.add(t) = tmp[t];
                    t += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn wrap8(
        inv: &[[__m512d; 3]; 3],
        hh: &[[__m512d; 3]; 3],
        x: __m512d,
        y: __m512d,
        z: __m512d,
    ) -> (__m512d, __m512d, __m512d) {
        unsafe {
            let f0 = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(x, inv[0][0]), _mm512_mul_pd(y, inv[0][1])),
                _mm512_mul_pd(z, inv[0][2]),
            );
            let f1 = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(x, inv[1][0]), _mm512_mul_pd(y, inv[1][1])),
                _mm512_mul_pd(z, inv[1][2]),
            );
            let f2 = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(x, inv[2][0]), _mm512_mul_pd(y, inv[2][1])),
                _mm512_mul_pd(z, inv[2][2]),
            );
            let f0 = _mm512_sub_pd(f0, round_away(f0));
            let f1 = _mm512_sub_pd(f1, round_away(f1));
            let f2 = _mm512_sub_pd(f2, round_away(f2));
            let o0 = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(f0, hh[0][0]), _mm512_mul_pd(f1, hh[0][1])),
                _mm512_mul_pd(f2, hh[0][2]),
            );
            let o1 = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(f0, hh[1][0]), _mm512_mul_pd(f1, hh[1][1])),
                _mm512_mul_pd(f2, hh[1][2]),
            );
            let o2 = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(f0, hh[2][0]), _mm512_mul_pd(f1, hh[2][1])),
                _mm512_mul_pd(f2, hh[2][2]),
            );
            (o0, o1, o2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_dist2_many_matches_the_plain_sum_of_squares() {
        let qs: Vec<[f64; 3]> = (0..37)
            .map(|i| [i as f64 * 0.3, 1.0 - i as f64, 0.5 * i as f64])
            .collect();
        let p = [0.25, -1.5, 2.0];
        let mut out = vec![0.0; qs.len()];
        open_dist2_many(p, &qs, &mut out);
        for (q, o) in qs.iter().zip(&out) {
            let (x, y, z) = (q[0] - p[0], q[1] - p[1], q[2] - p[2]);
            assert_eq!(o.to_bits(), ((x * x + y * y) + z * z).to_bits());
        }
    }

    #[test]
    fn wrap_many_folds_a_far_difference_into_the_cell() {
        let h = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
        let hinv = [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]];
        let d: Vec<[f64; 3]> = (0..19).map(|i| [9.2 + i as f64, -7.0, 0.2]).collect();
        let mut out = vec![[0.0; 3]; d.len()];
        wrap_many(&h, &hinv, &d, &mut out);
        for (a, b) in d.iter().zip(&out) {
            for k in 0..3 {
                assert!(b[k] >= -5.0 - 1e-12 && b[k] <= 5.0 + 1e-12);
                let shift = (a[k] - b[k]) / 10.0;
                assert!((shift - shift.round()).abs() < 1e-12);
            }
        }
    }
}
