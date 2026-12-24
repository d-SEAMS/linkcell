// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sum2 and Dot2 over array-of-structures coordinate frames.
//!
//! `readcon` stores one atom as three contiguous `f64`s. A centroid or a
//! kinetic energy is three strided reductions of that layout. These kernels
//! walk the rows once, deinterleave eight atoms, and update an Ogita–Rump–Oishi
//! accumulator per lane. The lane association depends only on the length:
//! lane `k` owns atoms `k, k+8, k+16, ...`, the tail is `Sum2` after the
//! eight-lane merge, and the merge tree is the same one `sum2` uses for
//! `8 <= n < 16`.
//!
//! The AVX-512 path is bit-identical to the scalar path. Callers that need a
//! rank-invariant exact value use [`repro_weighted_rows`] and [`repro_kinetic`].

use crate::eft::two_prod_fma;
use crate::repro::ReproAcc;

/// Sum2 of `w[i] * rows[i][d]` for each coordinate `d`.
///
/// Lengths must match. The error bound is the Dot2 bound of Ogita, Rump, and
/// Oishi: about `n * u^2` times the sum of absolute products, with `u` the
/// unit roundoff.
#[must_use]
pub fn sum2_weighted_rows(rows: &[[f64; 3]], w: &[f64]) -> [f64; 3] {
    assert_eq!(
        rows.len(),
        w.len(),
        "sum2_weighted_rows: slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if rows.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
        return unsafe { sum2_weighted_rows_avx512(rows, w) };
    }
    sum2_weighted_rows_scalar(rows, w)
}

/// Sum2 of the per-atom kinetic terms `0.5 * mass[i] * (vx^2 + vy^2 + vz^2)`.
///
/// Each term is the same IEEE expression a four-lane kinetic energy already
/// evaluates. The reduction is an eight-lane Sum2, so a cancelled contribution
/// that shared a lane can be recovered, and the Dot2 error bound applies to
/// that sum. Lengths must match.
#[must_use]
pub fn dot2_kinetic(mass: &[f64], vel: &[[f64; 3]]) -> f64 {
    assert_eq!(mass.len(), vel.len(), "dot2_kinetic: slice lengths differ");
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if mass.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
        return unsafe { dot2_kinetic_avx512(mass, vel) };
    }
    dot2_kinetic_scalar(mass, vel)
}

/// Order-invariant exact sum of `w[i] * rows[i][d]` for each coordinate.
///
/// Tiles the rows into [`ReproAcc::add_dot_slice`], which is the AVX-512
/// product path inside `repro_dot`. The result matches `repro_dot` of the
/// split columns for products inside the reproducible window.
#[must_use]
pub fn repro_weighted_rows(rows: &[[f64; 3]], w: &[f64]) -> [f64; 3] {
    assert_eq!(
        rows.len(),
        w.len(),
        "repro_weighted_rows: slice lengths differ"
    );
    const TILE: usize = 256;
    let mut acc = [ReproAcc::new(), ReproAcc::new(), ReproAcc::new()];
    let mut weight = [0.0; TILE];
    let mut cols = [[0.0; TILE]; 3];
    let n = rows.len();
    let mut off = 0;
    while off < n {
        let k = (n - off).min(TILE);
        for i in 0..k {
            weight[i] = w[off + i];
            let row = rows[off + i];
            cols[0][i] = row[0];
            cols[1][i] = row[1];
            cols[2][i] = row[2];
        }
        for d in 0..3 {
            acc[d].add_dot_slice(&weight[..k], &cols[d][..k]);
        }
        off += k;
    }
    [acc[0].finalize(), acc[1].finalize(), acc[2].finalize()]
}

/// Order-invariant exact kinetic energy `sum 0.5 * m * (vx^2 + vy^2 + vz^2)`.
///
/// `0.5 * m` is the IEEE product. Each velocity component is split with
/// [`two_prod_fma`] and both pieces are accumulated with [`ReproAcc::add_dot_slice`],
/// which is the exact triple product when `0.5 * m` and the square are normal.
#[must_use]
pub fn repro_kinetic(mass: &[f64], vel: &[[f64; 3]]) -> f64 {
    assert_eq!(mass.len(), vel.len(), "repro_kinetic: slice lengths differ");
    const TILE: usize = 256;
    let mut acc = ReproAcc::new();
    let mut half = [0.0; TILE];
    let mut primary = [0.0; TILE];
    let mut error = [0.0; TILE];
    let n = mass.len();
    let mut off = 0;
    while off < n {
        let k = (n - off).min(TILE);
        for i in 0..k {
            half[i] = 0.5 * mass[off + i];
        }
        for d in 0..3 {
            for i in 0..k {
                let (p, e) = two_prod_fma(vel[off + i][d], vel[off + i][d]);
                primary[i] = p;
                error[i] = e;
            }
            acc.add_dot_slice(&half[..k], &primary[..k]);
            acc.add_dot_slice(&half[..k], &error[..k]);
        }
        off += k;
    }
    acc.finalize()
}

fn add_prod(sum: &mut f64, comp: &mut f64, a: f64, b: f64) {
    let h = a * b;
    let r = a.mul_add(b, -h);
    let t = *sum + h;
    let z = t - *sum;
    let e = (*sum - (t - z)) + (h - z);
    *comp += e + r;
    *sum = t;
}

fn add_value(sum: &mut f64, comp: &mut f64, value: f64) {
    let t = *sum + value;
    let z = t - *sum;
    let e = (*sum - (t - z)) + (value - z);
    *comp += e;
    *sum = t;
}

fn atom_kinetic(half_mass: f64, v: [f64; 3]) -> f64 {
    half_mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

/// Eight-lane merge used by `sum2` for `8 <= n < 16`, returned before `s + c`.
fn merge8(s: [f64; 8], c: [f64; 8]) -> (f64, f64) {
    let mut s4 = [0.0; 4];
    let mut c4 = [0.0; 4];
    for k in 0..4 {
        let t = s[k] + s[k + 4];
        let z = t - s[k];
        let e = (s[k] - (t - z)) + (s[k + 4] - z);
        s4[k] = t;
        c4[k] = c[k] + (e + c[k + 4]);
    }
    let t0 = s4[0] + s4[2];
    let z0 = t0 - s4[0];
    let e0 = (s4[0] - (t0 - z0)) + (s4[2] - z0);
    let c0 = c4[0] + (e0 + c4[2]);
    let t1 = s4[1] + s4[3];
    let z1 = t1 - s4[1];
    let e1 = (s4[1] - (t1 - z1)) + (s4[3] - z1);
    let c1 = c4[1] + (e1 + c4[3]);
    let t = t0 + t1;
    let z = t - t0;
    let e = (t0 - (t - z)) + (t1 - z);
    (t, c0 + (e + c1))
}

fn sum2_weighted_rows_scalar(rows: &[[f64; 3]], w: &[f64]) -> [f64; 3] {
    let n = rows.len();
    let mut sum = [[0.0; 8]; 3];
    let mut comp = [[0.0; 8]; 3];
    let blocks = n / 8;
    for b in 0..blocks {
        let base = b * 8;
        for k in 0..8 {
            let weight = w[base + k];
            let row = rows[base + k];
            for d in 0..3 {
                add_prod(&mut sum[d][k], &mut comp[d][k], weight, row[d]);
            }
        }
    }
    let mut out = [0.0; 3];
    for d in 0..3 {
        let (mut hs, mut hc) = merge8(sum[d], comp[d]);
        for j in (blocks * 8)..n {
            add_prod(&mut hs, &mut hc, w[j], rows[j][d]);
        }
        out[d] = hs + hc;
    }
    out
}

fn dot2_kinetic_scalar(mass: &[f64], vel: &[[f64; 3]]) -> f64 {
    let n = mass.len();
    let mut sum = [0.0; 8];
    let mut comp = [0.0; 8];
    let blocks = n / 8;
    for b in 0..blocks {
        let base = b * 8;
        for k in 0..8 {
            let half = 0.5 * mass[base + k];
            add_value(&mut sum[k], &mut comp[k], atom_kinetic(half, vel[base + k]));
        }
    }
    let (mut hs, mut hc) = merge8(sum, comp);
    for j in (blocks * 8)..n {
        add_value(&mut hs, &mut hc, atom_kinetic(0.5 * mass[j], vel[j]));
    }
    hs + hc
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sum2_weighted_rows_avx512(rows: &[[f64; 3]], w: &[f64]) -> [f64; 3] {
    use core::arch::x86_64::{_mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd};

    unsafe {
        let n = rows.len();
        let mut sum = [_mm512_set1_pd(0.0); 3];
        let mut comp = [_mm512_set1_pd(0.0); 3];
        let blocks = n / 8;
        let row_ptr = rows.as_ptr().cast::<f64>();
        let w_ptr = w.as_ptr();
        for b in 0..blocks {
            let (x, y, z) = load_xyz(row_ptr.add(b * 24));
            let wv = _mm512_loadu_pd(w_ptr.add(b * 8));
            for (d, coords) in [x, y, z].into_iter().enumerate() {
                let h = _mm512_mul_pd(wv, coords);
                let r = _mm512_fmsub_pd(wv, coords, h);
                step(&mut sum[d], &mut comp[d], h, r);
            }
        }
        let mut out = [0.0; 3];
        for d in 0..3 {
            let (mut hs, mut hc) = merge8(store8(sum[d]), store8(comp[d]));
            for j in (blocks * 8)..n {
                add_prod(&mut hs, &mut hc, w[j], rows[j][d]);
            }
            out[d] = hs + hc;
        }
        out
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot2_kinetic_avx512(mass: &[f64], vel: &[[f64; 3]]) -> f64 {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd};

    unsafe {
        let n = mass.len();
        let half_scale = _mm512_set1_pd(0.5);
        let zero = _mm512_set1_pd(0.0);
        let mut sum = zero;
        let mut comp = zero;
        let blocks = n / 8;
        let vel_ptr = vel.as_ptr().cast::<f64>();
        let m_ptr = mass.as_ptr();
        for b in 0..blocks {
            let (x, y, z) = load_xyz(vel_ptr.add(b * 24));
            let half = _mm512_mul_pd(_mm512_loadu_pd(m_ptr.add(b * 8)), half_scale);
            let x2 = _mm512_mul_pd(x, x);
            let y2 = _mm512_mul_pd(y, y);
            let z2 = _mm512_mul_pd(z, z);
            let mag = _mm512_add_pd(_mm512_add_pd(x2, y2), z2);
            let energy = _mm512_mul_pd(half, mag);
            step(&mut sum, &mut comp, energy, zero);
        }
        let (mut hs, mut hc) = merge8(store8(sum), store8(comp));
        for j in (blocks * 8)..n {
            add_value(&mut hs, &mut hc, atom_kinetic(0.5 * mass[j], vel[j]));
        }
        hs + hc
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn step(
    sum: &mut core::arch::x86_64::__m512d,
    comp: &mut core::arch::x86_64::__m512d,
    h: core::arch::x86_64::__m512d,
    r: core::arch::x86_64::__m512d,
) {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_sub_pd};
    let t = _mm512_add_pd(*sum, h);
    let z = _mm512_sub_pd(t, *sum);
    let e = _mm512_add_pd(
        _mm512_sub_pd(*sum, _mm512_sub_pd(t, z)),
        _mm512_sub_pd(h, z),
    );
    *comp = _mm512_add_pd(*comp, _mm512_add_pd(e, r));
    *sum = t;
}

/// Split 24 contiguous `f64`s (eight `[f64; 3]` rows) into x, y, z vectors.
///
/// Lanes are atoms 0..7 in that order, matching the scalar lane index.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn load_xyz(
    base: *const f64,
) -> (
    core::arch::x86_64::__m512d,
    core::arch::x86_64::__m512d,
    core::arch::x86_64::__m512d,
) {
    use core::arch::x86_64::{
        _mm512_loadu_pd, _mm512_mask_blend_pd, _mm512_permutex2var_pd, _mm512_permutexvar_pd,
        _mm512_set_epi64,
    };
    unsafe {
        let v0 = _mm512_loadu_pd(base);
        let v1 = _mm512_loadu_pd(base.add(8));
        let v2 = _mm512_loadu_pd(base.add(16));
        // x of atoms 0..7 sits at indices 0,3,6,9,12,15,18,21.
        let x_lo = _mm512_permutex2var_pd(v0, _mm512_set_epi64(0, 0, 15, 12, 9, 6, 3, 0), v1);
        let x_hi = _mm512_permutexvar_pd(_mm512_set_epi64(5, 2, 0, 0, 0, 0, 0, 0), v2);
        let x = _mm512_mask_blend_pd(0b1100_0000, x_lo, x_hi);
        // y: 1,4,7,10,13,16,19,22.
        let y_lo = _mm512_permutex2var_pd(v0, _mm512_set_epi64(0, 0, 0, 13, 10, 7, 4, 1), v1);
        let y_hi = _mm512_permutexvar_pd(_mm512_set_epi64(6, 3, 0, 0, 0, 0, 0, 0), v2);
        let y = _mm512_mask_blend_pd(0b1110_0000, y_lo, y_hi);
        // z: 2,5,8,11,14,17,20,23.
        let z_lo = _mm512_permutex2var_pd(v0, _mm512_set_epi64(0, 0, 0, 14, 11, 8, 5, 2), v1);
        let z_hi = _mm512_permutexvar_pd(_mm512_set_epi64(7, 4, 1, 0, 0, 0, 0, 0), v2);
        let z = _mm512_mask_blend_pd(0b1110_0000, z_lo, z_hi);
        (x, y, z)
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn store8(v: core::arch::x86_64::__m512d) -> [f64; 8] {
    use core::arch::x86_64::_mm512_storeu_pd;
    unsafe {
        let mut out = [0.0; 8];
        _mm512_storeu_pd(out.as_mut_ptr(), v);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{
        dot2_kinetic, dot2_kinetic_scalar, repro_kinetic, repro_weighted_rows, sum2_weighted_rows,
        sum2_weighted_rows_scalar,
    };
    use crate::cert::{exact_dot_f64, exact_sum_f64};
    use crate::repro::repro_dot;

    fn rows_of(n: usize, seed: u64) -> (Vec<[f64; 3]>, Vec<f64>, Vec<f64>) {
        let mut rows = vec![[0.0; 3]; n];
        let mut w = vec![0.0; n];
        let mut mass = vec![0.0; n];
        let mut state = seed | 1;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            u * 4.0 - 2.0
        };
        for i in 0..n {
            rows[i] = [next(), next(), next()];
            w[i] = next() + 0.25;
            mass[i] = next().abs() + 0.1;
        }
        (rows, w, mass)
    }

    #[test]
    fn weighted_rows_match_scalar_and_column_dot2() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 48, 64, 100, 128] {
            let (rows, w, _) = rows_of(n, 0x5eed_0000 + n as u64);
            let got = sum2_weighted_rows(&rows, &w);
            let scalar = sum2_weighted_rows_scalar(&rows, &w);
            for d in 0..3 {
                assert_eq!(got[d].to_bits(), scalar[d].to_bits(), "n={n} d={d}");
                let col: Vec<f64> = rows.iter().map(|r| r[d]).collect();
                let exact = exact_dot_f64(&w, &col);
                let scale = w
                    .iter()
                    .zip(&col)
                    .map(|(a, b)| a.abs() * b.abs())
                    .sum::<f64>();
                let g = crate::cert::gamma(n.max(1));
                let bound = g * g * scale + 4.0 * f64::EPSILON * exact.abs();
                let err = (got[d] - exact).abs();
                assert!(err <= bound, "n={n} d={d} err={err} bound={bound}");
            }
        }
    }

    #[test]
    fn weighted_rows_recover_a_cancelled_column() {
        let mut rows = vec![[0.0; 3]; 16];
        let w = vec![1.0; 16];
        rows[0][1] = 1e16;
        rows[8][1] = -1e16;
        rows[1][1] = 1.0;
        rows[15][1] = 2.5;
        let got = sum2_weighted_rows(&rows, &w);
        assert_eq!(got[1].to_bits(), 3.5f64.to_bits());
        assert_eq!(got[0].to_bits(), 0.0f64.to_bits());
        assert_eq!(got[2].to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn kinetic_matches_scalar_and_recovers_a_cancelled_square() {
        for n in [0usize, 1, 7, 8, 15, 16, 32, 64, 127, 128] {
            let (_, _, mass) = rows_of(n, 99 + n as u64);
            let (vel, _, _) = rows_of(n, 7 + n as u64);
            let got = dot2_kinetic(&mass, &vel);
            let scalar = dot2_kinetic_scalar(&mass, &vel);
            assert_eq!(got.to_bits(), scalar.to_bits(), "n={n}");
        }
        let mut mass = vec![0.0; 16];
        let mut vel = vec![[0.0; 3]; 16];
        mass[0] = 2.0;
        vel[0][0] = 1e8;
        mass[4] = 2.0;
        vel[4][1] = 1.0;
        mass[8] = -2.0;
        vel[8][0] = 1e8;
        let got = dot2_kinetic(&mass, &vel);
        assert_eq!(got.to_bits(), 1.0f64.to_bits());
    }

    #[test]
    fn exact_rows_match_repro_dot_and_ignore_order() {
        let (rows, w, mass) = rows_of(40, 12345);
        let got = repro_weighted_rows(&rows, &w);
        for d in 0..3 {
            let col: Vec<f64> = rows.iter().map(|r| r[d]).collect();
            assert_eq!(got[d].to_bits(), repro_dot(&w, &col).to_bits());
            assert_eq!(got[d].to_bits(), exact_dot_f64(&w, &col).to_bits());
        }
        let mut rev_rows = rows.clone();
        let mut rev_w = w.clone();
        rev_rows.reverse();
        rev_w.reverse();
        assert_eq!(repro_weighted_rows(&rev_rows, &rev_w), got);

        let ke = repro_kinetic(&mass, &rows);
        let mut pieces = Vec::new();
        for (m, v) in mass.iter().zip(&rows) {
            let half = 0.5 * m;
            for d in 0..3 {
                let (sq, sq_err) = crate::eft::two_prod_fma(v[d], v[d]);
                let (p, e) = crate::eft::two_prod_fma(half, sq);
                pieces.push(p);
                pieces.push(e);
                if sq_err != 0.0 {
                    let (p2, e2) = crate::eft::two_prod_fma(half, sq_err);
                    pieces.push(p2);
                    pieces.push(e2);
                }
            }
        }
        let exact = exact_sum_f64(&pieces);
        assert_eq!(ke.to_bits(), exact.to_bits());
        let mut rev_mass = mass.clone();
        rev_mass.reverse();
        assert_eq!(repro_kinetic(&rev_mass, &rev_rows).to_bits(), ke.to_bits());
    }
}
