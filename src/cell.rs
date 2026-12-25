//! Periodic cell: re-export of [`minimage::Cell`].
//!
//! Lattice vectors are the columns of H. Constructors, the fractional
//! wrap, [`Cell::dist2`], [`Cell::lattice_shift`], and
//! [`Cell::dist2_shifted`] live in minimage. This module keeps the
//! linkcell names so the walk does not own a second H.
//!
//! [`dist2_ortho_diffs`] is the orthorhombic Highway kernel: packed
//! `dx, dy, dz`, one reciprocal per axis, then
//! `dr -= box * round(dr / box)` after `abs`. That is a minimum-image
//! wrap of a raw difference. [`crate::pairs_within`] does not call it.
//! The stencil has already chosen the image `S`, and the row distance
//! is [`Cell::dist2_shifted`]. A second wrap pulls a far image back
//! inside the cutoff and labels it with the wrong `S`.
//! [`crate::knearest_brute`] does call it on an orthorhombic box,
//! where that wrap is the whole distance.
//!
//! ```
//! use linkcell::dist2_ortho_diffs;
//!
//! # fn main() -> Result<(), linkcell::Error> {
//! let dx = [9.2];
//! let dy = [0.0];
//! let dz = [0.0];
//! let mut out = [0.0];
//! dist2_ortho_diffs(&dx, &dy, &dz, 10.0, 10.0, 10.0, &mut out)?;
//! assert!((out[0] - 0.64).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub use minimage::Cell;
pub use minimage::{
    dist2_many, dist2_ortho_diffs, dist2_pairs, reduce_pairs, reduce_pairs_packed, wrap_many,
};

/// `true` when a selected periodic face has zero or non-finite width.
///
/// `periodic[k]` selects axis `k`. The altitude is [`Cell::widths`] on
/// that axis. A positive finite width is not collapsed. The image count
/// `ceil(cutoff / width)` depends on the cutoff, and past 16 images each
/// way the mesh edge clamps to the shortest width, so a much shorter face
/// can still exceed the bin cap. No selected axis is not collapsed.
pub(crate) fn periodic_face_collapsed(cell: &Cell, periodic: [bool; 3]) -> bool {
    let widths = cell.widths();
    for axis in 0..3 {
        if periodic[axis] && (!widths[axis].is_finite() || widths[axis] <= 0.0) {
            return true;
        }
    }
    false
}

/// The rgsafemath-core batch kernels serve this call: the feature is on and
/// [`crate::simd::select`] picked the path they run on. Any other path, a
/// forced one included, takes the code below them.
#[cfg(feature = "rgsafemath")]
#[inline]
fn batch_kernels() -> bool {
    crate::simd::select() == crate::simd::Path::Avx512
}

/// Open squared Euclidean distances from `p` to each row of `qs`.
///
/// `cell` must be an orthorhombic box whose half-width on every axis is
/// larger than every difference `qs[k] - p`, so no image is taken. The
/// AVX-512 path runs `rgsafemath_core::batchgeom`; every path stores the
/// same bits.
///
/// # Errors
///
/// Returns an error if `out.len() != qs.len()`.
#[inline]
pub fn open_dist2_many(
    cell: &Cell,
    p: [f64; 3],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> Result<(), crate::Error> {
    #[cfg(feature = "rgsafemath")]
    if out.len() == qs.len() && batch_kernels() {
        rgsafemath_core::batchgeom::open_dist2_many(p, qs, out);
        return Ok(());
    }
    minimage::dist2_many(cell, p, qs, out).map_err(crate::Error::from)
}

/// Open Euclidean distance matrix of packed rows, `n x n` row-major.
///
/// `out[i * n + j] = |r[i] - r[j]|`. The AVX-512 path runs
/// `rgsafemath_core::batchgeom`; every path stores the same bits.
///
/// # Errors
///
/// Returns an error if `out.len() != r.len() * r.len()`.
#[inline]
pub fn open_pair_distances(r: &[[f64; 3]], out: &mut [f64]) -> Result<(), crate::Error> {
    let n = r.len();
    if out.len() != n * n {
        return Err(crate::Error::BufferSize);
    }
    #[cfg(feature = "rgsafemath")]
    if batch_kernels() {
        if rgsafemath_core::batchgeom::open_pair_distances_on_lanes(n) {
            rgsafemath_core::batchgeom::open_pair_distances(r, out);
        } else {
            rgsafemath_core::batchgeom::short_open_pair_distances(r, out);
        }
        return Ok(());
    }
    for i in 0..n {
        for j in 0..n {
            let x = r[i][0] - r[j][0];
            let y = r[i][1] - r[j][1];
            let z = r[i][2] - r[j][2];
            out[i * n + j] = ((x * x + y * y) + z * z).sqrt();
        }
    }
    Ok(())
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use crate::simd;

    fn cloud(n: usize, span: f64) -> Vec<[f64; 3]> {
        let mut s = 0x9e37_79b9_7f4a_7c15_u64 ^ n as u64;
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * span
        };
        (0..n).map(|_| [next(), next(), next()]).collect()
    }

    #[test]
    fn open_batches_store_the_same_bits_on_every_path() {
        let cell = Cell::ortho(1.0e6, 1.0e6, 1.0e6).unwrap();
        let p = [0.3, -0.2, 0.1];
        for path in simd::paths_to_compare() {
            let _guard = simd::force(path);
            for n in (0usize..=17).chain([33, 64, 257, 300]) {
                let r = cloud(n, 20.0);
                let mut d2 = vec![f64::NAN; n];
                open_dist2_many(&cell, p, &r, &mut d2).unwrap();
                for (q, o) in r.iter().zip(&d2) {
                    let (x, y, z) = (q[0] - p[0], q[1] - p[1], q[2] - p[2]);
                    let want = (x * x + y * y) + z * z;
                    assert_eq!(o.to_bits(), want.to_bits(), "{} n={n}", path.name());
                }
                let mut m = vec![f64::NAN; n * n];
                open_pair_distances(&r, &mut m).unwrap();
                for i in 0..n {
                    for j in 0..n {
                        let x = r[i][0] - r[j][0];
                        let y = r[i][1] - r[j][1];
                        let z = r[i][2] - r[j][2];
                        let want = ((x * x + y * y) + z * z).sqrt();
                        let got = m[i * n + j];
                        assert_eq!(got.to_bits(), want.to_bits(), "{} n={n}", path.name());
                    }
                }
                let mut bad = vec![0.0; n * n + 1];
                assert!(open_pair_distances(&r, &mut bad).is_err());
                let mut bad = vec![0.0; n + 1];
                assert!(open_dist2_many(&cell, p, &r, &mut bad).is_err());
            }
        }
    }

    /// The kernels agree wherever the contract of [`open_dist2_many`] holds,
    /// so only a box too small for the batch shows which one ran: minimage
    /// folds the difference, the rgsafemath kernel does not.
    #[test]
    fn a_forced_path_keeps_open_batches_off_the_wide_kernels() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let _guard = simd::force(simd::Path::Scalar);
        for n in [1usize, 4, 8, 16, 33] {
            let mut out = vec![0.0; n];
            open_dist2_many(&cell, [0.0; 3], &vec![[9.0, 0.0, 0.0]; n], &mut out).unwrap();
            assert_eq!(out, vec![1.0; n], "n={n}");
        }
    }

    #[test]
    fn periodic_batches_store_the_bits_of_the_single_pair_calls() {
        let rows = [
            [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
            // Orthorhombic within the tolerance: the edges folded with are
            // the face widths, not the diagonal.
            [[10.0, 1e-12, 0.0], [0.0, 11.1, 1e-12], [3e-12, 0.0, 12.3]],
            [[8.0, 0.4, 0.1], [0.2, 7.0, 0.3], [0.1, 0.2, 9.0]],
            [[9.0, 0.0, 0.0], [3.0, 8.0, 0.0], [1.0, -2.0, 7.0]],
        ];
        for h in rows {
            let cell = Cell::from_ase(h).unwrap();
            for n in [1usize, 4, 7, 8, 16, 33] {
                for span in [1.0, 20.0, 1.0e3, 1.0e8] {
                    let (ps, qs) = (cloud(n, 1.0), cloud(n, span));
                    let mut got = vec![0.0; n];
                    dist2_many(&cell, ps[0], &qs, &mut got).unwrap();
                    for (q, o) in qs.iter().zip(&got) {
                        assert_eq!(o.to_bits(), cell.dist2(ps[0], *q).to_bits(), "{h:?} {span}");
                    }
                    dist2_pairs(&cell, &ps, &qs, &mut got).unwrap();
                    for ((p, q), o) in ps.iter().zip(&qs).zip(&got) {
                        assert_eq!(o.to_bits(), cell.dist2(*p, *q).to_bits(), "{h:?} {span}");
                    }
                }
            }
        }
    }
}
