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
pub use minimage::{dist2_ortho_diffs, reduce_pairs, reduce_pairs_packed};

/// `true` when a selected periodic face has zero or non-finite width.
///
/// `periodic[k]` selects axis `k`. The altitude is [`Cell::widths`] on
/// that axis. A positive finite width is not collapsed. The image count
/// `ceil(cutoff / width)` depends on the cutoff, and the mesh edge
/// clamps to the shortest width, so a much shorter face can still
/// exceed the bin cap. No selected axis is not collapsed.
pub(crate) fn periodic_face_collapsed(cell: &Cell, periodic: [bool; 3]) -> bool {
    let widths = cell.widths();
    for axis in 0..3 {
        if periodic[axis] && (!widths[axis].is_finite() || widths[axis] <= 0.0) {
            return true;
        }
    }
    false
}

/// Squared MIC distances for packed pair lists ps and qs.
///
/// The pair-list kernel stays minimage's own: the rgsafemath pair-list
/// kernel was slower on the measured host.
///
/// # Errors
///
/// Returns an error if ps.len() != qs.len() or out.len() != ps.len().
#[inline]
pub fn dist2_pairs(
    cell: &Cell,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> Result<(), crate::Error> {
    minimage::dist2_pairs(cell, ps, qs, out).map_err(crate::Error::from)
}

/// Rows from which linkcell's batch distance and wrap call rgsafemath-core.
const RGSAFE_MIN: usize = 8;

/// Squared MIC distances from p to each packed candidate in qs.
///
/// From RGSAFE_MIN rows the squared distances come from
/// rgsafemath_core::batchgeom when the rgsafemath feature is on.
///
/// # Errors
///
/// Returns an error if out.len() != qs.len().
#[inline]
pub fn dist2_many(
    cell: &Cell,
    p: [f64; 3],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> Result<(), crate::Error> {
    #[cfg(feature = "rgsafemath")]
    if out.len() == qs.len() && qs.len() >= RGSAFE_MIN {
        let h = cell.h();
        if cell.is_ortho() {
            rgsafemath_core::batchgeom::dist2_ortho_many([h[0][0], h[1][1], h[2][2]], p, qs, out);
            return Ok(());
        }
        if !cell.is_restricted() && qs.len() < RGSAFE_SKEW_DIST2_MAX {
            rgsafemath_core::batchgeom::dist2_wrap_many(&h, &cell.hinv(), p, qs, out);
            return Ok(());
        }
    }
    minimage::dist2_many(cell, p, qs, out).map_err(crate::Error::from)
}

/// Minimum-image wrap of packed difference vectors.
///
/// From RGSAFE_MIN rows the wrapped rows come from
/// rgsafemath_core::batchgeom when the rgsafemath feature is on.
///
/// # Errors
///
/// Returns an error if out.len() != diffs.len().
#[inline]
pub fn wrap_many(
    cell: &Cell,
    diffs: &[[f64; 3]],
    out: &mut [[f64; 3]],
) -> Result<(), crate::Error> {
    #[cfg(feature = "rgsafemath")]
    if out.len() == diffs.len() && diffs.len() >= RGSAFE_MIN && cell.is_ortho() {
        let h = cell.h();
        rgsafemath_core::batchgeom::wrap_ortho_many([h[0][0], h[1][1], h[2][2]], diffs, out);
        return Ok(());
    }
    minimage::wrap_many(cell, diffs, out).map_err(crate::Error::from)
}

/// Open squared Euclidean distances from `p` to each row of `qs`.
///
/// `cell` must be an orthorhombic box whose half-width on every axis is
/// larger than every difference `qs[k] - p`, so no image is taken.
/// The squared distances come from `rgsafemath_core::batchgeom`.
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
    if out.len() != qs.len() {
        return minimage::dist2_many(cell, p, qs, out).map_err(|_| crate::Error::BufferSize);
    }
    #[cfg(feature = "rgsafemath")]
    if qs.len() >= RGSAFE_MIN {
        rgsafemath_core::batchgeom::open_dist2_many(p, qs, out);
        return Ok(());
    }
    minimage::dist2_many(cell, p, qs, out).map_err(|_| crate::Error::BufferSize)
}

/// Open Euclidean distance matrix of packed rows, `n x n` row-major.
///
/// `out[i * n + j] = |r[i] - r[j]|`. The arithmetic is
/// `rgsafemath_core::batchgeom::open_pair_distances`.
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
    if n >= RGSAFE_PAIR_MIN {
        rgsafemath_core::batchgeom::open_pair_distances(r, out);
        return Ok(());
    }
    open_pair_distances_plain(r, out);
    Ok(())
}

#[inline(never)]
fn open_pair_distances_plain(r: &[[f64; 3]], out: &mut [f64]) {
    let n = r.len();
    for i in 0..n {
        for j in 0..n {
            let x = r[i][0] - r[j][0];
            let y = r[i][1] - r[j][1];
            let z = r[i][2] - r[j][2];
            out[i * n + j] = ((x * x + y * y) + z * z).sqrt();
        }
    }
}

/// Rows from which open_pair_distances calls rgsafemath-core.
const RGSAFE_PAIR_MIN: usize = 8;
/// Skew-cell rows below which dist2_many calls rgsafemath-core.
#[cfg(feature = "rgsafemath")]
const RGSAFE_SKEW_DIST2_MAX: usize = 1024;

#[cfg(test)]
mod open_tests {
    use super::*;

    #[test]
    fn open_pair_distances_matches_the_plain_loop() {
        for n in [0usize, 1, 4, 8, 9, 16, 33, 64, 257, 1024] {
            let r: Vec<[f64; 3]> = (0..n)
                .map(|i| {
                    let t = i as f64;
                    [0.37 * t - 3.0, 1.1 - 0.21 * t, (t * 0.13).sin() * 4.0]
                })
                .collect();
            let mut out = vec![f64::NAN; n * n];
            open_pair_distances(&r, &mut out).unwrap();
            for i in 0..n {
                for j in 0..n {
                    let x = r[i][0] - r[j][0];
                    let y = r[i][1] - r[j][1];
                    let z = r[i][2] - r[j][2];
                    let want = ((x * x + y * y) + z * z).sqrt();
                    assert_eq!(
                        out[i * n + j].to_bits(),
                        want.to_bits(),
                        "n={n} i={i} j={j}"
                    );
                }
            }
            let mut bad = vec![0.0; n * n + 1];
            assert!(open_pair_distances(&r, &mut bad).is_err());
        }
    }
}
