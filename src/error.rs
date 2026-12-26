//! Recoverable failures from a neighbour search.

use std::fmt;

/// Why a search could not run.
///
/// A later release may add a cause, so a `match` on it needs a `_` arm.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// `k == 0`.
    ZeroK,
    /// A box length is not strictly positive, or H is singular.
    ///
    /// A cell needs a finite determinant of magnitude at least `1e-18`,
    /// in the cube of its length unit, and every face width positive. A
    /// negative edge of a diagonal cell is its length: the cell stores
    /// the vector with a positive diagonal entry, which spans the same
    /// lattice, and shifts count that vector. The C calls take the nine
    /// numbers of an `lc_cell` and count the vectors in it as given.
    BadBox,
    /// `n == 0` or the point list is empty. Not a buffer-size mismatch.
    Empty,
    /// Caller `out` length is not `n * k`.
    BufferSize,
    /// A size, index, weight, coordinate, or image offset does not fit
    /// its representation.
    Overflow,
    /// A squared distance or a periodic reduction overflowed binary64.
    DistanceOverflow,
    /// `mask` is `Some` and its length is not `n`.
    MaskLen,
    /// Linked-cell mesh would overflow or exceed the bin cap.
    TooManyCells,
    /// `cutoff` is not finite and strictly positive.
    BadCutoff,
    /// N-dimensional query radius is not finite and non-negative.
    BadNdRadius,
    /// DBSCAN epsilon is not finite and strictly positive.
    BadNdEps,
    /// DBSCAN `min_pts` is zero.
    BadNdMinPts,
    /// Periodic image stencil exceeds the 2^24 resource cap.
    ///
    /// The partner stencil returns this same error when its reach box
    /// would hold more than 2^31 slots. That admits a reach of two bins
    /// on every axis of a mesh at the bin cap. A larger box is not stored.
    TooManyImages,
    /// A buffer for the rows or the stencil of a search does not fit in
    /// memory: its size exceeds the address space, or the allocator
    /// refused it.
    OutOfMemory,
    /// The system refused a thread of the default pool, so a search long
    /// enough to need the pool did not run. The pool is tried once in a
    /// process. A short search, and one on the calling thread alone, still
    /// runs.
    NoThreads,
    /// A periodic face width is zero or non-finite.
    ///
    /// A positive finite width is not this error. The image count
    /// (`2 * ceil(cutoff / width) + 1`, product at most 2^24) depends
    /// on the cutoff. The mesh edge is clamped to the shortest width
    /// when the cutoff spans more than 16 of them, so a face much
    /// shorter than the other edges can exceed the bin cap; that is [`Error::TooManyCells`], not this
    /// error. When both caps hold, including a short face no shorter
    /// than the cutoff, the search returns the pairs. An open axis is
    /// not periodic:
    /// [`crate::cell_for_pbc`] replaces that row with a normal of the
    /// periodic rows and does not trip this error.
    Degenerate,
    /// A non-CUDA kind with an open axis and no `libvesin` loaded.
    ///
    /// Kind `2` is CUDA. With no `libvesin`, `lc_vesin_neighbors`
    /// returns this for any other kind when an axis is open, and
    /// returns [`Error::Device`] for CUDA even then.
    /// [`crate::NeighborCalc::compute`] returns this whenever an axis
    /// is open.
    Partial,
    /// CUDA with no `libvesin` loaded.
    ///
    /// Kind `2` is CUDA. With no `libvesin`, `lc_vesin_neighbors`
    /// returns this for kind `2` even when an axis is open.
    Device,
    /// An all-periodic device kind other than 0, 1, or 2.
    ///
    /// When every axis is periodic, `lc_vesin_neighbors` returns this
    /// for that kind whether or not `libvesin` is loaded. Kinds 0 and 1
    /// run on the CPU. Kind 2 is forwarded when `libvesin` is loaded,
    /// and is [`Error::Device`] when it is not.
    UnknownDevice,
    /// A point has more neighbours than the requested pad.
    Padded,
    /// A coordinate is not finite.
    NonFinite,
    /// The part count is zero, or the balance bound is not usable
    /// (not finite, below one, or does not scale into `u64`).
    BadPartition,
    /// The cell graph is not a square CSR of that grid.
    BadGraph,
    /// A device curve split was requested and no device is loaded, the
    /// device call failed, or the method is not a curve.
    /// [`crate::partition_graph`] returns this whenever a device is
    /// requested, including when a device is loaded and the method is a
    /// curve.
    NoDevice,
    /// The device curve split disagreed with the host weights, or a
    /// domain id is greater than or equal to the part count.
    DeviceMismatch,
    /// Scotch support was not compiled in.
    ScotchDisabled,
    /// The Scotch library rejected the graph.
    ScotchFailed,
    /// The row-major buffer shape is inconsistent.
    BadDimensions,
    /// A periodic length is not finite and strictly positive.
    BadPeriod,
    /// Point index is outside the indexed range.
    IndexOutOfRange,
    /// `n * d` does not fit in `usize`.
    NdProduct,
    /// The rounding of the cell and of the positions leaves the nearest
    /// image undecided. The distance calls keep the candidate minimage
    /// found.
    ///
    /// Only a strongly slanted cell, or points hundreds of cells apart,
    /// give this, and only in the calls that take one nearest image from
    /// minimage: [`crate::knearest_brute`] and the bead centres of
    /// [`crate::ReplicaList`].
    UndecidedImage,
    /// minimage failed for a cause that this release does not know.
    Minimage,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ZeroK => write!(f, "k must be at least 1"),
            Error::BadBox => write!(f, "singular or non-positive cell"),
            Error::Empty => write!(f, "no points"),
            Error::BufferSize => write!(f, "out buffer length must be n * k"),
            Error::Overflow => write!(f, "n * k overflows"),
            Error::DistanceOverflow => write!(f, "distance overflowed"),
            Error::MaskLen => write!(f, "mask length must be n"),
            Error::TooManyCells => write!(f, "linked-cell mesh is too fine"),
            Error::BadCutoff => write!(f, "cutoff must be finite and strictly positive"),
            Error::BadNdRadius => write!(f, "radius must be finite and non-negative"),
            Error::BadNdEps => write!(f, "eps must be finite and strictly positive"),
            Error::BadNdMinPts => write!(f, "min_pts must be at least 1"),
            Error::TooManyImages => write!(f, "periodic image count exceeds 2^24"),
            Error::OutOfMemory => write!(f, "a buffer of the search does not fit in memory"),
            Error::NoThreads => write!(f, "the threads of the pool cannot start"),
            Error::Degenerate => {
                write!(
                    f,
                    "periodic cell is degenerate: a face width is zero or non-finite"
                )
            }
            Error::Partial => write!(
                f,
                "partial periodicity needs libvesin.so on the loader path"
            ),
            Error::Device => write!(f, "this device needs libvesin.so on the loader path"),
            Error::UnknownDevice => write!(f, "unknown or unsupported all-periodic device kind"),
            Error::Padded => write!(f, "a point has more neighbours than padded_to"),
            Error::NonFinite => write!(f, "a coordinate is not finite"),
            Error::BadPartition => {
                write!(f, "part count must be positive and balance at least 1")
            }
            Error::BadGraph => write!(f, "cell graph is not a square CSR"),
            Error::NoDevice => write!(f, "CUDA curve split is not available"),
            Error::DeviceMismatch => {
                write!(f, "device curve split disagreed with the host weights")
            }
            Error::ScotchDisabled => write!(f, "Scotch support is compiled out"),
            Error::ScotchFailed => write!(f, "Scotch returned an error"),
            Error::BadDimensions => write!(f, "row-major buffer shape is inconsistent"),
            Error::BadPeriod => write!(f, "period length must be finite and positive"),
            Error::IndexOutOfRange => write!(f, "point index is out of range"),
            Error::NdProduct => write!(f, "n * d overflows"),
            Error::UndecidedImage => write!(f, "the nearest image is undecided"),
            Error::Minimage => write!(f, "minimage returned an error unknown to linkcell"),
        }
    }
}

impl std::error::Error for Error {}

impl From<minimage::Error> for Error {
    fn from(err: minimage::Error) -> Self {
        match err {
            minimage::Error::BadBox => Error::BadBox,
            minimage::Error::BufferSize => Error::BufferSize,
            minimage::Error::Empty => Error::Empty,
            minimage::Error::BadCutoff => Error::BadCutoff,
            minimage::Error::NonFinite => Error::NonFinite,
            minimage::Error::ImageShiftOverflow => Error::Overflow,
            minimage::Error::ImageExtent { .. } | minimage::Error::ImageCount { .. } => {
                Error::TooManyImages
            }
            minimage::Error::UndecidedImage => Error::UndecidedImage,
            // minimage may add a cause in any release.
            _ => Error::Minimage,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn device_display_names_each_cause() {
        assert_eq!(
            Error::Device.to_string(),
            "this device needs libvesin.so on the loader path"
        );
        assert_eq!(
            Error::UnknownDevice.to_string(),
            "unknown or unsupported all-periodic device kind"
        );
    }

    #[test]
    fn an_undecided_image_keeps_its_own_error() {
        assert_eq!(
            Error::from(minimage::Error::UndecidedImage),
            Error::UndecidedImage
        );
    }
}
