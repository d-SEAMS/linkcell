//! Cutoff rows read from a kept grid, with no stored pair list.
//!
//! [`pairs_within`](crate::pairs_within) and
//! [`pairs_within_pbc`](crate::pairs_within_pbc) bin the points, search,
//! and return every row. A [`RowGrid`] keeps the bins and hands the rows
//! of the points a caller names to a closure, one row at a time. No pair
//! is held between calls, so a list too large to store can still be
//! walked, and several threads can walk disjoint point ranges of one grid
//! at once.
//!
//! A periodic cell reads each row from the bins around the point's own,
//! with the bin runs, roles, and shifts of the CSR gather (see
//! `pair_gather.rs`). An open or mixed cell reads it from the occupied
//! bins and the partner stencil of `open_cell.rs`. Either way a row holds
//! the entries the pair list has for that source: the same targets, the
//! same shifts, and the same bits in every distance.

use super::gather::{
    bin_class, bin_steps, stencil_steps, AxisBin, Kind, PointStencil, Reach, RowOrder, Shifts,
    Step, Walker,
};
use super::sift::{join, Plan, Plans, Probe, Sift, Target, EMPTY_BOX};
use super::{
    bin_atoms, in_pool, keep_half, knobs, search_work, try_hold, uniform_reach, Binned, Grid,
    ImageOffsets,
};
use crate::basis::Basis;
use crate::cell::{periodic_face_collapsed, Cell};
use crate::open_cell::{check, next_up, MixedRows, PbcQuery, RowScratch};
use crate::simd::Path;
use crate::Error;
use std::ops::{ControlFlow, Range};

/// Axis-aligned bounds in the `site - image` frame (`probe - q`).
///
/// A bin whose every corner misses this box is not visited. The bounds
/// are an argument of one walk and are not kept after it returns. A NaN
/// bound walks every bin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowClip {
    /// Low corner of the box.
    pub lower: [f64; 3],
    /// High corner of the box.
    pub upper: [f64; 3],
}

/// `true` when no point of the bin can cut an axis-aligned cell.
///
/// A point `q` cuts the box `[lower, upper]` iff some corner `v` satisfies
/// `d . v >= 0.5 * |d|^2` for `d = probe - q`, i.e. `|q - (probe - v)|^2 <= |v|^2`.
/// Bounding the bin by its axis-aligned hull gives a sound lower bound on that
/// minimum distance (exact for orthorhombic bins).
fn bin_cannot_cut(
    cell: &Cell,
    n: [i32; 3],
    bin: usize,
    probe: [f64; 3],
    kind: Kind,
    shift: [f64; 3],
    bounds: RowClip,
) -> bool {
    if n[0] <= 0 || n[1] <= 0 || n[2] <= 0 {
        return false;
    }
    let nx = n[0] as usize;
    let ny = n[1] as usize;
    let Some(plane) = nx.checked_mul(ny) else {
        return false;
    };
    if plane == 0 || bin / plane >= n[2] as usize {
        return false;
    }
    let ix = bin % nx;
    let iy = (bin / nx) % ny;
    let iz = bin / plane;
    let frac = [
        ix as f64 / n[0] as f64,
        iy as f64 / n[1] as f64,
        iz as f64 / n[2] as f64,
    ];
    let origin = cell.cartesian(frac);
    let h = cell.h();
    let edge = [
        [
            h[0][0] / n[0] as f64,
            h[0][1] / n[0] as f64,
            h[0][2] / n[0] as f64,
        ],
        [
            h[1][0] / n[1] as f64,
            h[1][1] / n[1] as f64,
            h[1][2] / n[1] as f64,
        ],
        [
            h[2][0] / n[2] as f64,
            h[2][1] / n[2] as f64,
            h[2][2] / n[2] as f64,
        ],
    ];
    let mut bin_lo = origin;
    let mut bin_hi = origin;
    if kind == Kind::Target {
        for axis in 0..3 {
            bin_lo[axis] -= shift[axis];
            bin_hi[axis] -= shift[axis];
        }
    }
    for e in &edge {
        for axis in 0..3 {
            if e[axis] >= 0.0 {
                bin_hi[axis] += e[axis];
            } else {
                bin_lo[axis] += e[axis];
            }
        }
    }
    for mask in 0..8 {
        let v = [
            if mask & 1 != 0 {
                bounds.upper[0]
            } else {
                bounds.lower[0]
            },
            if mask & 2 != 0 {
                bounds.upper[1]
            } else {
                bounds.lower[1]
            },
            if mask & 4 != 0 {
                bounds.upper[2]
            } else {
                bounds.lower[2]
            },
        ];
        let c = [probe[0] - v[0], probe[1] - v[1], probe[2] - v[2]];
        let mut min_dist2 = 0.0;
        for axis in 0..3 {
            let raw_gap = if c[axis] < bin_lo[axis] {
                bin_lo[axis] - c[axis]
            } else if c[axis] > bin_hi[axis] {
                c[axis] - bin_hi[axis]
            } else {
                0.0
            };
            let round_pad = 64.0
                * f64::EPSILON
                * (probe[axis].abs() + bin_lo[axis].abs() + bin_hi[axis].abs() + 1.0);
            let gap = (raw_gap - round_pad).max(0.0);
            min_dist2 += gap * gap;
        }
        let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        // A small slack keeps a bin whose boundary merely rounds onto the sphere.
        if min_dist2 <= v2 + 2.0e-6 * (1.0 + v2 + min_dist2) {
            return false;
        }
    }
    true
}

/// `true` when this image cuts the box.
///
/// [`bin_cannot_cut`] skips a bin only when no point in it can cut. A bin
/// that can still cut may hold a point that cannot, and that point is not
/// a row. `d` is `q - probe`, the vector the row reports. A non-finite
/// distance is kept: every corner test would fail and drop it.
fn point_cuts(d: [f64; 3], dist2: f64, bounds: RowClip) -> bool {
    if !(dist2.is_finite() && d.iter().all(|x| x.is_finite())) {
        return true;
    }
    for mask in 0..8 {
        let v = [
            if mask & 1 != 0 {
                bounds.upper[0]
            } else {
                bounds.lower[0]
            },
            if mask & 2 != 0 {
                bounds.upper[1]
            } else {
                bounds.lower[1]
            },
            if mask & 4 != 0 {
                bounds.upper[2]
            } else {
                bounds.lower[2]
            },
        ];
        let dot = d[0] * v[0] + d[1] * v[1] + d[2] * v[2];
        let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let min_dist2 = dist2 + 2.0 * dot + v2;
        if min_dist2 <= v2 + 2.0e-6 * (1.0 + v2 + min_dist2) {
            return true;
        }
    }
    false
}

/// Marks a point the mask dropped.
const MASKED: u32 = u32::MAX;

/// One entry of a row: an image of point `j` within the cutoff of point `i`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    /// Source index: the point the row belongs to.
    pub i: usize,
    /// Target index.
    pub j: usize,
    /// Integer cell shift applied to the target, as in
    /// [`Pair`](crate::Pair).
    pub shift: [i32; 3],
    /// `r_j - r_i` with the shift applied. Its squared length is `dist2`.
    /// On a fully periodic cell it is taken from the positions folded
    /// into the cell, so it equals `r_j + shift H - r_i` of the positions
    /// as given up to the rounding of that fold. With an open axis it is
    /// that expression itself.
    pub vector: [f64; 3],
    /// Squared distance after the shift, the bits
    /// [`pairs_within_pbc`](crate::pairs_within_pbc) stores.
    pub dist2: f64,
}

/// Where a buffered read of rows stands: the next entry is entry
/// `entry` of the row of point `point`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowCursor {
    /// Point whose row is read next.
    pub point: usize,
    /// Entries of that row already read.
    pub entry: usize,
}

impl RowCursor {
    /// The first entry of the row of `point`.
    pub fn at(point: usize) -> Self {
        RowCursor { point, entry: 0 }
    }
}

/// The bins of one cutoff search, kept so its rows can be read on demand.
///
/// [`RowGrid::build`] bins the points once. [`RowGrid::for_rows`] and
/// [`RowGrid::for_point`] then visit the rows of the points they are
/// given and store no pair. The grid holds the folded positions, the
/// bins, and two indices per point, so its size grows with the number of
/// points and bins and not with the number of pairs. In a cell only a few
/// cutoffs wide it also keeps the runs of images the visits looked
/// through, at most 65,536 of them.
///
/// Both visits take `&self` and change no row of the grid. Any number of
/// threads may visit one grid at the same time; disjoint point ranges
/// then cover each row once.
///
/// ```
/// use linkcell::{Cell, PbcQuery, RowGrid};
///
/// # fn main() -> Result<(), linkcell::Error> {
/// let sim = Cell::ortho(10.0, 10.0, 10.0)?;
/// let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0], [5.0, 5.0, 5.0]];
/// let grid = RowGrid::build(&xyz, &sim, &PbcQuery::periodic(1.0))?;
/// let mut rows = Vec::new();
/// grid.for_rows(0..3, false, |row| rows.push(*row))?;
/// assert_eq!(rows.len(), 2);
/// assert_eq!((rows[0].i, rows[0].j, rows[0].shift), (0, 1, [-1, 0, 0]));
/// assert_eq!((rows[1].i, rows[1].j, rows[1].shift), (1, 0, [1, 0, 0]));
/// assert!((rows[0].vector[0] + 0.8).abs() < 1e-12);
/// assert!((rows[0].dist2 - 0.64).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub struct RowGrid {
    points: usize,
    cutoff: f64,
    closed: bool,
    periodic: [bool; 3],
    kind: Rows,
}

enum Rows {
    /// No point is active.
    Empty,
    Periodic(Box<PeriodicRows>),
    Mixed(Box<MixedRows>),
}

impl RowGrid {
    /// Bin `xyz` for the rows of `query`.
    ///
    /// `query.periodic`, `query.cutoff`, `query.mask`, `query.cell_hint`,
    /// `query.closed`, and `query.exclude_self_images` mean what they do
    /// in [`pairs_within_pbc`](crate::pairs_within_pbc). `query.half` is
    /// not read: each visit says which side it wants. `cell` is not read
    /// when every axis is open.
    ///
    /// The errors are those of
    /// [`pairs_within_pbc`](crate::pairs_within_pbc) for the same
    /// arguments, less the ones that only a row buffer can raise.
    pub fn build(xyz: &[[f64; 3]], cell: &Cell, query: &PbcQuery<'_>) -> Result<Self, Error> {
        Self::build_for(xyz, cell.h(), cell, query)
    }

    /// [`RowGrid::build`] with the shifts counted along `given`, the vectors
    /// `cell` was built from.
    pub(crate) fn build_for(
        xyz: &[[f64; 3]],
        given: [[f64; 3]; 3],
        cell: &Cell,
        query: &PbcQuery<'_>,
    ) -> Result<Self, Error> {
        let mut grid = RowGrid {
            points: 0,
            cutoff: query.cutoff,
            closed: query.closed,
            periodic: query.periodic,
            kind: Rows::Empty,
        };
        grid.update_for(xyz, given, cell, query)?;
        Ok(grid)
    }

    /// Bin new points, a new cell, or a new query in place.
    ///
    /// The previous bins are released first, so the new ones reuse their
    /// buffers. After an error the grid holds no point and every row is
    /// out of range.
    pub fn update(
        &mut self,
        xyz: &[[f64; 3]],
        cell: &Cell,
        query: &PbcQuery<'_>,
    ) -> Result<(), Error> {
        self.update_for(xyz, cell.h(), cell, query)
    }

    /// [`RowGrid::update`] with the shifts counted along `given`, the
    /// vectors `cell` was built from.
    pub(crate) fn update_for(
        &mut self,
        xyz: &[[f64; 3]],
        given: [[f64; 3]; 3],
        cell: &Cell,
        query: &PbcQuery<'_>,
    ) -> Result<(), Error> {
        // A periodic grid lends its columns to the next one when it drops.
        let (slot_of, bin_of) = match std::mem::replace(&mut self.kind, Rows::Empty) {
            Rows::Periodic(old) => {
                let old = *old;
                (old.slot_of, old.bin_of)
            }
            _ => (Vec::new(), Vec::new()),
        };
        self.points = 0;
        self.cutoff = query.cutoff;
        self.closed = query.closed;
        self.periodic = query.periodic;
        check(xyz, query)?;
        self.kind = if query.periodic == [true, true, true] {
            if periodic_face_collapsed(cell, query.periodic) {
                return Err(Error::Degenerate);
            }
            match PeriodicRows::build(xyz, given, cell, query, slot_of, bin_of)? {
                Some(rows) => Rows::Periodic(Box::new(rows)),
                None => Rows::Empty,
            }
        } else {
            match MixedRows::build(xyz, given, cell, query)? {
                Some(rows) => Rows::Mixed(Box::new(rows)),
                None => Rows::Empty,
            }
        };
        self.points = xyz.len();
        Ok(())
    }

    /// Release the bins. The grid then holds no point and every row is
    /// out of range, until the next [`RowGrid::update`].
    pub fn clear(&mut self) {
        self.kind = Rows::Empty;
        self.points = 0;
    }

    /// Number of points binned, masked ones included. Rows are numbered
    /// `0..points()`.
    pub fn points(&self) -> usize {
        self.points
    }

    /// Number of bins held.
    pub fn bins(&self) -> usize {
        match &self.kind {
            Rows::Empty => 0,
            Rows::Periodic(rows) => rows.binned.grid.offsets.len().saturating_sub(1),
            Rows::Mixed(rows) => rows.bins(),
        }
    }

    /// An upper bound on the entries of every full row together, from the
    /// bin occupancy alone: for each point, the points in the bins its
    /// row reads, less itself. No distance is computed. A caller that
    /// must decide whether a stored list fits in memory reads this
    /// instead of counting the pairs. A half list holds at most half of
    /// it, rounded up. The sum saturates at `u64::MAX`.
    ///
    /// Returns [`Error::OutOfMemory`] when a bin's partner runs do not
    /// fit in memory.
    pub fn candidate_bound(&self) -> Result<u64, Error> {
        match &self.kind {
            Rows::Empty => Ok(0),
            Rows::Periodic(rows) => rows.candidates(),
            Rows::Mixed(rows) => Ok(rows.candidates()),
        }
    }

    /// Cutoff the rows are tested against.
    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    /// Axes that take images.
    pub fn periodic(&self) -> [bool; 3] {
        self.periodic
    }

    /// Visit the rows of the points in `rows`, in ascending point order.
    ///
    /// `visit` is called once for every image of `j` within the cutoff of
    /// `i`, with that entry as a [`Row`]. With `half` unset a row holds
    /// every such entry, so a pair is visited from both of its points,
    /// with opposite shifts and vectors and the same `dist2`. With `half`
    /// set a row keeps the entries the half list of
    /// [`pairs_within_pbc`](crate::pairs_within_pbc) lists under `i`:
    /// `j > i`, and the self images whose first non-zero shift is
    /// negative.
    ///
    /// The entries visited over `0..points()` are the rows of
    /// [`pairs_within_pbc`](crate::pairs_within_pbc) for the query the
    /// grid was built with, with the same shifts and the same bits in
    /// every `dist2`. Inside one row the entries come in bin order: the
    /// order of the bins around the point and of the points inside each
    /// bin. It is not sorted by `j`; [`RowGrid::for_rows_by_index`] is.
    /// It depends on the grid alone, so splitting a range does not change
    /// what any row holds or the order inside it. A masked point has an
    /// empty row.
    ///
    /// Returns [`Error::IndexOutOfRange`] before any visit when `rows`
    /// runs past [`RowGrid::points`], [`Error::Overflow`] when a shift
    /// does not fit `i32`, and [`Error::OutOfMemory`] when a bin's
    /// partner runs do not fit in memory. A range whose start is not
    /// below its end is empty.
    pub fn for_rows(
        &self,
        rows: Range<usize>,
        half: bool,
        mut visit: impl FnMut(&Row),
    ) -> Result<(), Error> {
        let walked = self.try_for_rows(rows, half, |row| {
            visit(row);
            ControlFlow::<()>::Continue(())
        })?;
        debug_assert!(walked.is_continue());
        Ok(())
    }

    /// [`RowGrid::for_rows`] with a visit that can stop the walk.
    ///
    /// `visit` returns [`ControlFlow::Break`] to stop. No entry is
    /// visited after that, and the value comes back as
    /// `Ok(ControlFlow::Break(value))`. A walk that visits every entry
    /// returns `Ok(ControlFlow::Continue(()))`.
    pub fn try_for_rows<B>(
        &self,
        rows: Range<usize>,
        half: bool,
        mut visit: impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        if rows.start >= rows.end {
            return Ok(ControlFlow::Continue(()));
        }
        if rows.end > self.points {
            return Err(Error::IndexOutOfRange);
        }
        let mut scratch = Scratch::default();
        for i in rows {
            if let ControlFlow::Break(stop) =
                self.row(i, half, None, None, &mut scratch, &mut visit)?
            {
                return Ok(ControlFlow::Break(stop));
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    /// [`RowGrid::for_rows`] with each row in ascending order of `j`, and
    /// the images of one `j` in ascending order of their shift, compared
    /// axis by axis.
    ///
    /// The entries are the same, with the same bits. The order depends on
    /// the pairs alone, not on the bins, so two grids that hold the same
    /// points agree on it. One row is held at a time while it is put in
    /// order. [`Error::OutOfMemory`] also covers that row.
    ///
    /// ```
    /// use linkcell::{Cell, PbcQuery, RowGrid};
    ///
    /// # fn main() -> Result<(), linkcell::Error> {
    /// let sim = Cell::ortho(2.0, 9.0, 9.0)?;
    /// let xyz = [[1.0, 1.0, 1.0], [0.2, 1.0, 1.0]];
    /// let grid = RowGrid::build(&xyz, &sim, &PbcQuery::periodic(2.1))?;
    /// let mut row = Vec::new();
    /// grid.for_rows_by_index(0..1, false, |r| row.push((r.j, r.shift[0])))?;
    /// assert_eq!(row, [(0, -1), (0, 1), (1, 0), (1, 1)]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn for_rows_by_index(
        &self,
        rows: Range<usize>,
        half: bool,
        mut visit: impl FnMut(&Row),
    ) -> Result<(), Error> {
        let walked = self.try_for_rows_by_index(rows, half, |row| {
            visit(row);
            ControlFlow::<()>::Continue(())
        })?;
        debug_assert!(walked.is_continue());
        Ok(())
    }

    /// [`RowGrid::for_rows_by_index`] with a visit that can stop the walk,
    /// as in [`RowGrid::try_for_rows`].
    pub fn try_for_rows_by_index<B>(
        &self,
        rows: Range<usize>,
        half: bool,
        mut visit: impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        if rows.start >= rows.end {
            return Ok(ControlFlow::Continue(()));
        }
        if rows.end > self.points {
            return Err(Error::IndexOutOfRange);
        }
        let mut scratch = Scratch::default();
        let mut order = RowOrder::default();
        let mut held: Vec<Row> = Vec::new();
        for i in rows {
            held.clear();
            let gathered = self.row(i, half, None, None, &mut scratch, &mut |row: &Row| {
                if held.len() == held.capacity() && try_hold(&mut held, 1).is_err() {
                    return ControlFlow::Break(());
                }
                held.push(*row);
                ControlFlow::Continue(())
            })?;
            if gathered.is_break() {
                return Err(Error::OutOfMemory);
            }
            for &k in order.of(&held, self.points)? {
                if let ControlFlow::Break(stop) = visit(&held[k as usize]) {
                    return Ok(ControlFlow::Break(stop));
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    /// Visit the row of point `i`: every entry [`RowGrid::for_rows`]
    /// gives that point, in the same order.
    ///
    /// Returns [`Error::IndexOutOfRange`] when `i` is not below
    /// [`RowGrid::points`], and otherwise the errors of
    /// [`RowGrid::for_rows`].
    pub fn for_point(
        &self,
        i: usize,
        half: bool,
        mut visit: impl FnMut(&Row),
    ) -> Result<(), Error> {
        let walked = self.try_for_point(i, half, |row| {
            visit(row);
            ControlFlow::<()>::Continue(())
        })?;
        debug_assert!(walked.is_continue());
        Ok(())
    }

    /// [`RowGrid::for_point`] with a visit that can stop the walk, as in
    /// [`RowGrid::try_for_rows`].
    pub fn try_for_point<B>(
        &self,
        i: usize,
        half: bool,
        mut visit: impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        if i >= self.points {
            return Err(Error::IndexOutOfRange);
        }
        self.row(i, half, None, None, &mut Scratch::default(), &mut visit)
    }

    /// [`RowGrid::try_for_point`] that skips bins unable to cut `clip`.
    ///
    /// `clip` is read for this call and dropped when the call returns.
    /// A grid that is not fully periodic ignores it and walks every bin.
    pub fn try_for_point_clip<B>(
        &self,
        i: usize,
        half: bool,
        clip: RowClip,
        mut visit: impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        if i >= self.points {
            return Err(Error::IndexOutOfRange);
        }
        self.row(
            i,
            half,
            None,
            Some(clip),
            &mut Scratch::default(),
            &mut visit,
        )
    }

    /// [`RowGrid::for_point`] with [`RowGrid::try_for_point_clip`]'s box.
    pub fn for_point_clip(
        &self,
        i: usize,
        half: bool,
        clip: RowClip,
        mut visit: impl FnMut(&Row),
    ) -> Result<(), Error> {
        let walked = self.try_for_point_clip(i, half, clip, |row| {
            visit(row);
            ControlFlow::<()>::Continue(())
        })?;
        debug_assert!(walked.is_continue());
        Ok(())
    }

    /// Visit a point's row at a finite positive radius up to the grid's
    /// cutoff. The original boundary convention and lattice shifts apply.
    /// Periodic cells restrict the stencil to this radius and keep the
    /// original bins. Open and mixed cells filter their fixed-cutoff row.
    pub fn for_point_within(
        &self,
        i: usize,
        radius: f64,
        half: bool,
        mut visit: impl FnMut(&Row),
    ) -> Result<(), Error> {
        let walked = self.try_for_point_within(i, radius, half, |row| {
            visit(row);
            ControlFlow::<()>::Continue(())
        })?;
        debug_assert!(walked.is_continue());
        Ok(())
    }

    /// [`RowGrid::for_point_within`] with a visit that can stop the walk.
    /// Returns [`Error::BadCutoff`] when the radius is outside the range
    /// of the grid and [`Error::IndexOutOfRange`] for an invalid point.
    pub fn try_for_point_within<B>(
        &self,
        i: usize,
        radius: f64,
        half: bool,
        mut visit: impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        if i >= self.points {
            return Err(Error::IndexOutOfRange);
        }
        if !radius.is_finite() || radius <= 0.0 || radius > self.cutoff {
            return Err(Error::BadCutoff);
        }
        let cut2 = (radius < self.cutoff).then(|| {
            let squared = radius * radius;
            if self.closed {
                next_up(squared)
            } else {
                squared
            }
        });
        self.row(i, half, cut2, None, &mut Scratch::default(), &mut visit)
    }

    /// [`RowGrid::try_for_point_within`] that skips bins unable to cut `clip`.
    ///
    /// `clip` is read for this call and dropped when the call returns.
    /// A grid that is not fully periodic ignores it and walks every bin.
    pub fn try_for_point_within_clip<B>(
        &self,
        i: usize,
        radius: f64,
        half: bool,
        clip: RowClip,
        mut visit: impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        if i >= self.points {
            return Err(Error::IndexOutOfRange);
        }
        if !radius.is_finite() || radius <= 0.0 || radius > self.cutoff {
            return Err(Error::BadCutoff);
        }
        let cut2 = (radius < self.cutoff).then(|| {
            let squared = radius * radius;
            if self.closed {
                next_up(squared)
            } else {
                squared
            }
        });
        self.row(
            i,
            half,
            cut2,
            Some(clip),
            &mut Scratch::default(),
            &mut visit,
        )
    }

    /// [`RowGrid::for_point_within`] with [`RowGrid::try_for_point_within_clip`]'s box.
    pub fn for_point_within_clip(
        &self,
        i: usize,
        radius: f64,
        half: bool,
        clip: RowClip,
        mut visit: impl FnMut(&Row),
    ) -> Result<(), Error> {
        let walked = self.try_for_point_within_clip(i, radius, half, clip, |row| {
            visit(row);
            ControlFlow::<()>::Continue(())
        })?;
        debug_assert!(walked.is_continue());
        Ok(())
    }

    /// Visit a point's row up to `radius`, with squared distances
    /// strictly greater than `inner_squared`. This delivers the newly
    /// reachable images when the caller grows a site's radius.
    pub fn try_for_point_shell<B>(
        &self,
        i: usize,
        inner_squared: f64,
        radius: f64,
        half: bool,
        mut visit: impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        if !inner_squared.is_finite() || inner_squared < 0.0 || inner_squared > radius * radius {
            return Err(Error::BadCutoff);
        }
        self.try_for_point_within(i, radius, half, |row| {
            if row.dist2 > inner_squared {
                visit(row)
            } else {
                ControlFlow::Continue(())
            }
        })
    }

    /// [`RowGrid::try_for_point_shell`] that skips bins unable to cut `clip`.
    ///
    /// `clip` is read for this call and dropped when the call returns.
    pub fn try_for_point_shell_clip<B>(
        &self,
        i: usize,
        inner_squared: f64,
        radius: f64,
        half: bool,
        clip: RowClip,
        mut visit: impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        if !inner_squared.is_finite() || inner_squared < 0.0 || inner_squared > radius * radius {
            return Err(Error::BadCutoff);
        }
        self.try_for_point_within_clip(i, radius, half, clip, |row| {
            if row.dist2 > inner_squared {
                visit(row)
            } else {
                ControlFlow::Continue(())
            }
        })
    }

    /// Copy row entries into `out`, from `cursor` up to the row of point
    /// `end`, and move `cursor` past them. Returns how many were written.
    ///
    /// The entries are those of [`RowGrid::for_rows`] over
    /// `cursor.point..end`, less the first `cursor.entry` of the first
    /// row, in the same order. The read stops when `out` is full or the
    /// rows are exhausted; it is done when `cursor.point == end`. A
    /// caller that walks many rows calls this in a loop and handles a
    /// whole buffer at a time, with one call per buffer instead of one
    /// per entry. A read that resumes inside a row walks that row again
    /// to its place, so a buffer shorter than a row costs that row once
    /// per call.
    ///
    /// Returns [`Error::IndexOutOfRange`] when `end` is past
    /// [`RowGrid::points`] or `cursor.point` is past `end`, and otherwise
    /// the errors of [`RowGrid::for_rows`]. An empty `out` reads nothing.
    pub fn fill_rows(
        &self,
        cursor: &mut RowCursor,
        end: usize,
        half: bool,
        out: &mut [Row],
    ) -> Result<usize, Error> {
        if end > self.points || cursor.point > end {
            return Err(Error::IndexOutOfRange);
        }
        let mut written = 0;
        let mut scratch = Scratch::default();
        while cursor.point < end && written < out.len() {
            let skip = cursor.entry;
            let mut seen = 0usize;
            let room = &mut out[written..];
            let mut taken = 0usize;
            let walked = self.row(
                cursor.point,
                half,
                None,
                None,
                &mut scratch,
                &mut |row: &Row| {
                    if seen < skip {
                        seen += 1;
                        return ControlFlow::Continue(());
                    }
                    if taken == room.len() {
                        return ControlFlow::Break(());
                    }
                    room[taken] = *row;
                    taken += 1;
                    seen += 1;
                    ControlFlow::Continue(())
                },
            )?;
            written += taken;
            if walked.is_break() {
                cursor.entry = seen;
                break;
            }
            cursor.point += 1;
            cursor.entry = 0;
        }
        Ok(written)
    }

    /// The row of point `i`, which is in range.
    fn row<B>(
        &self,
        i: usize,
        half: bool,
        narrow_cut2: Option<f64>,
        clip: Option<RowClip>,
        scratch: &mut Scratch,
        visit: &mut impl FnMut(&Row) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Error> {
        let mut stop = None;
        let mut entry = |j: usize, shift: [i32; 3], vector: [f64; 3], dist2: f64| {
            if narrow_cut2.is_some_and(|cut2| dist2 >= cut2) {
                return true;
            }
            let row = Row {
                i,
                j,
                shift,
                vector,
                dist2,
            };
            match visit(&row) {
                ControlFlow::Continue(()) => true,
                ControlFlow::Break(value) => {
                    stop = Some(value);
                    false
                }
            }
        };
        match &self.kind {
            Rows::Empty => {}
            Rows::Periodic(grid) => {
                grid.row(i, half, narrow_cut2, clip, scratch, &mut entry)?;
            }
            Rows::Mixed(grid) => {
                grid.row(i, half, &mut scratch.open, &mut entry)?;
            }
        }
        Ok(match stop {
            Some(value) => ControlFlow::Break(value),
            None => ControlFlow::Continue(()),
        })
    }
}

/// What one visit builds. Each visit owns one, so the grid stays shared.
#[derive(Default)]
struct Scratch {
    own: Own,
    squared: [Vec<f64>; 3],
    /// Runs the last row may reach, by [`Plan::near`].
    near: Vec<u32>,
    /// The same for an open or mixed cell.
    open: RowScratch,
}

/// The runs of the bin read last, when the grid neither tabulates nor
/// keeps them.
#[derive(Default)]
struct Own {
    bin: Option<usize>,
    axes: [Vec<AxisBin>; 3],
    plan: Plan,
}

/// Points in a bin from which its runs are kept and bounded. Below it that
/// costs more than it saves.
const SHARED_BIN: usize = 3;

/// The runs of a mesh with no tabulated ones, and what bounds them.
struct BinPlans {
    plans: Plans,
    /// Box of the slots of each bin: low corner, then high corner.
    boxes: Vec<[f64; 6]>,
}

fn bin_boxes(grid: &Grid) -> Result<Vec<[f64; 6]>, Error> {
    let mut boxes = Vec::new();
    try_hold(&mut boxes, grid.offsets.len().saturating_sub(1))?;
    let co = &grid.coords;
    for bin in grid.offsets.windows(2) {
        let mut corners = EMPTY_BOX;
        for s in bin[0]..bin[1] {
            let q = [co.x[s], co.y[s], co.z[s]];
            corners = join(corners, [q[0], q[1], q[2], q[0], q[1], q[2]]);
        }
        boxes.push(corners);
    }
    Ok(boxes)
}

/// A fully periodic grid: the bins of the pair walk, the runs of the CSR
/// gather, and where each point sits.
struct PeriodicRows {
    binned: Binned,
    cell: Cell,
    images: ImageOffsets,
    /// Bin widths, as the stencil takes them.
    width: [f64; 3],
    shifts: Shifts,
    /// The runs of a bin by where it sits on each axis, or empty when
    /// they depend on the bin (see `Walker::new`).
    steps: Vec<Vec<Step>>,
    /// The runs of a bin when `steps` is empty.
    plans: Option<BinPlans>,
    /// Slot of each point in the grid columns, or [`MASKED`].
    slot_of: Vec<u32>,
    /// Bin of each point.
    bin_of: Vec<u32>,
    exclude_self: bool,
    projection_bound: f64,
}

fn neg_shift(s: [i32; 3]) -> Result<[i32; 3], Error> {
    Ok([
        s[0].checked_neg().ok_or(Error::Overflow)?,
        s[1].checked_neg().ok_or(Error::Overflow)?,
        s[2].checked_neg().ok_or(Error::Overflow)?,
    ])
}

fn bin_coords(c: usize, n: [i32; 3]) -> Result<[i32; 3], Error> {
    if n[0] <= 0 || n[1] <= 0 || n[2] <= 0 {
        return Err(Error::Degenerate);
    }
    let nx = n[0] as usize;
    let ny = n[1] as usize;
    let nz = n[2] as usize;
    let plane = nx.checked_mul(ny).ok_or(Error::Overflow)?;
    if plane == 0 || c / plane >= nz {
        return Err(Error::Overflow);
    }
    Ok([(c % nx) as i32, ((c / nx) % ny) as i32, (c / plane) as i32])
}

/// `(first_bin, point_lo, point_hi)` for one partner run.
pub(super) fn partner_run(
    off: &[usize],
    c: usize,
    rel: isize,
    bins: usize,
) -> Result<(usize, usize, usize), Error> {
    let base = isize::try_from(c).map_err(|_| Error::Overflow)?;
    let sum = base.checked_add(rel).ok_or(Error::Overflow)?;
    let first = usize::try_from(sum).map_err(|_| Error::Overflow)?;
    let last = first.checked_add(bins).ok_or(Error::Overflow)?;
    if last >= off.len() {
        return Err(Error::Overflow);
    }
    let (lo, hi) = (off[first], off[last]);
    if hi < lo {
        return Err(Error::Overflow);
    }
    Ok((first, lo, hi))
}

/// The largest absolute row sum of the reciprocal unit normals' Gram
/// matrix bounds the squared norm of the Cartesian projection.
fn projection_bound(cell: &Cell) -> f64 {
    let inverse = cell.hinv();
    let widths = cell.widths();
    let normals: [[f64; 3]; 3] =
        std::array::from_fn(|a| std::array::from_fn(|k| inverse[k][a] * widths[a]));
    normals.iter().fold(1.0_f64, |bound, a| {
        let sum: f64 = normals
            .iter()
            .map(|b| (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).abs())
            .sum();
        bound.max(sum)
    })
}

impl PeriodicRows {
    /// `None` when no point is active. `slot_of` and `bin_of` are
    /// buffers to reuse.
    fn build(
        xyz: &[[f64; 3]],
        given: [[f64; 3]; 3],
        cell: &Cell,
        query: &PbcQuery<'_>,
        mut slot_of: Vec<u32>,
        mut bin_of: Vec<u32>,
    ) -> Result<Option<Self>, Error> {
        let n = xyz.len();
        // A closed cutoff is binned one double wider, so the reach and
        // the runs cover the boundary, and its rows are tested against
        // the next double above `cutoff²`; see `next_up`.
        let cutoff = if query.closed {
            next_up(query.cutoff)
        } else {
            query.cutoff
        };
        let basis = Basis::of(given, cell, [true; 3], cutoff)?;
        let cell = basis.as_ref().map_or(cell, |b| &b.cell);
        // Only the bins can use the pool, from so many atoms on.
        let work = if n < knobs::grid_atoms() {
            0
        } else {
            search_work(n, cell, cutoff)
        };
        let binned = in_pool(work, || {
            bin_atoms(xyz, cell, cutoff, query.mask, query.cell_hint, true)
        })??;
        let Some(mut binned) = binned else {
            return Ok(None);
        };
        if query.closed {
            binned.cut2 = next_up(query.cutoff * query.cutoff);
        }
        let images = ImageOffsets::new(
            xyz,
            cell,
            basis.as_ref(),
            binned.active.as_deref(),
            binned.repeats,
        )?;
        let (width, shifts, steps) = Walker::new(&binned, cell)?.into_tables();
        let plans = if steps.is_empty() {
            Some(BinPlans {
                plans: Plans::new(binned.grid.offsets.len().saturating_sub(1))?,
                boxes: bin_boxes(&binned.grid)?,
            })
        } else {
            None
        };
        slot_of.clear();
        bin_of.clear();
        try_hold(&mut slot_of, n)?;
        try_hold(&mut bin_of, n)?;
        slot_of.resize(n, MASKED);
        bin_of.resize(n, 0);
        let grid = &binned.grid;
        let n_off = grid.offsets.len();
        if n_off == 0 {
            return Err(Error::Overflow);
        }
        for c in 0..n_off - 1 {
            let start = grid.offsets[c];
            let end = grid.offsets[c + 1];
            if end < start || end > grid.coords.id.len() {
                return Err(Error::Overflow);
            }
            for (offset, id) in grid.coords.id[start..end].iter().enumerate() {
                let s = start.checked_add(offset).ok_or(Error::Overflow)?;
                let i = *id as usize;
                if i >= n || s > u32::MAX as usize || c > u32::MAX as usize {
                    return Err(Error::Overflow);
                }
                slot_of[i] = u32::try_from(s).map_err(|_| Error::Overflow)?;
                bin_of[i] = u32::try_from(c).map_err(|_| Error::Overflow)?;
            }
        }
        Ok(Some(PeriodicRows {
            binned,
            cell: *cell,
            images,
            width,
            shifts,
            steps,
            plans,
            slot_of,
            bin_of,
            exclude_self: query.exclude_self_images,
            projection_bound: projection_bound(cell),
        }))
    }

    /// Candidates every row tests, summed over the points: for each
    /// point, the slots of the runs of its bin less the point itself.
    fn candidates(&self) -> Result<u64, Error> {
        let grid = &self.binned.grid;
        let off = &grid.offsets;
        let mut scratch = Scratch::default();
        let mut total = 0u64;
        let nbin = off.len();
        if nbin == 0 {
            return Ok(0);
        }
        for c in 0..nbin - 1 {
            if off[c + 1] < off[c] {
                return Err(Error::Overflow);
            }
            let here = (off[c + 1] - off[c]) as u64;
            if here == 0 {
                continue;
            }
            let b = bin_coords(c, grid.n)?;
            let mut around = 0u64;
            for step in self.steps_of(c, b, &mut scratch)? {
                let (_first, lo, hi) = partner_run(off, c, step.rel, step.bins)?;
                around = around.saturating_add((hi - lo) as u64);
            }
            total = total.saturating_add(here.saturating_mul(around.saturating_sub(1)));
        }
        Ok(total)
    }

    /// The runs of bin `c` at `b`: tabulated, kept, or built into
    /// `scratch`.
    fn steps_of<'s>(
        &'s self,
        c: usize,
        b: [i32; 3],
        scratch: &'s mut Scratch,
    ) -> Result<&'s [Step], Error> {
        match &self.plans {
            None => Ok(&self.steps[bin_class(b, self.binned.grid.n)]),
            Some(plans) => Ok(&self.plan_of(plans, c, b, &mut scratch.own)?.steps),
        }
    }

    /// The runs of bin `c` at `b`: kept, or built into `own`. They are
    /// kept, and have boxes, when the bin holds [`SHARED_BIN`] points.
    fn plan_of<'s>(
        &'s self,
        plans: &'s BinPlans,
        c: usize,
        b: [i32; 3],
        own: &'s mut Own,
    ) -> Result<&'s Plan, Error> {
        let BinPlans { plans, boxes } = plans;
        if let Some(kept) = plans.get(c)? {
            return Ok(kept);
        }
        if own.bin != Some(c) {
            own.bin = None;
            let grid = &self.binned.grid;
            let shared = grid.offsets[c + 1] - grid.offsets[c] >= SHARED_BIN;
            if own.plan.steps.capacity() == 0 {
                own.plan = plans.buffers();
            }
            let reach = Reach {
                n: grid.n,
                reach: self.binned.reach,
                ortho: self.cell.is_ortho(),
                width: self.width,
                cut2: self.binned.cut2,
                shifts: &self.shifts,
                cell: &self.cell,
                offsets: Some(&grid.offsets),
            };
            bin_steps(&reach, c, b, &mut own.axes, &mut own.plan.steps)?;
            own.plan.boxes.clear();
            if shared {
                own.plan.bound(c, boxes, grid.max_abs)?;
            }
            match plans.keep(c, std::mem::take(&mut own.plan)) {
                Ok(kept) => return Ok(kept),
                Err(plan) => own.plan = plan,
            }
            own.bin = Some(c);
        }
        Ok(&own.plan)
    }

    /// The runs of bin `c` at `b` that can hold a point within `cut2` of
    /// `p`, built into `scratch`: the reach of that radius, less the bins
    /// farther than it from `p` itself.
    fn narrow_steps<'s>(
        &'s self,
        c: usize,
        b: [i32; 3],
        p: [f64; 3],
        cut2: f64,
        scratch: &'s mut Scratch,
    ) -> Result<&'s [Step], Error> {
        let grid = &self.binned.grid;
        let widest = self.binned.reach.iter().copied().max().unwrap_or(0);
        let reduced = uniform_reach(grid.n, grid.widths, cut2, widest);
        let reach = Reach {
            n: grid.n,
            reach: std::array::from_fn(|a| reduced[a].min(self.binned.reach[a])),
            ortho: self.cell.is_ortho(),
            width: self.width,
            cut2,
            shifts: &self.shifts,
            cell: &self.cell,
            offsets: Some(&grid.offsets),
        };
        scratch.own.bin = None;
        let folded = self.cell.fractional(p);
        let centre: [f64; 3] = std::array::from_fn(|a| folded[a] * f64::from(grid.n[a]));
        // A re-folded coordinate near a boundary can round into the
        // neighbouring bin. Bound it by the known home bin instead.
        let in_bin =
            (0..3).all(|a| centre[a] >= f64::from(b[a]) && centre[a] <= f64::from(b[a] + 1));
        let point = if in_bin && self.projection_bound.is_finite() {
            // Account for the Cartesian fold and subtraction before
            // projecting, including positions in cells far from zero.
            let rounding = grid.max_abs * (32.0 * f64::EPSILON);
            for a in 0..3 {
                let squared = &mut scratch.squared[a];
                squared.clear();
                let lo = reach.reach[a].checked_neg().ok_or(Error::Overflow)?;
                squared.extend((lo..=reach.reach[a]).map(|offset| {
                    let delta = (f64::from(b[a]) + f64::from(offset) + 0.5 - centre[a]).abs();
                    let gap = (delta - 0.5).max(0.0) * self.width[a];
                    let lower = crate::bins::certify(gap - rounding);
                    lower * lower
                }));
            }
            Some(PointStencil {
                squared: &scratch.squared,
                limit: cut2 * self.projection_bound * (1.0 + 32.0 * f64::EPSILON),
            })
        } else {
            None
        };
        stencil_steps(
            &reach,
            c,
            b,
            point,
            &mut scratch.own.axes,
            &mut scratch.own.plan.steps,
        )?;
        Ok(&scratch.own.plan.steps)
    }

    /// The unclipped row. Its own function, so a walk with no box
    /// compiles to the loop this had before the clip existed.
    #[inline(never)]
    fn row_plain(
        &self,
        i: usize,
        half: bool,
        narrow_cut2: Option<f64>,
        scratch: &mut Scratch,
        visit: &mut impl FnMut(usize, [i32; 3], [f64; 3], f64) -> bool,
    ) -> Result<bool, Error> {
        let s = self.slot_of[i];
        if s == MASKED {
            return Ok(true);
        }
        let s = s as usize;
        let grid = &self.binned.grid;
        let off = &grid.offsets;
        let c = self.bin_of[i] as usize;
        if off.len() < 2 || c >= off.len() - 1 {
            return Err(Error::Overflow);
        }
        let b = bin_coords(c, grid.n)?;
        let co = &grid.coords;
        let p = [co.x[s], co.y[s], co.z[s]];
        let cut2 = narrow_cut2.unwrap_or(self.binned.cut2);
        let mut path = self.binned.path;
        let (steps, near) = if narrow_cut2.is_some() {
            (self.narrow_steps(c, b, p, cut2, scratch)?, None)
        } else if let Some(plans) = &self.plans {
            let Scratch { own, near, .. } = scratch;
            let plan = self.plan_of(plans, c, b, own)?;
            if plan.boxes.is_empty() {
                // Runs of a slot or two are no work for a vector.
                path = Path::Scalar;
                (&plan.steps[..], None)
            } else {
                plan.near(p, cut2, path, near)?;
                (&plan.steps[..], Some(&near[..]))
            }
        } else {
            (&self.steps[bin_class(b, grid.n)][..], None)
        };
        let to = Target {
            cols: co.cols(),
            offsets: off,
            steps,
            near,
            bin: c,
            p,
            i: co.id[s],
            cut2,
            half,
        };
        let mut sift = Sift::new();
        loop {
            let more = sift.fill(&to, path)?;
            for (at, slots) in sift.parts() {
                let step = &steps[at];
                let probe = Probe::new(p, step);
                let wrapped = match step.kind {
                    Kind::Plain => [0; 3],
                    Kind::Source => step.s,
                    Kind::Target => neg_shift(step.s)?,
                };
                for &t in slots {
                    let t = t as usize;
                    let j = co.id[t] as usize;
                    if j == i && (step.kind == Kind::Plain || self.exclude_self) {
                        continue;
                    }
                    let shift = self.images.shift(i, j, wrapped);
                    if half && j == i && !keep_half(i, j, shift) {
                        continue;
                    }
                    let (d, dist2) = probe.entry([co.x[t], co.y[t], co.z[t]]);
                    if !visit(j, shift, d, dist2) {
                        return Ok(false);
                    }
                }
            }
            if !more {
                return Ok(true);
            }
        }
    }

    /// The row of point `i`, which is in range.
    ///
    /// Each run is read with the expression the CSR gather reads it
    /// with, which is the pair walk's for that pair or its negation, so
    /// `dist2` is the walk's bits. A source run reports its own shift. A
    /// target run holds the walk's shift for the reversed pair, so the
    /// row reports the opposite one. In both the difference the row
    /// forms is `r_j - r_i` with the reported shift applied. `visit`
    /// returns `false` to stop; the result is `false` when it did.
    fn row(
        &self,
        i: usize,
        half: bool,
        narrow_cut2: Option<f64>,
        clip: Option<RowClip>,
        scratch: &mut Scratch,
        visit: &mut impl FnMut(usize, [i32; 3], [f64; 3], f64) -> bool,
    ) -> Result<bool, Error> {
        // Every corner test against a NaN bound fails, which would skip
        // bins that can cut the box.
        let Some(bounds) = clip.filter(|b| !b.lower.iter().chain(&b.upper).any(|x| x.is_nan()))
        else {
            return self.row_plain(i, half, narrow_cut2, scratch, visit);
        };
        let s = self.slot_of[i];
        if s == MASKED {
            return Ok(true);
        }
        let s = s as usize;
        let grid = &self.binned.grid;
        let off = &grid.offsets;
        let c = self.bin_of[i] as usize;
        if off.len() < 2 || c >= off.len() - 1 {
            return Err(Error::Overflow);
        }
        let b = bin_coords(c, grid.n)?;
        let co = &grid.coords;
        let p = [co.x[s], co.y[s], co.z[s]];
        let cut2 = narrow_cut2.unwrap_or(self.binned.cut2);
        let steps = if narrow_cut2.is_some() {
            self.narrow_steps(c, b, p, cut2, scratch)?
        } else {
            self.steps_of(c, b, scratch)?
        };
        for step in steps {
            let (first, lo, hi) = partner_run(off, c, step.rel, step.bins)?;
            if lo >= hi {
                continue;
            }
            let (probe, wrapped) = match step.kind {
                Kind::Plain => (p, [0; 3]),
                Kind::Source => (
                    [
                        p[0] - step.shift[0],
                        p[1] - step.shift[1],
                        p[2] - step.shift[2],
                    ],
                    step.s,
                ),
                Kind::Target => (p, neg_shift(step.s)?),
            };
            // One bin at a time, so a bin that cannot cut the box is skipped.
            macro_rules! scan_points {
                ($t0:expr, $t1:expr) => {{
                    for t in $t0..$t1 {
                        let mut q = [co.x[t], co.y[t], co.z[t]];
                        if step.kind == Kind::Target {
                            q = [
                                q[0] - step.shift[0],
                                q[1] - step.shift[1],
                                q[2] - step.shift[2],
                            ];
                        }
                        let (dx, dy, dz) = (q[0] - probe[0], q[1] - probe[1], q[2] - probe[2]);
                        let dist2 = dx * dx + dy * dy + dz * dz;
                        if dist2 >= cut2 {
                            continue;
                        }
                        let j = co.id[t] as usize;
                        if j == i && (step.kind == Kind::Plain || self.exclude_self) {
                            continue;
                        }
                        if half && j < i {
                            continue;
                        }
                        let shift = self.images.shift(i, j, wrapped);
                        if half && j == i && !keep_half(i, j, shift) {
                            continue;
                        }
                        if !point_cuts([dx, dy, dz], dist2, bounds) {
                            continue;
                        }
                        if !visit(j, shift, [dx, dy, dz], dist2) {
                            return Ok(false);
                        }
                    }
                }};
            }
            for bin in first..first + step.bins {
                let (blo, bhi) = (off[bin], off[bin + 1]);
                if blo >= bhi {
                    continue;
                }
                if bin_cannot_cut(
                    &self.cell, grid.n, bin, probe, step.kind, step.shift, bounds,
                ) {
                    continue;
                }
                scan_points!(blo, bhi);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::super::sift::KEPT_STEPS;
    use super::*;

    fn assert_shared<T: Send + Sync>() {}

    #[test]
    fn a_grid_is_shared_between_threads() {
        assert_shared::<RowGrid>();
    }

    type Entry = (usize, usize, [i32; 3], [u64; 3], u64);

    /// Rows by a test of every slot of every run, one at a time: the order
    /// and the bits a visit promises, with no box and no vector.
    fn slot_by_slot(grid: &PeriodicRows, n: usize, half: bool) -> Vec<Entry> {
        let co = &grid.binned.grid.coords;
        let mut scratch = Scratch::default();
        let mut rows = Vec::new();
        for i in 0..n {
            if grid.slot_of[i] == MASKED {
                continue;
            }
            let (s, c) = (grid.slot_of[i] as usize, grid.bin_of[i] as usize);
            let p = [co.x[s], co.y[s], co.z[s]];
            let b = bin_coords(c, grid.binned.grid.n).unwrap();
            for step in grid.steps_of(c, b, &mut scratch).unwrap() {
                let (_, lo, hi) =
                    partner_run(&grid.binned.grid.offsets, c, step.rel, step.bins).unwrap();
                for t in lo..hi {
                    let (q, j) = ([co.x[t], co.y[t], co.z[t]], co.id[t] as usize);
                    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                    let (d, wrapped) = match step.kind {
                        Kind::Plain => (sub(q, p), [0; 3]),
                        Kind::Source => (sub(q, sub(p, step.shift)), step.s),
                        Kind::Target => (sub(sub(q, step.shift), p), step.s.map(|s| -s)),
                    };
                    let dist2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let shift = grid.images.shift(i, j, wrapped);
                    let own = i == j && (wrapped == [0; 3] || grid.exclude_self);
                    if dist2 < grid.binned.cut2 && !own && (!half || keep_half(i, j, shift)) {
                        rows.push((i, j, shift, d.map(f64::to_bits), dist2.to_bits()));
                    }
                }
            }
        }
        rows
    }

    /// Every path visits the entries of the slot by slot walk, in its order
    /// and with its bits: bins of one point and of hundreds, one bin and
    /// many, runs kept, bounded, and tabulated.
    #[test]
    fn every_path_walks_the_same_rows() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Edges, tilt, points, and cutoff.
        let cases = [
            ([3.0, 3.0, 3.0], 0.0, 1, 11.0),
            ([4.0, 4.0, 4.0], 0.0, 2, 9.0),
            ([4.0, 5.0, 6.0], 0.3, 5, 8.5),
            ([6.2, 6.2, 6.2], 0.0, 8, 8.5),
            ([12.4, 12.4, 12.4], 0.0, 64, 15.0),
            ([12.4, 12.4, 12.4], -0.4, 64, 15.0),
            ([15.5, 15.5, 15.5], 0.0, 125, 8.5),
            ([6.0, 6.0, 90.0], 0.1, 130, 8.5),
            ([5.0, 40.0, 40.0], 0.0, 300, 8.5),
            ([10.0, 10.0, 10.0], 0.2, 700, 6.0),
            ([30.0, 28.0, 33.0], 0.0, 900, 4.0),
            ([30.0, 28.0, 33.0], 0.5, 900, 4.0),
        ];
        let mut entries = 0;
        for (k, (edge, tilt, n, cutoff)) in cases.into_iter().enumerate() {
            let h = [
                [edge[0], 0.0, 0.0],
                [tilt * edge[0], edge[1], 0.0],
                [-0.5 * tilt * edge[0], tilt * edge[1], edge[2]],
            ];
            let cell = Cell::from_vectors(h[0], h[1], h[2], [0.0; 3]).unwrap();
            // Some points lie outside the cell.
            let xyz: Vec<[f64; 3]> = (0..n)
                .map(|_| {
                    let f = [2.0 * next() - 0.5, next(), next()];
                    std::array::from_fn(|a| f[0] * h[0][a] + f[1] * h[1][a] + f[2] * h[2][a])
                })
                .collect();
            let mask: Vec<bool> = (0..n).map(|i| n == 1 || i % 7 != 3).collect();
            for flags in 0..8 {
                let (half, closed, masked) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                let query = PbcQuery::periodic(cutoff)
                    .closed(closed)
                    .exclude_self_images(closed)
                    .mask(masked.then_some(&mask[..]));
                let mut want = None;
                for path in crate::simd::paths_to_compare() {
                    let _on = crate::simd::force(path);
                    let grid = RowGrid::build(&xyz, &cell, &query).unwrap();
                    let Rows::Periodic(rows) = &grid.kind else {
                        panic!("case {k} is periodic");
                    };
                    let want = want.get_or_insert_with(|| slot_by_slot(rows, n, half));
                    let name = path.name();
                    // The second walk reads the runs the first one kept.
                    for walk in 0..2 {
                        let mut got = Vec::new();
                        grid.for_rows(0..n, half, |r| {
                            let bits = r.vector.map(f64::to_bits);
                            got.push((r.i, r.j, r.shift, bits, r.dist2.to_bits()));
                        })
                        .unwrap();
                        assert!(got == *want, "case {k} flags {flags} walk {walk} on {name}");
                    }
                    entries += want.len();
                }
            }
        }
        assert!(entries > 1_000_000);
    }

    /// The box of a run never hides a slot inside the cutoff, whatever the
    /// rounding: points on a lattice, at the cutoff and one double to
    /// either side of it, in cells whose shifts do not round to a double.
    #[test]
    fn a_box_keeps_every_slot_at_the_cutoff() {
        for (edge, far) in [(4.0, 0.0), (0.7, 0.0), (1.1, 1.0e6), (4.3, -3.0e4)] {
            let step = edge / 4.0;
            let cell = Cell::ortho(edge, edge, edge).unwrap();
            let xyz: Vec<[f64; 3]> = (0..64)
                .map(|k| [k % 4, k / 4 % 4, k / 16].map(|c| far + f64::from(c) * step))
                .collect();
            let exact = 5.0 * step;
            for cutoff in [f64::from_bits(exact.to_bits() - 1), exact, next_up(exact)] {
                for closed in [false, true] {
                    let query = PbcQuery::periodic(cutoff).closed(closed);
                    let grid = RowGrid::build(&xyz, &cell, &query).unwrap();
                    let Rows::Periodic(rows) = &grid.kind else {
                        panic!("the cell is periodic");
                    };
                    let mut got = Vec::new();
                    grid.for_rows(0..64, false, |r| {
                        let bits = r.vector.map(f64::to_bits);
                        got.push((r.i, r.j, r.shift, bits, r.dist2.to_bits()));
                    })
                    .unwrap();
                    let want = slot_by_slot(rows, 64, false);
                    assert!(got == want, "edge {edge} cutoff {cutoff} closed {closed}");
                }
            }
        }
    }

    /// One bin with more runs than a grid keeps: every visit builds them.
    #[test]
    fn more_runs_than_a_grid_keeps_are_walked_alike() {
        let cell = Cell::ortho(1.0, 1.0, 1.0).unwrap();
        for xyz in [
            vec![[0.25; 3]],
            vec![[0.25; 3], [0.5, 0.1, 0.9], [0.8, 0.7, 0.3]],
        ] {
            let grid = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(29.0)).unwrap();
            let Rows::Periodic(rows) = &grid.kind else {
                panic!("the cell is periodic");
            };
            let want = slot_by_slot(rows, xyz.len(), true);
            let kept = rows
                .plans
                .as_ref()
                .unwrap()
                .plans
                .kept
                .load(Ordering::Relaxed);
            assert_eq!(kept, 0);
            let mut got = Vec::new();
            grid.for_rows(0..xyz.len(), true, |r| {
                let bits = r.vector.map(f64::to_bits);
                got.push((r.i, r.j, r.shift, bits, r.dist2.to_bits()));
            })
            .unwrap();
            assert!(got == want);
            assert!(got.len() > KEPT_STEPS / 2);
        }
    }

    #[test]
    fn bin_cannot_cut_keeps_interior_hit_when_corners_miss() {
        // Orthorhombic box [0, 30] x [0, 30] x [0, 30] with 1x1x1 bin.
        // Probe at (10, 15, 15), flat cell [-10, 10] x [-1, 1] x [-1, 1].
        // Bin is [0, 30]^3 (shifted or single bin); specifically take a
        // 3x1x3 grid so bin (0, 0, 1) is [0, 10] x [0, 30] x [10, 20].
        // Every corner has |dy| = 15 so d . v < 0.5 |d|^2, yet q = (0, 15, 15)
        // inside the bin has d = (10, 0, 0) which cuts [-10, 10] in half.
        let cell = Cell::ortho(30.0, 30.0, 30.0).unwrap();
        let n = [3, 1, 3];
        // Bin (0, 0, 1) on that mesh: iz * nx * ny.
        let bin = 3;
        let probe = [10.0, 15.0, 15.0];
        let bounds = RowClip {
            lower: [-10.0, -1.0, -1.0],
            upper: [10.0, 1.0, 1.0],
        };
        assert!(!bin_cannot_cut(
            &cell,
            n,
            bin,
            probe,
            Kind::Plain,
            [0.0; 3],
            bounds,
        ));

        // A bin far away on y (y in [27, 30] for probe at y=15, cell [-10, 10] x [-1, 1] x [-1, 1])
        // has min_dist2 >= 11^2 = 121 > |v|^2 = 102, so no point in the bin can cut.
        // Bin (1, 9, 1) on n = [3, 10, 3]: ix + iy * nx + iz * nx * ny.
        let n_far = [3, 10, 3];
        let bin_far = 1 + 9 * 3 + 30;
        assert!(bin_cannot_cut(
            &cell,
            n_far,
            bin_far,
            probe,
            Kind::Plain,
            [0.0; 3],
            bounds,
        ));
    }
}
