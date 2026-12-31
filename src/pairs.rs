//! Cutoff pair list with integer cell shifts.
//!
//! [`knearest`](crate::knearest) unique-indexes the neighbour and
//! drops the image. This walk keeps every atom-image pair whose
//! squared distance is strictly below `cutoff²`, including periodic
//! self-images. Each unordered pair is tested once. Hits from a bin
//! are buffered, then the rows are written. A full list writes both
//! `(i, j, S)` and `(j, i, -S)`. Displacement is `q - p + lattice_shift(S)`,
//! which is [`Cell::dist2_shifted`](crate::Cell::dist2_shifted). This is
//! not [`dist2_ortho_diffs`](crate::dist2_ortho_diffs): that Highway
//! kernel wraps a raw difference into the central cell, and a second
//! wrap on an already shifted delta changes which rows survive.

use crate::basis::Basis;
use crate::bins::{self, axis_gap};
use crate::cell::{periodic_face_collapsed, Cell};
use crate::simd::Path;
use crate::spare::Spare;
use crate::tally::Tally;
use crate::Error;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[path = "pair_wide.rs"]
mod wide;

#[path = "pair_gather.rs"]
mod gather;

#[path = "pair_csr.rs"]
mod csr;

#[path = "pair_rows.rs"]
mod rows;

#[path = "pair_sift.rs"]
pub(crate) mod sift;
#[cfg(feature = "capi")]
pub(crate) use csr::{check as csr_check, csr_rows, CsrDest, CsrWrite};
pub use csr::{pairs_within_csr, PairCsr};
pub use rows::RowClip;
pub use rows::{Row, RowCursor, RowGrid};

const MAX_IMAGES: i64 = 1 << 24;

/// Partner slots in one stencil, one per bin per direction in the reach
/// box. A box larger than this is [`Error::TooManyImages`] and is not
/// allocated. 2^31 admits a reach of two bins on every axis of a mesh
/// at the bin cap, which is the stencil a cubic cell of a few hundred
/// bins on a side builds and searches. The needle (widths 0.001, 0.001,
/// 10 at cutoff 0.1) is about 8e10 slots and is refused before the loop.
const MAX_PARTNERS: usize = 1 << 31;

/// One atom-image pair inside the cutoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    /// Source index.
    pub i: usize,
    /// Target index.
    pub j: usize,
    /// Integer cell shift applied to the target (`S` in vesin/tonari),
    /// along the vectors of [`Cell::h`].
    pub shift: [i32; 3],
    /// Squared distance after the shift.
    pub dist2: f64,
}

pub(crate) fn keep_half(i: usize, j: usize, shift: [i32; 3]) -> bool {
    if i != j {
        return i < j;
    }
    for s in shift {
        if s != 0 {
            return s < 0;
        }
    }
    true
}

/// Pairs with `dist2 < cutoff²`, one row per atom-image.
///
/// `cutoff` is a length in the same unit as the cell vectors. `dist2`
/// is that unit squared. `half` keeps the canonical side of `(i, j, S)`
/// versus `(j, i, -S)`. Zero-shift self pairs are omitted. Periodic
/// self-images stay. `S` counts along the vectors of [`Cell::h`], also in
/// a triclinic cell, and [`Cell::lattice_shift`] turns it into a vector. A
/// box with a negative edge is held with that edge positive. A cell whose
/// volume is at least 8 times the product of its face widths is searched in
/// the short vectors of the same lattice, so that its slant costs no time
/// or memory.
///
/// `cell_hint` of `None`, or a value that is not finite and strictly
/// positive, selects `cutoff / k` with `k` in `1..=6` from the
/// occupancy rule (the rounded fourth root of the estimated atoms per
/// cutoff-sized cell after that estimate is divided by 16). A cell with
/// an axis shorter than the cutoff takes the `k`, in half steps, of the
/// least estimated work. An axis shorter than the edge is one bin. The
/// edge is at most the cutoff or the shortest box width, whichever is
/// longer, and at most the shortest width when 16 of them do not reach
/// the cutoff.
///
/// Returns [`Error::BadCutoff`] when `cutoff` is not finite and
/// strictly positive, [`Error::Empty`] when `xyz` is empty,
/// [`Error::MaskLen`] when `mask` has the wrong length,
/// [`Error::Overflow`] when `n` exceeds `u32::MAX` or a shift along the
/// vectors of a very slanted cell does not fit in `i32`,
/// [`Error::TooManyImages`] when the image count exceeds 2^24 or the
/// partner stencil's reach box exceeds 2^31 slots,
/// [`Error::OutOfMemory`] when a buffer for the rows does not fit,
/// [`Error::TooManyCells`] on the same bin cap as
/// [`knearest`](crate::knearest), and [`Error::Degenerate`] when a face
/// width is zero or non-finite.
/// A positive finite width is not rejected by its ratio to the longest
/// edge. The image count and the bin cap run before any row buffer is
/// reserved. These inputs return `Err`.
///
/// ```
/// use linkcell::{pairs_within, Cell};
///
/// # fn main() -> Result<(), linkcell::Error> {
/// let sim = Cell::ortho(10.0, 10.0, 10.0)?;
/// let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
/// let rows = pairs_within(&xyz, &sim, 1.0, None, None, true)?;
/// assert_eq!(rows.len(), 1);
/// assert_eq!((rows[0].i, rows[0].j), (0, 1));
/// assert_ne!(rows[0].shift, [0, 0, 0]);
/// assert!((rows[0].dist2 - 0.64).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn pairs_within(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
) -> Result<Vec<Pair>, Error> {
    let mut out = Vec::new();
    pairs_within_into(xyz, simbox, cutoff, mask, cell_hint, half, &mut out)?;
    Ok(out)
}

/// How many rows [`pairs_within`] would write, without writing them.
///
/// The tile still plans the bins and tests every candidate. It does not
/// store a `Pair` row, so the time is the search rather than the row
/// stream, and its memory does not grow with the count. The count matches
/// `pairs_within(...).len()` for the same arguments.
pub fn pairs_within_count(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
) -> Result<usize, Error> {
    let plan = plan_with(
        xyz,
        simbox,
        cutoff,
        mask,
        cell_hint,
        half,
        Some(simbox.h()),
        true,
    )?;
    #[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
    if let Some(words) = plan.fused().filter(|_| knobs::fused()) {
        return Ok(plan.count_rows(&words));
    }
    Ok(plan.count(&Count::all(Tally::none())).rows())
}

/// Write [`pairs_within`] into `out`, keeping its allocation.
///
/// The rows go into the memory `out` has when it is large enough, so a
/// rank that calls this again reuses the pages of the first call. A new
/// `Vec` above 32 MiB is mapped and returned to the system on every call,
/// which adds about half the time of the search.
pub fn pairs_within_into(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
    out: &mut Vec<Pair>,
) -> Result<(), Error> {
    let n_act = prepare_pairs(xyz, simbox, cutoff, mask, cell_hint)?;
    if n_act == 0 {
        out.clear();
        return Ok(());
    }
    let work = search_work(n_act, simbox, cutoff);
    let rows_guess = rows_to_hold(n_act, xyz.len(), simbox, cutoff, half);
    // Image and bin caps have already run. A guess that does not fit is
    // OutOfMemory and does not search.
    if !reservation_fits::<Pair>(rows_guess) {
        return Err(Error::OutOfMemory);
    }
    if walk_threads(work) == 1 {
        let plan = plan(xyz, simbox, cutoff, mask, cell_hint, half)?;
        #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
        if let Some(words) = plan.fused().filter(|_| knobs::fused()) {
            return plan.fused_pairs(&words, out);
        }
        return plan.search().fill_pairs(out);
    }
    // The buffer is reserved here, on the caller's thread, from the
    // ideal-gas estimate; search and write then run in one pool entry.
    room_for(out, pairs_to_hold(rows_guess))?;
    let room = out.capacity();
    let base = RowPtr(out.as_mut_ptr() as *mut std::mem::MaybeUninit<Pair>);
    let (rows, rest) = in_pool(work, || -> Result<(usize, Option<Found>), Error> {
        let plan = plan(xyz, simbox, cutoff, mask, cell_hint, half)?;
        // A full list on AVX-512 with each thread's rows past L2: each
        // thread counts its bins' rows, then writes them from the tile
        // kernel at their offset, so no hit is buffered. A short estimate
        // falls back to buffered hits.
        #[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
        if let Some(words) = plan.fused_split().filter(|_| knobs::fused()) {
            let ranges = cell_ranges(&plan.grid.offsets, plan.threads);
            // The count costs a second search; it pays once each thread's
            // rows outgrow L2 and their stores can run behind the tile.
            let per = rows_guess / ranges.len().max(1);
            if ranges.len() > 1
                && ranges.len() <= crate::pool_width()
                && ahead(per, std::mem::size_of::<Pair>())
            {
                let off = plan.fused_offsets(&words, &ranges);
                let rows = off[ranges.len()];
                if rows <= room {
                    // Safety: `out` has room for `room >= rows` rows.
                    unsafe { plan.fused_fill(&words, base, &ranges, &off) };
                    return Ok((rows, None));
                }
            }
        }
        let found = plan.search();
        let rows = found.rows();
        if rows > room {
            return Ok((rows, Some(found)));
        }
        // Safety: `out` has room for `room >= rows` rows.
        unsafe { found.write_pairs(base.ptr()) };
        Ok((rows, None))
    })??;
    if let Some(found) = rest {
        return found.fill_pairs(out);
    }
    // Safety: every row below `rows` is written.
    unsafe { out.set_len(rows) };
    Ok(())
}

/// Ask Linux to back the 2 MB-aligned interior of a large buffer this
/// library allocated with transparent huge pages, so the row stores take
/// one page walk per 2 MB rather than per 4 KB. It is advice: the system's
/// policy decides, and nothing outside the buffer is touched.
fn advise_huge<T>(buf: &mut Vec<T>) {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        const HUGE: usize = 1 << 21;
        const MADV_HUGEPAGE: std::ffi::c_int = 14;
        extern "C" {
            fn madvise(
                addr: *mut std::ffi::c_void,
                len: usize,
                advice: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }
        let bytes = buf.capacity().saturating_mul(std::mem::size_of::<T>());
        if bytes < 2 * HUGE {
            return;
        }
        let start = buf.as_mut_ptr() as usize;
        let lo = (start + HUGE - 1) & !(HUGE - 1);
        let hi = (start + bytes) & !(HUGE - 1);
        if hi > lo {
            // Safety: `lo..hi` lies inside the buffer's allocation, and the
            // advice changes neither its contents nor its mapping.
            unsafe { madvise(lo as *mut std::ffi::c_void, hi - lo, MADV_HUGEPAGE) };
        }
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    let _ = buf;
}

/// Rows to reserve for `hits` expected pairs: a quarter more than the
/// ideal gas, two rows per pair on a full list.
fn row_guess(hits: usize, half: bool) -> usize {
    let rows = if half { hits } else { hits.saturating_mul(2) };
    rows.saturating_add(rows / 4).saturating_add(64)
}

/// Rows to reserve for a list of `n_act` active points out of `n`. The
/// points a rank keeps lie together, so each meets the density of all `n`.
fn rows_to_hold(n_act: usize, n: usize, simbox: &Cell, cutoff: f64, half: bool) -> usize {
    let share = n_act as f64 / n as f64;
    row_guess(
        (hit_estimate(n, simbox, cutoff) as f64 * share) as usize,
        half,
    )
}

/// The largest block glibc takes from its heap. A larger one is a mapping
/// that ends when it is freed, so that the next list starts on new pages.
/// The limit is 32 MiB on 64-bit systems (`M_MMAP_THRESHOLD` in `mallopt(3)`)
/// and holds for the block and its header in whole pages; glibc 2.39 takes
/// only what stays below it. A page of 64 KiB, the largest of these systems,
/// and 32 bytes for the header satisfy every version and page size. Other
/// allocators have rules of their own.
const HEAP_BLOCK: Option<usize> = if cfg!(all(
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
)) {
    Some((32 << 20) - (64 << 10) - 32)
} else {
    None
};

/// Rows to reserve in a `Pair` buffer for a guess of `rows`, a quarter more
/// than the estimate. Where the estimate and a twentieth fit
/// [`HEAP_BLOCK`], the buffer is no longer than that. A list that turns out
/// longer moves to a larger one.
fn pairs_to_hold(rows: usize) -> usize {
    let estimate = rows / 5 * 4;
    HEAP_BLOCK
        .map(|block| block / std::mem::size_of::<Pair>())
        .filter(|&most| estimate + estimate / 20 <= most)
        .map_or(rows, |most| rows.min(most))
}

/// Rows to reserve in a new shift column for a list of `rows`.
///
/// glibc returns the free end of its heap to the system when it is longer
/// than twice the largest block freed so far, and keeps 128 KiB of it
/// (`M_TRIM_THRESHOLD` and `M_TOP_PAD` in `mallopt(3)`). A row takes 28 bytes
/// in the four columns and 12 in the longest, so every freed list went back
/// and the next one started on new pages. With a shift column as long as the
/// other three together, those 128 KiB, and 64 KiB for small blocks behind
/// the list, it stays. Nothing is written past `rows`, so the length costs
/// addresses and no memory.
fn shifts_to_hold(rows: usize) -> usize {
    const TOP_PAD: usize = 128 << 10;
    const SHIFT: usize = std::mem::size_of::<[i32; 3]>();
    let list = rows.saturating_mul(COLUMN_BYTES);
    let bytes = (list - rows.saturating_mul(SHIFT)).saturating_add(TOP_PAD + (64 << 10));
    let fits = HEAP_BLOCK.is_some_and(|block| bytes <= block);
    if fits && list > TOP_PAD {
        bytes / SHIFT
    } else {
        rows
    }
}

/// `true` when `count` elements of `T` fit in `isize::MAX` bytes.
fn reservation_fits<T>(count: usize) -> bool {
    count
        .checked_mul(std::mem::size_of::<T>())
        .is_some_and(|bytes| bytes <= isize::MAX as usize)
}

/// The four column vectors of one row guess fit in `isize::MAX` bytes.
fn columns_fit(rows: usize) -> bool {
    reservation_fits::<i32>(rows)
        && reservation_fits::<[i32; 3]>(rows)
        && reservation_fits::<f64>(rows)
}

/// Reserve `additional` slots, or [`Error::OutOfMemory`] when the
/// size does not fit the address space or the allocator refuses the block.
pub(crate) fn try_hold<T>(buf: &mut Vec<T>, additional: usize) -> Result<(), Error> {
    buf.try_reserve(additional).map_err(|_| Error::OutOfMemory)
}

/// Clear `buf` and make room for `rows` rows. An allocation that has the
/// room stays as it is.
pub(crate) fn room_for<T>(buf: &mut Vec<T>, rows: usize) -> Result<(), Error> {
    buf.clear();
    if buf.capacity() < rows {
        try_hold(buf, rows)?;
        advise_huge(buf);
    }
    Ok(())
}

/// The same rows as [`pairs_within`], as four columns.
///
/// `i`, `j`, and `shift` are the vesin / tonari `ijS` layout and
/// `dist2` is the squared distance. Row `t` of each column is one
/// atom-image. The vectors are cleared, then filled once; their
/// capacity is kept for the next call. An index above `i32::MAX` is
/// [`Error::Overflow`].
pub fn pairs_within_columns(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
    out: &mut PairColumns,
) -> Result<(), Error> {
    if xyz.len() > i32::MAX as usize {
        return Err(Error::Overflow);
    }
    let n_act = prepare_pairs(xyz, simbox, cutoff, mask, cell_hint)?;
    if n_act == 0 {
        out.i.clear();
        out.j.clear();
        out.shift.clear();
        out.dist2.clear();
        return Ok(());
    }
    let est = hit_estimate(xyz.len(), simbox, cutoff);
    let work = work_of(xyz.len(), est);
    let rows_guess = row_guess(est, half);
    if !columns_fit(rows_guess) {
        return Err(Error::OutOfMemory);
    }
    if walk_threads(work) == 1 {
        let plan = plan(xyz, simbox, cutoff, mask, cell_hint, half)?;
        #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
        if plan.fused().is_some() && knobs::fused() {
            return plan.fused_columns(out);
        }
        plan.search().fill_columns(out)?;
        return Ok(());
    }
    // Columns are reserved on the caller's thread; search and write run
    // in one pool entry.
    out.room_for(rows_guess)?;
    let ptrs = ColumnPtrs {
        i: RowPtr(out.i.as_mut_ptr() as *mut std::mem::MaybeUninit<i32>),
        j: RowPtr(out.j.as_mut_ptr() as *mut std::mem::MaybeUninit<i32>),
        shift: RowPtr(out.shift.as_mut_ptr() as *mut std::mem::MaybeUninit<i32>),
        d2: RowPtr(out.dist2.as_mut_ptr() as *mut std::mem::MaybeUninit<f64>),
    };
    let (rows, rest) = in_pool(work, || -> Result<(usize, Option<Found>), Error> {
        let plan = plan(xyz, simbox, cutoff, mask, cell_hint, half)?;
        // Half lists buffer every hit and then copy it into the columns.
        // Past L2 that copy is the slow part: count the rows of each bin
        // range and write them from the tile kernel at their own offset.
        #[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
        if let Some(words) = plan.fused_split_columns().filter(|_| knobs::fused()) {
            let ranges = cell_ranges(&plan.grid.offsets, plan.threads);
            let per = rows_guess / ranges.len().max(1);
            // A second walk pays when each atom has many neighbours and the
            // buffered copy is the large traffic. A sparse list is faster
            // written once.
            let dense = est / xyz.len().max(1) >= 64;
            if dense
                && ranges.len() > 1
                && ranges.len() <= crate::pool_width()
                && ahead(per, COLUMN_BYTES)
            {
                let off = plan.fused_offsets(&words, &ranges);
                let rows = off[ranges.len()];
                if rows <= rows_guess {
                    // Safety: every column holds `rows_guess >= rows` rows.
                    unsafe { plan.fused_fill_columns(&words, ptrs, &ranges, &off) };
                    return Ok((rows, None));
                }
            }
        }
        let found = plan.search();
        let rows = found.rows();
        if rows > rows_guess {
            return Ok((rows, Some(found)));
        }
        // Safety: every column holds `rows_guess >= rows` rows.
        unsafe { found.write_columns(ptrs.i.ptr(), ptrs.j.ptr(), ptrs.shift.ptr(), ptrs.d2.ptr()) };
        Ok((rows, None))
    })??;
    match rest {
        Some(found) => found.fill_columns(out)?,
        // Safety: every row below `rows` is written in every column.
        None => unsafe {
            out.i.set_len(rows);
            out.j.set_len(rows);
            out.shift.set_len(rows);
            out.dist2.set_len(rows);
        },
    }
    Ok(())
}

/// Run `work` on a pool thread when the call will use several threads.
///
/// A caller outside the pool would otherwise run the serial steps while
/// every worker spins, one thread more than the pool has cores. Inside
/// the pool the caller sleeps on the join instead. Output buffers are
/// still allocated on the caller's thread: glibc keeps a heap per thread,
/// and a freed block goes back to the one it came from, where the next
/// call of the same thread finds it.
///
/// The pool is the one the C ABI was asked for (`crate::asked_width`), or
/// rayon's own. An in-place scope waits on its own latch. A host thread can
/// therefore call from a destructor after its Rayon thread-local latch is
/// gone.
///
/// [`Error::NoThreads`], and no `work`, when the call needs rayon's pool and
/// its threads cannot start.
pub(crate) fn in_pool<R: Send>(amount: usize, work: impl FnOnce() -> R + Send) -> Result<R, Error> {
    #[cfg(feature = "parallel")]
    if long_enough(amount) && rayon::current_thread_index().is_none() {
        #[cfg(feature = "capi")]
        if crate::asked_width() > 1 {
            return Ok(crate::capi::on_pool(crate::asked_width(), work));
        }
        crate::pool::check()?;
        if crate::pool_width() > 1 {
            let mut result = None;
            rayon::in_place_scope(|scope| {
                scope.spawn(|_| result = Some(work()));
            });
            let Some(value) = result else {
                unreachable!("scoped row search returned");
            };
            return Ok(value);
        }
    }
    let _ = amount;
    Ok(work())
}

/// Images each way along the shortest axis up to which that axis leaves
/// the bins of the others alone. A flatter cell keeps bins as short as its
/// shortest width, whose count and stencil run into their caps before a
/// row is reserved: its rows alone could take all memory.
const THIN_IMAGES: f64 = 16.0;

/// Target bin edge of a cutoff search in `simbox`: the caller's hint, or
/// [`default_edge`].
///
/// An axis shorter than the edge is one bin and leaves the edge of the
/// others alone. A hint past both the cutoff and the shortest width would
/// only put more candidates in every bin, so it is held to the longer.
pub(crate) fn search_edge(simbox: &Cell, cell_hint: Option<f64>, n: usize, cutoff: f64) -> f64 {
    let shortest = simbox.widths().into_iter().fold(f64::INFINITY, f64::min);
    let flat = shortest * THIN_IMAGES < cutoff;
    let longest = if flat { shortest } else { shortest.max(cutoff) };
    let edge = cell_hint
        .filter(|edge| edge.is_finite() && *edge > 0.0)
        .unwrap_or_else(|| {
            if shortest < cutoff && !flat {
                cutoff / thin_split(simbox, n, cutoff)
            } else {
                default_edge(simbox, n, cutoff)
            }
        });
    edge.min(longest)
}

/// Bin edge when the caller did not pass one.
///
/// One cell per cutoff sweeps a cube `6.4` times the cutoff ball. Splitting
/// the cutoff into `k` cells, with `k` chosen the way vesin does,
///
/// `k = round((atoms_per_cell / (2 * 8))^(1/4))` clamped to `1..=6`,
///
/// cuts that volume when a cell would otherwise hold many atoms. `8` is
/// the cell-visit cost in units of one candidate check.
/// [`thin_split`] is the rule for a cell with an axis shorter than the
/// cutoff.
fn default_edge(simbox: &Cell, n: usize, cutoff: f64) -> f64 {
    let mut per = n as f64;
    for width in simbox.widths() {
        let cells = (width / cutoff).floor().clamp(1.0, 1.0e7);
        per /= cells;
    }
    let k = (per / (2.0 * VISIT_COST)).sqrt().sqrt();
    let k = if k.is_finite() {
        k.round().clamp(1.0, 6.0)
    } else {
        1.0
    };
    let edge = cutoff / k;
    if edge.is_finite() && edge > 0.0 {
        edge
    } else {
        cutoff
    }
}

/// The cell-visit cost in units of one candidate check.
const VISIT_COST: f64 = 8.0;

/// `k` in `cutoff / k`, the bin edge of a cell with an axis shorter than
/// the cutoff, in half steps.
///
/// The rule for wide cells splits every axis alike. A short axis is one
/// bin whatever `k` is, and each of its images is another visit, so here
/// the cost of each `k` is counted: the bins an atom's bin reaches, times
/// the candidates of one, a visit's overhead, and a visit's fixed cost
/// shared by the atoms of the source bin. A visit of less than `TILE`
/// candidates costs a whole vector. Of the bins reached, a slanted cell
/// leaves out fewer by their distance, which its larger overhead stands for.
fn thin_split(simbox: &Cell, n: usize, cutoff: f64) -> f64 {
    const TILE: f64 = 8.0;
    let overhead = if simbox.is_ortho() { 4.0 } else { 6.0 };
    let widths = simbox.widths();
    let (mut best, mut least) = (1.0, f64::INFINITY);
    for halves in 2..=12u8 {
        let k = 0.5 * f64::from(halves);
        let (mut per, mut reached) = (n as f64, 1.0);
        for width in widths {
            let bins = (width * k / cutoff).floor().max(1.0);
            per /= bins;
            reached *= 2.0 * (cutoff * bins / width).ceil() + 1.0;
        }
        let cost = reached * (per.max(TILE) + overhead + VISIT_COST / per);
        if cost < least {
            (best, least) = (k, cost);
        }
        // Smaller bins only add visits from here on.
        if per <= TILE {
            break;
        }
    }
    best
}

/// What one atom costs a search beside its pairs, in pairs.
const ATOM_WORK: usize = 12;

/// The length of a search of `n` points that finds `hits` unordered pairs,
/// in pairs.
pub(crate) fn work_of(n: usize, hits: usize) -> usize {
    hits.saturating_add(n.saturating_mul(ATOM_WORK))
}

/// [`work_of`] a search of `n` points within `cutoff`.
pub(crate) fn search_work(n: usize, simbox: &Cell, cutoff: f64) -> usize {
    work_of(n, hit_estimate(n, simbox, cutoff))
}

/// Ideal-gas count of unordered pairs within `cutoff` for `n` points.
pub(crate) fn hit_estimate(n: usize, simbox: &Cell, cutoff: f64) -> usize {
    // The product of the widths is the volume only of a cell near a box.
    // The search itself reports a cell it cannot shorten.
    let basis = Basis::of_slanted(simbox, cutoff).unwrap_or(None);
    let w = basis.as_ref().map_or(simbox, |b| &b.cell).widths();
    let volume = (w[0] * w[1] * w[2]).max(1.0e-30);
    let shell = 4.1887902047863905 * cutoff * cutoff * cutoff;
    let pairs = 0.5 * (n as f64) * (n as f64) * shell / volume;
    if pairs.is_finite() {
        pairs.min(usize::MAX as f64 / 2.0) as usize
    } else {
        0
    }
}

/// Cutoff rows as columns: `i[t]`, `j[t]`, `shift[t]`, `dist2[t]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairColumns {
    /// Source index.
    pub i: Vec<i32>,
    /// Target index.
    pub j: Vec<i32>,
    /// Integer cell shift applied to the target (`S`).
    pub shift: Vec<[i32; 3]>,
    /// Squared distance after the shift.
    pub dist2: Vec<f64>,
}

impl PairColumns {
    /// Number of rows.
    pub fn len(&self) -> usize {
        self.i.len()
    }

    /// `true` when there are no rows.
    pub fn is_empty(&self) -> bool {
        self.i.is_empty()
    }

    /// Unique unordered atom pairs `(i, j)` with `i < j`.
    ///
    /// Periodic self-images (`i == j`) are omitted.
    pub fn sparsity(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::with_capacity(self.i.len());
        for (&i, &j) in self.i.iter().zip(self.j.iter()) {
            if i != j && i >= 0 && j >= 0 {
                let a = i as usize;
                let b = j as usize;
                pairs.push(if a < b { (a, b) } else { (b, a) });
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }

    /// Sort the stored rows in place by `(i, j, shift)`.
    ///
    /// Columns of unequal length return [`Error::BufferSize`] and leave the
    /// rows unchanged.
    pub fn sort_rows(&mut self) -> Result<(), Error> {
        let n = self.i.len();
        if self.j.len() != n || self.shift.len() != n || self.dist2.len() != n {
            return Err(Error::BufferSize);
        }
        if (1..n).all(|q| {
            (self.i[q - 1], self.j[q - 1], self.shift[q - 1])
                <= (self.i[q], self.j[q], self.shift[q])
        }) {
            return Ok(());
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&t| (self.i[t], self.j[t], self.shift[t]));
        let old_i = self.i.clone();
        let old_j = self.j.clone();
        let old_shift = self.shift.clone();
        let old_dist2 = self.dist2.clone();
        for (dst, &src) in order.iter().enumerate() {
            self.i[dst] = old_i[src];
            self.j[dst] = old_j[src];
            self.shift[dst] = old_shift[src];
            self.dist2[dst] = old_dist2[src];
        }
        Ok(())
    }

    /// [`room_for`] for every column. A new shift column is longer than the
    /// others, by [`shifts_to_hold`].
    fn room_for(&mut self, rows: usize) -> Result<(), Error> {
        room_for(&mut self.i, rows)?;
        room_for(&mut self.j, rows)?;
        let shifts = if self.shift.capacity() < rows {
            shifts_to_hold(rows)
        } else {
            rows
        };
        room_for(&mut self.shift, shifts)?;
        room_for(&mut self.dist2, rows)
    }
}

/// Integer images removed when positions are wrapped into the search cell.
/// Only relative images matter, so a common translation needs no storage.
#[derive(Clone, Default)]
struct ImageOffsets {
    /// `None` when no atom has one and the search is in the caller's
    /// vectors.
    images: Option<std::sync::Arc<Vec<[i64; 3]>>>,
    /// The search is in these vectors. `images` is in the caller's.
    basis: Option<Box<Basis>>,
}

impl ImageOffsets {
    /// `cell` is the one searched, that of `basis` when there is one.
    fn new(
        xyz: &[[f64; 3]],
        cell: &Cell,
        basis: Option<&Basis>,
        active: Option<&[usize]>,
        repeats: [i32; 3],
    ) -> Result<Self, Error> {
        let repeats = match basis {
            None => repeats.map(i64::from),
            Some(basis) => basis.given_repeats(repeats),
        };
        let inverse = cell.hinv();
        let mut reference = None;
        let mut images = Vec::new();
        let mut low = [0i64; 3];
        let mut high = [0i64; 3];
        let count = active.map_or(xyz.len(), |indices| indices.len());
        for at in 0..count {
            let i = active.map_or(at, |indices| indices[at]);
            let wrapped = cell.cartesian(cell.fractional(xyz[i]));
            let delta = [
                xyz[i][0] - wrapped[0],
                xyz[i][1] - wrapped[1],
                xyz[i][2] - wrapped[2],
            ];
            let image: [f64; 3] = std::array::from_fn(|a| {
                (inverse[0][a] * delta[0] + inverse[1][a] * delta[1] + inverse[2][a] * delta[2])
                    .round()
            });
            let base = reference.get_or_insert(image);
            let mut relative = [0i64; 3];
            for a in 0..3 {
                let value = image[a] - base[a];
                if !value.is_finite() || value.abs() > i32::MAX as f64 {
                    return Err(Error::Overflow);
                }
                relative[a] = value as i64;
            }
            if let Some(basis) = basis {
                relative = basis.given(relative);
            }
            for a in 0..3 {
                low[a] = low[a].min(relative[a]);
                high[a] = high[a].max(relative[a]);
                let span = high[a].saturating_sub(low[a]).saturating_add(repeats[a]);
                if span > i64::from(i32::MAX) {
                    return Err(Error::Overflow);
                }
            }
            if images.is_empty() && (basis.is_some() || relative != [0; 3]) {
                images.resize(xyz.len(), [0; 3]);
            }
            if !images.is_empty() {
                images[i] = relative;
            }
        }
        Ok(Self {
            images: (!images.is_empty()).then(|| std::sync::Arc::new(images)),
            basis: basis.cloned().map(Box::new),
        })
    }

    /// The shifts of the stencil are the reported ones.
    fn is_empty(&self) -> bool {
        self.images.is_none()
    }

    fn shift(&self, i: usize, j: usize, wrapped: [i32; 3]) -> [i32; 3] {
        let Some(images) = &self.images else {
            return wrapped;
        };
        let wrapped = wrapped.map(i64::from);
        let given = match &self.basis {
            None => wrapped,
            Some(basis) => basis.given(wrapped),
        };
        // The image span plus the stencil radius fits i32 in new().
        std::array::from_fn(|a| (given[a] + images[i][a] - images[j][a]) as i32)
    }
}

/// The grid, stencil, and bounds of one cutoff search.
pub(crate) struct Plan {
    images: ImageOffsets,
    grid: Grid,
    partners: std::sync::Arc<PartnerList>,
    cut2: f64,
    margin: f64,
    /// [`Path`] chosen once on the calling thread.
    path: Path,
    half: bool,
    threads: usize,
}

impl Plan {
    fn walk(&self) -> Walk<'_> {
        Walk {
            grid: &self.grid,
            cut2: self.cut2,
            margin: self.margin,
            partners: &self.partners,
            path: self.path,
            count: None,
        }
    }

    /// Every hit, by cell range.
    pub(crate) fn search(&self) -> Found {
        Found {
            images: self.images.clone(),
            chunks: self.walk().collect(self.threads),
            counted: None,
            half: self.half,
            path: self.path,
        }
    }

    /// [`Plan::search`] for a caller that wants the number of rows first: the
    /// hits, or only their number once `count` may not keep them.
    pub(crate) fn count(&self, count: &Count) -> Found {
        let walk = Walk {
            count: Some(count),
            ..self.walk()
        };
        let mut chunks = walk.collect(self.threads);
        let hits = chunks.iter().map(|c| c.counted + c.js.len()).sum();
        let counted = count.tally.past(hits).then(|| {
            chunks.iter_mut().map(|c| {
                c.count_off(count);
                c.counted
            })
        });
        let counted = counted.map(Iterator::sum);
        Found {
            images: self.images.clone(),
            chunks,
            counted,
            half: self.half,
            path: self.path,
        }
    }

    /// One thread and AVX-512: the rows, full or half, can be written
    /// from the tile kernel in one pass.
    #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
    fn fused(&self) -> Option<RowWords> {
        if self.threads == 1
            && self.path == Path::Avx512
            && self.images.is_empty()
            && self.partners.far.is_none()
        {
            RowWords::of_pair()
        } else {
            None
        }
    }
}

/// [`Plan::search`] after [`plan`], for the rows [`pairs_within`] accepts,
/// with shifts counted along `given`, the vectors `simbox` was built from.
#[cfg_attr(not(feature = "capi"), allow(dead_code))]
pub(crate) fn search(
    xyz: &[[f64; 3]],
    given: [[f64; 3]; 3],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
) -> Result<Found, Error> {
    let n_act = prepare_pairs(xyz, simbox, cutoff, mask, cell_hint)?;
    let rows_guess = row_guess(hit_estimate(xyz.len(), simbox, cutoff), half);
    if n_act > 0 && !reservation_fits::<Pair>(rows_guess) {
        return Err(Error::OutOfMemory);
    }
    Ok(plan_with(
        xyz,
        simbox,
        cutoff,
        mask,
        cell_hint,
        half,
        Some(given),
        false,
    )?
    .search())
}

/// [`search`] for a caller that has no buffer for the rows yet: see
/// [`Plan::count`].
#[cfg_attr(not(feature = "capi"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn count(
    xyz: &[[f64; 3]],
    given: [[f64; 3]; 3],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
    count: &Count,
) -> Result<Found, Error> {
    let n_act = prepare_pairs(xyz, simbox, cutoff, mask, cell_hint)?;
    let rows_guess = row_guess(hit_estimate(xyz.len(), simbox, cutoff), half);
    // No memory stops this search, so one whose rows no address space holds
    // would count for hours what the fill then refuses.
    if n_act > 0 && !reservation_fits::<Pair>(rows_guess) {
        return Err(Error::OutOfMemory);
    }
    Ok(plan_with(
        xyz,
        simbox,
        cutoff,
        mask,
        cell_hint,
        half,
        Some(given),
        true,
    )?
    .count(count))
}

pub(crate) fn plan(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
) -> Result<Plan, Error> {
    let given = simbox.h();
    plan_with(
        xyz,
        simbox,
        cutoff,
        mask,
        cell_hint,
        half,
        Some(given),
        false,
    )
}

/// [`plan`] for a caller that never reads a shift. The per-atom images
/// are one serial pass over every atom, and only shifts read them.
#[cfg(test)]
pub(crate) fn plan_unshifted(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
) -> Result<Plan, Error> {
    plan_with(xyz, simbox, cutoff, mask, cell_hint, half, None, false)
}

/// `given` holds the vectors the shifts are counted along, or `None` when
/// no shift is read. `count` when the caller may only want the number of
/// rows, and [`partners_for`] need not store a long list.
#[allow(clippy::too_many_arguments)]
fn plan_with(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    half: bool,
    given: Option<[[f64; 3]; 3]>,
    count: bool,
) -> Result<Plan, Error> {
    let basis = match given {
        Some(given) => Basis::of(given, simbox, [true; 3], cutoff)?,
        None => Basis::of_slanted(simbox, cutoff)?,
    };
    let simbox = basis.as_ref().map_or(simbox, |b| &b.cell);
    let Some(binned) = bin_atoms(xyz, simbox, cutoff, mask, cell_hint, false)? else {
        return Ok(Plan {
            images: ImageOffsets::default(),
            grid: Grid::empty(),
            partners: std::sync::Arc::new(PartnerList {
                key: ([0; 12], [1, 1, 1], [0; 3], 0),
                off: vec![0],
                items: Vec::new(),
                s_max: 0.0,
                d_max: 0.0,
                far: None,
            }),
            cut2: cutoff * cutoff,
            margin: 0.0,
            path: Path::Scalar,
            half,
            threads: 1,
        });
    };
    let Binned {
        grid,
        reach,
        repeats,
        active,
        cut2,
        path,
        threads,
    } = binned;
    let partners = partners_for(&grid, simbox, reach, cut2, count)?;
    let margin = expanded_margin(&grid, &partners, cutoff);
    Ok(Plan {
        images: if given.is_some() {
            ImageOffsets::new(xyz, simbox, basis.as_ref(), active.as_deref(), repeats)?
        } else {
            ImageOffsets::default()
        },
        grid,
        partners,
        cut2,
        margin,
        path,
        half,
        threads,
    })
}

/// The bins of one search, before any stencil.
pub(crate) struct Binned {
    grid: Grid,
    /// Bins each bin looks across, per axis.
    reach: [i32; 3],
    /// Images per axis each side of the box.
    repeats: [i32; 3],
    /// Atom numbers of the masked-in atoms, under a mask.
    active: Option<Vec<usize>>,
    cut2: f64,
    /// [`Path`] chosen once on the calling thread.
    path: Path,
    threads: usize,
}

/// Cutoff, length, mask, and a zero or non-finite periodic width, before
/// any row reservation.
fn preflight(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
) -> Result<(), Error> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Error::BadCutoff);
    }
    if xyz.is_empty() {
        return Err(Error::Empty);
    }
    if xyz.len() > u32::MAX as usize {
        return Err(Error::Overflow);
    }
    if let Some(m) = mask {
        if m.len() != xyz.len() {
            return Err(Error::MaskLen);
        }
    }
    if periodic_face_collapsed(simbox, [true, true, true]) {
        return Err(Error::Degenerate);
    }
    Ok(())
}

/// Active points. A mask has already been checked for length.
fn active_len(n: usize, mask: Option<&[bool]>) -> usize {
    match mask {
        Some(m) => m.iter().filter(|&&on| on).count(),
        None => n,
    }
}

/// Images per axis, the product of `2 * repeats + 1` capped at
/// [`MAX_IMAGES`]. Checked multiplication: a product that overflows is
/// [`Error::TooManyImages`], the same as a product past the cap.
fn image_repeats(simbox: &Cell, cutoff: f64) -> Result<[i32; 3], Error> {
    let w = simbox.widths();
    let mut image_count: i64 = 1;
    let mut repeats = [0i32; 3];
    for a in 0..3 {
        let r = (cutoff / w[a]).ceil();
        if !r.is_finite() || r > i32::MAX as f64 {
            return Err(Error::TooManyImages);
        }
        let repeats_a = r as i32;
        let factor = i64::from(repeats_a)
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or(Error::TooManyImages)?;
        if factor <= 0 || image_count > MAX_IMAGES / factor {
            return Err(Error::TooManyImages);
        }
        image_count = image_count
            .checked_mul(factor)
            .ok_or(Error::TooManyImages)?;
        repeats[a] = repeats_a;
    }
    Ok(repeats)
}

/// Image count, bin cap, and the reach those bins imply.
fn stencil_limits(
    simbox: &Cell,
    cutoff: f64,
    cell_hint: Option<f64>,
    n_act: usize,
) -> Result<([i32; 3], [i32; 3], i32), Error> {
    let repeats = image_repeats(simbox, cutoff)?;
    let edge = search_edge(simbox, cell_hint, n_act, cutoff);
    let dims = bins::grid_dims(simbox, edge)?;
    let w = simbox.widths();
    let cell_min = (w[0] / f64::from(dims[0]))
        .min(w[1] / f64::from(dims[1]))
        .min(w[2] / f64::from(dims[2]));
    let reach_cut = (cutoff / cell_min).ceil();
    if !reach_cut.is_finite() || reach_cut > i32::MAX as f64 {
        return Err(Error::TooManyImages);
    }
    let mut max_reach = reach_cut as i32;
    for a in 0..3 {
        let span = repeats[a]
            .checked_mul(dims[a])
            .ok_or(Error::TooManyImages)?;
        max_reach = max_reach.max(span);
    }
    Ok((repeats, dims, max_reach.max(1)))
}

/// Argument checks, then the image and bin caps. `Ok(0)` when no atom
/// is active: that search has no stencil and no row buffer.
///
/// Called before any capacity estimate is reserved. [`bin_atoms`] repeats
/// the same caps, so a cell that fails here never reaches a reservation
/// and a cell that passes is the cell the walk accepts.
pub(crate) fn prepare_pairs(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
) -> Result<usize, Error> {
    preflight(xyz, simbox, cutoff, mask)?;
    let n_act = active_len(xyz.len(), mask);
    if n_act == 0 {
        return Ok(0);
    }
    let basis = Basis::of_slanted(simbox, cutoff)?;
    let simbox = basis.as_ref().map_or(simbox, |b| &b.cell);
    let _ = stencil_limits(simbox, cutoff, cell_hint, n_act)?;
    Ok(n_act)
}

/// Check the arguments, then bin the active atoms. `None` when no atom
/// is active. `lean` builds the grid of [`Grid::build`] for a walk that
/// reads only the folded positions.
fn bin_atoms(
    xyz: &[[f64; 3]],
    simbox: &Cell,
    cutoff: f64,
    mask: Option<&[bool]>,
    cell_hint: Option<f64>,
    lean: bool,
) -> Result<Option<Binned>, Error> {
    preflight(xyz, simbox, cutoff, mask)?;
    let n = xyz.len();
    let active: Option<Vec<usize>> = mask.map(|m| (0..n).filter(|&i| m[i]).collect());
    let n_act = active.as_ref().map_or(n, |a| a.len());
    if n_act == 0 {
        return Ok(None);
    }

    let (repeats, dims, max_reach) = stencil_limits(simbox, cutoff, cell_hint, n_act)?;
    let w = simbox.widths();
    let cut2 = cutoff * cutoff;
    // One reach for every atom: the shorter gap at either edge of a bin.
    // The box is symmetric, so each unordered pair is visited from one
    // side and written out in both shift directions when `half` is off.
    let reach = uniform_reach(dims, w, cut2, max_reach);
    let work = search_work(n_act, simbox, cutoff);
    let large = n_act >= knobs::grid_atoms();
    // The walk of a lean grid enters the pool on its own account.
    #[cfg(feature = "parallel")]
    if long_enough(work) && (large || !lean) {
        crate::pool::check()?;
    }
    let threads = walk_threads(work);
    let grid_threads = if large { threads } else { 1 };
    // One path for the fold, the cull, the tile, and the writers.
    // Read on this thread, before the grid's rayon fan-out.
    let path = crate::simd::select();
    let grid = Grid::build(
        xyz,
        simbox,
        active.as_deref(),
        dims,
        grid_threads,
        path,
        lean,
    );
    Ok(Some(Binned {
        grid,
        reach,
        repeats,
        active,
        cut2,
        path,
        threads,
    }))
}

/// Whether a search of `amount` ([`work_of`]) pays for waking the pool.
pub(crate) fn long_enough(amount: usize) -> bool {
    #[cfg(feature = "parallel")]
    return amount >= knobs::split_work();
    #[cfg(not(feature = "parallel"))]
    {
        let _ = amount;
        false
    }
}

/// Threads for one search of `amount` ([`work_of`]): one without
/// `parallel`, or when the search is too short to pay for waking the pool.
pub(crate) fn walk_threads(amount: usize) -> usize {
    #[cfg(feature = "parallel")]
    {
        // A short search does not start the pool.
        if long_enough(amount) {
            return crate::pool_width().max(1);
        }
    }
    let _ = amount;
    1
}

struct Partner {
    /// Target bin.
    jc: usize,
    shift_s: [i32; 3],
    shift: [f64; 3],
    /// Source corner minus target corner minus `shift`: a source slot's
    /// relative position plus this is its image relative to the target
    /// corner.
    delta: [f64; 3],
}

/// The bins each bin looks into, with their shifts. It depends on the
/// box, the bin counts, the reach, and the cutoff, not on the atoms, so a
/// search of the same box reuses it; the walk skips an empty target bin.
struct PartnerList {
    key: PartnerKey,
    off: Vec<usize>,
    items: Vec<Partner>,
    /// Largest |component| of any shift and of any `delta`.
    s_max: f64,
    d_max: f64,
    /// The list is not stored: `off` and `items` are empty, and the walk
    /// forms the partners of each bin again.
    far: Option<Stencil>,
}

/// Reach box slots from which a count does not store its partners: beyond a
/// megabyte or so of them, when they also outnumber the atoms by far. A cell
/// much thinner than the cutoff has millions for a handful of atoms.
const FAR_SLOTS: usize = 1 << 15;
const FAR_SLOTS_PER_ATOM: usize = 1 << 10;

/// The box (edges and origin, as bits), the bin counts, the reach, and
/// the squared cutoff.
type PartnerKey = ([u64; 12], [i32; 3], [i32; 3], u64);

static PARTNERS: std::sync::Mutex<Option<std::sync::Arc<PartnerList>>> =
    std::sync::Mutex::new(None);

/// [`build_partners`], or the last list when its key matches. For a `count`,
/// a long list of few atoms is only measured, and not kept.
fn partners_for(
    grid: &Grid,
    simbox: &Cell,
    reach: [i32; 3],
    cut2: f64,
    count: bool,
) -> Result<std::sync::Arc<PartnerList>, Error> {
    let h = simbox.h();
    let o = simbox.origin();
    let mut boxbits = [0u64; 12];
    for a in 0..3 {
        for b in 0..3 {
            boxbits[3 * a + b] = h[a][b].to_bits();
        }
        boxbits[9 + a] = o[a].to_bits();
    }
    let key: PartnerKey = (boxbits, grid.n, reach, cut2.to_bits());
    if let Ok(slot) = PARTNERS.lock() {
        if let Some(list) = slot.as_ref() {
            if list.key == key {
                return Ok(std::sync::Arc::clone(list));
            }
        }
    }
    let stencil = Stencil::new(grid, simbox, reach, cut2);
    let slots = stencil.slots()?;
    let most = grid.atoms().saturating_mul(FAR_SLOTS_PER_ATOM);
    if count && slots > most.max(FAR_SLOTS) {
        return Ok(std::sync::Arc::new(measure_partners(grid, stencil, key)?));
    }
    let built = std::sync::Arc::new(build_partners(grid, &stencil, key)?);
    if let Ok(mut slot) = PARTNERS.lock() {
        *slot = Some(std::sync::Arc::clone(&built));
    }
    Ok(built)
}

/// Gap between bins `src` and `dst` of an axis. It does not shrink as
/// `dst` moves away from one `src`: products and differences round
/// monotonically. Where both move, a bin farther apart adds a whole bin
/// width, far more than the rounding of the two products.
fn bin_gap(src: i64, dst: i64, width: f64) -> f64 {
    let lo_s = src as f64 * width;
    let hi_s = (src + 1) as f64 * width;
    let lo_d = dst as f64 * width;
    let hi_d = (dst + 1) as f64 * width;
    if hi_s <= lo_d {
        lo_d - hi_s
    } else if hi_d <= lo_s {
        lo_s - hi_d
    } else {
        0.0
    }
}

fn bins_too_far(ortho: bool, src: [i32; 3], dst: [i32; 3], width: [f64; 3], cut2: f64) -> bool {
    let gap = std::array::from_fn(|a| bin_gap(i64::from(src[a]), i64::from(dst[a]), width[a]));
    gaps_too_far(ortho, gap, cut2)
}

/// No point of one bin is within the cutoff of a point of another that
/// lies `gap` away along each axis.
fn gaps_too_far(ortho: bool, gap: [f64; 3], cut2: f64) -> bool {
    let bound = if ortho {
        let d = (gap[0] * gap[0] + gap[1] * gap[1] + gap[2] * gap[2]).sqrt();
        let d = bins::certify(d);
        d * d
    } else {
        let d = bins::certify(gap[0].max(gap[1]).max(gap[2]));
        d * d
    };
    bound >= cut2
}

/// What decides the partners of a bin.
struct Stencil {
    simbox: Cell,
    n: [i32; 3],
    width: [f64; 3],
    reach: [i32; 3],
    ortho: bool,
    cut2: f64,
}

impl Stencil {
    fn new(grid: &Grid, simbox: &Cell, reach: [i32; 3], cut2: f64) -> Self {
        Self {
            simbox: *simbox,
            n: grid.n,
            width: std::array::from_fn(|a| grid.widths[a] / f64::from(grid.n[a])),
            reach,
            ortho: simbox.is_ortho(),
            cut2,
        }
    }

    fn bins(&self) -> Result<usize, Error> {
        let [nx, ny, nz] = self.n;
        (nx as usize)
            .checked_mul(ny as usize)
            .and_then(|v| v.checked_mul(nz as usize))
            .ok_or(Error::TooManyCells)
    }

    /// Slots of the full reach box over every bin, the most partners there
    /// can be. A box past the cap, or a list of it that does not fit in
    /// `isize::MAX` bytes, is an error.
    fn slots(&self) -> Result<usize, Error> {
        let mut slots = self.bins()?;
        for r in self.reach {
            let span = i64::from(r)
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or(Error::TooManyImages)?;
            let span = usize::try_from(span).map_err(|_| Error::TooManyImages)?;
            slots = slots.checked_mul(span).ok_or(Error::TooManyImages)?;
        }
        if slots > MAX_PARTNERS {
            return Err(Error::TooManyImages);
        }
        if !reservation_fits::<Partner>(slots) {
            return Err(Error::OutOfMemory);
        }
        Ok(slots)
    }

    /// `visit(partner)` for every bin that bin `cell` looks into, one side of
    /// each pair of bins.
    #[inline(always)]
    fn each(
        &self,
        grid: &Grid,
        cell: usize,
        mut visit: impl FnMut(Partner) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let [nx, ny, nz] = self.n;
        let [rx, ry, rz] = self.reach;
        let row = cell / nx as usize;
        let src = [
            (cell % nx as usize) as i32,
            (row % ny as usize) as i32,
            (row / ny as usize) as i32,
        ];
        for dz in -rz..=rz {
            for dy in -ry..=ry {
                for dx in -rx..=rx {
                    if !keep_dir(dx, dy, dz) {
                        continue;
                    }
                    let dst = [src[0] + dx, src[1] + dy, src[2] + dz];
                    if bins_too_far(self.ortho, src, dst, self.width, self.cut2) {
                        continue;
                    }
                    let jc = bins::wrap_cell(dst, grid.n);
                    let shift_s = [
                        dst[0].div_euclid(nx),
                        dst[1].div_euclid(ny),
                        dst[2].div_euclid(nz),
                    ];
                    let shift = self
                        .simbox
                        .lattice_shift(shift_s[0], shift_s[1], shift_s[2]);
                    let (a, b) = (grid.corners[cell], grid.corners[jc]);
                    let delta = [
                        a[0] - b[0] - shift[0],
                        a[1] - b[1] - shift[1],
                        a[2] - b[2] - shift[2],
                    ];
                    visit(Partner {
                        jc,
                        shift_s,
                        shift,
                        delta,
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// `s_max` and `d_max` raised to what `partner` has.
fn widen(s_max: &mut f64, d_max: &mut f64, partner: &Partner) {
    for k in 0..3 {
        *s_max = s_max.max(partner.shift[k].abs());
        *d_max = d_max.max(partner.delta[k].abs());
    }
}

/// The bounds of a [`PartnerList`] without its partners.
fn measure_partners(grid: &Grid, stencil: Stencil, key: PartnerKey) -> Result<PartnerList, Error> {
    let (mut s_max, mut d_max) = (0.0f64, 0.0f64);
    for cell in 0..stencil.bins()? {
        stencil.each(grid, cell, |partner| {
            widen(&mut s_max, &mut d_max, &partner);
            Ok(())
        })?;
    }
    Ok(PartnerList {
        key,
        off: Vec::new(),
        items: Vec::new(),
        s_max,
        d_max,
        far: Some(stencil),
    })
}

/// The list of `stencil`, whose [`Stencil::slots`] have passed.
fn build_partners(grid: &Grid, stencil: &Stencil, key: PartnerKey) -> Result<PartnerList, Error> {
    let ncell = stencil.bins()?;
    let mut off = Vec::new();
    try_hold(&mut off, ncell + 1)?;
    off.resize(ncell + 1, 0);
    let mut items = Vec::new();
    let (mut s_max, mut d_max) = (0.0f64, 0.0f64);
    for cell in 0..ncell {
        stencil.each(grid, cell, |partner| {
            widen(&mut s_max, &mut d_max, &partner);
            if items.len() == MAX_PARTNERS {
                return Err(Error::TooManyImages);
            }
            if items.len() == items.capacity() {
                let room = MAX_PARTNERS - items.len();
                let extra = items.capacity().max(64).min(room);
                try_hold(&mut items, extra)?;
            }
            items.push(partner);
            Ok(())
        })?;
        off[cell + 1] = items.len();
    }
    let list = PartnerList {
        key,
        off,
        items,
        s_max,
        d_max,
        far: None,
    };
    crate::open_cell::note_stencil_build();
    Ok(list)
}

#[derive(Default)]
struct Coords {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    /// Position relative to the corner of the slot's own bin.
    rx: Vec<f64>,
    ry: Vec<f64>,
    rz: Vec<f64>,
    /// `rx^2 + ry^2 + rz^2`.
    r2: Vec<f64>,
    /// Atom index of each slot.
    id: Vec<u32>,
}

impl Coords {
    /// Empty columns with room for `nslot` slots each; a `lean` grid
    /// leaves the relative columns empty.
    fn clear_for(&mut self, nslot: usize, lean: bool) {
        for v in [&mut self.rx, &mut self.ry, &mut self.rz, &mut self.r2] {
            v.clear();
            if !lean {
                v.reserve(nslot);
            }
        }
        for v in [&mut self.x, &mut self.y, &mut self.z] {
            v.clear();
            v.reserve(nslot);
        }
        self.id.clear();
        self.id.reserve(nslot);
    }

    /// # Safety
    /// Every column holds `nslot` written slots, but the relative ones
    /// of a `lean` grid.
    unsafe fn set_len(&mut self, nslot: usize, lean: bool) {
        if !lean {
            for v in [&mut self.rx, &mut self.ry, &mut self.rz, &mut self.r2] {
                v.set_len(nslot);
            }
        }
        for v in [&mut self.x, &mut self.y, &mut self.z] {
            v.set_len(nslot);
        }
        self.id.set_len(nslot);
    }
}

/// Buffers a grid lends back when it drops, so the next search of a
/// similar size neither allocates nor faults them in.
#[derive(Default)]
struct GridBufs {
    offsets: Vec<usize>,
    corners: Vec<[f64; 3]>,
    coords: Coords,
    fold: FoldCols,
    tally: Vec<u32>,
    order: Vec<u32>,
    boxes: Boxes,
}

/// Bounding boxes, in each bin's relative coordinates, of the slot runs
/// the tile kernel reads together: runs of eight from a bin's first slot
/// (targets) and runs of four (sources). A source run and a target run
/// whose boxes are a cutoff apart hold no pair, so the kernel skips them
/// (the cluster pairs of GROMACS, decided per search).
#[derive(Default)]
struct Boxes {
    /// Whether the boxes are built: only for bins of [`CULL_RUNS`] runs of
    /// eight on average. Without them every run start is zero.
    on: bool,
    /// First run of eight, and of four, of each bin; one more entry past
    /// the last bin.
    vstart: Vec<usize>,
    gstart: Vec<usize>,
    /// `lo x y z` then `hi x y z` per run of eight, with eight runs of
    /// padding so a kernel can read eight runs from any bin's first.
    v: [Vec<f64>; 6],
    /// The same per run of four.
    g: [Vec<f64>; 6],
}

impl Boxes {
    /// Run starts of every bin, and room for every box, when `on`.
    fn starts(&mut self, offsets: &[usize], on: bool) {
        self.on = on;
        self.vstart.clear();
        self.gstart.clear();
        if !on {
            self.vstart.resize(offsets.len(), 0);
            self.gstart.resize(offsets.len(), 0);
            return;
        }
        let (mut v, mut g) = (0usize, 0usize);
        for w in offsets.windows(2) {
            self.vstart.push(v);
            self.gstart.push(g);
            let n = w[1] - w[0];
            v += n.div_ceil(8);
            g += n.div_ceil(4);
        }
        self.vstart.push(v);
        self.gstart.push(g);
        // The columns are read and written only through raw pointers, so
        // they stay empty: `fill` writes every run, and the padding is
        // written here.
        for a in self.v.iter_mut() {
            a.clear();
            a.reserve(v + 8);
            // Safety: the capacity covers the padding.
            unsafe { std::ptr::write_bytes(a.as_mut_ptr().add(v), 0, 8) };
        }
        for a in self.g.iter_mut() {
            a.clear();
            a.reserve(g);
        }
    }

    fn ptrs(&mut self) -> BoxPtrs {
        let raw = |a: &mut Vec<f64>| RowPtr(a.as_mut_ptr() as *mut std::mem::MaybeUninit<f64>);
        let [v0, v1, v2, v3, v4, v5] = &mut self.v;
        let [g0, g1, g2, g3, g4, g5] = &mut self.g;
        BoxPtrs {
            v: [raw(v0), raw(v1), raw(v2), raw(v3), raw(v4), raw(v5)],
            g: [raw(g0), raw(g1), raw(g2), raw(g3), raw(g4), raw(g5)],
        }
    }
}

/// Raw [`Boxes`] columns for writes at disjoint bins from several threads.
#[derive(Clone, Copy)]
struct BoxPtrs {
    v: [RowPtr<f64>; 6],
    g: [RowPtr<f64>; 6],
}

impl BoxPtrs {
    /// Boxes of the runs of slots `lo..hi` (one bin), from run `v0` of
    /// eight and `g0` of four.
    ///
    /// # Safety
    /// This thread wrote the slots, the runs are in range, and no other
    /// thread writes them.
    unsafe fn fill(self, slots: SlotPtrs, lo: usize, hi: usize, v0: usize, g0: usize) {
        let (rx, ry, rz) = (slots.rx.ptr(), slots.ry.ptr(), slots.rz.ptr());
        // Runs of four, each run of eight the union of two of them.
        let mut last = ([0.0f64; 3], [0.0f64; 3]);
        for (m, a) in (lo..hi).step_by(4).enumerate() {
            let (mut l, mut h) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for s in a..(a + 4).min(hi) {
                let r = [*rx.add(s), *ry.add(s), *rz.add(s)];
                for ax in 0..3 {
                    l[ax] = l[ax].min(r[ax]);
                    h[ax] = h[ax].max(r[ax]);
                }
            }
            for ax in 0..3 {
                (*self.g[ax].at(g0 + m)).write(l[ax]);
                (*self.g[3 + ax].at(g0 + m)).write(h[ax]);
            }
            let odd = m % 2 == 1;
            if odd {
                for ax in 0..3 {
                    l[ax] = l[ax].min(last.0[ax]);
                    h[ax] = h[ax].max(last.1[ax]);
                }
            }
            if odd || a + 4 >= hi {
                for ax in 0..3 {
                    (*self.v[ax].at(v0 + m / 2)).write(l[ax]);
                    (*self.v[3 + ax].at(v0 + m / 2)).write(h[ax]);
                }
            }
            last = (l, h);
        }
    }
}

static GRID_POOL: Spare<GridBufs> = Spare::new();

fn give_grid_bufs(bufs: GridBufs) {
    const MAX_KEEP: usize = 1 << 20;
    if bufs.coords.x.capacity() <= MAX_KEEP && bufs.offsets.capacity() <= MAX_KEEP {
        GRID_POOL.give(bufs);
    }
}

/// Active atoms in bin order. The occupants of bin `c` are the slots
/// `offsets[c]..offsets[c + 1]`, ordered inside the bin by [`Keys`] and
/// then by atom index, so eight slots in a row are a compact block
/// whatever the input order.
struct Grid {
    n: [i32; 3],
    widths: [f64; 3],
    offsets: Vec<usize>,
    /// Cartesian corner of every bin, `H (ix/nx, iy/ny, iz/nz) + origin`.
    corners: Vec<[f64; 3]>,
    coords: Coords,
    /// Largest |component| of the folded and of the relative positions.
    max_abs: f64,
    max_rel: f64,
    /// The fold, the counts, and the slot order, kept for the next grid.
    fold: FoldCols,
    tally: Vec<u32>,
    order: Vec<u32>,
    boxes: Boxes,
}

impl Drop for Grid {
    fn drop(&mut self) {
        give_grid_bufs(GridBufs {
            offsets: std::mem::take(&mut self.offsets),
            corners: std::mem::take(&mut self.corners),
            coords: std::mem::take(&mut self.coords),
            fold: std::mem::take(&mut self.fold),
            tally: std::mem::take(&mut self.tally),
            order: std::mem::take(&mut self.order),
            boxes: std::mem::take(&mut self.boxes),
        });
    }
}

/// One atom in a thread's staging area: folded position, sub-cell inside
/// its bin, and atom index.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Default)]
struct Staged {
    p: [f64; 3],
    sub: u32,
    atom: u32,
}

/// Every active atom's folded position and key, between the passes.
#[derive(Default)]
struct FoldCols {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    key: Vec<u32>,
}

impl FoldCols {
    fn clear_for(&mut self, n: usize) {
        for v in [&mut self.x, &mut self.y, &mut self.z] {
            v.clear();
            v.reserve(n);
        }
        self.key.clear();
        self.key.reserve(n);
    }

    fn ptrs(&mut self) -> FoldPtrs {
        let raw = |v: &mut Vec<f64>| RowPtr(v.as_mut_ptr() as *mut std::mem::MaybeUninit<f64>);
        FoldPtrs {
            x: raw(&mut self.x),
            y: raw(&mut self.y),
            z: raw(&mut self.z),
            key: RowPtr(self.key.as_mut_ptr() as *mut std::mem::MaybeUninit<u32>),
        }
    }
}

/// Raw [`FoldCols`] for writes at disjoint atoms from several threads.
#[derive(Clone, Copy)]
struct FoldPtrs {
    x: RowPtr<f64>,
    y: RowPtr<f64>,
    z: RowPtr<f64>,
    key: RowPtr<u32>,
}

impl FoldPtrs {
    /// # Safety
    /// `k` is in range and no other thread touches it.
    #[inline(always)]
    unsafe fn put(self, k: usize, p: [f64; 3], key: usize) {
        (*self.x.at(k)).write(p[0]);
        (*self.y.at(k)).write(p[1]);
        (*self.z.at(k)).write(p[2]);
        (*self.key.at(k)).write(key as u32);
    }

    /// # Safety
    /// Atom `k` is written.
    #[inline(always)]
    unsafe fn get(self, k: usize) -> ([f64; 3], usize) {
        (
            [
                (*self.x.at(k)).assume_init(),
                (*self.y.at(k)).assume_init(),
                (*self.z.at(k)).assume_init(),
            ],
            (*self.key.at(k)).assume_init() as usize,
        )
    }
}

/// Sort keys of the slots: the bin, then a Morton code of the atom's
/// sub-cell, `sub` per axis (a power of two), so a run of slots inside a
/// bin covers a compact part of it.
#[derive(Clone, Copy)]
struct Keys {
    n: [i32; 3],
    sub: i32,
}

impl Keys {
    /// Sub-cells per axis for `n_act` atoms in `ncell` bins: about one
    /// atom per sub-cell, so eight slots in a row are a compact block, and
    /// never more keys than atoms.
    fn sub_for(n_act: usize, ncell: usize) -> i32 {
        let per_bin = n_act / ncell.max(1);
        if per_bin >= 48 {
            4
        } else if per_bin >= 6 {
            2
        } else {
            1
        }
    }

    /// Sub-cells per axis over the whole box.
    fn fine(self) -> [i32; 3] {
        [
            self.n[0] * self.sub,
            self.n[1] * self.sub,
            self.n[2] * self.sub,
        ]
    }

    /// Keys per bin.
    fn per_bin(self) -> usize {
        (self.sub * self.sub * self.sub) as usize
    }

    /// Key of the sub-cell `b`: the bin's flat index times
    /// [`Keys::per_bin`], plus the Morton code inside the bin.
    #[inline(always)]
    fn key(self, b: [i32; 3]) -> usize {
        let shift = self.sub.trailing_zeros();
        let low = self.sub - 1;
        let coarse = bins::flat_cell([b[0] >> shift, b[1] >> shift, b[2] >> shift], self.n);
        // Interleave the low bits of the three axes, x lowest.
        let spread = |v: i32| {
            let v = (v & low) as usize;
            (v & 1) | ((v & 2) << 2) | ((v & 4) << 4)
        };
        let m = spread(b[0]) | (spread(b[1]) << 1) | (spread(b[2]) << 2);
        coarse * self.per_bin() + m
    }
}

/// Fold atoms `lo..hi` into `fold` and count each key (or each bin,
/// with `by_bin`), exactly as [`bins::fold_point`]: unmasked atoms go
/// eight at a time on AVX-512, with the same operations in the same order.
#[allow(clippy::too_many_arguments)]
fn fold_range(
    simbox: &Cell,
    xyz: &[[f64; 3]],
    active: Option<&[usize]>,
    keys: Keys,
    by_bin: bool,
    path: Path,
    lo: usize,
    hi: usize,
    fold: FoldPtrs,
    count: &mut [u32],
) {
    let shift = if by_bin {
        keys.per_bin().trailing_zeros()
    } else {
        0
    };
    #[allow(unused_mut)]
    let mut slot = lo;
    #[cfg(not(all(target_arch = "x86_64", linkcell_avx512)))]
    let _ = path;
    #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
    if active.is_none() && path == Path::Avx512 {
        // Safety: AVX-512F was detected, `lo..hi` indexes `xyz`, and this
        // caller owns `fold` over that range.
        slot = unsafe { fold_avx512(simbox, xyz, keys, shift, lo, hi, fold, count) };
    }
    let fine = keys.fine();
    for k in slot..hi {
        let i = active.map_or(k, |a| a[k]);
        let (q, b) = bins::fold_point(simbox, xyz[i], fine);
        let key = keys.key(b);
        count[key >> shift] += 1;
        // Safety: the caller owns `fold` over `lo..hi`.
        unsafe { fold.put(k, q, key) };
    }
}

/// [`fold_range`] for eight unmasked atoms at a time, with [`Keys::key`]
/// in registers; returns the first slot left for the scalar fold.
///
/// # Safety
/// AVX-512F is available, `lo..hi` indexes `xyz`, and the caller owns
/// `fold` over that range.
#[allow(clippy::incompatible_msrv, clippy::too_many_arguments)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f")]
unsafe fn fold_avx512(
    simbox: &Cell,
    xyz: &[[f64; 3]],
    keys: Keys,
    shift: u32,
    lo: usize,
    hi: usize,
    fold: FoldPtrs,
    count: &mut [u32],
) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_mullo_epi32, _mm256_or_si256,
        _mm256_set1_epi32, _mm256_sll_epi32, _mm256_slli_epi32, _mm256_srl_epi32,
        _mm256_storeu_si256, _mm512_storeu_pd, _mm_cvtsi32_si128,
    };
    let f = bins::Fold8::new(simbox, keys.fine());
    let flat = xyz.as_ptr() as *const f64;
    let bits = keys.sub.trailing_zeros() as i32;
    let down = _mm_cvtsi32_si128(bits);
    let up = _mm_cvtsi32_si128(3 * bits);
    let (nx, ny) = (_mm256_set1_epi32(keys.n[0]), _mm256_set1_epi32(keys.n[1]));
    let low = _mm256_set1_epi32(keys.sub - 1);
    let (one, two, four) = (
        _mm256_set1_epi32(1),
        _mm256_set1_epi32(2),
        _mm256_set1_epi32(4),
    );
    let spread = |v: __m256i| {
        let v = _mm256_and_si256(v, low);
        _mm256_or_si256(
            _mm256_and_si256(v, one),
            _mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(v, two)),
                _mm256_slli_epi32::<4>(_mm256_and_si256(v, four)),
            ),
        )
    };
    let mut lane = [0u32; 8];
    let mut k = lo;
    while k + 8 <= hi {
        let (_, p, b) = bins::fold8_regs(&f, flat.add(3 * k));
        let coarse = _mm256_add_epi32(
            _mm256_mullo_epi32(
                _mm256_add_epi32(
                    _mm256_mullo_epi32(_mm256_srl_epi32(b[2], down), ny),
                    _mm256_srl_epi32(b[1], down),
                ),
                nx,
            ),
            _mm256_srl_epi32(b[0], down),
        );
        let m = _mm256_or_si256(
            spread(b[0]),
            _mm256_or_si256(
                _mm256_slli_epi32::<1>(spread(b[1])),
                _mm256_slli_epi32::<2>(spread(b[2])),
            ),
        );
        let key = _mm256_or_si256(_mm256_sll_epi32(coarse, up), m);
        _mm512_storeu_pd(fold.x.ptr().add(k), p[0]);
        _mm512_storeu_pd(fold.y.ptr().add(k), p[1]);
        _mm512_storeu_pd(fold.z.ptr().add(k), p[2]);
        _mm256_storeu_si256(fold.key.ptr().add(k) as *mut _, key);
        _mm256_storeu_si256(lane.as_mut_ptr() as *mut _, key);
        for &c in &lane {
            count[(c >> shift) as usize] += 1;
        }
        k += 8;
    }
    k
}

/// Raw slot columns for writes at disjoint slots from several threads.
#[derive(Clone, Copy)]
struct SlotPtrs {
    x: RowPtr<f64>,
    y: RowPtr<f64>,
    z: RowPtr<f64>,
    rx: RowPtr<f64>,
    ry: RowPtr<f64>,
    rz: RowPtr<f64>,
    r2: RowPtr<f64>,
    id: RowPtr<u32>,
    /// Write the folded positions and atom numbers only.
    lean: bool,
}

impl SlotPtrs {
    fn of(c: &mut Coords, lean: bool) -> Self {
        let raw = |v: &mut Vec<f64>| RowPtr(v.as_mut_ptr() as *mut std::mem::MaybeUninit<f64>);
        SlotPtrs {
            x: raw(&mut c.x),
            y: raw(&mut c.y),
            z: raw(&mut c.z),
            rx: raw(&mut c.rx),
            ry: raw(&mut c.ry),
            rz: raw(&mut c.rz),
            r2: raw(&mut c.r2),
            id: RowPtr(c.id.as_mut_ptr() as *mut std::mem::MaybeUninit<u32>),
            lean,
        }
    }

    /// Write atom `i` at `slot`; returns the largest |component| of the
    /// folded and of the relative position (zero on a lean grid).
    ///
    /// # Safety
    /// `slot` is in range and no other thread writes it.
    #[inline(always)]
    unsafe fn put(self, slot: usize, i: usize, p: [f64; 3], o: [f64; 3]) -> (f64, f64) {
        (*self.x.at(slot)).write(p[0]);
        (*self.y.at(slot)).write(p[1]);
        (*self.z.at(slot)).write(p[2]);
        (*self.id.at(slot)).write(i as u32);
        let abs = p[0].abs().max(p[1].abs()).max(p[2].abs());
        if self.lean {
            return (abs, 0.0);
        }
        let (rx, ry, rz) = (p[0] - o[0], p[1] - o[1], p[2] - o[2]);
        (*self.rx.at(slot)).write(rx);
        (*self.ry.at(slot)).write(ry);
        (*self.rz.at(slot)).write(rz);
        (*self.r2.at(slot)).write(rx * rx + ry * ry + rz * rz);
        (abs, rx.abs().max(ry.abs()).max(rz.abs()))
    }
}

impl Grid {
    /// Fold every active atom, count each key, scan, then scatter into
    /// the slot columns. With several threads each thread folds one block
    /// of atoms (a block distribution) and groups it by bin in its own
    /// staging area; then each thread owns a run of bins, reads them from
    /// every staging area in thread order, sorts them by sub-cell, and
    /// writes its run of slots alone. The order is one thread's.
    ///
    /// A `lean` grid, for a walk that reads only the folded positions,
    /// has no corners, relative columns, or boxes.
    fn build(
        xyz: &[[f64; 3]],
        simbox: &Cell,
        active: Option<&[usize]>,
        n: [i32; 3],
        threads: usize,
        path: Path,
        lean: bool,
    ) -> Grid {
        let ncell = (n[0] as usize) * (n[1] as usize) * (n[2] as usize);
        let n_act = active.map_or(xyz.len(), |a| a.len());
        let atom = |k: usize| active.map_or(k, |a| a[k]);
        // Buffers come from the last grid and are not zeroed: the fold
        // writes every atom, the corner pass every bin, and the scatter
        // every slot, before any of them is read.
        let GridBufs {
            mut offsets,
            mut corners,
            mut coords,
            mut fold,
            mut tally,
            mut order,
            mut boxes,
        } = GRID_POOL.take();
        offsets.clear();
        offsets.reserve(ncell + 1);
        corners.clear();
        corners.reserve(ncell);
        coords.clear_for(n_act, lean);
        // The fold is read only through `fp`; its vectors stay empty.
        fold.clear_for(n_act);
        let fp = fold.ptrs();
        let cp = RowPtr(corners.as_mut_ptr() as *mut std::mem::MaybeUninit<[f64; 3]>);
        let slots = SlotPtrs::of(&mut coords, lean);
        // Corners of bins `lo..hi`, stepping the bin indices rather than
        // dividing the flat index.
        let corners_of = |lo: usize, hi: usize| {
            if lean {
                return;
            }
            let (nx, ny) = (n[0] as usize, n[1] as usize);
            let (mut ix, mut iy, mut iz) = (lo % nx, (lo / nx) % ny, lo / (nx * ny));
            for c in lo..hi {
                let corner = simbox.cartesian([
                    f64::from(ix as i32) / f64::from(n[0]),
                    f64::from(iy as i32) / f64::from(n[1]),
                    f64::from(iz as i32) / f64::from(n[2]),
                ]);
                // Safety: the caller owns `corners` over `lo..hi`.
                unsafe { (*cp.at(c)).write(corner) };
                ix += 1;
                if ix == nx {
                    ix = 0;
                    iy += 1;
                    if iy == ny {
                        iy = 0;
                        iz += 1;
                    }
                }
            }
        };
        let (mut max_abs, mut max_rel) = (0.0f64, 0.0f64);
        let keys = Keys {
            n,
            sub: Keys::sub_for(n_act, ncell),
        };
        let per = keys.per_bin();
        let nkey = ncell * per;
        let cull = !lean && path != Path::Scalar && n_act >= 8 * CULL_RUNS * ncell && !no_cull();
        #[cfg(feature = "parallel")]
        let parallel = threads > 1;
        #[cfg(not(feature = "parallel"))]
        let parallel = {
            let _ = threads;
            false
        };
        if parallel {
            #[cfg(feature = "parallel")]
            {
                let p = crate::pool_width().max(1);
                let block = |k: usize, len: usize| (k * len / p, (k + 1) * len / p);
                let shift = per.trailing_zeros();
                // Pass 1: each thread folds a block of atoms, groups it by bin
                // in its own staging area (atom order inside a bin), and folds
                // a block of bin corners.
                let staged: Vec<(Vec<Staged>, Vec<usize>)> = rayon::broadcast(|ctx| {
                    let _timer = crate::pop::JobTimer::new();
                    let k = ctx.index();
                    let (lo, hi) = block(k, n_act);
                    let mut count = vec![0u32; ncell];
                    // Atom blocks are disjoint, so each thread owns its range.
                    fold_range(
                        simbox, xyz, active, keys, true, path, lo, hi, fp, &mut count,
                    );
                    let mut first = Vec::with_capacity(ncell + 1);
                    let mut at = 0usize;
                    for &c in &count {
                        first.push(at);
                        at += c as usize;
                    }
                    first.push(at);
                    let mut next = first.clone();
                    let mut stage = vec![Staged::default(); hi - lo];
                    for slot in lo..hi {
                        // Safety: the fold above wrote this thread's atoms.
                        let (p, key) = unsafe { fp.get(slot) };
                        let c = key >> shift;
                        stage[next[c]] = Staged {
                            p,
                            sub: (key & (per - 1)) as u32,
                            atom: atom(slot) as u32,
                        };
                        next[c] += 1;
                    }
                    let (clo, chi) = block(k, ncell);
                    // Corner blocks are disjoint.
                    corners_of(clo, chi);
                    (stage, first)
                });
                // Safety: pass 1 wrote every corner; the grid keeps no fold.
                if !lean {
                    unsafe { corners.set_len(ncell) };
                }
                // Scan: bin `c` starts at `offsets[c]`.
                let mut at = 0usize;
                for c in 0..ncell {
                    offsets.push(at);
                    for (_, first) in &staged {
                        at += first[c + 1] - first[c];
                    }
                }
                offsets.push(at);
                boxes.starts(&offsets, cull);
                let bp = boxes.ptrs();
                let (vstart, gstart) = (&boxes.vstart, &boxes.gstart);
                // Pass 2: each thread owns a run of bins, balanced by atoms,
                // reads their atoms from every staging area in thread order
                // (so in atom order), sorts each bin by sub-cell with a stable
                // count, and writes that run of slots, and their boxes,
                // alone: the order is one thread's, and no cache line is
                // written by two threads.
                let ranges = cell_ranges(&offsets, p);
                let (staged, corners, offsets, ranges) = (&staged, &corners, &offsets, &ranges);
                let maxima: Vec<(f64, f64)> = rayon::broadcast(|ctx| {
                    let _timer = crate::pop::JobTimer::new();
                    let (mut ma, mut mr) = (0.0f64, 0.0f64);
                    let Some(&(clo, chi)) = ranges.get(ctx.index()) else {
                        return (ma, mr);
                    };
                    let mut bucket = vec![0usize; per + 1];
                    for c in clo..chi {
                        bucket.iter_mut().for_each(|b| *b = 0);
                        for (stage, first) in staged {
                            for e in &stage[first[c]..first[c + 1]] {
                                bucket[e.sub as usize + 1] += 1;
                            }
                        }
                        let mut acc = offsets[c];
                        for b in bucket.iter_mut() {
                            acc += *b;
                            *b = acc;
                        }
                        for (stage, first) in staged {
                            for e in &stage[first[c]..first[c + 1]] {
                                let dest = bucket[e.sub as usize];
                                bucket[e.sub as usize] += 1;
                                // Safety: bin `c`, and so its slots, belongs to
                                // this thread alone.
                                let corner = if lean { [0.0; 3] } else { corners[c] };
                                let (a, r) =
                                    unsafe { slots.put(dest, e.atom as usize, e.p, corner) };
                                ma = ma.max(a);
                                mr = mr.max(r);
                            }
                        }
                        if cull {
                            // Safety: this thread wrote bin `c` and owns its runs.
                            unsafe {
                                bp.fill(slots, offsets[c], offsets[c + 1], vstart[c], gstart[c])
                            };
                        }
                    }
                    (ma, mr)
                });
                for (a, r) in maxima {
                    max_abs = max_abs.max(a);
                    max_rel = max_rel.max(r);
                }
            }
        } else {
            let _timer = crate::pop::JobTimer::new();
            tally.clear();
            tally.resize(nkey, 0);
            fold_range(
                simbox, xyz, active, keys, false, path, 0, n_act, fp, &mut tally,
            );
            corners_of(0, ncell);
            if !lean {
                // Safety: `corners_of` wrote every corner.
                unsafe { corners.set_len(ncell) };
            }
            // `tally` becomes the next free slot of each key.
            let mut at = 0usize;
            for bin in tally.chunks_exact_mut(per) {
                offsets.push(at);
                for t in bin {
                    let count = *t as usize;
                    *t = at as u32;
                    at += count;
                }
            }
            offsets.push(at);
            // Sort atom numbers by key, then fill the slot columns in slot
            // order: the random accesses are reads of the fold, and every
            // column is written front to back.
            order.clear();
            order.reserve(n_act);
            let op = order.as_mut_ptr();
            for k in 0..n_act {
                // Safety: the fold wrote atom `k`; `tally` keeps each
                // destination inside `0..n_act`.
                unsafe {
                    let key = (*fp.key.at(k)).assume_init() as usize;
                    let dest = tally[key] as usize;
                    tally[key] += 1;
                    op.add(dest).write(k as u32);
                }
            }
            boxes.starts(&offsets, cull);
            let bp = boxes.ptrs();
            for c in 0..ncell {
                let corner = if lean { [0.0; 3] } else { corners[c] };
                for dest in offsets[c]..offsets[c + 1] {
                    // Safety: every slot below `n_act` holds an atom number,
                    // the fold wrote that atom, and one thread writes.
                    let (a, r) = unsafe {
                        let k = *op.add(dest) as usize;
                        let (p, _) = fp.get(k);
                        slots.put(dest, atom(k), p, corner)
                    };
                    max_abs = max_abs.max(a);
                    max_rel = max_rel.max(r);
                }
                if cull {
                    // Safety: one thread, and bin `c` is written.
                    unsafe {
                        bp.fill(
                            slots,
                            offsets[c],
                            offsets[c + 1],
                            boxes.vstart[c],
                            boxes.gstart[c],
                        )
                    };
                }
            }
        }
        // Safety: the scatter wrote every slot of every column once.
        unsafe { coords.set_len(n_act, lean) };
        Grid {
            n,
            widths: simbox.widths(),
            offsets,
            corners,
            coords,
            max_abs,
            max_rel,
            fold,
            tally,
            order,
            boxes,
        }
    }

    fn atoms(&self) -> usize {
        self.coords.id.len()
    }

    /// No bins and no atoms: every search on it is empty.
    fn empty() -> Grid {
        Grid {
            n: [1, 1, 1],
            widths: [0.0; 3],
            offsets: vec![0],
            corners: Vec::new(),
            coords: Coords::default(),
            max_abs: 0.0,
            max_rel: 0.0,
            fold: FoldCols::default(),
            tally: Vec::new(),
            order: Vec::new(),
            boxes: Boxes {
                vstart: vec![0],
                gstart: vec![0],
                ..Boxes::default()
            },
        }
    }
}

/// Bound on the difference between the expanded squared distance
/// `|r_q|^2 - 2 r_q . r_p' + |r_p'|^2` and the direct one
/// `|q - (p - S)|^2`, both in double precision.
///
/// Each value is a short sum of terms no larger than the square of the
/// largest magnitude in it: absolute coordinates `A`, shifts `S`,
/// relative coordinates `R`, and block offsets `D`, per component. Every
/// rounding is at most `2^-53` of such a term, and there are fewer than
/// 32 of them per value; `192 = 64 * 3` covers both values and the
/// three components. A lane within this of `cutoff^2` is decided by the
/// direct formula, so the expanded form never changes a row.
fn expanded_margin(grid: &Grid, partners: &PartnerList, cutoff: f64) -> f64 {
    let (a, r) = (grid.max_abs, grid.max_rel);
    let (s, d) = (partners.s_max, partners.d_max);
    let span = 2.0 * a + s + 2.0 * r + d + cutoff;
    192.0 * f64::EPSILON * 0.5 * span * span
}

/// `true` for exactly one of `(d)` and `(-d)`. The zero offset is the home cell.
fn keep_dir(dx: i32, dy: i32, dz: i32) -> bool {
    if dx != 0 {
        return dx > 0;
    }
    if dy != 0 {
        return dy > 0;
    }
    if dz != 0 {
        return dz > 0;
    }
    false
}

fn uniform_reach(nbin: [i32; 3], widths: [f64; 3], cut2: f64, max_reach: i32) -> [i32; 3] {
    let mut reach = [1i32; 3];
    loop {
        let mut grew = false;
        for a in 0..3 {
            let n = nbin[a];
            let w = widths[a];
            let nf = f64::from(n);
            let s_hi = (1.0 - 1.0e-12) / nf;
            let gap = bins::certify(
                axis_gap(0.0, 0, reach[a], n, w).min(axis_gap(s_hi, 0, reach[a], n, w)),
            );
            let bound = if gap > 0.0 && gap.is_finite() {
                gap * gap
            } else {
                0.0
            };
            if bound < cut2 && reach[a] < max_reach {
                reach[a] += 1;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    reach
}

struct Walk<'a> {
    grid: &'a Grid,
    cut2: f64,
    /// [`expanded_margin`] of this search.
    #[cfg_attr(not(all(target_arch = "x86_64", linkcell_avx512)), allow(dead_code))]
    margin: f64,
    partners: &'a PartnerList,
    /// [`Path`] chosen by the caller. Workers read this and do not call
    /// [`crate::simd::select`].
    path: Path,
    /// Set when the caller first wants the number of rows.
    count: Option<&'a Count>,
}

#[derive(Clone, Copy)]
struct Block {
    i_lo: usize,
    i_hi: usize,
    j_lo: usize,
    j_hi: usize,
    shift_s: [i32; 3],
    shift: [f64; 3],
    /// [`Partner::delta`]; zero for the home cell.
    #[cfg_attr(not(all(target_arch = "x86_64", linkcell_avx512)), allow(dead_code))]
    delta: [f64; 3],
    /// Home cell: source `s` only sees occupants `s + 1 ..`.
    tri: bool,
    /// [`Boxes`] of the target bin's first run of eight and the source
    /// bin's first run of four.
    #[cfg_attr(not(all(target_arch = "x86_64", linkcell_avx512)), allow(dead_code))]
    jv: usize,
    #[cfg_attr(not(all(target_arch = "x86_64", linkcell_avx512)), allow(dead_code))]
    ig: usize,
}

/// Length of a search ([`work_of`]) from which it enters the pool.
///
/// A sleeping pool takes about 15 µs to wake. On this 8-core host, with
/// the AVX-512 tile, two and eight threads are faster than one where one
/// takes about 80 µs: 256 atoms at 1.2 thousand pairs, 32 atoms at 9
/// thousand. One is faster at 128 atoms and 1.8 thousand pairs, and at 64
/// atoms and 2.3 thousand.
#[cfg(feature = "parallel")]
const PARALLEL_WORK: usize = 4_000;

/// Active atoms from which a split walk also builds its bins on several
/// threads. The fold then wakes the workers the search uses next; at 1024
/// atoms in an 18 Å cube on this 8-core host the two builds tie, and at
/// 4096 the threaded one is faster.
const PARALLEL_GRID: usize = 1_024;

/// The walk's thresholds and paths as values an autotuner can set (the
/// `tune` feature, through `lc_tune_set`); otherwise each is its
/// constant. Every one is read once per call, outside the tiles.
pub(crate) mod knobs {
    // `lc_tune_set` keys.
    #[cfg(feature = "tune")]
    pub(crate) const SPLIT_WORK: usize = 0;
    #[cfg(feature = "tune")]
    pub(crate) const GRID_ATOMS: usize = 1;
    #[cfg(feature = "tune")]
    pub(crate) const FUSED: usize = 2;
    #[cfg(feature = "tune")]
    pub(crate) const CHUNKS: usize = 3;
    #[cfg(feature = "tune")]
    pub(crate) const AHEAD_FROM: usize = 4;

    #[cfg(feature = "tune")]
    pub(crate) static VALUES: [std::sync::atomic::AtomicUsize; 5] = [
        std::sync::atomic::AtomicUsize::new(super::DEFAULT_SPLIT_WORK),
        std::sync::atomic::AtomicUsize::new(super::PARALLEL_GRID),
        std::sync::atomic::AtomicUsize::new(1),
        std::sync::atomic::AtomicUsize::new(1),
        std::sync::atomic::AtomicUsize::new(super::AHEAD_FROM),
    ];

    #[cfg(feature = "tune")]
    fn get(key: usize) -> usize {
        VALUES[key].load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Length of a search from which it enters the pool.
    #[cfg(feature = "parallel")]
    pub(crate) fn split_work() -> usize {
        #[cfg(feature = "tune")]
        return get(SPLIT_WORK);
        #[cfg(not(feature = "tune"))]
        super::PARALLEL_WORK
    }

    /// Active atoms from which a split walk builds its bins on several threads.
    pub(crate) fn grid_atoms() -> usize {
        #[cfg(feature = "tune")]
        return get(GRID_ATOMS);
        #[cfg(not(feature = "tune"))]
        super::PARALLEL_GRID
    }

    /// One thread writes a full list straight from the tile.
    #[cfg_attr(not(all(target_arch = "x86_64", linkcell_avx512)), allow(dead_code))]
    pub(crate) fn fused() -> bool {
        #[cfg(feature = "tune")]
        return get(FUSED) != 0;
        #[cfg(not(feature = "tune"))]
        true
    }

    /// Bin ranges per thread in a split search.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn chunks() -> usize {
        #[cfg(feature = "tune")]
        return get(CHUNKS).max(1);
        #[cfg(not(feature = "tune"))]
        1
    }

    /// Output bytes per thread from which the writers prefetch ahead.
    pub(crate) fn ahead_from() -> usize {
        #[cfg(feature = "tune")]
        return get(AHEAD_FROM);
        #[cfg(not(feature = "tune"))]
        super::AHEAD_FROM
    }
}

/// The split knob's default: [`PARALLEL_WORK`], or never without `parallel`.
#[cfg(feature = "tune")]
#[cfg(feature = "parallel")]
const DEFAULT_SPLIT_WORK: usize = PARALLEL_WORK;
#[cfg(feature = "tune")]
#[cfg(not(feature = "parallel"))]
const DEFAULT_SPLIT_WORK: usize = usize::MAX;

/// Bytes of a hit in a [`Scratch`]: two indices and a squared distance.
#[cfg(feature = "capi")]
pub(crate) const HIT_BYTES: usize = 16;

/// Hits for the whole chunk. The distance loop appends here, then one
/// pass writes the rows. Runs share a shift so the inner loop does not.
#[derive(Default)]
struct Scratch {
    atom: Vec<u32>,
    js: Vec<u32>,
    d2: Vec<f64>,
    run_shift: Vec<[i32; 3]>,
    run_end: Vec<usize>,
    /// Hits counted and dropped. Zero unless the walk has a [`Count`].
    counted: usize,
    /// Hits held that the tally knows of.
    told: usize,
    /// Hits from which the walk asks the tally again.
    ask_at: usize,
}

/// What a walk does with its hits when the caller has no buffer for the rows
/// yet: keep them while the tally allows it, for the fill that follows, and
/// from then on only count them.
pub(crate) struct Count {
    pub(crate) tally: Tally,
    /// The rows to count, as in [`Found::hold_to`].
    most: f64,
    apart: bool,
}

impl Count {
    pub(crate) fn all(tally: Tally) -> Self {
        Self::held_to(tally, f64::INFINITY, false)
    }

    pub(crate) fn held_to(tally: Tally, most: f64, apart: bool) -> Self {
        Self { tally, most, apart }
    }
}

impl Scratch {
    /// No hits, and room for `hits`. Columns that are too short are dropped
    /// first, so growing them copies nothing.
    fn clear_for(&mut self, hits: usize) {
        if self.js.capacity() < hits {
            *self = Self::default();
        }
        self.atom.clear();
        self.js.clear();
        self.d2.clear();
        self.run_shift.clear();
        self.run_end.clear();
        self.reserve_more(hits);
        self.counted = 0;
        self.told = 0;
        self.ask_at = usize::MAX;
    }

    /// Tell the tally of the hits held, and count them off when they are too
    /// many to keep.
    #[cold]
    #[inline(never)]
    fn tell(&mut self, count: &Count) {
        let held = self.js.len();
        if count.tally.hold(held - self.told) {
            self.count_off(count);
        } else {
            self.told = held;
        }
        self.ask_at = self.told + Tally::STEP;
    }

    /// Count the hits held, and drop them.
    fn count_off(&mut self, count: &Count) {
        self.hold_to(count.most, count.apart);
        let counted = self.counted + self.js.len();
        if self.js.capacity() > 2 * MAX_SCRATCH {
            *self = Self::default();
        }
        self.atom.clear();
        self.js.clear();
        self.d2.clear();
        self.run_shift.clear();
        self.run_end.clear();
        self.counted = counted;
        self.told = 0;
    }

    /// Drop every hit past `most`, and with `apart` every hit of an atom
    /// with its own image. The others keep their order.
    #[cfg_attr(not(feature = "capi"), allow(dead_code))]
    fn hold_to(&mut self, most: f64, apart: bool) {
        let own = |s: &Self| s.atom.iter().zip(&s.js).any(|(a, j)| a == j);
        if !(self.d2.iter().any(|&d| d > most) || (apart && own(self))) {
            return;
        }
        let (mut at, mut lo) = (0, 0);
        for end in &mut self.run_end {
            for k in lo..*end {
                let (a, j, d) = (self.atom[k], self.js[k], self.d2[k]);
                if d <= most && !(apart && a == j) {
                    (self.atom[at], self.js[at], self.d2[at]) = (a, j, d);
                    at += 1;
                }
            }
            lo = *end;
            *end = at;
        }
        self.atom.truncate(at);
        self.js.truncate(at);
        self.d2.truncate(at);
    }

    fn reserve_more(&mut self, extra: usize) {
        let need = self.js.len().saturating_add(extra);
        if self.js.capacity() < need {
            self.atom.reserve(extra);
            self.js.reserve(extra);
            self.d2.reserve(extra);
        }
    }

    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    fn finish(&mut self, n: usize) {
        debug_assert!(n <= self.js.capacity());
        unsafe {
            self.atom.set_len(n);
            self.js.set_len(n);
            self.d2.set_len(n);
        }
    }

    fn push(&mut self, atom: u32, j: u32, d2: f64) {
        self.atom.push(atom);
        self.js.push(j);
        self.d2.push(d2);
    }

    fn note(&mut self, before: usize, shift: [i32; 3]) {
        let after = self.js.len();
        if after > before {
            self.run_shift.push(shift);
            self.run_end.push(after);
        }
    }
}

static HIT_POOL: Spare<Vec<Scratch>> = Spare::new();

/// The hit buffers of one search, one for each cell range. They go back to
/// [`HIT_POOL`] when the search is done with them.
struct Hits {
    bufs: Vec<Scratch>,
    /// Buffers this search fills. Any behind them wait for one on more
    /// threads.
    used: usize,
}

impl Hits {
    fn take(used: usize) -> Self {
        let mut bufs = HIT_POOL.take();
        if bufs.len() < used {
            bufs.resize_with(used, Scratch::default);
        }
        Self { bufs, used }
    }
}

impl std::ops::Deref for Hits {
    type Target = [Scratch];

    fn deref(&self) -> &[Scratch] {
        &self.bufs[..self.used]
    }
}

impl std::ops::DerefMut for Hits {
    fn deref_mut(&mut self) -> &mut [Scratch] {
        &mut self.bufs[..self.used]
    }
}

impl Drop for Hits {
    fn drop(&mut self) {
        // 64 MB, at 16 bytes a hit.
        const MAX_KEEP: usize = 1 << 22;
        let room: usize = self.bufs.iter().map(|b| b.js.capacity()).sum();
        if room <= MAX_KEEP {
            HIT_POOL.give(std::mem::take(&mut self.bufs));
        }
    }
}

/// Every hit of one search, by cell range. Nothing is a row yet: each
/// caller expands these once into its own layout.
pub(crate) struct Found {
    images: ImageOffsets,
    chunks: Hits,
    /// The number of hits when they were not kept.
    counted: Option<usize>,
    half: bool,
    /// [`Path`] of the search. The AVX-512 writers use the same path.
    #[cfg_attr(not(all(target_arch = "x86_64", linkcell_avx512)), allow(dead_code))]
    path: Path,
}

impl Found {
    fn rows_of(&self, chunk: &Scratch) -> usize {
        if self.half {
            chunk.js.len()
        } else {
            chunk.js.len() * 2
        }
    }

    /// Output rows over every chunk.
    pub(crate) fn rows(&self) -> usize {
        match self.counted {
            Some(hits) if self.half => hits,
            Some(hits) => 2 * hits,
            None => self.chunks.iter().map(|c| self.rows_of(c)).sum(),
        }
    }

    /// Whether the rows can be written. A [`Plan::count`] of a long list has
    /// their number alone.
    #[cfg_attr(not(feature = "capi"), allow(dead_code))]
    pub(crate) fn whole(&self) -> bool {
        self.counted.is_none()
    }

    fn offsets(&self) -> Vec<usize> {
        debug_assert!(self.counted.is_none(), "these rows were only counted");
        let mut off = Vec::with_capacity(self.chunks.len() + 1);
        off.push(0usize);
        for chunk in self.chunks.iter() {
            off.push(off.last().copied().unwrap_or(0) + self.rows_of(chunk));
        }
        off
    }

    /// Clear `out`, then write every row into it.
    fn fill_pairs(&self, out: &mut Vec<Pair>) -> Result<(), Error> {
        let total = self.rows();
        room_for(out, total)?;
        // Safety: `out` has room for `total` rows, and every one is written.
        unsafe {
            self.write_pairs(out.as_mut_ptr());
            out.set_len(total);
        }
        Ok(())
    }

    /// Every row, written at `out`.
    ///
    /// # Safety
    /// `out` has room for [`Found::rows`] rows.
    unsafe fn write_pairs(&self, out: *mut Pair) {
        if !self.images.is_empty() {
            unsafe {
                self.write_rows(out, |i, j, shift, dist2| Pair {
                    i: i as usize,
                    j: j as usize,
                    shift,
                    dist2,
                });
            }
            return;
        }
        #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
        let words = if self.path == Path::Avx512 {
            RowWords::of_pair()
        } else {
            None
        };
        let base = RowPtr(out as *mut std::mem::MaybeUninit<Pair>);
        // Chunk `t` writes the rows `off[t]..off[t + 1]`, which partition
        // `0..rows`, and nothing reads them before every chunk is done.
        self.each_chunk(|t, off, chunk| {
            let rows = self.rows_of(chunk);
            if rows == 0 {
                return;
            }
            let dst = unsafe { std::slice::from_raw_parts_mut(base.at(off[t]), rows) };
            let ahead = ahead(rows, std::mem::size_of::<Pair>());
            #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
            if let Some(words) = words {
                let at = dst.as_mut_ptr();
                // Safety: AVX-512 was detected for this search, and `dst`
                // holds the rows of `chunk`, two per hit on a full list and
                // one on a half list.
                unsafe {
                    match (self.half, ahead) {
                        (false, true) => write_full_avx512::<true>(at, chunk, &words),
                        (false, false) => write_full_avx512::<false>(at, chunk, &words),
                        (true, true) => write_half_avx512::<true>(at, chunk, &words),
                        (true, false) => write_half_avx512::<false>(at, chunk, &words),
                    }
                };
                return;
            }
            if self.half {
                write_half(
                    dst,
                    &chunk.atom,
                    &chunk.js,
                    &chunk.d2,
                    &chunk.run_shift,
                    &chunk.run_end,
                    ahead,
                );
                return;
            }
            write_full(
                dst,
                &chunk.atom,
                &chunk.js,
                &chunk.d2,
                &chunk.run_shift,
                &chunk.run_end,
                ahead,
            );
        });
    }

    /// Clear `out`, then write every row into its four columns.
    pub(crate) fn fill_columns(&self, out: &mut PairColumns) -> Result<(), Error> {
        let total = self.rows();
        out.room_for(total)?;
        // Safety: each column has room for `total` rows.
        unsafe {
            self.write_columns(
                out.i.as_mut_ptr(),
                out.j.as_mut_ptr(),
                out.shift.as_mut_ptr() as *mut i32,
                out.dist2.as_mut_ptr(),
            );
            out.i.set_len(total);
            out.j.set_len(total);
            out.shift.set_len(total);
            out.dist2.set_len(total);
        }
        Ok(())
    }

    /// # Safety
    /// `i`, `j`, and `d2` are writable for [`Found::rows`] values and
    /// `shift` for three times that.
    pub(crate) unsafe fn write_columns(
        &self,
        i: *mut i32,
        j: *mut i32,
        shift: *mut i32,
        d2: *mut f64,
    ) {
        let cols = ColumnPtrs {
            i: RowPtr(i as *mut std::mem::MaybeUninit<i32>),
            j: RowPtr(j as *mut std::mem::MaybeUninit<i32>),
            shift: RowPtr(shift as *mut std::mem::MaybeUninit<i32>),
            d2: RowPtr(d2 as *mut std::mem::MaybeUninit<f64>),
        };
        self.each_chunk(|t, off, chunk| {
            let rows = self.rows_of(chunk);
            if rows == 0 {
                return;
            }
            let at = off[t];
            let (ci, cj, cs, cd) = unsafe {
                (
                    std::slice::from_raw_parts_mut(cols.i.at(at), rows),
                    std::slice::from_raw_parts_mut(cols.j.at(at), rows),
                    std::slice::from_raw_parts_mut(cols.shift.at(3 * at), 3 * rows),
                    std::slice::from_raw_parts_mut(cols.d2.at(at), rows),
                )
            };
            let ahead = ahead(rows, COLUMN_BYTES);
            #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
            if self.path == Path::Avx512 {
                // Safety: AVX-512 was detected, and each column holds the
                // rows of `chunk`, two per hit on a full list and one on a
                // half list (three values per row of shift).
                unsafe {
                    match (self.half, ahead) {
                        (false, true) => write_columns_avx512::<true>(ci, cj, cs, cd, chunk),
                        (false, false) => write_columns_avx512::<false>(ci, cj, cs, cd, chunk),
                        (true, true) => write_half_columns_avx512::<true>(ci, cj, cs, cd, chunk),
                        (true, false) => write_half_columns_avx512::<false>(ci, cj, cs, cd, chunk),
                    }
                };
                return;
            }
            write_columns(ci, cj, cs, cd, chunk, self.half, ahead);
        });
        if !self.images.is_empty() {
            for at in 0..self.rows() {
                // Every output entry is initialized by the completed chunk writes.
                unsafe {
                    let old = [
                        *shift.add(3 * at),
                        *shift.add(3 * at + 1),
                        *shift.add(3 * at + 2),
                    ];
                    let (from, to) = (*i.add(at) as usize, *j.add(at) as usize);
                    let mut corrected = self.images.shift(from, to, old);
                    // The side of a self image goes by the reported shift.
                    if self.half && !keep_half(from, to, corrected) {
                        corrected = corrected.map(|s| -s);
                    }
                    for (a, value) in corrected.into_iter().enumerate() {
                        *shift.add(3 * at + a) = value;
                    }
                }
            }
        }
    }

    /// `out[t] = row(i, j, shift, dist2)` for every row `t`.
    ///
    /// # Safety
    /// `out` is writable for [`Found::rows`] values of `R`.
    #[cfg_attr(not(feature = "capi"), allow(dead_code))]
    pub(crate) unsafe fn write_rows<R, F>(&self, out: *mut R, row: F)
    where
        R: Send,
        F: Fn(i32, i32, [i32; 3], f64) -> R + Sync,
    {
        let base = RowPtr(out as *mut std::mem::MaybeUninit<R>);
        self.each_chunk(|t, off, chunk| {
            let rows = self.rows_of(chunk);
            if rows == 0 {
                return;
            }
            let dst = unsafe { std::slice::from_raw_parts_mut(base.at(off[t]), rows) };
            let ahead = ahead(rows, std::mem::size_of::<R>());
            let mut at = 0usize;
            let mut lo = 0usize;
            for (r, &hi) in chunk.run_end.iter().enumerate() {
                for k in lo..hi {
                    let a = chunk.atom[k] as i32;
                    let b = chunk.js[k] as i32;
                    let shift = self
                        .images
                        .shift(a as usize, b as usize, chunk.run_shift[r]);
                    let neg = [-shift[0], -shift[1], -shift[2]];
                    let d = chunk.d2[k];
                    if ahead {
                        prefetch(dst.as_ptr().wrapping_add(at + AHEAD_ROWS));
                        if !self.half {
                            prefetch(dst.as_ptr().wrapping_add(at + AHEAD_ROWS + 1));
                        }
                    }
                    if self.half {
                        if keep_half(a as usize, b as usize, shift) {
                            dst[at].write(row(a, b, shift, d));
                        } else {
                            dst[at].write(row(b, a, neg, d));
                        }
                        at += 1;
                    } else {
                        dst[at].write(row(a, b, shift, d));
                        dst[at + 1].write(row(b, a, neg, d));
                        at += 2;
                    }
                }
                lo = hi;
            }
        });
    }

    /// Drop every row with `dist2 > most`, and with `apart` every row of an
    /// atom with its own image.
    #[cfg_attr(not(feature = "capi"), allow(dead_code))]
    pub(crate) fn hold_to(&mut self, most: f64, apart: bool) {
        #[cfg(feature = "parallel")]
        if self.chunks.len() > 1 && crate::pool_width() > 1 {
            use rayon::prelude::*;
            self.chunks
                .par_iter_mut()
                .for_each(|chunk| chunk.hold_to(most, apart));
            return;
        }
        for chunk in self.chunks.iter_mut() {
            chunk.hold_to(most, apart);
        }
    }

    /// The hits to ask [`in_pool`] for before the rows are written: none
    /// when one thread writes them.
    #[cfg(feature = "capi")]
    pub(crate) fn writing(&self) -> usize {
        if self.chunks.len() > 1 {
            usize::MAX
        } else {
            0
        }
    }

    /// `job(t, offsets, chunk)` for every chunk, on several threads when
    /// there is more than one chunk.
    fn each_chunk<F>(&self, job: F)
    where
        F: Fn(usize, &[usize], &Scratch) + Sync,
    {
        let off = self.offsets();
        #[cfg(feature = "parallel")]
        if self.chunks.len() > 1 && crate::pool_width() > 1 {
            // Chunk `t` was searched on thread `t`; writing it there reads
            // that core's cache.
            if self.chunks.len() <= crate::pool_width() {
                rayon::broadcast(|ctx| {
                    if let Some(chunk) = self.chunks.get(ctx.index()) {
                        let _timer = crate::pop::JobTimer::new();
                        job(ctx.index(), &off, chunk);
                    }
                });
            } else {
                use rayon::prelude::*;
                self.chunks.par_iter().enumerate().for_each(|(t, chunk)| {
                    let _timer = crate::pop::JobTimer::new();
                    job(t, &off, chunk);
                });
            }
            return;
        }
        for (t, chunk) in self.chunks.iter().enumerate() {
            let _timer = crate::pop::JobTimer::new();
            job(t, &off, chunk);
        }
    }
}

/// A destination several jobs write at disjoint offsets.
///
/// Safety: jobs write distinct slots and do not read a slot another job writes.
struct RowPtr<T>(*mut std::mem::MaybeUninit<T>);
impl<T> Clone for RowPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for RowPtr<T> {}
unsafe impl<T: Send> Send for RowPtr<T> {}
unsafe impl<T: Send> Sync for RowPtr<T> {}
impl<T> RowPtr<T> {
    unsafe fn at(self, index: usize) -> *mut std::mem::MaybeUninit<T> {
        self.0.add(index)
    }

    /// The pointer itself; a closure that calls this captures the whole
    /// `RowPtr`, which is `Send`, not the raw field.
    fn ptr(self) -> *mut T {
        self.0 as *mut T
    }
}

#[derive(Clone, Copy)]
struct ColumnPtrs {
    i: RowPtr<i32>,
    j: RowPtr<i32>,
    shift: RowPtr<i32>,
    d2: RowPtr<f64>,
}

/// Rows past each store that the writers prefetch (about 2 KB of `Pair`
/// rows). A store whose line is out in L3 otherwise waits at the head of
/// the store buffer, and once the buffer fills the walk behind it stalls
/// too, so the walk and the row stream take turns instead of overlapping.
const AHEAD_ROWS: usize = 52;

/// Output bytes per thread from which the writers prefetch: rows that
/// stay in a 2 MB L2 gain nothing, and the prefetches cost instructions.
const AHEAD_FROM: usize = 3 << 20;

/// Tests force the prefetch off (1) or on (2) to compare the rows; on
/// also takes a split full list through [`Plan::fused_fill`].
#[cfg(test)]
static AHEAD_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Fills through [`Plan::fused_fill`], counted for the tests.
#[cfg(test)]
static FUSED_FILLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a writer of `rows` rows of `bytes` bytes prefetches ahead.
fn ahead(rows: usize, bytes: usize) -> bool {
    #[cfg(test)]
    match AHEAD_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    rows.saturating_mul(bytes) >= knobs::ahead_from()
}

/// Bytes of one row in the four columns.
const COLUMN_BYTES: usize =
    2 * std::mem::size_of::<i32>() + std::mem::size_of::<[i32; 3]>() + std::mem::size_of::<f64>();

/// Prefetch the line holding `p`, which may lie past the end of its
/// buffer.
#[inline(always)]
fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    // Safety: a prefetch never faults and changes nothing the program
    // can read, wherever it points.
    unsafe {
        // The row stream is written once. A plain prefetch brings the line
        // in shared, and the store then waits on a second fetch for
        // ownership. This host has PREFETCHW (`3dnowprefetch`), so the
        // line arrives exclusive and the store does not fetch it again.
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_ET0 }>(p as *const i8)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

#[inline(never)]
fn write_columns(
    ci: &mut [std::mem::MaybeUninit<i32>],
    cj: &mut [std::mem::MaybeUninit<i32>],
    cs: &mut [std::mem::MaybeUninit<i32>],
    cd: &mut [std::mem::MaybeUninit<f64>],
    chunk: &Scratch,
    half: bool,
    ahead: bool,
) {
    let mut out = 0usize;
    let mut lo = 0usize;
    for (r, &hi) in chunk.run_end.iter().enumerate() {
        let shift = chunk.run_shift[r];
        let neg = [-shift[0], -shift[1], -shift[2]];
        for k in lo..hi {
            let a = chunk.atom[k] as i32;
            let b = chunk.js[k] as i32;
            let d = chunk.d2[k];
            // Every eighth row: eight rows are under a line of `i`, `j`,
            // and `dist2`, and a line and a half of `shift`.
            if ahead && out.is_multiple_of(8) {
                let at = out + AHEAD_ROWS;
                prefetch(ci.as_ptr().wrapping_add(at));
                prefetch(cj.as_ptr().wrapping_add(at));
                prefetch(cd.as_ptr().wrapping_add(at));
                prefetch(cs.as_ptr().wrapping_add(3 * at));
                prefetch(cs.as_ptr().wrapping_add(3 * at + 16));
            }
            if half {
                let (i, j, s) = if keep_half(a as usize, b as usize, shift) {
                    (a, b, shift)
                } else {
                    (b, a, neg)
                };
                ci[out].write(i);
                cj[out].write(j);
                cs[3 * out].write(s[0]);
                cs[3 * out + 1].write(s[1]);
                cs[3 * out + 2].write(s[2]);
                cd[out].write(d);
                out += 1;
            } else {
                ci[out].write(a);
                cj[out].write(b);
                cs[3 * out].write(shift[0]);
                cs[3 * out + 1].write(shift[1]);
                cs[3 * out + 2].write(shift[2]);
                cd[out].write(d);
                ci[out + 1].write(b);
                cj[out + 1].write(a);
                cs[3 * out + 3].write(neg[0]);
                cs[3 * out + 4].write(neg[1]);
                cs[3 * out + 5].write(neg[2]);
                cd[out + 1].write(d);
                out += 2;
            }
        }
        lo = hi;
    }
}

/// Full-width stores past the last hit stay inside this many extra slots.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const STORE_SLACK: usize = 16;

/// Worst-case hits kept in the scratch buffer. Larger blocks use the scalar walk.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const MAX_SCRATCH: usize = 1 << 20;

#[inline(never)]
fn write_full(
    dst: &mut [std::mem::MaybeUninit<Pair>],
    atom: &[u32],
    js: &[u32],
    d2: &[f64],
    shifts: &[[i32; 3]],
    ends: &[usize],
    ahead: bool,
) {
    let dp = dst.as_mut_ptr();
    let ap = atom.as_ptr();
    let jp = js.as_ptr();
    let yp = d2.as_ptr();
    let mut out = 0usize;
    let mut lo = 0usize;
    for (r, &hi) in ends.iter().enumerate() {
        let shift = shifts[r];
        let neg = [-shift[0], -shift[1], -shift[2]];
        for k in lo..hi {
            unsafe {
                let i = (*ap.add(k)) as usize;
                let j = (*jp.add(k)) as usize;
                let dist2 = *yp.add(k);
                if ahead {
                    // Two rows are 80 bytes: one prefetch would skip a
                    // line in five.
                    prefetch(dp.add(out).wrapping_add(AHEAD_ROWS));
                    prefetch(dp.add(out).wrapping_add(AHEAD_ROWS + 1));
                }
                (*dp.add(out)).write(Pair { i, j, shift, dist2 });
                (*dp.add(out + 1)).write(Pair {
                    i: j,
                    j: i,
                    shift: neg,
                    dist2,
                });
            }
            out += 2;
        }
        lo = hi;
    }
}

#[inline(never)]
fn write_half(
    dst: &mut [std::mem::MaybeUninit<Pair>],
    atom: &[u32],
    js: &[u32],
    d2: &[f64],
    shifts: &[[i32; 3]],
    ends: &[usize],
    ahead: bool,
) {
    let dp = dst.as_mut_ptr();
    let ap = atom.as_ptr();
    let jp = js.as_ptr();
    let yp = d2.as_ptr();
    let mut out = 0usize;
    let mut lo = 0usize;
    for (r, &hi) in ends.iter().enumerate() {
        let shift = shifts[r];
        let neg = [-shift[0], -shift[1], -shift[2]];
        for k in lo..hi {
            unsafe {
                let i = (*ap.add(k)) as usize;
                let j = (*jp.add(k)) as usize;
                let dist2 = *yp.add(k);
                if ahead {
                    prefetch(dp.add(out).wrapping_add(AHEAD_ROWS));
                }
                let pair = if keep_half(i, j, shift) {
                    Pair { i, j, shift, dist2 }
                } else {
                    Pair {
                        i: j,
                        j: i,
                        shift: neg,
                        dist2,
                    }
                };
                (*dp.add(out)).write(pair);
            }
            out += 1;
        }
        lo = hi;
    }
}

/// Word slots of a 40-byte `Pair`: `i`, `j`, `dist2`, and the first of
/// the two words that hold `shift` and its padding.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[derive(Clone, Copy)]
struct RowWords {
    /// Permute indices for four hits: eight rows, five registers.
    index: [[u64; 8]; 5],
    /// Dword permute indices for up to eight hits from two registers, one
    /// table of five registers per four hits.
    index32: [[[u32; 16]; 5]; 2],
    /// The same sources as `index32` for a half list, one row per hit in
    /// five registers for eight hits: `(i, j, S, d)` from table 0 and
    /// `(j, i, -S, d)` from table 1, picked per row by [`MIRROR32`].
    half32: [[[u32; 16]; 5]; 2],
    /// Buffered half rows, eight a time, from `[i0 .. i7, j0 .. j7]` and
    /// the eight distances: the dword of each row's `i`, `j`, and `dist2`
    /// in `rows_ij`, the dwords those fill in `rows_keep` (the high halves
    /// of `i` and `j` stay zero), and where `S` (dwords 0..3 of a source)
    /// or `-S` (dwords 3..6) go in `rows_s` and `rows_n` (dword 6, zero,
    /// elsewhere).
    rows_ij: [[u32; 16]; 5],
    rows_keep: [u16; 5],
    rows_s: [[u32; 16]; 5],
    rows_n: [[u32; 16]; 5],
}

/// For each set of mirrored hits among eight (bit `h` for hit `h`), the
/// dwords of each of the five registers of half-list rows that come from
/// the mirrored table: row `h` is words `5 h .. 5 h + 5`.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
static MIRROR32: [[u16; 5]; 256] = mirror_masks(10);

/// The same for the `shift` column, three dwords a row: the first 16
/// dwords in the low half, the next eight above them.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
static MIRROR3: [u32; 256] = {
    let m = mirror_masks(3);
    let mut out = [0u32; 256];
    let mut b = 0;
    while b < 256 {
        out[b] = m[b][0] as u32 | ((m[b][1] as u32 & 0xff) << 16);
        b += 1;
    }
    out
};

/// Dword masks of rows `dwords` dwords long, five 16-dword registers, for
/// every set of mirrored rows among eight.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
const fn mirror_masks(dwords: usize) -> [[u16; 5]; 256] {
    let mut out = [[0u16; 5]; 256];
    let mut b = 0;
    while b < 256 {
        let mut t = 0;
        while t < 80 {
            let row = t / dwords;
            if row < 8 && (b >> row) & 1 == 1 {
                out[b][t / 16] |= 1 << (t % 16);
            }
            t += 1;
        }
        b += 1;
    }
    out
}

#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
impl RowWords {
    /// `None` unless `Pair` is five whole words. The layout of a Rust
    /// struct is the compiler's choice, so it is read, not assumed.
    fn of_pair() -> Option<Self> {
        let p = Pair {
            i: 0,
            j: 0,
            shift: [0; 3],
            dist2: 0.0,
        };
        let base = &p as *const Pair as usize;
        let at = |a: usize| a - base;
        let off = [
            at(&p.i as *const usize as usize),
            at(&p.j as *const usize as usize),
            at(&p.dist2 as *const f64 as usize),
            at(&p.shift as *const [i32; 3] as usize),
        ];
        if std::mem::size_of::<Pair>() != 40 || off.iter().any(|o| o % 8 != 0) {
            return None;
        }
        let (wi, wj, wd, ws) = (off[0] / 8, off[1] / 8, off[2] / 8, off[3] / 8);
        let mut seen = [false; 5];
        for w in [wi, wj, wd, ws, ws + 1] {
            if w >= 5 || seen[w] {
                return None;
            }
            seen[w] = true;
        }
        // Sources: [a0 a1 a2 a3 b0 b1 b2 b3] then [d0 d1 d2 d3 S01 S2 N01 N2].
        // Row 2k is (a_k, b_k, S, d_k); row 2k + 1 is (b_k, a_k, -S, d_k).
        let mut index = [[0u64; 8]; 5];
        // Dword sources: [j0 .. j7, i, 0, s0, s1, s2, n0, n1, n2] then the
        // eight distances, two dwords each. Group `g` holds hits 4g..4g + 3.
        let mut index32 = [[[0u32; 16]; 5]; 2];
        for r in 0..8 {
            let (k, mirror) = ((r / 2) as u64, r % 2 == 1);
            let mut row = [0u64; 5];
            row[wi] = if mirror { 4 + k } else { k };
            row[wj] = if mirror { k } else { 4 + k };
            row[wd] = 8 + k;
            row[ws] = if mirror { 14 } else { 12 };
            row[ws + 1] = if mirror { 15 } else { 13 };
            for (w, &v) in row.iter().enumerate() {
                let t = 5 * r + w;
                index[t / 8][t % 8] = v;
            }
            for (g, table) in index32.iter_mut().enumerate() {
                let h = (4 * g + r / 2) as u32;
                let mut row = [[0u32; 2]; 5];
                row[wi] = if mirror { [h, 9] } else { [8, 9] };
                row[wj] = if mirror { [8, 9] } else { [h, 9] };
                row[wd] = [16 + 2 * h, 17 + 2 * h];
                row[ws] = if mirror { [13, 14] } else { [10, 11] };
                row[ws + 1] = if mirror { [15, 9] } else { [12, 9] };
                for (w, pair) in row.iter().enumerate() {
                    for (half, &v) in pair.iter().enumerate() {
                        let q = 10 * r + 2 * w + half;
                        table[q / 16][q % 16] = v;
                    }
                }
            }
        }
        // Half rows: row `h` is hit `h`, forward or mirrored.
        let mut half32 = [[[0u32; 16]; 5]; 2];
        for (side, table) in half32.iter_mut().enumerate() {
            let mirror = side == 1;
            for h in 0..8u32 {
                let mut row = [[0u32; 2]; 5];
                row[wi] = if mirror { [h, 9] } else { [8, 9] };
                row[wj] = if mirror { [8, 9] } else { [h, 9] };
                row[wd] = [16 + 2 * h, 17 + 2 * h];
                row[ws] = if mirror { [13, 14] } else { [10, 11] };
                row[ws + 1] = if mirror { [15, 9] } else { [12, 9] };
                for (w, pair) in row.iter().enumerate() {
                    for (half, &v) in pair.iter().enumerate() {
                        let q = 10 * h as usize + 2 * w + half;
                        table[q / 16][q % 16] = v;
                    }
                }
            }
        }
        let mut rows_ij = [[0u32; 16]; 5];
        let mut rows_keep = [0u16; 5];
        let mut rows_s = [[6u32; 16]; 5];
        let mut rows_n = [[6u32; 16]; 5];
        for h in 0..8u32 {
            let at = |w: usize, half: usize| {
                let q = 10 * h as usize + 2 * w + half;
                (q / 16, q % 16)
            };
            for (w, src) in [(wi, h), (wj, 8 + h)] {
                let (m, d) = at(w, 0);
                rows_ij[m][d] = src;
                rows_keep[m] |= 1 << d;
            }
            for half in 0..2 {
                let (m, d) = at(wd, half);
                rows_ij[m][d] = 16 + 2 * h + half as u32;
                rows_keep[m] |= 1 << d;
            }
            for (w, half, k) in [(ws, 0, 0u32), (ws, 1, 1), (ws + 1, 0, 2)] {
                let (m, d) = at(w, half);
                rows_s[m][d] = k;
                rows_n[m][d] = 3 + k;
            }
        }
        Some(Self {
            index,
            index32,
            half32,
            rows_ij,
            rows_keep,
            rows_s,
            rows_n,
        })
    }
}

/// `shift` as the two little-endian words of a row: `(s0, s1)` and `(s2, 0)`.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
fn shift_words(s: [i32; 3]) -> (u64, u64) {
    (
        u64::from(s[0] as u32) | (u64::from(s[1] as u32) << 32),
        u64::from(s[2] as u32),
    )
}

/// [`write_full`] four hits at a time: eight rows are five permutes of two
/// registers and five stores.
///
/// # Safety
/// AVX-512F is available, and `dst` holds two rows per hit of `chunk`.
#[allow(clippy::incompatible_msrv)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn write_full_avx512<const AHEAD: bool>(
    dst: *mut std::mem::MaybeUninit<Pair>,
    chunk: &Scratch,
    words: &RowWords,
) {
    use std::arch::x86_64::{
        __m128i, __m512i, _mm256_cvtepu32_epi64, _mm256_set_epi64x, _mm512_castsi256_si512,
        _mm512_inserti64x4, _mm512_loadu_si512, _mm512_permutex2var_epi64, _mm512_storeu_si512,
        _mm_loadu_si128,
    };
    let idx: [__m512i; 5] = [
        _mm512_loadu_si512(words.index[0].as_ptr() as *const _),
        _mm512_loadu_si512(words.index[1].as_ptr() as *const _),
        _mm512_loadu_si512(words.index[2].as_ptr() as *const _),
        _mm512_loadu_si512(words.index[3].as_ptr() as *const _),
        _mm512_loadu_si512(words.index[4].as_ptr() as *const _),
    ];
    let ap = chunk.atom.as_ptr();
    let jp = chunk.js.as_ptr();
    let dp = chunk.d2.as_ptr();
    let mut row = dst;
    let mut lo = 0usize;
    for (r, &hi) in chunk.run_end.iter().enumerate() {
        let shift = chunk.run_shift[r];
        let neg = [-shift[0], -shift[1], -shift[2]];
        let (s01, s2) = shift_words(shift);
        let (n01, n2) = shift_words(neg);
        let sh = _mm256_set_epi64x(n2 as i64, n01 as i64, s2 as i64, s01 as i64);
        let mut k = lo;
        while k + 4 <= hi {
            let a = _mm256_cvtepu32_epi64(_mm_loadu_si128(ap.add(k) as *const __m128i));
            let b = _mm256_cvtepu32_epi64(_mm_loadu_si128(jp.add(k) as *const __m128i));
            let ab = _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
            let d = _mm512_loadu_si512(dp.add(k) as *const _);
            let ds = _mm512_inserti64x4(d, sh, 1);
            let out = row as *mut u64;
            for (m, ix) in idx.iter().enumerate() {
                if AHEAD {
                    prefetch(out.add(8 * m).wrapping_add(5 * AHEAD_ROWS));
                }
                _mm512_storeu_si512(
                    out.add(8 * m) as *mut _,
                    _mm512_permutex2var_epi64(ab, *ix, ds),
                );
            }
            row = row.add(8);
            k += 4;
        }
        while k < hi {
            let i = *ap.add(k) as usize;
            let j = *jp.add(k) as usize;
            let dist2 = *dp.add(k);
            (*row).write(Pair { i, j, shift, dist2 });
            (*row.add(1)).write(Pair {
                i: j,
                j: i,
                shift: neg,
                dist2,
            });
            row = row.add(2);
            k += 1;
        }
        lo = hi;
    }
}

/// [`write_columns`] for a full list, eight hits (sixteen rows) at a time.
///
/// # Safety
/// AVX-512F is available, and the columns hold two rows per hit of
/// `chunk`; `cs` holds three values per row.
#[allow(clippy::incompatible_msrv)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn write_columns_avx512<const AHEAD: bool>(
    ci: &mut [std::mem::MaybeUninit<i32>],
    cj: &mut [std::mem::MaybeUninit<i32>],
    cs: &mut [std::mem::MaybeUninit<i32>],
    cd: &mut [std::mem::MaybeUninit<f64>],
    chunk: &Scratch,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm512_castsi256_si512, _mm512_loadu_pd, _mm512_loadu_si512,
        _mm512_permutex2var_epi32, _mm512_permutexvar_epi32, _mm512_permutexvar_pd,
        _mm512_setr_epi32, _mm512_setr_epi64, _mm512_storeu_pd, _mm512_storeu_si512,
    };
    // Row 2k is (a_k, b_k, S, d_k); row 2k + 1 is (b_k, a_k, -S, d_k).
    let ab = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    let ba = _mm512_setr_epi32(16, 0, 17, 1, 18, 2, 19, 3, 20, 4, 21, 5, 22, 6, 23, 7);
    let dup_lo = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    let dup_hi = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
    // Shift column of sixteen rows: (S, -S) eight times, 48 values.
    let pat = [
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3),
        _mm512_setr_epi32(4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1),
        _mm512_setr_epi32(2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5),
    ];
    let ap = chunk.atom.as_ptr();
    let jp = chunk.js.as_ptr();
    let dp = chunk.d2.as_ptr();
    let ip = ci.as_mut_ptr() as *mut i32;
    let jo = cj.as_mut_ptr() as *mut i32;
    let sp = cs.as_mut_ptr() as *mut i32;
    let dq = cd.as_mut_ptr() as *mut f64;
    let mut out = 0usize;
    let mut lo = 0usize;
    for (r, &hi) in chunk.run_end.iter().enumerate() {
        let s = chunk.run_shift[r];
        let six = [
            s[0], s[1], s[2], -s[0], -s[1], -s[2], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let src = _mm512_loadu_si512(six.as_ptr() as *const _);
        let sv = [
            _mm512_permutexvar_epi32(pat[0], src),
            _mm512_permutexvar_epi32(pat[1], src),
            _mm512_permutexvar_epi32(pat[2], src),
        ];
        let mut k = lo;
        while k + 8 <= hi {
            if AHEAD {
                let at = out + AHEAD_ROWS;
                prefetch(ip.wrapping_add(at));
                prefetch(jo.wrapping_add(at));
                prefetch(dq.wrapping_add(at));
                prefetch(dq.wrapping_add(at + 8));
                prefetch(sp.wrapping_add(3 * at));
                prefetch(sp.wrapping_add(3 * at + 16));
                prefetch(sp.wrapping_add(3 * at + 32));
            }
            let a = _mm512_castsi256_si512(_mm256_loadu_si256(ap.add(k) as *const __m256i));
            let b = _mm512_castsi256_si512(_mm256_loadu_si256(jp.add(k) as *const __m256i));
            _mm512_storeu_si512(ip.add(out) as *mut _, _mm512_permutex2var_epi32(a, ab, b));
            _mm512_storeu_si512(jo.add(out) as *mut _, _mm512_permutex2var_epi32(a, ba, b));
            let d = _mm512_loadu_pd(dp.add(k));
            _mm512_storeu_pd(dq.add(out), _mm512_permutexvar_pd(dup_lo, d));
            _mm512_storeu_pd(dq.add(out + 8), _mm512_permutexvar_pd(dup_hi, d));
            let so = sp.add(3 * out);
            _mm512_storeu_si512(so as *mut _, sv[0]);
            _mm512_storeu_si512(so.add(16) as *mut _, sv[1]);
            _mm512_storeu_si512(so.add(32) as *mut _, sv[2]);
            out += 16;
            k += 8;
        }
        while k < hi {
            let a = *ap.add(k) as i32;
            let b = *jp.add(k) as i32;
            let d = *dp.add(k);
            *ip.add(out) = a;
            *jo.add(out) = b;
            *dq.add(out) = d;
            *ip.add(out + 1) = b;
            *jo.add(out + 1) = a;
            *dq.add(out + 1) = d;
            let so = sp.add(3 * out);
            *so = s[0];
            *so.add(1) = s[1];
            *so.add(2) = s[2];
            *so.add(3) = -s[0];
            *so.add(4) = -s[1];
            *so.add(5) = -s[2];
            out += 2;
            k += 1;
        }
        lo = hi;
    }
}

/// [`write_half`] eight hits at a time: each register of rows is one
/// zero-masked permute of the hits' sides and distances, with `S` or `-S`
/// blended in per row.
///
/// # Safety
/// AVX-512F and AVX-512VL are available, and `dst` holds one row per hit
/// of `chunk`.
#[allow(clippy::incompatible_msrv)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline(never)]
unsafe fn write_half_avx512<const AHEAD: bool>(
    dst: *mut std::mem::MaybeUninit<Pair>,
    chunk: &Scratch,
    words: &RowWords,
) {
    use std::arch::x86_64::{
        __m256i, __m512i, _mm256_cmp_epu32_mask, _mm256_cmpeq_epi32_mask, _mm256_loadu_si256,
        _mm256_mask_blend_epi32, _mm512_castsi256_si512, _mm512_inserti64x4, _mm512_loadu_si512,
        _mm512_mask_blend_epi32, _mm512_maskz_permutex2var_epi32, _mm512_or_si512,
        _mm512_permutexvar_epi32, _mm512_setr_epi32, _mm512_storeu_si512, _MM_CMPINT_LT,
    };
    let load = |t: &[u32; 16]| _mm512_loadu_si512(t.as_ptr() as *const _);
    let ij: [__m512i; 5] = std::array::from_fn(|m| load(&words.rows_ij[m]));
    let ap = chunk.atom.as_ptr();
    let jp = chunk.js.as_ptr();
    let dp = chunk.d2.as_ptr();
    let mut out = 0usize;
    let mut lo = 0usize;
    for (r, &hi) in chunk.run_end.iter().enumerate() {
        let s = chunk.run_shift[r];
        let neg = [-s[0], -s[1], -s[2]];
        let self_fwd: u8 = if keep_half(0, 0, s) { 0xff } else { 0 };
        let six = _mm512_setr_epi32(
            s[0], s[1], s[2], neg[0], neg[1], neg[2], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let fs: [__m512i; 5] =
            std::array::from_fn(|m| _mm512_permutexvar_epi32(load(&words.rows_s[m]), six));
        let ns: [__m512i; 5] =
            std::array::from_fn(|m| _mm512_permutexvar_epi32(load(&words.rows_n[m]), six));
        let mut k = lo;
        while k + 8 <= hi {
            let a = _mm256_loadu_si256(ap.add(k) as *const __m256i);
            let b = _mm256_loadu_si256(jp.add(k) as *const __m256i);
            // Row `h` keeps (a_h, b_h, S) when a_h < b_h, or for an atom's
            // own image when the shift says so; otherwise (b_h, a_h, -S).
            let fwd = _mm256_cmp_epu32_mask::<_MM_CMPINT_LT>(a, b)
                | (_mm256_cmpeq_epi32_mask(a, b) & self_fwd);
            let sides = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_mask_blend_epi32(fwd, b, a)),
                _mm256_mask_blend_epi32(fwd, a, b),
            );
            let d = _mm512_loadu_si512(dp.add(k) as *const _);
            let pick = &MIRROR32[!fwd as usize];
            let row = dst.add(out) as *mut u64;
            for m in 0..5 {
                if AHEAD {
                    prefetch(row.add(8 * m).wrapping_add(5 * AHEAD_ROWS));
                }
                let v = _mm512_maskz_permutex2var_epi32(words.rows_keep[m], sides, ij[m], d);
                let sh = _mm512_mask_blend_epi32(pick[m], fs[m], ns[m]);
                _mm512_storeu_si512(row.add(8 * m) as *mut _, _mm512_or_si512(v, sh));
            }
            out += 8;
            k += 8;
        }
        while k < hi {
            let (i, j, dist2) = (*ap.add(k) as usize, *jp.add(k) as usize, *dp.add(k));
            let pair = if keep_half(i, j, s) {
                Pair {
                    i,
                    j,
                    shift: s,
                    dist2,
                }
            } else {
                Pair {
                    i: j,
                    j: i,
                    shift: neg,
                    dist2,
                }
            };
            (*dst.add(out)).write(pair);
            out += 1;
            k += 1;
        }
        lo = hi;
    }
}

/// [`write_columns`] for a half list, eight hits (eight rows) at a time:
/// one compare picks each hit's side, as in the tile kernel.
///
/// # Safety
/// AVX-512F and AVX-512VL are available, and the columns hold one row
/// per hit of `chunk`; `cs` holds three values per row.
#[allow(clippy::incompatible_msrv)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline(never)]
unsafe fn write_half_columns_avx512<const AHEAD: bool>(
    ci: &mut [std::mem::MaybeUninit<i32>],
    cj: &mut [std::mem::MaybeUninit<i32>],
    cs: &mut [std::mem::MaybeUninit<i32>],
    cd: &mut [std::mem::MaybeUninit<f64>],
    chunk: &Scratch,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_cmp_epu32_mask, _mm256_cmpeq_epi32_mask, _mm256_loadu_si256,
        _mm256_mask_blend_epi32, _mm256_storeu_si256, _mm512_castsi512_si256, _mm512_loadu_pd,
        _mm512_mask_blend_epi32, _mm512_permutexvar_epi32, _mm512_setr_epi32, _mm512_storeu_pd,
        _mm512_storeu_si512, _MM_CMPINT_LT,
    };
    let ap = chunk.atom.as_ptr();
    let jp = chunk.js.as_ptr();
    let dp = chunk.d2.as_ptr();
    let ip = ci.as_mut_ptr() as *mut i32;
    let jo = cj.as_mut_ptr() as *mut i32;
    let sp = cs.as_mut_ptr() as *mut i32;
    let dq = cd.as_mut_ptr() as *mut f64;
    let mut out = 0usize;
    let mut lo = 0usize;
    for (r, &hi) in chunk.run_end.iter().enumerate() {
        let s = chunk.run_shift[r];
        let neg = [-s[0], -s[1], -s[2]];
        let self_fwd: u8 = if keep_half(0, 0, s) { 0xff } else { 0 };
        let six = _mm512_setr_epi32(
            s[0], s[1], s[2], neg[0], neg[1], neg[2], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        // The shift column of eight rows, all S or all -S: dwords 0..16
        // and 16..24.
        let s_lo = _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0),
            six,
        );
        let n_lo = _mm512_permutexvar_epi32(
            _mm512_setr_epi32(3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3),
            six,
        );
        let s_hi = _mm512_castsi512_si256(_mm512_permutexvar_epi32(
            _mm512_setr_epi32(1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0),
            six,
        ));
        let n_hi = _mm512_castsi512_si256(_mm512_permutexvar_epi32(
            _mm512_setr_epi32(4, 5, 3, 4, 5, 3, 4, 5, 3, 3, 3, 3, 3, 3, 3, 3),
            six,
        ));
        let mut k = lo;
        while k + 8 <= hi {
            if AHEAD {
                let at = out + AHEAD_ROWS;
                prefetch(ip.wrapping_add(at));
                prefetch(jo.wrapping_add(at));
                prefetch(dq.wrapping_add(at));
                prefetch(sp.wrapping_add(3 * at));
                prefetch(sp.wrapping_add(3 * at + 16));
            }
            let a = _mm256_loadu_si256(ap.add(k) as *const __m256i);
            let b = _mm256_loadu_si256(jp.add(k) as *const __m256i);
            // Row `h` keeps (a_h, b_h, S) when a_h < b_h, or for an atom's
            // own image when the shift says so; otherwise (b_h, a_h, -S).
            let fwd = _mm256_cmp_epu32_mask::<_MM_CMPINT_LT>(a, b)
                | (_mm256_cmpeq_epi32_mask(a, b) & self_fwd);
            _mm256_storeu_si256(ip.add(out) as *mut _, _mm256_mask_blend_epi32(fwd, b, a));
            _mm256_storeu_si256(jo.add(out) as *mut _, _mm256_mask_blend_epi32(fwd, a, b));
            _mm512_storeu_pd(dq.add(out), _mm512_loadu_pd(dp.add(k)));
            let m3 = MIRROR3[!fwd as usize];
            _mm512_storeu_si512(
                sp.add(3 * out) as *mut _,
                _mm512_mask_blend_epi32(m3 as u16, s_lo, n_lo),
            );
            _mm256_storeu_si256(
                sp.add(3 * out + 16) as *mut _,
                _mm256_mask_blend_epi32((m3 >> 16) as u8, s_hi, n_hi),
            );
            out += 8;
            k += 8;
        }
        while k < hi {
            let (a, b, d) = (*ap.add(k), *jp.add(k), *dp.add(k));
            let (i, j, t) = if keep_half(a as usize, b as usize, s) {
                (a, b, s)
            } else {
                (b, a, neg)
            };
            *ip.add(out) = i as i32;
            *jo.add(out) = j as i32;
            *dq.add(out) = d;
            let so = sp.add(3 * out);
            *so = t[0];
            *so.add(1) = t[1];
            *so.add(2) = t[2];
            out += 1;
            k += 1;
        }
        lo = hi;
    }
}

/// Target runs of eight a bin needs before the tile kernel tests boxes:
/// with fewer, the bin stencil has already done most of the culling and
/// the box test costs more than it skips.
const CULL_RUNS: usize = 4;

/// Tests turn the box test off to compare against it, and count the
/// target runs it skips.
#[cfg(test)]
static NO_CULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static CULL_SKIPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn no_cull() -> bool {
    #[cfg(test)]
    return NO_CULL.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    false
}

/// Run `$body` with `$slot` at the first slot of every target run of
/// eight in `$block` whose [`Boxes`] entry comes within `$cut` (squared)
/// of the box of the source run of four holding slot `$s`, moved by
/// `($ox, $oy, $oz)`; in slot order. Eight target boxes are tested at a
/// time.
///
/// A source in the run, moved, lies inside the moved box (rounding is
/// monotonic), and each target lies inside its own box, so a pair's
/// relative distance is at least the box gap. `$cut` is the cutoff plus
/// twice the expansion margin, so a skipped run holds no lane the tile
/// kernel would keep, and the rows and their order are unchanged.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
macro_rules! near_runs {
    ($c:expr, $block:expr, $nvec:expr, $ox:expr, $oy:expr, $oz:expr, $cut:expr, $zero:expr,
     $s:expr, $slot:ident, $body:block) => {{
        use std::arch::x86_64::{
            _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_mask_cmp_pd_mask, _mm512_max_pd,
            _mm512_set1_pd, _mm512_sub_pd, _CMP_LT_OQ,
        };
        let g = $block.ig + ($s - $block.i_lo) / 4;
        let lo = [
            _mm512_set1_pd(*$c.gb[0].add(g) + $ox),
            _mm512_set1_pd(*$c.gb[1].add(g) + $oy),
            _mm512_set1_pd(*$c.gb[2].add(g) + $oz),
        ];
        let hi = [
            _mm512_set1_pd(*$c.gb[3].add(g) + $ox),
            _mm512_set1_pd(*$c.gb[4].add(g) + $oy),
            _mm512_set1_pd(*$c.gb[5].add(g) + $oz),
        ];
        let mut m0 = 0usize;
        while m0 < $nvec {
            let v = $block.jv + m0;
            let mut d2 = $zero;
            for ax in 0..3 {
                let gap = _mm512_max_pd(
                    _mm512_max_pd(
                        _mm512_sub_pd(_mm512_loadu_pd($c.vb[ax].add(v)), hi[ax]),
                        _mm512_sub_pd(lo[ax], _mm512_loadu_pd($c.vb[3 + ax].add(v))),
                    ),
                    $zero,
                );
                d2 = _mm512_fmadd_pd(gap, gap, d2);
            }
            let valid: u8 = if $nvec - m0 >= 8 {
                0xff
            } else {
                ((1u32 << ($nvec - m0)) - 1) as u8
            };
            let mut near: u8 = _mm512_mask_cmp_pd_mask(valid, d2, $cut, _CMP_LT_OQ);
            #[cfg(test)]
            CULL_SKIPS.fetch_add(
                (valid & !near).count_ones() as usize,
                std::sync::atomic::Ordering::Relaxed,
            );
            while near != 0 {
                let $slot = $block.j_lo + 8 * (m0 + near.trailing_zeros() as usize);
                near &= near - 1;
                $body
            }
            m0 += 8;
        }
    }};
}

/// Where the fused kernel writes: `Pair` rows as words, or four columns.
/// `n` is the row count so far. Each hit vector writes whole registers
/// past its last kept row; the next vector overwrites them, so every
/// buffer keeps [`FUSED_SLACK`] rows of room past `n`.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
struct FusedOut {
    rows: *mut u64,
    ci: *mut i32,
    cj: *mut i32,
    cs: *mut i32,
    cd: *mut f64,
    n: usize,
    /// Rows no store may reach: rows past it belong to another thread, so
    /// a full list's last registers before it are stored under a mask.
    limit: usize,
}

/// Mean atoms per bin under which one thread runs the tile inlined into
/// its block loop: with a few atoms a block, the call into the tile is
/// most of the block (256 atoms in the 18 Å cube, four a bin, 0.020 ->
/// 0.017 ms), while with full bins the tile's own register allocation is
/// a little better out of line.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
const INLINE_BLOCKS: usize = 8;

/// Where [`Plan::fused_into`] writes: room for `room` more rows past the
/// first `n`, on demand.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
trait FusedSink {
    fn room(&mut self, n: usize, room: usize) -> FusedOut;
}

#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
impl FusedSink for Vec<Pair> {
    fn room(&mut self, n: usize, room: usize) -> FusedOut {
        if self.capacity() - n < room {
            // Safety: the first `n` rows are written.
            unsafe { self.set_len(n) };
            self.reserve(room);
        }
        FusedOut {
            rows: self.as_mut_ptr() as *mut u64,
            ci: std::ptr::null_mut(),
            cj: std::ptr::null_mut(),
            cs: std::ptr::null_mut(),
            cd: std::ptr::null_mut(),
            n,
            limit: usize::MAX,
        }
    }
}

#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
impl FusedSink for PairColumns {
    fn room(&mut self, n: usize, room: usize) -> FusedOut {
        let cap = self
            .i
            .capacity()
            .min(self.j.capacity())
            .min(self.shift.capacity())
            .min(self.dist2.capacity());
        if cap - n < room {
            // Safety: the first `n` rows of every column are written.
            unsafe {
                self.i.set_len(n);
                self.j.set_len(n);
                self.shift.set_len(n);
                self.dist2.set_len(n);
            }
            self.i.reserve(room);
            self.j.reserve(room);
            self.shift.reserve(room);
            self.dist2.reserve(room);
        }
        FusedOut {
            rows: std::ptr::null_mut(),
            ci: self.i.as_mut_ptr(),
            cj: self.j.as_mut_ptr(),
            cs: self.shift.as_mut_ptr() as *mut i32,
            cd: self.dist2.as_mut_ptr(),
            n,
            limit: usize::MAX,
        }
    }
}

/// Counts rows: [`avx512_fused`] with `COUNT` writes nothing.
#[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
struct Counter;

#[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
impl FusedSink for Counter {
    fn room(&mut self, n: usize, _room: usize) -> FusedOut {
        FusedOut {
            rows: std::ptr::null_mut(),
            ci: std::ptr::null_mut(),
            cj: std::ptr::null_mut(),
            cs: std::ptr::null_mut(),
            cd: std::ptr::null_mut(),
            n,
            limit: usize::MAX,
        }
    }
}

/// Column slots below `limit`. Rows at `limit` and after belong to the
/// next thread, and a half-list tile must not store into them.
#[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
struct FixedCols {
    ci: *mut i32,
    cj: *mut i32,
    cs: *mut i32,
    cd: *mut f64,
    limit: usize,
}

#[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
impl FusedSink for FixedCols {
    fn room(&mut self, n: usize, _room: usize) -> FusedOut {
        FusedOut {
            rows: std::ptr::null_mut(),
            ci: self.ci,
            cj: self.cj,
            cs: self.cs,
            cd: self.cd,
            n,
            limit: self.limit,
        }
    }
}

/// The rows below `limit` of a buffer whose rows from `limit` on another
/// thread writes.
#[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
struct Fixed {
    rows: *mut u64,
    limit: usize,
}

#[cfg(all(target_arch = "x86_64", linkcell_avx512, feature = "parallel"))]
impl FusedSink for Fixed {
    fn room(&mut self, n: usize, _room: usize) -> FusedOut {
        FusedOut {
            rows: self.rows,
            ci: std::ptr::null_mut(),
            cj: std::ptr::null_mut(),
            cs: std::ptr::null_mut(),
            cd: std::ptr::null_mut(),
            n,
            limit: self.limit,
        }
    }
}

/// What [`avx512_fused`] does with its rows: write them with whole
/// registers, count them, or write them with the registers that would
/// pass the sink's limit stored under a mask.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
const PLAIN: u8 = 0;
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
const COUNT: u8 = 1;
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
const BOUNDED: u8 = 2;

/// Rows a hit vector may write past the last row it keeps.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
const FUSED_SLACK: usize = 16;

/// The AVX-512 tile kernel of [`avx512_scan`] with its list written in
/// place: `Pair` rows when `COLS` is false, the four columns when it is
/// true. Hit lanes are compressed, then four hits become eight rows (or
/// sixteen column entries) in whole registers; with `HALF`, each hit is
/// one row on the side [`keep_half`] keeps, so eight hits are five
/// registers. With `AHEAD`, each store first prefetches the line
/// [`AHEAD_ROWS`] rows on. `MODE` is [`PLAIN`], [`COUNT`] (rows counted,
/// nothing written), or [`BOUNDED`] (no store reaches `out.limit`).
///
/// # Safety
/// `block` indexes every column of `c`. Every buffer of `out` has room
/// for `out.n` plus every row of the block plus [`FUSED_SLACK`].
#[allow(clippy::incompatible_msrv)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f,avx512vl,popcnt,fma")]
#[inline]
unsafe fn avx512_fused<
    const COLS: bool,
    const INLINED: bool,
    const AHEAD: bool,
    const HALF: bool,
    const MODE: u8,
>(
    c: TileCols,
    cut2: f64,
    margin: f64,
    block: &Block,
    words: &RowWords,
    out: &mut FusedOut,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_cmp_epu32_mask, _mm256_cmpeq_epi32_mask, _mm256_loadu_si256,
        _mm256_mask_blend_epi32, _mm256_maskz_compress_epi32, _mm256_maskz_loadu_epi32,
        _mm256_set1_epi32, _mm256_storeu_si256, _mm512_add_pd, _mm512_castpd_si512,
        _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_loadu_pd, _mm512_loadu_si512,
        _mm512_mask_blend_epi32, _mm512_mask_cmp_pd_mask, _mm512_mask_set1_epi32,
        _mm512_mask_storeu_epi64, _mm512_maskz_compress_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd,
        _mm512_permutex2var_epi32, _mm512_permutexvar_epi32, _mm512_permutexvar_pd,
        _mm512_set1_epi32, _mm512_set1_pd, _mm512_setr_epi32, _mm512_setr_epi64, _mm512_storeu_pd,
        _mm512_storeu_si512, _mm512_sub_pd, _CMP_LT_OQ, _MM_CMPINT_LT,
    };
    let [sx, sy, sz] = block.shift;
    let [ox, oy, oz] = block.delta;
    let shift_s = block.shift_s;
    let neg = [-shift_s[0], -shift_s[1], -shift_s[2]];
    // Dwords 8..16 of the row source: the source id, a zero, S, and -S.
    let consts = _mm512_setr_epi32(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, shift_s[0], shift_s[1], shift_s[2], neg[0], neg[1], neg[2],
    );
    // Columns: row 2k is (i, j_k, S, d_k) and row 2k + 1 is (j_k, i, -S, d_k).
    let ij = _mm512_setr_epi32(0, 16, 0, 17, 0, 18, 0, 19, 0, 20, 0, 21, 0, 22, 0, 23);
    let ji = _mm512_setr_epi32(16, 0, 17, 0, 18, 0, 19, 0, 20, 0, 21, 0, 22, 0, 23, 0);
    let dup_lo = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    let dup_hi = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
    let six = [
        shift_s[0], shift_s[1], shift_s[2], neg[0], neg[1], neg[2], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let six = _mm512_loadu_si512(six.as_ptr() as *const _);
    let sv = [
        _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3),
            six,
        ),
        _mm512_permutexvar_epi32(
            _mm512_setr_epi32(4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1),
            six,
        ),
        _mm512_permutexvar_epi32(
            _mm512_setr_epi32(2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5),
            six,
        ),
    ];
    let cut_exact = _mm512_set1_pd(cut2);
    let mut n = out.n;
    // Half list: a target with the source's own index, which only a
    // periodic image of the source's own bin holds, keeps the forward row
    // exactly when `keep_half` does for this shift.
    let own_image = !block.tri && block.j_lo == block.i_lo;
    let self_fwd: u8 = if own_image && keep_half(0, 0, shift_s) {
        0xff
    } else {
        0
    };
    // The shift column of eight half rows, S or -S three dwords a row:
    // dwords 0..16 and 16..24 of each pattern.
    let (s_lo, n_lo, s_hi, n_hi) = (
        _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0),
            six,
        ),
        _mm512_permutexvar_epi32(
            _mm512_setr_epi32(3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3),
            six,
        ),
        _mm512_castsi512_si256(_mm512_permutexvar_epi32(
            _mm512_setr_epi32(1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0),
            six,
        )),
        _mm512_castsi512_si256(_mm512_permutexvar_epi32(
            _mm512_setr_epi32(4, 5, 3, 4, 5, 3, 4, 5, 3, 3, 3, 3, 3, 3, 3, 3),
            six,
        )),
    );

    macro_rules! emit {
        ($lo:expr, $iu:expr, $d2v:expr, $jids:expr) => {{
            let lo: u8 = $lo;
            let k = lo.count_ones() as usize;
            if MODE == COUNT {
                n += if HALF { k } else { 2 * k };
            } else {
                let dc = _mm512_maskz_compress_pd(lo, $d2v);
                let jc = _mm256_maskz_compress_epi32(lo, $jids);
                if HALF {
                    // Hit `h` keeps (i, j_h, S) when i < j_h, or for the source's
                    // own image when the shift says so; otherwise (j_h, i, -S).
                    let iv8 = _mm256_set1_epi32($iu as i32);
                    let mut fwd: u8 = _mm256_cmp_epu32_mask::<_MM_CMPINT_LT>(iv8, jc);
                    if self_fwd != 0 {
                        fwd |= _mm256_cmpeq_epi32_mask(iv8, jc);
                    }
                    let mir = !fwd;
                    if COLS {
                        if AHEAD {
                            let at = n + AHEAD_ROWS;
                            prefetch(out.ci.wrapping_add(at));
                            prefetch(out.cj.wrapping_add(at));
                            prefetch(out.cd.wrapping_add(at));
                            prefetch(out.cs.wrapping_add(3 * at));
                        }
                        let bi = _mm256_mask_blend_epi32(fwd, jc, iv8);
                        let bj = _mm256_mask_blend_epi32(fwd, iv8, jc);
                        let m3 = MIRROR3[mir as usize];
                        let slo = _mm512_mask_blend_epi32(m3 as u16, s_lo, n_lo);
                        let shi = _mm256_mask_blend_epi32((m3 >> 16) as u8, s_hi, n_hi);
                        // Eight-wide stores run past a short tail. Inside one
                        // thread the next tile overwrites that slack. On a
                        // split list the slack would land in the next thread's
                        // rows, so the last tiles copy only the `k` hits.
                        if MODE == BOUNDED && n + 8 > out.limit {
                            let mut ii = [0i32; 8];
                            let mut jj = [0i32; 8];
                            let mut dd = [0f64; 8];
                            let mut ss = [0i32; 24];
                            _mm256_storeu_si256(ii.as_mut_ptr() as *mut _, bi);
                            _mm256_storeu_si256(jj.as_mut_ptr() as *mut _, bj);
                            _mm512_storeu_pd(dd.as_mut_ptr(), dc);
                            _mm512_storeu_si512(ss.as_mut_ptr() as *mut _, slo);
                            _mm256_storeu_si256(ss.as_mut_ptr().add(16) as *mut _, shi);
                            let keep = k.min(out.limit.saturating_sub(n));
                            for h in 0..keep {
                                *out.ci.add(n + h) = ii[h];
                                *out.cj.add(n + h) = jj[h];
                                *out.cd.add(n + h) = dd[h];
                                let dst = out.cs.add(3 * (n + h));
                                *dst = ss[3 * h];
                                *dst.add(1) = ss[3 * h + 1];
                                *dst.add(2) = ss[3 * h + 2];
                            }
                        } else {
                            _mm256_storeu_si256(out.ci.add(n) as *mut _, bi);
                            _mm256_storeu_si256(out.cj.add(n) as *mut _, bj);
                            _mm512_storeu_pd(out.cd.add(n), dc);
                            _mm512_storeu_si512(out.cs.add(3 * n) as *mut _, slo);
                            _mm256_storeu_si256(out.cs.add(3 * n + 16) as *mut _, shi);
                        }
                    } else {
                        let at = out.rows.add(5 * n);
                        let a = _mm512_mask_blend_epi32(
                            0x00ff,
                            _mm512_mask_set1_epi32(consts, 0x0100, $iu as i32),
                            _mm512_castsi256_si512(jc),
                        );
                        let b = _mm512_castpd_si512(dc);
                        let pick = &MIRROR32[mir as usize];
                        let regs = (5 * k).div_ceil(8);
                        for m in 0..regs {
                            if AHEAD {
                                prefetch(at.add(8 * m).wrapping_add(5 * AHEAD_ROWS));
                            }
                            let ix = _mm512_mask_blend_epi32(
                                pick[m],
                                _mm512_loadu_si512(words.half32[0][m].as_ptr() as *const _),
                                _mm512_loadu_si512(words.half32[1][m].as_ptr() as *const _),
                            );
                            _mm512_storeu_si512(
                                at.add(8 * m) as *mut _,
                                _mm512_permutex2var_epi32(a, ix, b),
                            );
                        }
                    }
                    n += k;
                } else {
                    if COLS {
                        let at = n + AHEAD_ROWS;
                        if AHEAD {
                            prefetch(out.ci.wrapping_add(at));
                            prefetch(out.cj.wrapping_add(at));
                            prefetch(out.cd.wrapping_add(at));
                            prefetch(out.cs.wrapping_add(3 * at));
                        }
                        let iv = _mm512_set1_epi32($iu as i32);
                        let jz = _mm512_castsi256_si512(jc);
                        _mm512_storeu_si512(
                            out.ci.add(n) as *mut _,
                            _mm512_permutex2var_epi32(iv, ij, jz),
                        );
                        _mm512_storeu_si512(
                            out.cj.add(n) as *mut _,
                            _mm512_permutex2var_epi32(iv, ji, jz),
                        );
                        _mm512_storeu_pd(out.cd.add(n), _mm512_permutexvar_pd(dup_lo, dc));
                        let so = out.cs.add(3 * n);
                        _mm512_storeu_si512(so as *mut _, sv[0]);
                        if k > 2 {
                            if AHEAD {
                                prefetch(out.cs.wrapping_add(3 * at + 16));
                            }
                            _mm512_storeu_si512(so.add(16) as *mut _, sv[1]);
                        }
                        if k > 4 {
                            if AHEAD {
                                prefetch(out.cd.wrapping_add(at + 8));
                            }
                            _mm512_storeu_pd(out.cd.add(n + 8), _mm512_permutexvar_pd(dup_hi, dc));
                        }
                        if k > 5 {
                            if AHEAD {
                                prefetch(out.cs.wrapping_add(3 * at + 32));
                            }
                            _mm512_storeu_si512(so.add(32) as *mut _, sv[2]);
                        }
                    } else {
                        // Dword sources, as in [`RowWords::index32`]: the eight ids
                        // and this source's constants, then the eight distances, so
                        // both groups of four hits permute from the same pair.
                        let at = out.rows.add(5 * n);
                        let a = _mm512_mask_blend_epi32(
                            0x00ff,
                            _mm512_mask_set1_epi32(consts, 0x0100, $iu as i32),
                            _mm512_castsi256_si512(jc),
                        );
                        let b = _mm512_castpd_si512(dc);
                        if MODE == BOUNDED && n + 2 * k + 2 > out.limit {
                            // Whole registers reach up to six words past the rows,
                            // into another thread's: store only the rows' words.
                            for g in 0..2 {
                                let words_left = (10 * k).saturating_sub(40 * g);
                                for (m, ix) in words.index32[g].iter().enumerate() {
                                    let valid = words_left.saturating_sub(8 * m).min(8);
                                    if valid == 0 {
                                        break;
                                    }
                                    _mm512_mask_storeu_epi64(
                                        at.add(40 * g + 8 * m) as *mut _,
                                        ((1u32 << valid) - 1) as u8,
                                        _mm512_permutex2var_epi32(
                                            a,
                                            _mm512_loadu_si512(ix.as_ptr() as *const _),
                                            b,
                                        ),
                                    );
                                }
                            }
                        } else {
                            // Two rows per hit are ten words: only the registers that
                            // hold them, so a lone hit takes two stores, not five.
                            let regs = if k >= 4 { 5 } else { (10 * k).div_ceil(8) };
                            for (m, ix) in words.index32[0].iter().enumerate().take(regs) {
                                if AHEAD {
                                    prefetch(at.add(8 * m).wrapping_add(5 * AHEAD_ROWS));
                                }
                                _mm512_storeu_si512(
                                    at.add(8 * m) as *mut _,
                                    _mm512_permutex2var_epi32(
                                        a,
                                        _mm512_loadu_si512(ix.as_ptr() as *const _),
                                        b,
                                    ),
                                );
                            }
                            if k > 4 {
                                let at = at.add(40);
                                let regs = if k >= 8 {
                                    5
                                } else {
                                    (10 * (k - 4)).div_ceil(8)
                                };
                                for (m, ix) in words.index32[1].iter().enumerate().take(regs) {
                                    if AHEAD {
                                        prefetch(at.add(8 * m).wrapping_add(5 * AHEAD_ROWS));
                                    }
                                    _mm512_storeu_si512(
                                        at.add(8 * m) as *mut _,
                                        _mm512_permutex2var_epi32(
                                            a,
                                            _mm512_loadu_si512(ix.as_ptr() as *const _),
                                            b,
                                        ),
                                    );
                                }
                            }
                        }
                    }
                    n += 2 * k;
                }
            }
        }};
    }
    // Direct `dx * dx + dy * dy + dz * dz` for the lanes `load!` just read.
    // Separate multiply and add, same association as [`Walk::scan_scalar`].
    macro_rules! direct_vec {
        ($s:expr, $slot:expr, $tm:expr) => {{
            let s = $s;
            let px = *c.x.add(s) - sx;
            let py = *c.y.add(s) - sy;
            let pz = *c.z.add(s) - sz;
            let (bx, by, bz) = (_mm512_set1_pd(px), _mm512_set1_pd(py), _mm512_set1_pd(pz));
            let (jx, jy, jz) = if $tm == 0xff {
                (
                    _mm512_loadu_pd(c.x.add($slot)),
                    _mm512_loadu_pd(c.y.add($slot)),
                    _mm512_loadu_pd(c.z.add($slot)),
                )
            } else {
                (
                    _mm512_maskz_loadu_pd($tm, c.x.add($slot)),
                    _mm512_maskz_loadu_pd($tm, c.y.add($slot)),
                    _mm512_maskz_loadu_pd($tm, c.z.add($slot)),
                )
            };
            let dx = _mm512_sub_pd(jx, bx);
            let dy = _mm512_sub_pd(jy, by);
            let dz = _mm512_sub_pd(jz, bz);
            _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                _mm512_mul_pd(dz, dz),
            )
        }};
    }
    // One exact distance, the same products as the scalar walk. The
    // expanded box test used to run first and then recompute this.
    macro_rules! lanes {
        ($s:expr, $slot:expr, $tm:expr, $jids:expr) => {{
            let d2v = direct_vec!($s, $slot, $tm);
            let lo: u8 = _mm512_mask_cmp_pd_mask($tm, d2v, cut_exact, _CMP_LT_OQ);
            if lo != 0 {
                let iu = *c.id.add($s);
                emit!(lo, iu, d2v, $jids);
            }
        }};
    }
    macro_rules! load {
        ($slot:expr, $j_hi:expr) => {{
            let slot = $slot;
            if slot + 8 <= $j_hi {
                (0xffu8, _mm256_loadu_si256(c.id.add(slot) as *const __m256i))
            } else {
                let tm: u8 = ((1u32 << ($j_hi - slot)) - 1) as u8;
                (
                    tm,
                    _mm256_maskz_loadu_epi32(tm, c.id.add(slot) as *const i32),
                )
            }
        }};
    }
    let j_hi = block.j_hi;
    let nvec = (j_hi - block.j_lo).div_ceil(8);
    // Hits of one source stay together, in slot order, which is the
    // scalar walk's order. A run of four sources shares one target load.
    // The bin coordinates are three columns, and reading them once per
    // source misses L1 once a bin leaves the 48 KB data cache. Hits are
    // buffered, then written source by source, so the rows stay in order.
    // A bin longer than the buffer keeps the one-source loop.
    const QUAD: usize = 4;
    const QUAD_CAP: usize = 192;
    let quad = !block.tri && block.i_hi - block.i_lo >= QUAD && j_hi - block.j_lo <= QUAD_CAP;
    let cull_box = !block.tri && c.cull && nvec >= CULL_RUNS;
    /// One target run against `ns` sources. Distances use the same
    /// products as [`direct_vec`].
    macro_rules! quad_hits {
        ($s0:expr, $ns:expr, $slot:expr, $cnt:expr, $idb:expr, $d2b:expr) => {{
            let slot = $slot;
            let (tm, jx, jy, jz, jids) = if slot + 8 <= j_hi {
                (
                    0xffu8,
                    _mm512_loadu_pd(c.x.add(slot)),
                    _mm512_loadu_pd(c.y.add(slot)),
                    _mm512_loadu_pd(c.z.add(slot)),
                    _mm256_loadu_si256(c.id.add(slot) as *const __m256i),
                )
            } else {
                let tm: u8 = ((1u32 << (j_hi - slot)) - 1) as u8;
                (
                    tm,
                    _mm512_maskz_loadu_pd(tm, c.x.add(slot)),
                    _mm512_maskz_loadu_pd(tm, c.y.add(slot)),
                    _mm512_maskz_loadu_pd(tm, c.z.add(slot)),
                    _mm256_maskz_loadu_epi32(tm, c.id.add(slot) as *const i32),
                )
            };
            for k in 0..$ns {
                let sk = $s0 + k;
                let px = *c.x.add(sk) - sx;
                let py = *c.y.add(sk) - sy;
                let pz = *c.z.add(sk) - sz;
                let dx = _mm512_sub_pd(jx, _mm512_set1_pd(px));
                let dy = _mm512_sub_pd(jy, _mm512_set1_pd(py));
                let dz = _mm512_sub_pd(jz, _mm512_set1_pd(pz));
                let d2v = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                    _mm512_mul_pd(dz, dz),
                );
                let lo: u8 = _mm512_mask_cmp_pd_mask(tm, d2v, cut_exact, _CMP_LT_OQ);
                if lo != 0 {
                    let knt = lo.count_ones() as usize;
                    let at = $cnt[k];
                    _mm512_storeu_pd(
                        ($d2b[k].as_mut_ptr() as *mut f64).add(at),
                        _mm512_maskz_compress_pd(lo, d2v),
                    );
                    _mm256_storeu_si256(
                        ($idb[k].as_mut_ptr() as *mut i32).add(at) as *mut _,
                        _mm256_maskz_compress_epi32(lo, jids),
                    );
                    $cnt[k] = at + knt;
                }
            }
        }};
    }
    macro_rules! quad_flush {
        ($s0:expr, $ns:expr, $cnt:expr, $idb:expr, $d2b:expr) => {{
            for k in 0..$ns {
                let iu = *c.id.add($s0 + k);
                let mut h = 0usize;
                while h < $cnt[k] {
                    let m = ($cnt[k] - h).min(8);
                    let d2v = _mm512_loadu_pd(($d2b[k].as_ptr() as *const f64).add(h));
                    let jids = _mm256_loadu_si256(
                        ($idb[k].as_ptr() as *const i32).add(h) as *const __m256i
                    );
                    let mask = ((1u32 << m) - 1) as u8;
                    emit!(mask, iu, d2v, jids);
                    h += m;
                }
            }
        }};
    }
    if quad && cull_box {
        let cut_box = _mm512_set1_pd(cut2 + 2.0 * margin);
        let zero = std::arch::x86_64::_mm512_setzero_pd();
        let mut s = block.i_lo;
        while s + QUAD <= block.i_hi {
            let mut cnt = [0usize; QUAD];
            // Written before they are read. Zeroing them would be a second
            // store stream the size of the bin.
            let mut idb = [std::mem::MaybeUninit::<[i32; QUAD_CAP + 8]>::uninit(); QUAD];
            let mut d2b = [std::mem::MaybeUninit::<[f64; QUAD_CAP + 8]>::uninit(); QUAD];
            near_runs!(c, block, nvec, ox, oy, oz, cut_box, zero, s, slot, {
                quad_hits!(s, QUAD, slot, cnt, idb, d2b);
            });
            quad_flush!(s, QUAD, cnt, idb, d2b);
            s += QUAD;
        }
        for s in s..block.i_hi {
            near_runs!(c, block, nvec, ox, oy, oz, cut_box, zero, s, slot, {
                let (tm, jids) = load!(slot, j_hi);
                lanes!(s, slot, tm, jids);
            });
        }
    } else if cull_box {
        let cut_box = _mm512_set1_pd(cut2 + 2.0 * margin);
        let zero = std::arch::x86_64::_mm512_setzero_pd();
        for s in block.i_lo..block.i_hi {
            near_runs!(c, block, nvec, ox, oy, oz, cut_box, zero, s, slot, {
                let (tm, jids) = load!(slot, j_hi);
                lanes!(s, slot, tm, jids);
            });
        }
    } else if quad {
        let mut s = block.i_lo;
        while s + QUAD <= block.i_hi {
            let mut cnt = [0usize; QUAD];
            let mut idb = [std::mem::MaybeUninit::<[i32; QUAD_CAP + 8]>::uninit(); QUAD];
            let mut d2b = [std::mem::MaybeUninit::<[f64; QUAD_CAP + 8]>::uninit(); QUAD];
            let mut slot = block.j_lo;
            while slot < j_hi {
                quad_hits!(s, QUAD, slot, cnt, idb, d2b);
                slot += 8;
            }
            quad_flush!(s, QUAD, cnt, idb, d2b);
            s += QUAD;
        }
        for s in s..block.i_hi {
            let mut slot = block.j_lo;
            while slot < j_hi {
                let (tm, jids) = load!(slot, j_hi);
                lanes!(s, slot, tm, jids);
                slot += 8;
            }
        }
    } else if !block.tri {
        for s in block.i_lo..block.i_hi {
            let mut slot = block.j_lo;
            while slot < j_hi {
                let (tm, jids) = load!(slot, j_hi);
                lanes!(s, slot, tm, jids);
                slot += 8;
            }
        }
    } else {
        for s in block.i_lo..block.i_hi {
            let mut slot = s + 1;
            while slot < j_hi {
                let (tm, jids) = load!(slot, j_hi);
                lanes!(s, slot, tm, jids);
                slot += 8;
            }
        }
    }
    out.n = n;
}

#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
impl Plan {
    fn tile_cols(&self) -> TileCols {
        TileCols::of(&self.grid)
    }

    /// `visit(block)` for the home block and every partner of each bin in
    /// `c_lo..c_hi`, in bin order.
    fn each_block_in(&self, c_lo: usize, c_hi: usize, mut visit: impl FnMut(&Block)) {
        for cell in c_lo..c_hi {
            let lo = self.grid.offsets[cell];
            let hi = self.grid.offsets[cell + 1];
            if lo == hi {
                continue;
            }
            if hi - lo >= 2 {
                visit(&Block {
                    i_lo: lo,
                    i_hi: hi,
                    j_lo: lo,
                    j_hi: hi,
                    shift_s: [0, 0, 0],
                    shift: [0.0; 3],
                    delta: [0.0; 3],
                    tri: true,
                    jv: self.grid.boxes.vstart[cell],
                    ig: self.grid.boxes.gstart[cell],
                });
            }
            let (p0, p1) = (self.partners.off[cell], self.partners.off[cell + 1]);
            for p in &self.partners.items[p0..p1] {
                let (j_lo, j_hi) = (self.grid.offsets[p.jc], self.grid.offsets[p.jc + 1]);
                if j_lo == j_hi {
                    continue;
                }
                visit(&Block {
                    i_lo: lo,
                    i_hi: hi,
                    j_lo,
                    j_hi,
                    shift_s: p.shift_s,
                    shift: p.shift,
                    delta: p.delta,
                    tri: false,
                    jv: self.grid.boxes.vstart[p.jc],
                    ig: self.grid.boxes.gstart[cell],
                });
            }
        }
    }

    /// Rows a block can add, plus the unkept registers past them.
    fn block_room<const HALF: bool>(block: &Block) -> usize {
        let pairs = (block.i_hi - block.i_lo) * (block.j_hi - block.j_lo);
        if HALF {
            pairs + FUSED_SLACK
        } else {
            2 * pairs + FUSED_SLACK
        }
    }

    /// Rows to reserve before the tile kernel writes, from the walk's
    /// estimate; a short estimate grows block by block.
    fn fused_guess(&self) -> usize {
        let hits = self.walk().guess_hits(self.grid.atoms());
        if self.half {
            hits + FUSED_SLACK
        } else {
            2 * hits + FUSED_SLACK
        }
    }

    /// [`Plan::fused`]: clear `out`, then write every row into it from the
    /// tile kernel.
    fn fused_pairs(&self, words: &RowWords, out: &mut Vec<Pair>) -> Result<(), Error> {
        let _timer = crate::pop::JobTimer::new();
        let guess = self.fused_guess();
        room_for(out, pairs_to_hold(guess))?;
        let ahead = ahead(guess, std::mem::size_of::<Pair>());
        let n = self.fused_sink::<false, _>(words, out, ahead);
        // Safety: every row below `n` is written.
        unsafe { out.set_len(n) };
        Ok(())
    }

    /// [`pairs_within_count`]: the tile's row count, with no row stored.
    #[cfg(feature = "parallel")]
    fn count_rows(&self, words: &RowWords) -> usize {
        let mut counter = Counter;
        let all = (0, self.grid.offsets.len() - 1, 0);
        if self.half {
            self.fused_side::<false, true, COUNT, _>(words, &mut counter, false, all)
        } else {
            self.fused_side::<false, false, COUNT, _>(words, &mut counter, false, all)
        }
    }

    /// The tile kernel over every block into `sink`, for a full or a half
    /// list: inlined into its block loop when bins are sparse, and
    /// prefetching ahead of its stores when `ahead`. Returns the rows
    /// written.
    fn fused_sink<const COLS: bool, S: FusedSink>(
        &self,
        words: &RowWords,
        sink: &mut S,
        ahead: bool,
    ) -> usize {
        let all = (0, self.grid.offsets.len() - 1, 0);
        if self.half {
            self.fused_side::<COLS, true, PLAIN, S>(words, sink, ahead, all)
        } else {
            self.fused_side::<COLS, false, PLAIN, S>(words, sink, ahead, all)
        }
    }

    /// [`Plan::fused_sink`] for one kind of list, over the bins `range.0`
    /// up to `range.1` from row `range.2`, in [`avx512_fused`]'s `MODE`.
    fn fused_side<const COLS: bool, const HALF: bool, const MODE: u8, S: FusedSink>(
        &self,
        words: &RowWords,
        sink: &mut S,
        ahead: bool,
        range: (usize, usize, usize),
    ) -> usize {
        let cols = self.tile_cols();
        let inline = self.grid.atoms() < INLINE_BLOCKS * (self.grid.offsets.len() - 1);
        let r = range;
        // Safety: AVX-512 was detected for this plan.
        unsafe {
            match (inline, ahead) {
                (true, false) => {
                    self.fused_into::<COLS, false, HALF, MODE, S>(cols, words, sink, r)
                }
                (true, true) => self.fused_into::<COLS, true, HALF, MODE, S>(cols, words, sink, r),
                (false, false) => {
                    self.fused_blocks::<COLS, false, HALF, MODE, S>(cols, words, sink, r)
                }
                (false, true) => {
                    self.fused_blocks::<COLS, true, HALF, MODE, S>(cols, words, sink, r)
                }
            }
        }
    }

    /// [`Plan::each_block_in`] with the tile kernel out of line.
    ///
    /// # Safety
    /// AVX-512F, AVX-512VL, POPCNT, and FMA are available.
    unsafe fn fused_blocks<
        const COLS: bool,
        const AHEAD: bool,
        const HALF: bool,
        const MODE: u8,
        S: FusedSink,
    >(
        &self,
        cols: TileCols,
        words: &RowWords,
        sink: &mut S,
        (c_lo, c_hi, n0): (usize, usize, usize),
    ) -> usize {
        let mut n = n0;
        self.each_block_in(c_lo, c_hi, |block| {
            let mut fo = sink.room(n, Self::block_room::<HALF>(block));
            // Safety: the sink has room for `n` plus the block plus the
            // slack, and the features are the caller's.
            unsafe {
                avx512_fused::<COLS, false, AHEAD, HALF, MODE>(
                    cols,
                    self.cut2,
                    self.margin,
                    block,
                    words,
                    &mut fo,
                )
            };
            n = fo.n;
        });
        n
    }

    /// The block loop of [`Plan::fused_sink`] for sparse bins, compiled
    /// with the tile's target features so the tile inlines into it:
    /// [`Plan::each_block_in`]'s order, the home block of each bin and then
    /// its partners.
    ///
    /// # Safety
    /// AVX-512F, AVX-512VL, POPCNT, and FMA are available.
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "avx512f,avx512vl,popcnt,fma")]
    unsafe fn fused_into<
        const COLS: bool,
        const AHEAD: bool,
        const HALF: bool,
        const MODE: u8,
        S: FusedSink,
    >(
        &self,
        cols: TileCols,
        words: &RowWords,
        sink: &mut S,
        (c_lo, c_hi, n0): (usize, usize, usize),
    ) -> usize {
        let mut n = n0;
        for cell in c_lo..c_hi {
            let (lo, hi) = (self.grid.offsets[cell], self.grid.offsets[cell + 1]);
            if lo == hi {
                continue;
            }
            let (p0, p1) = (self.partners.off[cell], self.partners.off[cell + 1]);
            for q in p0..=p1 {
                let block = if q == p0 {
                    if hi - lo < 2 {
                        continue;
                    }
                    Block {
                        i_lo: lo,
                        i_hi: hi,
                        j_lo: lo,
                        j_hi: hi,
                        shift_s: [0, 0, 0],
                        shift: [0.0; 3],
                        delta: [0.0; 3],
                        tri: true,
                        jv: self.grid.boxes.vstart[cell],
                        ig: self.grid.boxes.gstart[cell],
                    }
                } else {
                    let p = &self.partners.items[q - 1];
                    let (j_lo, j_hi) = (self.grid.offsets[p.jc], self.grid.offsets[p.jc + 1]);
                    if j_lo == j_hi {
                        continue;
                    }
                    Block {
                        i_lo: lo,
                        i_hi: hi,
                        j_lo,
                        j_hi,
                        shift_s: p.shift_s,
                        shift: p.shift,
                        delta: p.delta,
                        tri: false,
                        jv: self.grid.boxes.vstart[p.jc],
                        ig: self.grid.boxes.gstart[cell],
                    }
                };
                let mut fo = sink.room(n, Self::block_room::<HALF>(&block));
                // Safety: the sink has room for `n` plus the block plus the
                // slack, and the features are the caller's.
                avx512_fused::<COLS, true, AHEAD, HALF, MODE>(
                    cols,
                    self.cut2,
                    self.margin,
                    &block,
                    words,
                    &mut fo,
                );
                n = fo.n;
            }
        }
        n
    }

    /// Several threads and a half list of columns. The tile writes eight
    /// rows even when fewer hits remain, so the fill uses [`BOUNDED`].
    #[cfg(feature = "parallel")]
    fn fused_split_columns(&self) -> Option<RowWords> {
        if self.threads > 1 && self.half && self.path == Path::Avx512 && self.images.is_empty() {
            RowWords::of_pair()
        } else {
            None
        }
    }

    /// Several threads, a full list, and AVX-512: each thread counts the
    /// rows of its bins, then writes them from the tile kernel in place.
    #[cfg(feature = "parallel")]
    fn fused_split(&self) -> Option<RowWords> {
        if self.threads > 1 && !self.half && self.path == Path::Avx512 && self.images.is_empty() {
            RowWords::of_pair()
        } else {
            None
        }
    }

    /// The first row of each range of bins in `ranges`, then the total,
    /// counted on one thread a range.
    #[cfg(feature = "parallel")]
    fn fused_offsets(&self, words: &RowWords, ranges: &[(usize, usize)]) -> Vec<usize> {
        let counts: Vec<usize> = rayon::broadcast(|ctx| {
            ranges.get(ctx.index()).map_or(0, |&(lo, hi)| {
                let _timer = crate::pop::JobTimer::new();
                if self.half {
                    self.fused_side::<false, true, COUNT, _>(
                        words,
                        &mut Counter,
                        false,
                        (lo, hi, 0),
                    )
                } else {
                    self.fused_side::<false, false, COUNT, _>(
                        words,
                        &mut Counter,
                        false,
                        (lo, hi, 0),
                    )
                }
            })
        });
        let mut off = Vec::with_capacity(ranges.len() + 1);
        off.push(0usize);
        for c in counts.iter().take(ranges.len()) {
            off.push(off[off.len() - 1] + c);
        }
        off
    }

    /// The rows of `ranges[t]` at `off[t]..off[t + 1]` of `base`, written
    /// from the tile kernel on thread `t`.
    ///
    /// # Safety
    /// `base` holds `off[ranges.len()]` rows.
    #[cfg(feature = "parallel")]
    unsafe fn fused_fill(
        &self,
        words: &RowWords,
        base: RowPtr<Pair>,
        ranges: &[(usize, usize)],
        off: &[usize],
    ) {
        #[cfg(test)]
        FUSED_FILLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        rayon::broadcast(|ctx| {
            let t = ctx.index();
            if let Some(&(lo, hi)) = ranges.get(t) {
                let _timer = crate::pop::JobTimer::new();
                let mut sink = Fixed {
                    rows: base.ptr() as *mut u64,
                    limit: off[t + 1],
                };
                let ahead = ahead(off[t + 1] - off[t], std::mem::size_of::<Pair>());
                let n = self.fused_side::<false, false, BOUNDED, _>(
                    words,
                    &mut sink,
                    ahead,
                    (lo, hi, off[t]),
                );
                debug_assert_eq!(n, off[t + 1]);
            }
        });
    }

    /// Half-list columns, several threads: count each bin range, then write
    /// it from the tile kernel. The last tiles of a range store only the
    /// hits that belong to that range.
    ///
    /// # Safety
    /// Every column of `cols` holds `off[ranges.len()]` rows.
    #[cfg(feature = "parallel")]
    unsafe fn fused_fill_columns(
        &self,
        words: &RowWords,
        cols: ColumnPtrs,
        ranges: &[(usize, usize)],
        off: &[usize],
    ) {
        #[cfg(test)]
        FUSED_FILLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        rayon::broadcast(|ctx| {
            let t = ctx.index();
            if let Some(&(lo, hi)) = ranges.get(t) {
                let _timer = crate::pop::JobTimer::new();
                let mut sink = FixedCols {
                    ci: cols.i.ptr(),
                    cj: cols.j.ptr(),
                    cs: cols.shift.ptr(),
                    cd: cols.d2.ptr(),
                    limit: off[t + 1],
                };
                let ahead = ahead(off[t + 1] - off[t], COLUMN_BYTES);
                let n = self.fused_side::<true, true, BOUNDED, _>(
                    words,
                    &mut sink,
                    ahead,
                    (lo, hi, off[t]),
                );
                debug_assert_eq!(n, off[t + 1]);
            }
        });
    }

    /// [`Plan::fused`] into four columns.
    fn fused_columns(&self, out: &mut PairColumns) -> Result<(), Error> {
        let _timer = crate::pop::JobTimer::new();
        let words = match RowWords::of_pair() {
            Some(w) => w,
            None => return self.search().fill_columns(out),
        };
        let guess = self.fused_guess();
        if !columns_fit(guess) {
            return self.search().fill_columns(out);
        }
        out.room_for(guess)?;
        let n = self.fused_sink::<true, _>(&words, out, ahead(guess, COLUMN_BYTES));
        // Safety: every row below `n` is written in every column.
        unsafe {
            out.i.set_len(n);
            out.j.set_len(n);
            out.shift.set_len(n);
            out.dist2.set_len(n);
        }
        Ok(())
    }
}

impl Walk<'_> {
    fn scan_block(&self, scratch: &mut Scratch, block: &Block) {
        if block.i_lo >= block.i_hi || block.j_lo >= block.j_hi {
            return;
        }
        let ns = block.i_hi - block.i_lo;
        let span = block.j_hi - block.j_lo;
        // A tile of four by eight is slower than the scalar loop when the
        // bin holds one or two atoms. Ice at 3.5 Å and the 4096-atom water
        // cell are in that regime; the wide tile stays for fuller bins.
        if span < 8 || ns < 4 || ns > MAX_SCRATCH / span {
            self.scan_scalar(scratch, block);
            return;
        }
        let before = scratch.js.len();
        scratch.reserve_more(ns * span + STORE_SLACK);
        match self.path {
            #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
            Path::Avx512 => {
                let cols = TileCols::of(self.grid);
                // Safety: `select` returned AVX-512, so F, VL, POPCNT, and FMA are on.
                unsafe {
                    avx512_scan(cols, self.cut2, self.margin, block, scratch);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => {
                let cols = TileCols::of(self.grid);
                // Safety: `select` returned AVX2, so AVX2 and FMA are on.
                unsafe {
                    wide::avx2_scan(cols, self.cut2, self.margin, block, scratch);
                }
            }
            #[cfg(target_arch = "aarch64")]
            Path::Neon => {
                let cols = TileCols::of(self.grid);
                // Safety: NEON is baseline on aarch64, and `select` returned it.
                unsafe {
                    wide::neon_scan(cols, self.cut2, self.margin, block, scratch);
                }
            }
            _ => {
                self.scan_scalar(scratch, block);
                return;
            }
        }
        scratch.note(before, block.shift_s);
    }

    fn scan_scalar(&self, scratch: &mut Scratch, block: &Block) {
        let mut before = scratch.js.len();
        let sx = block.shift[0];
        let sy = block.shift[1];
        let sz = block.shift[2];
        for s in block.i_lo..block.i_hi {
            let j_lo = if block.tri { s + 1 } else { block.j_lo };
            if j_lo >= block.j_hi {
                continue;
            }
            let c = &self.grid.coords;
            let i = c.id[s];
            let px = c.x[s] - sx;
            let py = c.y[s] - sy;
            let pz = c.z[s] - sz;
            for slot in j_lo..block.j_hi {
                let dx = c.x[slot] - px;
                let dy = c.y[slot] - py;
                let dz = c.z[slot] - pz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < self.cut2 {
                    let j = c.id[slot];
                    if j == i && block.shift_s == [0, 0, 0] {
                        continue;
                    }
                    scratch.push(i, j, d2);
                }
            }
            // One bin can hold more pairs than a count may keep.
            if scratch.js.len() >= scratch.ask_at {
                scratch.note(before, block.shift_s);
                self.tell(scratch);
                before = scratch.js.len();
            }
        }
        scratch.note(before, block.shift_s);
    }

    fn tell(&self, scratch: &mut Scratch) {
        if let Some(count) = self.count {
            scratch.tell(count);
        }
    }

    fn append_cell(&self, scratch: &mut Scratch, cell: usize) {
        let lo = self.grid.offsets[cell];
        let hi = self.grid.offsets[cell + 1];
        if lo == hi {
            return;
        }
        if hi - lo >= 2 {
            self.scan_block(
                scratch,
                &Block {
                    i_lo: lo,
                    i_hi: hi,
                    j_lo: lo,
                    j_hi: hi,
                    shift_s: [0, 0, 0],
                    shift: [0.0; 3],
                    delta: [0.0; 3],
                    tri: true,
                    jv: self.grid.boxes.vstart[cell],
                    ig: self.grid.boxes.gstart[cell],
                },
            );
        }
        if let Some(stencil) = &self.partners.far {
            let each = stencil.each(self.grid, cell, |partner| {
                self.append_partner(scratch, cell, &partner);
                Ok(())
            });
            debug_assert!(each.is_ok());
            return;
        }
        let p0 = self.partners.off[cell];
        let p1 = self.partners.off[cell + 1];
        for partner in &self.partners.items[p0..p1] {
            self.append_partner(scratch, cell, partner);
        }
    }

    #[inline(always)]
    fn append_partner(&self, scratch: &mut Scratch, cell: usize, partner: &Partner) {
        let (j_lo, j_hi) = (
            self.grid.offsets[partner.jc],
            self.grid.offsets[partner.jc + 1],
        );
        if j_lo == j_hi {
            return;
        }
        self.scan_block(
            scratch,
            &Block {
                i_lo: self.grid.offsets[cell],
                i_hi: self.grid.offsets[cell + 1],
                j_lo,
                j_hi,
                shift_s: partner.shift_s,
                shift: partner.shift,
                delta: partner.delta,
                tri: false,
                jv: self.grid.boxes.vstart[partner.jc],
                ig: self.grid.boxes.gstart[cell],
            },
        );
        if scratch.js.len() >= scratch.ask_at {
            self.tell(scratch);
        }
    }

    /// Ideal-gas hit count for `n_src` sources, with a quarter more.
    /// A denser shell grows the buffer.
    fn guess_hits(&self, n_src: usize) -> usize {
        let w = self.grid.widths;
        let full = (w[0] * w[1] * w[2]).max(1.0e-30);
        let radius = self.cut2.sqrt();
        let shell = 4.1887902047863905 * radius * radius * radius;
        let n = self.grid.atoms().max(1) as f64;
        // A rank's atoms fill a block of bins, not the whole cell. The
        // gas count uses that block's volume, so the row buffer covers
        // the list on the first allocation.
        let volume = full * self.occupied_fraction();
        let neighbors = (n * shell / volume).ceil().max(1.0).min(n);
        ((n_src as f64) * neighbors * 0.5 * 1.25) as usize
    }

    /// Share of the cell that holds at least one atom, from the bin
    /// bounding box. One means the atoms span every axis.
    fn occupied_fraction(&self) -> f64 {
        let nx = self.grid.n[0];
        let ny = self.grid.n[1];
        let nz = self.grid.n[2];
        if nx <= 0 || ny <= 0 || nz <= 0 {
            return 1.0;
        }
        let ncell = (nx as usize) * (ny as usize) * (nz as usize);
        let off = &self.grid.offsets;
        if off.len() != ncell + 1 {
            return 1.0;
        }
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        let mut any = false;
        for c in 0..ncell {
            if off[c + 1] == off[c] {
                continue;
            }
            any = true;
            let ix = (c % nx as usize) as i32;
            let iy = ((c / nx as usize) % ny as usize) as i32;
            let iz = (c / (nx as usize * ny as usize)) as i32;
            min[0] = min[0].min(ix);
            min[1] = min[1].min(iy);
            min[2] = min[2].min(iz);
            max[0] = max[0].max(ix);
            max[1] = max[1].max(iy);
            max[2] = max[2].max(iz);
        }
        if !any {
            return 1.0;
        }
        let span = [
            (max[0] - min[0] + 1) as f64 / f64::from(nx),
            (max[1] - min[1] + 1) as f64 / f64::from(ny),
            (max[2] - min[2] + 1) as f64 / f64::from(nz),
        ];
        (span[0] * span[1] * span[2]).clamp(1.0 / ncell as f64, 1.0)
    }

    /// Search the bins `start..end` into `hits`.
    fn fill_range(&self, hits: &mut Scratch, start: usize, end: usize) {
        let _timer = crate::pop::JobTimer::new();
        // Every block changes the lengths of the columns. On this thread's
        // stack they share no cache line with another thread's.
        let mut scratch = std::mem::take(hits);
        let n_src = self.grid.offsets[end] - self.grid.offsets[start];
        let guess = self.guess_hits(n_src);
        match self.count {
            Some(count) => {
                // Hits that will not be kept need no room.
                let all = self.guess_hits(self.grid.atoms());
                let kept = !count.tally.past(all);
                scratch.clear_for(if kept { guess } else { 2 * Tally::STEP });
                scratch.ask_at = Tally::STEP;
            }
            None => scratch.clear_for(guess),
        }
        for cell in start..end {
            self.append_cell(&mut scratch, cell);
        }
        *hits = scratch;
    }

    /// Hits by cell range: with several threads, thread `k` searches
    /// range `k`, so the writer on that thread reads its own cache.
    fn collect(&self, threads: usize) -> Hits {
        let ncell = self.grid.offsets.len() - 1;
        #[cfg(feature = "parallel")]
        if threads > 1 && ncell > 1 {
            let ranges = cell_ranges(&self.grid.offsets, threads * knobs::chunks());
            if ranges.len() > 1 {
                let mut hits = Hits::take(ranges.len());
                if ranges.len() <= crate::pool_width() {
                    let bufs =
                        RowPtr(hits.bufs.as_mut_ptr() as *mut std::mem::MaybeUninit<Scratch>);
                    rayon::broadcast(|ctx| {
                        let t = ctx.index();
                        if let Some(&(start, end)) = ranges.get(t) {
                            // Safety: every range has a buffer, and thread
                            // `t` alone touches buffer `t`.
                            let hits = unsafe { &mut *bufs.ptr().add(t) };
                            self.fill_range(hits, start, end);
                        }
                    });
                } else {
                    use rayon::prelude::*;
                    hits.bufs
                        .par_iter_mut()
                        .zip(&ranges)
                        .for_each(|(hits, &(start, end))| self.fill_range(hits, start, end));
                }
                return hits;
            }
        }
        let _ = threads;
        let mut hits = Hits::take(1);
        self.fill_range(&mut hits.bufs[0], 0, ncell);
        hits
    }
}

#[cfg(feature = "parallel")]
fn cell_ranges(offsets: &[usize], threads: usize) -> Vec<(usize, usize)> {
    let ncell = offsets.len() - 1;
    if ncell == 0 {
        return Vec::new();
    }
    let threads = threads.max(1).min(ncell);
    if threads == 1 {
        return vec![(0, ncell)];
    }
    let total = offsets[ncell];
    if total == 0 {
        return vec![(0, ncell)];
    }
    let mut ranges = Vec::with_capacity(threads);
    let mut start = 0usize;
    for t in 1..threads {
        let target = total * t / threads;
        let mut end = start;
        while end < ncell && offsets[end] < target {
            end += 1;
        }
        if end == start {
            end = (start + 1).min(ncell);
        }
        if end <= start {
            break;
        }
        ranges.push((start, end));
        start = end;
    }
    if start < ncell {
        ranges.push((start, ncell));
    }
    ranges
}

/// Slot columns one wide tile reads, and the [`Boxes`] of its runs.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy)]
struct TileCols {
    x: *const f64,
    y: *const f64,
    z: *const f64,
    rx: *const f64,
    ry: *const f64,
    rz: *const f64,
    r2: *const f64,
    id: *const u32,
    cull: bool,
    vb: [*const f64; 6],
    gb: [*const f64; 6],
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl TileCols {
    fn of(grid: &Grid) -> Self {
        let c = &grid.coords;
        let b = &grid.boxes;
        TileCols {
            x: c.x.as_ptr(),
            y: c.y.as_ptr(),
            z: c.z.as_ptr(),
            rx: c.rx.as_ptr(),
            ry: c.ry.as_ptr(),
            rz: c.rz.as_ptr(),
            r2: c.r2.as_ptr(),
            id: c.id.as_ptr(),
            cull: b.on,
            vb: std::array::from_fn(|k| b.v[k].as_ptr()),
            gb: std::array::from_fn(|k| b.g[k].as_ptr()),
        }
    }
}

/// # Safety
/// `block` indexes every column of `c`. `scratch` has room for every
/// pair in the block plus [`STORE_SLACK`] slots.
///
/// A source `p` in the block, moved by `block.delta`, is `p'` relative
/// to the target bin's corner. Each lane forms
/// `t = |r_q|^2 - 2 r_q . p'` with three fused multiply-adds, and that
/// `t` only decides the screen. A lane within `margin` of `cut2` is
/// recomputed one at a time. Every stored value is the direct
/// `|q - (p - S)|^2` of [`Walk::scan_scalar`], separate multiply and add.
#[allow(clippy::incompatible_msrv)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f,avx512vl,popcnt,fma")]
#[inline(never)]
unsafe fn avx512_scan(c: TileCols, cut2: f64, margin: f64, block: &Block, scratch: &mut Scratch) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_maskz_compress_epi32, _mm256_maskz_loadu_epi32,
        _mm256_set1_epi32, _mm256_storeu_si256, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd,
        _mm512_mask_cmp_pd_mask, _mm512_maskz_compress_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd,
        _mm512_set1_pd, _mm512_storeu_pd, _mm512_sub_pd, _CMP_LT_OQ,
    };
    let atom_p = scratch.atom.as_mut_ptr();
    let js_p = scratch.js.as_mut_ptr();
    let d2_p = scratch.d2.as_mut_ptr();
    let mut n = scratch.js.len();
    let [sx, sy, sz] = block.shift;
    let [ox, oy, oz] = block.delta;
    let cut_lo = _mm512_set1_pd(cut2 - margin);
    let cut_hi = cut2 + margin;

    // Lanes of one source the expanded form cannot decide: the direct
    // formula, one lane at a time.
    macro_rules! direct {
        ($s:expr, $slot:expr, $mask:expr) => {{
            let s = $s;
            let iu = *c.id.add(s);
            let px = *c.x.add(s) - sx;
            let py = *c.y.add(s) - sy;
            let pz = *c.z.add(s) - sz;
            let mut bits: u32 = u32::from($mask);
            while bits != 0 {
                let slot = $slot + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let dx = *c.x.add(slot) - px;
                let dy = *c.y.add(slot) - py;
                let dz = *c.z.add(slot) - pz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < cut2 {
                    atom_p.add(n).write(iu);
                    js_p.add(n).write(*c.id.add(slot));
                    d2_p.add(n).write(d2);
                    n += 1;
                }
            }
        }};
    }
    // A source: its id lane, -2 p', |p'|^2, and the threshold on `t`.
    macro_rules! source {
        ($s:expr) => {{
            let s = $s;
            let px = *c.rx.add(s) + ox;
            let py = *c.ry.add(s) + oy;
            let pz = *c.rz.add(s) + oz;
            let pp = px * px + py * py + pz * pz;
            (
                _mm256_set1_epi32(*c.id.add(s) as i32),
                _mm512_set1_pd(-2.0 * px),
                _mm512_set1_pd(-2.0 * py),
                _mm512_set1_pd(-2.0 * pz),
                _mm512_set1_pd(pp),
                _mm512_set1_pd(cut_hi - pp),
            )
        }};
    }
    // Hit lanes are compressed in a register and stored at full width.
    // Lanes past the hit count are scratch that the next store or
    // `finish` overwrites; `STORE_SLACK` keeps them inside capacity.
    // The occupants of a mesh are distinct atoms, so a zero-shift block
    // never pairs an atom with itself: the home cell starts at `s + 1`
    // and every partner is another bin.
    // Direct `dx * dx + dy * dy + dz * dz` for the lanes `load!` just read.
    macro_rules! direct_vec {
        ($s:expr, $slot:expr, $tm:expr) => {{
            let s = $s;
            let px = *c.x.add(s) - sx;
            let py = *c.y.add(s) - sy;
            let pz = *c.z.add(s) - sz;
            let (bx, by, bz) = (_mm512_set1_pd(px), _mm512_set1_pd(py), _mm512_set1_pd(pz));
            let (jx, jy, jz) = if $tm == 0xff {
                (
                    _mm512_loadu_pd(c.x.add($slot)),
                    _mm512_loadu_pd(c.y.add($slot)),
                    _mm512_loadu_pd(c.z.add($slot)),
                )
            } else {
                (
                    _mm512_maskz_loadu_pd($tm, c.x.add($slot)),
                    _mm512_maskz_loadu_pd($tm, c.y.add($slot)),
                    _mm512_maskz_loadu_pd($tm, c.z.add($slot)),
                )
            };
            let dx = _mm512_sub_pd(jx, bx);
            let dy = _mm512_sub_pd(jy, by);
            let dz = _mm512_sub_pd(jz, bz);
            _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                _mm512_mul_pd(dz, dz),
            )
        }};
    }
    macro_rules! lanes {
        ($s:expr, $slot:expr, $tm:expr, $src:expr, $jx:expr, $jy:expr, $jz:expr, $jr:expr, $jids:expr) => {{
            let (iv, ax, ay, az, pp, thr) = $src;
            let t = _mm512_fmadd_pd(
                $jz,
                az,
                _mm512_fmadd_pd($jy, ay, _mm512_fmadd_pd($jx, ax, $jr)),
            );
            let hi: u8 = _mm512_mask_cmp_pd_mask($tm, t, thr, _CMP_LT_OQ);
            if hi != 0 {
                let d2_exp = _mm512_add_pd(t, pp);
                let lo: u8 = _mm512_mask_cmp_pd_mask(hi, d2_exp, cut_lo, _CMP_LT_OQ);
                if lo == hi {
                    let d2v = direct_vec!($s, $slot, $tm);
                    _mm512_storeu_pd(d2_p.add(n), _mm512_maskz_compress_pd(lo, d2v));
                    _mm256_storeu_si256(
                        js_p.add(n) as *mut __m256i,
                        _mm256_maskz_compress_epi32(lo, $jids),
                    );
                    _mm256_storeu_si256(atom_p.add(n) as *mut __m256i, iv);
                    n += lo.count_ones() as usize;
                } else {
                    direct!($s, $slot, hi);
                }
            }
        }};
    }
    macro_rules! load {
        ($slot:expr, $j_hi:expr) => {{
            let slot = $slot;
            if slot + 8 <= $j_hi {
                (
                    0xffu8,
                    _mm512_loadu_pd(c.rx.add(slot)),
                    _mm512_loadu_pd(c.ry.add(slot)),
                    _mm512_loadu_pd(c.rz.add(slot)),
                    _mm512_loadu_pd(c.r2.add(slot)),
                    _mm256_loadu_si256(c.id.add(slot) as *const __m256i),
                )
            } else {
                let tm: u8 = ((1u32 << ($j_hi - slot)) - 1) as u8;
                (
                    tm,
                    _mm512_maskz_loadu_pd(tm, c.rx.add(slot)),
                    _mm512_maskz_loadu_pd(tm, c.ry.add(slot)),
                    _mm512_maskz_loadu_pd(tm, c.rz.add(slot)),
                    _mm512_maskz_loadu_pd(tm, c.r2.add(slot)),
                    _mm256_maskz_loadu_epi32(tm, c.id.add(slot) as *const i32),
                )
            }
        }};
    }

    let j_hi = block.j_hi;
    let nvec = (j_hi - block.j_lo).div_ceil(8);
    // One source at a time, then its targets in slot order. That is the
    // scalar walk's order. Four sources at once would interleave hits.
    let cull_box = !block.tri && c.cull && nvec >= CULL_RUNS;
    if cull_box {
        let cut_box = _mm512_set1_pd(cut2 + 2.0 * margin);
        let zero = std::arch::x86_64::_mm512_setzero_pd();
        for s in block.i_lo..block.i_hi {
            let s0 = source!(s);
            near_runs!(c, block, nvec, ox, oy, oz, cut_box, zero, s, slot, {
                let (tm, jx, jy, jz, jr, jids) = load!(slot, j_hi);
                lanes!(s, slot, tm, s0, jx, jy, jz, jr, jids);
            });
        }
    } else if !block.tri {
        for s in block.i_lo..block.i_hi {
            let s0 = source!(s);
            let mut slot = block.j_lo;
            while slot < j_hi {
                let (tm, jx, jy, jz, jr, jids) = load!(slot, j_hi);
                lanes!(s, slot, tm, s0, jx, jy, jz, jr, jids);
                slot += 8;
            }
        }
    } else {
        for s in block.i_lo..block.i_hi {
            let s0 = source!(s);
            let mut slot = s + 1;
            while slot < j_hi {
                let (tm, jx, jy, jz, jr, jids) = load!(slot, j_hi);
                lanes!(s, slot, tm, s0, jx, jy, jz, jr, jids);
                slot += 8;
            }
        }
    }
    scratch.finish(n);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cell;

    /// A skewed basis of an ordinary lattice still lists its pairs, and
    /// every shift is written in that basis.
    #[test]
    fn a_skewed_basis_lists_pairs_in_its_own_shifts() {
        let a = [4.1, 0.3, 0.0];
        let b = [4.1e7, 3.0e6 + 6.0, 0.0];
        let c = [0.0, 0.0, 7.0];
        let skewed = Cell::from_vectors(a, b, c, [0.0; 3]).unwrap();
        let plain = Cell::from_vectors(a, [0.0, 6.0, 0.0], c, [0.0; 3]).unwrap();
        let xyz = [[0.0, 0.0, 0.0], [1.0, 0.5, 0.2], [0.4, 2.0, 1.0]];
        let cutoff = 5.0;
        // b = 1e7 a + [0, 6, 0], so a plain shift (x, y, z) is the
        // skewed shift (x - 1e7 y, y, z).
        let to_skewed = |s: [i32; 3]| [s[0] - 10_000_000 * s[1], s[1], s[2]];
        for half in [false, true] {
            let got = pairs_within(&xyz, &skewed, cutoff, None, None, half).unwrap();
            let want = pairs_within(&xyz, &plain, cutoff, None, None, false).unwrap();
            let mut expect: Vec<_> = want
                .iter()
                .map(|p| (p.i, p.j, to_skewed(p.shift), p.dist2))
                .filter(|&(i, j, s, _)| !half || keep_half(i, j, s))
                .collect();
            let mut have: Vec<_> = got.iter().map(|p| (p.i, p.j, p.shift, p.dist2)).collect();
            expect.sort_by_key(|x| (x.0, x.1, x.2));
            have.sort_by_key(|x| (x.0, x.1, x.2));
            assert_eq!(have.len(), expect.len(), "half {half}");
            for (h, e) in have.iter().zip(expect.iter()) {
                assert_eq!((h.0, h.1, h.2), (e.0, e.1, e.2), "half {half}");
                assert!((h.3 - e.3).abs() < 1.0e-6, "half {half} {} {}", h.3, e.3);
            }
            assert_eq!(
                pairs_within_count(&xyz, &skewed, cutoff, None, None, half).unwrap(),
                have.len()
            );
            let mut cols = PairColumns::default();
            pairs_within_columns(&xyz, &skewed, cutoff, None, None, half, &mut cols).unwrap();
            let mut col_rows: Vec<_> = (0..cols.len())
                .map(|t| (cols.i[t] as usize, cols.j[t] as usize, cols.shift[t]))
                .collect();
            col_rows.sort_unstable();
            let keys: Vec<_> = have.iter().map(|h| (h.0, h.1, h.2)).collect();
            assert_eq!(col_rows, keys, "half {half}");
            let found = search(&xyz, skewed.h(), &skewed, cutoff, None, None, half).unwrap();
            let mut again = PairColumns::default();
            found.fill_columns(&mut again).unwrap();
            let mut found_rows: Vec<_> = (0..again.len())
                .map(|t| (again.i[t] as usize, again.j[t] as usize, again.shift[t]))
                .collect();
            found_rows.sort_unstable();
            assert_eq!(found_rows, keys, "half {half}");
            let mut query = crate::PbcQuery::periodic(cutoff);
            query.half = half;
            let mut csr = crate::PairCsr::default();
            crate::pairs_within_csr(&xyz, &skewed, &query, true, &mut csr).unwrap();
            let mut plain_csr = crate::PairCsr::default();
            crate::pairs_within_csr(&xyz, &plain, &query, true, &mut plain_csr).unwrap();
            assert_eq!(csr.offsets, plain_csr.offsets, "half {half}");
            for i in 0..xyz.len() {
                let lo = csr.offsets[i] as usize;
                let hi = csr.offsets[i + 1] as usize;
                let mut got_row = csr.cols[lo..hi].to_vec();
                let mut want_row = plain_csr.cols[lo..hi].to_vec();
                got_row.sort_unstable();
                want_row.sort_unstable();
                assert_eq!(got_row, want_row, "half {half} row {i}");
            }
            let grid = crate::RowGrid::build(&xyz, &skewed, &query).unwrap();
            let mut grid_rows = Vec::new();
            grid.for_rows(0..xyz.len(), half, |row| {
                grid_rows.push((row.i, row.j, row.shift));
            })
            .unwrap();
            grid_rows.sort_unstable();
            assert_eq!(grid_rows, keys, "half {half}");
        }
    }

    /// The half-vector pair is undecided in the caller basis.
    /// The row grid still lists it, and the squared distance stays finite.
    #[test]
    fn an_undecided_pair_stays_on_the_row_grid() {
        let cell = Cell::from_vectors(
            [4.1, 0.3, 0.0],
            [4.1e7, 3.0e6 + 6.0, 0.0],
            [0.0, 0.0, 7.0],
            [0.0; 3],
        )
        .unwrap();
        let xyz = [[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]];
        let marked = cell.try_displacement_euclidean(xyz[0], xyz[1]);
        assert!(marked.is_err(), "{marked:?}");
        let kept = cell.displacement_euclidean(xyz[0], xyz[1]);
        let kept2 = kept[0] * kept[0] + kept[1] * kept[1] + kept[2] * kept[2];
        assert!(kept2.is_finite(), "{kept:?}");
        let query = crate::PbcQuery::periodic(5.0);
        let grid = crate::RowGrid::build(&xyz, &cell, &query).unwrap();
        let mut rows = Vec::new();
        grid.for_rows(0..xyz.len(), false, |row| {
            rows.push((row.i, row.j, row.shift, row.dist2));
        })
        .unwrap();
        assert!(
            rows.iter().any(|row| (row.3 - kept2).abs() < 1.0e-6),
            "kept {kept2} rows {rows:?}"
        );
        let listed = pairs_within(&xyz, &cell, 5.0, None, None, false).unwrap();
        let mut from_grid: Vec<_> = rows.iter().map(|row| (row.0, row.1, row.2)).collect();
        let mut from_pairs: Vec<_> = listed
            .iter()
            .map(|pair| (pair.i, pair.j, pair.shift))
            .collect();
        from_grid.sort_unstable();
        from_pairs.sort_unstable();
        assert_eq!(from_grid, from_pairs);
    }

    /// Above `isize::MAX` bytes the vector refuses, and no allocator is
    /// asked. Just below it the allocator refuses: 2^63 bytes exceed every
    /// address space.
    #[test]
    fn a_refused_reservation_is_out_of_memory() {
        let mut buf: Vec<u64> = Vec::new();
        assert_eq!(try_hold(&mut buf, usize::MAX), Err(Error::OutOfMemory));
        let most = isize::MAX as usize / std::mem::size_of::<u64>();
        // The optimizer may drop a reservation that nothing reads.
        // black_box keeps that reservation in a release build.
        assert_eq!(
            try_hold(std::hint::black_box(&mut buf), most),
            Err(Error::OutOfMemory)
        );
        assert_eq!(buf.capacity(), 0);
        assert_eq!(try_hold(&mut buf, 3), Ok(()));
        assert!(buf.capacity() >= 3);
    }

    #[test]
    fn tight_cluster_matches_brute_force() {
        // Every pair sits inside the cutoff, and the box is large, so the
        // ideal-gas row estimate is a handful. The walk still has to
        // return the full list. 520 is above the parallel split.
        let n = 520usize;
        let mut xyz = vec![[0.0f64; 3]; n];
        let g = 9i32;
        let mut k = 0usize;
        'fill: for z in 0..g {
            for y in 0..g {
                for x in 0..g {
                    if k >= n {
                        break 'fill;
                    }
                    xyz[k] = [x as f64 * 0.05, y as f64 * 0.05, z as f64 * 0.05];
                    k += 1;
                }
            }
        }
        let sim = Cell::ortho(80.0, 80.0, 80.0).unwrap();
        let cutoff = 2.0;
        let cut2 = cutoff * cutoff;
        let mut brute: Vec<(usize, usize, f64)> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = xyz[j][0] - xyz[i][0];
                let dy = xyz[j][1] - xyz[i][1];
                let dz = xyz[j][2] - xyz[i][2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < cut2 {
                    brute.push((i, j, d2));
                    brute.push((j, i, d2));
                }
            }
        }
        brute.sort_by_key(|a| (a.0, a.1));
        let run = || pairs_within(&xyz, &sim, cutoff, None, None, false).unwrap();
        #[cfg(feature = "parallel")]
        let got = {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            pool.install(run)
        };
        #[cfg(not(feature = "parallel"))]
        let got = run();
        let mut rows: Vec<(usize, usize, f64)> = got.iter().map(|p| (p.i, p.j, p.dist2)).collect();
        rows.sort_by_key(|a| (a.0, a.1));
        assert_eq!(rows.len(), n * (n - 1));
        assert_eq!(rows.len(), brute.len());
        for (got_row, brute_row) in rows.iter().zip(brute.iter()) {
            assert_eq!(got_row.0, brute_row.0);
            assert_eq!(got_row.1, brute_row.1);
            assert!((got_row.2 - brute_row.2).abs() < 1e-9);
        }
    }

    /// Run `f` on a pool of `threads` workers.
    fn on_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        #[cfg(feature = "parallel")]
        {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(f)
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = threads;
            f()
        }
    }

    fn row_keys(rows: &[Pair]) -> Vec<(usize, usize, [i32; 3], u64)> {
        let mut k: Vec<_> = rows
            .iter()
            .map(|p| (p.i, p.j, p.shift, p.dist2.to_bits()))
            .collect();
        k.sort();
        k
    }

    #[test]
    fn one_thread_and_eight_write_the_same_rows() {
        // 1000 jittered points: the one-thread call writes rows straight
        // from the tile kernel, the eight-thread call buffers hits first.
        let sim = Cell::ortho(18.0, 17.0, 19.0).unwrap();
        let mut xyz = Vec::new();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for iz in 0..10 {
            for iy in 0..10 {
                for ix in 0..10 {
                    xyz.push([
                        (ix as f64 + 0.3 * next()) * 1.8,
                        (iy as f64 + 0.3 * next()) * 1.7,
                        (iz as f64 + 0.3 * next()) * 1.9,
                    ]);
                }
            }
        }
        for half in [false, true] {
            let one = on_threads(1, || {
                pairs_within(&xyz, &sim, 4.0, None, None, half).unwrap()
            });
            let eight = on_threads(8, || {
                pairs_within(&xyz, &sim, 4.0, None, None, half).unwrap()
            });
            assert_eq!(row_keys(&one), row_keys(&eight), "half={half}");
            let mut c1 = PairColumns::default();
            let mut c8 = PairColumns::default();
            on_threads(1, || {
                pairs_within_columns(&xyz, &sim, 4.0, None, None, half, &mut c1).unwrap()
            });
            on_threads(8, || {
                pairs_within_columns(&xyz, &sim, 4.0, None, None, half, &mut c8).unwrap()
            });
            let cols = |c: &PairColumns| {
                let mut k: Vec<_> = (0..c.len())
                    .map(|t| {
                        (
                            c.i[t] as usize,
                            c.j[t] as usize,
                            c.shift[t],
                            c.dist2[t].to_bits(),
                        )
                    })
                    .collect();
                k.sort();
                k
            };
            assert_eq!(cols(&c1), row_keys(&one), "columns half={half}");
            assert_eq!(cols(&c8), row_keys(&one), "columns eight half={half}");
        }
    }

    #[test]
    fn sub_cells_keep_the_same_rows_in_the_same_order_on_eight_threads() {
        // 64 atoms per bin, so each bin is sorted by 4x4x4 sub-cells, and
        // above the threaded-bins threshold, so eight threads sort them in
        // a third pass. Atom order is shuffled, so it does not follow position.
        let sim = Cell::ortho(18.0, 18.0, 18.0).unwrap();
        let mut state = 0x5851_f42d_4c95_7f2du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut xyz = Vec::new();
        for iz in 0..16 {
            for iy in 0..16 {
                for ix in 0..16 {
                    let j = |v: u64| 0.3 * ((v >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
                    xyz.push([
                        (ix as f64 + 0.5 + j(next())) * 1.125,
                        (iy as f64 + 0.5 + j(next())) * 1.125,
                        (iz as f64 + 0.5 + j(next())) * 1.125,
                    ]);
                }
            }
        }
        for i in (1..xyz.len()).rev() {
            let k = (next() % (i as u64 + 1)) as usize;
            xyz.swap(i, k);
        }
        assert!(xyz.len() >= PARALLEL_GRID);
        for half in [false, true] {
            let one = on_threads(1, || {
                pairs_within(&xyz, &sim, 4.0, None, None, half).unwrap()
            });
            let eight = on_threads(8, || {
                pairs_within(&xyz, &sim, 4.0, None, None, half).unwrap()
            });
            assert_eq!(one.len(), eight.len(), "half={half}");
            assert!(one == eight, "half={half}: rows differ in content or order");
        }
    }

    #[test]
    fn box_culling_keeps_every_row_in_order() {
        // 1100 random points in boxes three bins a side at a 3 Å cutoff:
        // about 40 atoms per bin, so the tile kernel tests run boxes, on
        // the threaded bins too. Then a 1 Å cubic lattice with the cutoff
        // on its sqrt(11) shell and every coordinate a few ulps off, so
        // thousands of pairs sit within the margin of the cutoff.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut unit = || (next() >> 11) as f64 / (1u64 << 53) as f64;
        let mut systems = Vec::new();
        for sim in [
            Cell::ortho(9.3, 9.6, 9.9).unwrap(),
            Cell::from_vectors(
                [9.6, 0.0, 0.0],
                [1.2, 9.5, 0.0],
                [-0.8, 0.9, 9.7],
                [0.5, -0.3, 0.2],
            )
            .unwrap(),
        ] {
            let xyz: Vec<[f64; 3]> = (0..1100)
                .map(|_| sim.cartesian([1.2 * unit() - 0.1, unit(), 1.1 * unit() - 0.05]))
                .collect();
            systems.push((sim, xyz, 3.0));
        }
        let mut lattice = Vec::new();
        for iz in 0..10 {
            for iy in 0..10 {
                for ix in 0..10 {
                    let mut p = [ix as f64 + 0.5, iy as f64 + 0.5, iz as f64 + 0.5];
                    for v in p.iter_mut() {
                        let ulps = (next() % 13) as i64 - 6;
                        *v = f64::from_bits((v.to_bits() as i64 + ulps) as u64);
                    }
                    lattice.push(p);
                }
            }
        }
        let shell = 11.0f64.sqrt();
        systems.push((Cell::ortho(10.0, 10.0, 10.0).unwrap(), lattice, shell));
        let before = CULL_SKIPS.load(std::sync::atomic::Ordering::Relaxed);
        for (sim, xyz, cutoff) in &systems {
            let (sim, cutoff) = (sim, *cutoff);
            let mask: Vec<bool> = (0..xyz.len()).map(|k| k % 9 != 4).collect();
            if cutoff == shell {
                let rows = pairs_within(xyz, sim, cutoff, None, None, false).unwrap();
                let near = rows
                    .iter()
                    .filter(|p| (p.dist2 - cutoff * cutoff).abs() < 1e-12)
                    .count();
                assert!(near > 1000, "only {near} rows near the cutoff");
            }
            for threads in [1, 8] {
                for half in [false, true] {
                    for mask in [None, Some(mask.as_slice())] {
                        let run = |cull: bool| {
                            NO_CULL.store(!cull, std::sync::atomic::Ordering::Relaxed);
                            let (rows, cols) = on_threads(threads, || {
                                let rows =
                                    pairs_within(xyz, sim, cutoff, mask, None, half).unwrap();
                                let mut cols = PairColumns::default();
                                pairs_within_columns(xyz, sim, cutoff, mask, None, half, &mut cols)
                                    .unwrap();
                                (rows, cols)
                            });
                            NO_CULL.store(false, std::sync::atomic::Ordering::Relaxed);
                            (rows, cols)
                        };
                        let (culled, culled_cols) = run(true);
                        let (plain, plain_cols) = run(false);
                        let what = format!("threads={threads} half={half} mask={}", mask.is_some());
                        assert!(culled.len() > 1000, "{what}");
                        assert!(culled == plain, "{what}: rows differ in content or order");
                        assert_eq!(culled_cols.i, plain_cols.i, "{what}");
                        assert_eq!(culled_cols.j, plain_cols.j, "{what}");
                        assert_eq!(culled_cols.shift, plain_cols.shift, "{what}");
                        let bits = |c: &PairColumns| -> Vec<u64> {
                            c.dist2.iter().map(|d| d.to_bits()).collect()
                        };
                        assert_eq!(bits(&culled_cols), bits(&plain_cols), "{what}");
                    }
                }
            }
        }
        let _ = before;
        let (sim, xyz, cutoff) = &systems[0];
        for path in crate::simd::paths_to_compare() {
            if path == Path::Scalar {
                continue;
            }
            let at = CULL_SKIPS.load(std::sync::atomic::Ordering::Relaxed);
            on_threads(1, || {
                let _guard = crate::simd::force(path);
                let _ = pairs_within(xyz, sim, *cutoff, None, None, false).unwrap();
            });
            let skipped = CULL_SKIPS.load(std::sync::atomic::Ordering::Relaxed) - at;
            assert!(skipped > 0, "{path:?} skipped no target run");
        }
    }

    #[test]
    fn vector_fold_matches_fold_point_bit_for_bit() {
        let cells = [
            Cell::ortho(18.0, 17.0, 19.0).unwrap(),
            Cell::from_vectors(
                [10.0, 0.0, 0.0],
                [5.0, 8.660254037844386, 0.0],
                [1.0, -2.0, 9.5],
                [0.3, -1.0, 2.0],
            )
            .unwrap(),
            Cell::from_vectors(
                [9.0, 3.0, 2.0],
                [1.0, 9.0, -2.0],
                [-1.5, 2.0, 9.5],
                [0.0; 3],
            )
            .unwrap(),
        ];
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for sim in &cells {
            let mut xyz: Vec<[f64; 3]> = (0..203)
                .map(|_| {
                    [
                        (next() - 0.3) * 60.0,
                        (next() - 0.7) * 45.0,
                        (next() - 0.5) * 80.0,
                    ]
                })
                .collect();
            let w = sim.widths();
            xyz.extend_from_slice(&[
                [0.0; 3],
                [w[0], w[1], w[2]],
                [-0.0, -1e-300, 1e-300],
                [w[0] * 0.5, -w[1], 3.0 * w[2]],
            ]);
            let n = [5, 4, 7];
            for sub in [1, 2, 4] {
                let keys = Keys { n, sub };
                let nkey = 140 * keys.per_bin();
                let mut fold = FoldCols::default();
                fold.clear_for(xyz.len());
                let fp = fold.ptrs();
                let mut count = vec![0u32; nkey];
                fold_range(
                    sim,
                    &xyz,
                    None,
                    keys,
                    false,
                    crate::simd::select(),
                    0,
                    xyz.len(),
                    fp,
                    &mut count,
                );
                let mut want_count = vec![0u32; nkey];
                for (k, r) in xyz.iter().enumerate() {
                    let (q, b) = bins::fold_point(sim, *r, keys.fine());
                    let key = keys.key(b);
                    want_count[key] += 1;
                    // Safety: the fold wrote every atom.
                    let (p, got) = unsafe { fp.get(k) };
                    assert_eq!(got, key, "atom {k} sub {sub}");
                    for (a, (got, want)) in p.iter().zip(q).enumerate() {
                        assert_eq!(got.to_bits(), want.to_bits(), "atom {k} axis {a}");
                    }
                }
                assert_eq!(count, want_count);
            }
        }
    }

    #[test]
    fn dense_cluster_on_several_threads_matches_one() {
        // The ideal-gas estimate sees 4520 atoms in a 20 Å box and splits
        // the walk; 520 of them sit inside 0.4 Å, so their bin holds far
        // more pairs than the estimate.
        let sim = Cell::ortho(20.0, 20.0, 20.0).unwrap();
        let mut xyz = Vec::new();
        'fill: for z in 0..9 {
            for y in 0..9 {
                for x in 0..9 {
                    if xyz.len() == 520 {
                        break 'fill;
                    }
                    xyz.push([
                        10.0 + x as f64 * 0.05,
                        10.0 + y as f64 * 0.05,
                        10.0 + z as f64 * 0.05,
                    ]);
                }
            }
        }
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    if xyz.len() == 4520 {
                        break;
                    }
                    xyz.push([
                        x as f64 * 1.25 + 0.31,
                        y as f64 * 1.25 + 0.17,
                        z as f64 * 1.25 + 0.53,
                    ]);
                }
            }
        }
        #[cfg(feature = "parallel")]
        assert!(search_work(xyz.len(), &sim, 2.0) >= PARALLEL_WORK);
        let one = on_threads(1, || {
            pairs_within(&xyz, &sim, 2.0, None, None, false).unwrap()
        });
        let eight = on_threads(8, || {
            pairs_within(&xyz, &sim, 2.0, None, None, false).unwrap()
        });
        assert_eq!(row_keys(&one), row_keys(&eight));
        let cluster = eight.iter().filter(|p| p.i < 520 && p.j < 520).count();
        assert_eq!(cluster, 520 * 519);
    }

    #[test]
    fn one_thread_matches_the_shift_scan() {
        let sim = Cell::ortho(18.0, 18.0, 18.0).unwrap();
        let mut xyz = Vec::new();
        for iz in 0..9 {
            for iy in 0..9 {
                for ix in 0..9 {
                    xyz.push([
                        (ix as f64 + 0.5) * 2.0,
                        (iy as f64 + 0.5) * 2.0,
                        (iz as f64 + 0.5) * 2.0,
                    ]);
                }
            }
        }
        let cutoff = 4.0;
        let got = on_threads(1, || {
            pairs_within(&xyz, &sim, cutoff, None, None, false).unwrap()
        });
        let mut keys: Vec<_> = got.iter().map(|p| (p.i, p.j, p.shift)).collect();
        keys.sort();
        let mut want = Vec::new();
        for i in 0..xyz.len() {
            for j in 0..xyz.len() {
                for na in -1..=1 {
                    for nb in -1..=1 {
                        for nc in -1..=1 {
                            if i == j && na == 0 && nb == 0 && nc == 0 {
                                continue;
                            }
                            let d2 =
                                sim.dist2_shifted(xyz[i], xyz[j], sim.lattice_shift(na, nb, nc));
                            if d2 < cutoff * cutoff {
                                want.push((i, j, [na, nb, nc]));
                            }
                        }
                    }
                }
            }
        }
        want.sort();
        assert_eq!(keys, want);
        for p in &got {
            let d2 = sim.dist2_shifted(
                xyz[p.i],
                xyz[p.j],
                sim.lattice_shift(p.shift[0], p.shift[1], p.shift[2]),
            );
            assert!((p.dist2 - d2).abs() < 1e-9);
        }
    }

    #[test]
    fn columns_hold_the_same_rows() {
        let sim = Cell::ortho(18.0, 18.0, 18.0).unwrap();
        let mut xyz = Vec::new();
        for iz in 0..9 {
            for iy in 0..9 {
                for ix in 0..9 {
                    xyz.push([
                        ix as f64 * 2.0 + 0.3,
                        iy as f64 * 2.0 + 0.1,
                        iz as f64 * 2.0 + 0.7,
                    ]);
                }
            }
        }
        let mut cols = PairColumns::default();
        for half in [false, true] {
            let rows = pairs_within(&xyz, &sim, 4.0, None, None, half).unwrap();
            pairs_within_columns(&xyz, &sim, 4.0, None, None, half, &mut cols).unwrap();
            assert_eq!(cols.len(), rows.len());
            let mut a: Vec<_> = rows
                .iter()
                .map(|p| (p.i as i32, p.j as i32, p.shift, p.dist2.to_bits()))
                .collect();
            let mut b: Vec<_> = (0..cols.len())
                .map(|t| (cols.i[t], cols.j[t], cols.shift[t], cols.dist2[t].to_bits()))
                .collect();
            a.sort();
            b.sort();
            assert_eq!(a, b, "half={half}");
        }
    }

    #[test]
    fn sparse_bins_write_the_same_rows_on_one_thread_and_eight() {
        // Under eight atoms a bin, one thread runs the tile inlined into its
        // block loop, for rows and for columns; several threads buffer hits.
        // 3000 atoms in a 40 A cell: about three a bin, and enough pairs
        // that a wide pool splits the walk. A two-CPU machine has no
        // eight-wide pool, so the comparison uses the machine width.
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let width = cpus.min(8);
        if width < 2 {
            return;
        }
        let cells = [
            Cell::ortho(40.0, 39.0, 41.0).unwrap(),
            Cell::from_vectors(
                [40.0, 0.0, 0.0],
                [6.0, 39.0, 0.0],
                [-4.0, 3.0, 40.5],
                [0.3, 0.0, -0.2],
            )
            .unwrap(),
        ];
        let mut state = 0x6a09_e667_f3bc_c908u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for sim in &cells {
            let xyz: Vec<[f64; 3]> = (0..3000)
                .map(|_| sim.cartesian([unit(), unit(), unit()]))
                .collect();
            let work = search_work(xyz.len(), sim, 4.0);
            if on_threads(width, || walk_threads(work)) <= 1 {
                return;
            }
            for half in [false, true] {
                let (one, one_cols) = on_threads(1, || {
                    let rows = pairs_within(&xyz, sim, 4.0, None, None, half).unwrap();
                    let mut cols = PairColumns::default();
                    pairs_within_columns(&xyz, sim, 4.0, None, None, half, &mut cols).unwrap();
                    (rows, cols)
                });
                let eight = on_threads(width, || {
                    pairs_within(&xyz, sim, 4.0, None, None, half).unwrap()
                });
                assert!(one.len() > 10_000, "half={half}");
                assert!(one == eight, "half={half}: rows differ in content or order");
                assert_eq!(one_cols.len(), one.len());
                for (t, p) in one.iter().enumerate() {
                    assert_eq!(
                        (
                            one_cols.i[t],
                            one_cols.j[t],
                            one_cols.shift[t],
                            one_cols.dist2[t].to_bits()
                        ),
                        (p.i as i32, p.j as i32, p.shift, p.dist2.to_bits()),
                        "half={half} row {t}"
                    );
                }
            }
        }
    }

    #[test]
    fn half_rows_keep_their_side_on_periodic_images() {
        // Cells narrower than the cutoff: every block is an image of the
        // source's own bin, so a target can carry the source's own index
        // and the shift picks the side. One thread writes the half list
        // from the tile; eight threads buffer hits; both must be the full
        // list's rows that `keep_half` keeps, bit for bit, in one order.
        let cells = [
            Cell::ortho(6.0, 6.5, 7.0).unwrap(),
            Cell::from_vectors(
                [6.5, 0.0, 0.0],
                [1.5, 6.0, 0.0],
                [-1.0, 0.8, 7.0],
                [0.1, 0.0, 0.0],
            )
            .unwrap(),
        ];
        let mut state = 0x3c6e_f372_fe94_f82bu64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let key = |p: &Pair| (p.i, p.j, p.shift, p.dist2.to_bits());
        for sim in &cells {
            let xyz: Vec<[f64; 3]> = (0..250)
                .map(|_| sim.cartesian([unit(), unit(), unit()]))
                .collect();
            let one = on_threads(1, || {
                pairs_within(&xyz, sim, 7.5, None, None, true).unwrap()
            });
            let eight = on_threads(8, || {
                pairs_within(&xyz, sim, 7.5, None, None, true).unwrap()
            });
            let full = on_threads(1, || {
                pairs_within(&xyz, sim, 7.5, None, None, false).unwrap()
            });
            assert!(
                one.iter().any(|p| p.i == p.j),
                "no periodic self-image rows"
            );
            assert!(one == eight, "one thread and eight differ");
            let mut want: Vec<_> = full
                .iter()
                .filter(|p| keep_half(p.i, p.j, p.shift))
                .map(key)
                .collect();
            let mut got: Vec<_> = one.iter().map(key).collect();
            want.sort();
            got.sort();
            assert_eq!(got, want);
            let mut cols = PairColumns::default();
            on_threads(1, || {
                pairs_within_columns(&xyz, sim, 7.5, None, None, true, &mut cols).unwrap()
            });
            assert_eq!(cols.len(), one.len());
            for (t, p) in one.iter().enumerate() {
                assert_eq!(
                    (cols.i[t], cols.j[t], cols.shift[t], cols.dist2[t].to_bits()),
                    (p.i as i32, p.j as i32, p.shift, p.dist2.to_bits()),
                    "column row {t}"
                );
            }
        }
    }

    /// Tests that set [`AHEAD_TEST`] take this, so one does not turn the
    /// other's forcing off.
    static AHEAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn split_tile_fill_writes_the_one_thread_rows() {
        let _held = AHEAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Each thread counts its bins' rows, then the tile writes them at
        // their offset, under a mask at the end of each range: the rows,
        // their order, and their bits must be the one-thread tile's, on
        // full bins with box culling, sparse bins, a sheared cell, and a
        // mask.
        use std::sync::atomic::Ordering::Relaxed;
        let mut state = 0xa54f_f53a_5f1d_36f1u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let cells = [
            Cell::ortho(18.0, 17.0, 19.0).unwrap(),
            Cell::from_vectors(
                [18.0, 0.0, 0.0],
                [3.0, 17.5, 0.0],
                [-2.0, 1.5, 18.5],
                [0.2, -0.1, 0.0],
            )
            .unwrap(),
            Cell::ortho(40.0, 39.0, 41.0).unwrap(),
        ];
        // The split fill needs the pool and active AVX-512; with another
        // selected path the rows still match through the buffered writers.
        let split = cfg!(all(
            feature = "parallel",
            target_arch = "x86_64",
            linkcell_avx512
        )) && Path::Avx512.usable()
            && crate::simd::select() == Path::Avx512;
        for (c, sim) in cells.iter().enumerate() {
            let n = if c == 2 { 3000 } else { 4000 };
            let xyz: Vec<[f64; 3]> = (0..n)
                .map(|_| sim.cartesian([unit(), unit(), unit()]))
                .collect();
            let mask: Vec<bool> = (0..n).map(|k| k % 7 != 3).collect();
            for m in [None, Some(mask.as_slice())] {
                let one = on_threads(1, || pairs_within(&xyz, sim, 4.0, m, None, false).unwrap());
                let fills = FUSED_FILLS.load(Relaxed);
                AHEAD_TEST.store(2, Relaxed);
                let eight = on_threads(8, || pairs_within(&xyz, sim, 4.0, m, None, false).unwrap());
                AHEAD_TEST.store(0, Relaxed);
                assert!(
                    !split || FUSED_FILLS.load(Relaxed) > fills,
                    "cell {c}: the split fill did not run"
                );
                assert!(one.len() > 10_000);
                assert!(one == eight, "cell {c} mask={}", m.is_some());
            }
        }
    }

    #[test]
    fn prefetching_writers_write_the_same_rows_in_order() {
        let _held = AHEAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Every writer with its prefetch forced on and forced off: the
        // tile kernel (out of line with full bins, inlined with sparse
        // ones) for rows and columns on one thread, and the buffered
        // writers for rows, columns, and half lists on eight.
        use std::sync::atomic::Ordering::Relaxed;
        let mut state = 0xbb67_ae85_84ca_a73bu64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let dense = Cell::ortho(18.0, 17.0, 19.0).unwrap();
        let sparse = Cell::ortho(40.0, 39.0, 41.0).unwrap();
        let sets: Vec<(Cell, Vec<[f64; 3]>)> = vec![
            (
                dense,
                (0..4000)
                    .map(|_| dense.cartesian([unit(), unit(), unit()]))
                    .collect(),
            ),
            (
                sparse,
                (0..3000)
                    .map(|_| sparse.cartesian([unit(), unit(), unit()]))
                    .collect(),
            ),
        ];
        let run = |sim: &Cell, xyz: &[[f64; 3]], threads: usize, half: bool| {
            on_threads(threads, || {
                let rows = pairs_within(xyz, sim, 4.0, None, None, half).unwrap();
                let mut cols = PairColumns::default();
                pairs_within_columns(xyz, sim, 4.0, None, None, half, &mut cols).unwrap();
                (rows, cols)
            })
        };
        for (sim, xyz) in &sets {
            for threads in [1, 8] {
                for half in [false, true] {
                    AHEAD_TEST.store(1, Relaxed);
                    let off = run(sim, xyz, threads, half);
                    AHEAD_TEST.store(2, Relaxed);
                    let on = run(sim, xyz, threads, half);
                    AHEAD_TEST.store(0, Relaxed);
                    assert!(off.0.len() > 10_000);
                    assert!(off.0 == on.0, "rows: threads={threads} half={half}");
                    assert!(off.1 == on.1, "columns: threads={threads} half={half}");
                    // The C rows (`lc_pairs_within_rows`).
                    #[cfg(feature = "capi")]
                    {
                        let c_rows = |mode: u8| {
                            AHEAD_TEST.store(mode, Relaxed);
                            on_threads(threads, || {
                                let found =
                                    search(xyz, sim.h(), sim, 4.0, None, None, half).unwrap();
                                let n = found.rows();
                                let mut out: Vec<(i32, i32, [i32; 3], u64)> = Vec::with_capacity(n);
                                // Safety: `out` holds `n` rows.
                                unsafe {
                                    found.write_rows(out.as_mut_ptr(), |i, j, s, d| {
                                        (i, j, s, d.to_bits())
                                    });
                                    out.set_len(n);
                                }
                                out
                            })
                        };
                        let (off, on) = (c_rows(1), c_rows(2));
                        AHEAD_TEST.store(0, Relaxed);
                        assert!(off == on, "C rows: threads={threads} half={half}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_later_call_writes_into_the_same_memory() {
        // Every kernel and writer, on one thread and on several: a call that
        // finds room for its rows leaves the caller's allocations in place.
        let mut state = 0x3c6e_f372_fe94_f82bu64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let sim = Cell::ortho(18.0, 17.0, 19.0).unwrap();
        let xyz: Vec<[f64; 3]> = (0..2000)
            .map(|_| sim.cartesian([unit(), unit(), unit()]))
            .collect();
        for path in crate::simd::paths_to_compare() {
            for threads in [1, 4] {
                for half in [false, true] {
                    let what = format!("{path:?} threads={threads} half={half}");
                    on_threads(threads, || {
                        let _guard = crate::simd::force(path);
                        let want = pairs_within(&xyz, &sim, 4.0, None, None, half).unwrap();
                        let (mut rows, mut cols) = (Vec::new(), PairColumns::default());
                        let mut first = None;
                        for _ in 0..3 {
                            pairs_within_into(&xyz, &sim, 4.0, None, None, half, &mut rows)
                                .unwrap();
                            pairs_within_columns(&xyz, &sim, 4.0, None, None, half, &mut cols)
                                .unwrap();
                            assert!(rows == want, "{what}: rows differ");
                            assert_eq!(cols.len(), want.len(), "{what}");
                            let held = (
                                (rows.as_ptr(), rows.capacity()),
                                (cols.i.as_ptr(), cols.i.capacity()),
                                (cols.j.as_ptr(), cols.j.capacity()),
                                (cols.shift.as_ptr(), cols.shift.capacity()),
                                (cols.dist2.as_ptr(), cols.dist2.capacity()),
                            );
                            assert_eq!(*first.get_or_insert(held), held, "{what}");
                        }
                    });
                }
            }
        }
    }

    #[test]
    fn a_rank_reserves_rows_for_the_points_it_keeps() {
        // A 16 x 16 x 16 lattice in a box of four bins a side, and a rank
        // that keeps the eighth of it in the lower corner, two bins a side.
        // Both buffers are below the heap's largest block, so each is as
        // long as its guess.
        let sim = Cell::ortho(18.0, 18.0, 18.0).unwrap();
        let at = |k: usize| (k as f64 + 0.5) * 1.125;
        let xyz: Vec<[f64; 3]> = (0..4096)
            .map(|k| [at(k % 16), at(k / 16 % 16), at(k / 256)])
            .collect();
        let mask: Vec<bool> = xyz.iter().map(|p| p.iter().all(|&x| x < 9.0)).collect();
        assert_eq!(mask.iter().filter(|&&on| on).count(), 512);
        for threads in [1, 4] {
            for half in [false, true] {
                let what = format!("threads={threads} half={half}");
                let rows = |mask: Option<&[bool]>| {
                    on_threads(threads, || {
                        pairs_within(&xyz, &sim, 3.5, mask, Some(4.5), half).unwrap()
                    })
                };
                let (all, own) = (rows(None), rows(Some(&mask)));
                let kept: Vec<Pair> = all
                    .iter()
                    .filter(|p| mask[p.i] && mask[p.j])
                    .copied()
                    .collect();
                assert_eq!(row_keys(&own), row_keys(&kept), "{what}");
                // An eighth, and the constant slack of a guess (64 rows).
                assert!(
                    own.capacity() <= all.capacity() / 8 + 64 + 1,
                    "{what}: room for {} rows of {}",
                    own.capacity(),
                    all.capacity()
                );
            }
        }
    }

    #[test]
    fn a_new_list_fits_the_heap_when_its_estimate_does() {
        // 4096 points expect 771 thousand rows, 29.4 MiB of `Pair`. With a
        // quarter more the buffer would be above the heap's largest block.
        let mut state = 0x71c9_5f0e_2d13_a6b7u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let sim = Cell::ortho(18.0, 18.0, 18.0).unwrap();
        let xyz: Vec<[f64; 3]> = (0..4096)
            .map(|_| sim.cartesian([unit(), unit(), unit()]))
            .collect();
        for path in crate::simd::paths_to_compare() {
            for threads in [1, 4] {
                let what = format!("{path:?} threads={threads}");
                let (rows, cols) = on_threads(threads, || {
                    let _guard = crate::simd::force(path);
                    let rows = pairs_within(&xyz, &sim, 4.0, None, None, false).unwrap();
                    let mut cols = PairColumns::default();
                    pairs_within_columns(&xyz, &sim, 4.0, None, None, false, &mut cols).unwrap();
                    (rows, cols)
                });
                assert_eq!(rows.len(), cols.len(), "{what}");
                let Some(block) = HEAP_BLOCK else { continue };
                let bytes = rows.capacity() * std::mem::size_of::<Pair>();
                assert!(bytes <= block, "{what}: {bytes} bytes of rows");
                // The free end of the heap stays up to twice the longest block.
                let shifts = 12 * cols.shift.capacity();
                let list = 4 * (cols.i.capacity() + cols.j.capacity())
                    + shifts
                    + 8 * cols.dist2.capacity();
                assert!(shifts <= block, "{what}: {shifts} bytes of shifts");
                assert!(2 * shifts > list, "{what}: {shifts} of {list} bytes");
            }
        }
        // An estimate above the block keeps the whole guess, and so does a
        // small one. A short list needs no longer column.
        let large = (32 << 20) / 12;
        for rows in [0, 1, 1000, 4000, large] {
            assert_eq!(pairs_to_hold(rows), rows);
            assert_eq!(shifts_to_hold(rows), rows);
        }
    }

    #[test]
    fn far_image_is_not_rewrapped() {
        let sim = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let xyz = [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]];
        let pairs = pairs_within(&xyz, &sim, 3.0, None, Some(10.0), false).unwrap();
        assert_eq!(pairs.len(), 2);
        assert!(pairs.iter().all(|p| p.shift == [0, 0, 0]));
        assert!(pairs.iter().all(|p| (p.dist2 - 0.01).abs() < 1e-12));
    }

    #[test]
    fn highway_mic_matches_wrap_pair_distance() {
        let sim = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
        let pairs = pairs_within(&xyz, &sim, 1.0, None, None, true).unwrap();
        let mut mic = [0.0];
        crate::dist2_ortho_diffs(
            &[xyz[1][0] - xyz[0][0]],
            &[xyz[1][1] - xyz[0][1]],
            &[xyz[1][2] - xyz[0][2]],
            10.0,
            10.0,
            10.0,
            &mut mic,
        )
        .unwrap();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].shift, [-1, 0, 0]);
        assert!((pairs[0].dist2 - mic[0]).abs() < 1e-12);
        assert!((mic[0] - 0.64).abs() < 1e-12);
    }

    #[test]
    fn wrap_pair_keeps_shift() {
        let sim = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
        let pairs = pairs_within(&xyz, &sim, 1.0, None, None, false).unwrap();
        assert_eq!(pairs.len(), 2);
        let a = pairs.iter().find(|p| p.i == 0 && p.j == 1).unwrap();
        assert_eq!(a.shift, [-1, 0, 0]);
        assert!((a.dist2 - 0.64).abs() < 1e-12);
    }

    #[test]
    fn half_list_is_canonical() {
        let sim = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
        let pairs = pairs_within(&xyz, &sim, 1.0, None, None, true).unwrap();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].i, 0);
        assert_eq!(pairs[0].j, 1);
    }

    #[test]
    fn sheared_cutoff_matches_shift_scan() {
        let sim = Cell::from_vectors(
            [4.0, 0.0, 0.0],
            [1.5, 3.0, 0.0],
            [0.2, -0.4, 3.5],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        let xyz = [
            sim.cartesian([0.05, 0.10, 0.20]),
            sim.cartesian([0.90, 0.15, 0.80]),
            sim.cartesian([0.40, 0.70, 0.30]),
            sim.cartesian([0.12, 0.85, 0.05]),
        ];
        let cutoff = 2.5;
        let got = pairs_within(&xyz, &sim, cutoff, None, Some(1.0), false).unwrap();
        let mut want = Vec::new();
        let cut2 = cutoff * cutoff;
        for i in 0..xyz.len() {
            for j in 0..xyz.len() {
                for na in -2..=2 {
                    for nb in -2..=2 {
                        for nc in -2..=2 {
                            if i == j && na == 0 && nb == 0 && nc == 0 {
                                continue;
                            }
                            let shift = sim.lattice_shift(na, nb, nc);
                            let pi = sim.cartesian(sim.fractional(xyz[i]));
                            let pj = sim.cartesian(sim.fractional(xyz[j]));
                            let d2 = sim.dist2_shifted(pi, pj, shift);
                            if d2 < cut2 {
                                want.push((i, j, [na, nb, nc]));
                            }
                        }
                    }
                }
            }
        }
        let mut got_key: Vec<_> = got.iter().map(|p| (p.i, p.j, p.shift)).collect();
        got_key.sort();
        want.sort();
        assert_eq!(got_key, want);
    }

    #[test]
    fn wide_cube_matches_shift_scan() {
        let sim = Cell::ortho(18.0, 18.0, 18.0).unwrap();
        let mut xyz = Vec::new();
        for iz in 0..8 {
            for iy in 0..8 {
                for ix in 0..8 {
                    xyz.push([
                        (ix as f64 + 0.5) * 18.0 / 8.0,
                        (iy as f64 + 0.5) * 18.0 / 8.0,
                        (iz as f64 + 0.5) * 18.0 / 8.0,
                    ]);
                }
            }
        }
        let cutoff = 4.0;
        let cut2 = cutoff * cutoff;
        for half in [false, true] {
            let got = pairs_within(&xyz, &sim, cutoff, None, None, half).unwrap();
            let mut want = Vec::new();
            for i in 0..xyz.len() {
                for j in 0..xyz.len() {
                    for na in -1..=1 {
                        for nb in -1..=1 {
                            for nc in -1..=1 {
                                if i == j && na == 0 && nb == 0 && nc == 0 {
                                    continue;
                                }
                                let shift = [na, nb, nc];
                                let d2 = sim.dist2_shifted(
                                    xyz[i],
                                    xyz[j],
                                    sim.lattice_shift(na, nb, nc),
                                );
                                if d2 < cut2 && (!half || keep_half(i, j, shift)) {
                                    want.push((i, j, shift));
                                }
                            }
                        }
                    }
                }
            }
            let mut got_key: Vec<_> = got.iter().map(|p| (p.i, p.j, p.shift)).collect();
            got_key.sort();
            want.sort();
            assert_eq!(got_key, want);
        }
    }

    /// The default edge, a longer hint, and a shorter one, on cells with a
    /// short axis: one bin along it, and the others split as if it were long.
    #[test]
    fn a_short_axis_leaves_the_other_bins_long() {
        let bins = |edges: [f64; 3], hint: Option<f64>, cutoff: f64| {
            let cell = Cell::ortho(edges[0], edges[1], edges[2]).unwrap();
            let volume = edges[0] * edges[1] * edges[2];
            let n = (0.08 * volume) as usize;
            bins::grid_dims(&cell, search_edge(&cell, hint, n, cutoff)).unwrap()
        };
        assert_eq!(bins([80.5, 80.5, 4.0], None, 6.0), [13, 13, 1]);
        assert_eq!(bins([4.0, 4.0, 1500.5], None, 6.0), [1, 1, 250]);
        assert_eq!(bins([80.5, 80.5, 4.0], None, 12.0), [13, 13, 1]);
        assert_eq!(bins([80.5, 80.5, 4.0], Some(6.0), 6.0), [13, 13, 1]);
        assert_eq!(bins([80.5, 80.5, 4.0], Some(1.0e9), 6.0), [13, 13, 1]);
        assert_eq!(bins([80.5, 80.5, 4.0], Some(2.5), 6.0), [32, 32, 1]);
        assert_eq!(bins([4.0, 4.0, 4.0], None, 6.0), [1, 1, 1]);
        // Seventeen images each way: bins as short as the shortest width.
        assert_eq!(bins([20.5, 20.5, 0.5], None, 8.5), [40, 40, 1]);
    }

    /// Slabs, rods, and small cells, straight and slanted, with one or more
    /// axes shorter than the cutoff: every image of a scan of all shifts and
    /// no other, and the same bits on every path and thread count.
    #[test]
    fn cells_with_a_short_axis_match_the_shift_scan() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let cutoff = 3.0;
        for case in 0..24 {
            let short = |u: f64| 0.8 + 2.0 * u;
            let long = |u: f64| 4.0 + 10.0 * u;
            let edges: [f64; 3] = std::array::from_fn(|a| match (case % 4, a) {
                (0, 2) | (1, 0 | 1) | (2, _) => short(unit()),
                (3, 1) => short(unit()),
                _ => long(unit()),
            });
            let tilt = if case % 8 < 4 { 0.0 } else { 0.4 };
            let mut slant = |edge: f64| tilt * (2.0 * unit() - 1.0) * edge;
            let sim = Cell::from_vectors(
                [edges[0], 0.0, 0.0],
                [slant(edges[0]), edges[1], 0.0],
                [slant(edges[0]), slant(edges[1]), edges[2]],
                [0.3, -0.2, 0.1],
            )
            .unwrap();
            let n = (0.2 * edges[0] * edges[1] * edges[2]).clamp(3.0, 60.0) as usize;
            let xyz: Vec<[f64; 3]> = (0..n)
                .map(|_| sim.cartesian([unit(), unit(), unit()]))
                .collect();
            let reach = image_repeats(&sim, cutoff).unwrap();
            for half in [false, true] {
                let mut want = Vec::new();
                for i in 0..n {
                    for j in 0..n {
                        for na in -reach[0]..=reach[0] {
                            for nb in -reach[1]..=reach[1] {
                                for nc in -reach[2]..=reach[2] {
                                    let shift = [na, nb, nc];
                                    if (i == j && shift == [0; 3])
                                        || (half && !keep_half(i, j, shift))
                                    {
                                        continue;
                                    }
                                    let by = sim.lattice_shift(na, nb, nc);
                                    let d2 = sim.dist2_shifted(xyz[i], xyz[j], by);
                                    if d2 < cutoff * cutoff {
                                        want.push((i, j, shift, d2));
                                    }
                                }
                            }
                        }
                    }
                }
                want.sort_by_key(|&(i, j, shift, _)| (i, j, shift));
                let mut first: Option<Vec<Pair>> = None;
                for path in crate::simd::paths_to_compare() {
                    for threads in [1, 8] {
                        let got = on_threads(threads, || {
                            let _guard = crate::simd::force(path);
                            pairs_within(&xyz, &sim, cutoff, None, None, half).unwrap()
                        });
                        let what = format!("case {case} half={half} {path:?} on {threads}");
                        let first = first.get_or_insert_with(|| got.clone());
                        assert!(got == *first, "{what}: rows differ in content or order");
                        let keys = row_keys(&got);
                        assert_eq!(keys.len(), want.len(), "{what}");
                        for (g, w) in keys.iter().zip(&want) {
                            assert_eq!((g.0, g.1, g.2), (w.0, w.1, w.2), "{what}");
                            assert!((f64::from_bits(g.3) - w.3).abs() < 1e-10, "{what}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dense_cube_matches_shift_scan() {
        let sim = Cell::ortho(6.0, 6.0, 6.0).unwrap();
        let mut xyz = Vec::new();
        for iz in 0..5 {
            for iy in 0..5 {
                for ix in 0..5 {
                    xyz.push([
                        (ix as f64 + 0.5) * 1.2,
                        (iy as f64 + 0.5) * 1.2,
                        (iz as f64 + 0.5) * 1.2,
                    ]);
                }
            }
        }
        let cutoff = 2.0;
        let got = pairs_within(&xyz, &sim, cutoff, None, None, false).unwrap();
        let mut keys: Vec<_> = got.iter().map(|p| (p.i, p.j, p.shift)).collect();
        keys.sort();
        let cut2 = cutoff * cutoff;
        let mut want = Vec::new();
        for i in 0..xyz.len() {
            for j in 0..xyz.len() {
                for na in -1..=1 {
                    for nb in -1..=1 {
                        for nc in -1..=1 {
                            if i == j && na == 0 && nb == 0 && nc == 0 {
                                continue;
                            }
                            let shift = [na, nb, nc];
                            let pi = sim.cartesian(sim.fractional(xyz[i]));
                            let pj = sim.cartesian(sim.fractional(xyz[j]));
                            let d2 = sim.dist2_shifted(pi, pj, sim.lattice_shift(na, nb, nc));
                            if d2 < cut2 {
                                want.push((i, j, shift));
                            }
                        }
                    }
                }
            }
        }
        want.sort();
        assert_eq!(keys, want);
    }

    #[test]
    fn bad_cutoff() {
        let sim = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let xyz = [[0.0, 0.0, 0.0]];
        assert_eq!(
            pairs_within(&xyz, &sim, 0.0, None, None, false).unwrap_err(),
            Error::BadCutoff
        );
    }

    fn thread_counts() -> Vec<usize> {
        let mut counts = vec![1usize];
        #[cfg(feature = "parallel")]
        counts.extend([2usize, 3, 8]);
        counts.sort_unstable();
        counts.dedup();
        counts
    }

    fn pair_rows(
        threads: usize,
        path: Path,
        xyz: &[[f64; 3]],
        cell: &Cell,
        cutoff: f64,
    ) -> Vec<(i32, i32, [i32; 3], u64)> {
        on_threads(threads, || {
            let _guard = crate::simd::force(path);
            let rows = pairs_within(xyz, cell, cutoff, None, None, false).unwrap();
            let mut cols = PairColumns::default();
            pairs_within_columns(xyz, cell, cutoff, None, None, false, &mut cols).unwrap();
            let from_rows: Vec<_> = rows
                .iter()
                .map(|p| (p.i as i32, p.j as i32, p.shift, p.dist2.to_bits()))
                .collect();
            let from_cols: Vec<_> = (0..cols.len())
                .map(|t| (cols.i[t], cols.j[t], cols.shift[t], cols.dist2[t].to_bits()))
                .collect();
            assert_eq!(from_rows, from_cols);
            from_rows
        })
    }

    /// Jittered triclinic pairs stay bitwise identical to scalar, including order.
    #[test]
    fn rank_invariant_pairs_on_jittered_triclinic() {
        let cell = Cell::from_vectors(
            [36.0, 0.0, 0.0],
            [3.5, 34.0, 0.0],
            [-2.5, 2.0, 33.0],
            [0.3, -0.2, 0.15],
        )
        .unwrap();
        let n = 12usize;
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut xyz = Vec::new();
        for iz in 0..n {
            for iy in 0..n {
                for ix in 0..n {
                    let j = |v: u64| ((v >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.15;
                    xyz.push(cell.cartesian([
                        (ix as f64 + 0.5) / n as f64 + j(next()),
                        (iy as f64 + 0.5) / n as f64 + j(next()),
                        (iz as f64 + 0.5) / n as f64 + j(next()),
                    ]));
                }
            }
        }
        xyz[0][0] = -0.0;
        xyz[1][1] = f64::from_bits(xyz[1][1].to_bits().wrapping_add(1));
        xyz[2][2] = 1.0e-320;
        let reference = pair_rows(1, Path::Scalar, &xyz, &cell, 5.0);
        assert!(reference.len() > 1000, "only {} pairs", reference.len());
        for threads in thread_counts() {
            for path in crate::simd::paths_to_compare() {
                let got = pair_rows(threads, path, &xyz, &cell, 5.0);
                assert_eq!(
                    got,
                    reference,
                    "threads={threads} path={path:?} len {} vs {}",
                    got.len(),
                    reference.len()
                );
            }
        }
    }

    #[test]
    fn simd_paths_exercised() {
        let names: Vec<_> = crate::simd::paths_to_compare()
            .iter()
            .map(|p| p.name())
            .collect();
        println!("exercised={}", names.join(","));
        println!("native={}", crate::simd::native().name());
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            if let Some(flags) = text.lines().find(|line| line.starts_with("flags")) {
                println!("{flags}");
            }
            if let Some(model) = text.lines().find(|line| line.starts_with("model name")) {
                println!("{model}");
            }
        }
        assert!(names.contains(&"scalar"));
    }

    fn sha256(data: &[u8]) -> [u8; 32] {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h = [
            0x6a09e667u32,
            0xbb67ae85,
            0x3c6ef372,
            0xa54ff53a,
            0x510e527f,
            0x9b05688c,
            0x1f83d9ab,
            0x5be0cd19,
        ];
        let bit_len = (data.len() as u64).wrapping_mul(8);
        let mut msg = data.to_vec();
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.as_chunks::<64>().0 {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
                (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ (!e & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
            h[5] = h[5].wrapping_add(f);
            h[6] = h[6].wrapping_add(g);
            h[7] = h[7].wrapping_add(hh);
        }
        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn hex32(bytes: &[u8; 32]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for b in bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0xf) as usize] as char);
        }
        s
    }

    /// 5^3 lattice, spacing 2.5, cutoff 4. The first point's x is -0,
    /// the second point's y is one ulp above its lattice value, and the
    /// third point's z is subnormal.
    fn golden_dist2_bytes() -> Vec<u8> {
        let n = 5usize;
        let a = 2.5f64;
        let boxl = n as f64 * a;
        let cell = Cell::ortho(boxl, boxl, boxl).unwrap();
        let mut xyz = Vec::new();
        for iz in 0..n {
            for iy in 0..n {
                for ix in 0..n {
                    xyz.push([ix as f64 * a, iy as f64 * a, iz as f64 * a]);
                }
            }
        }
        xyz[0][0] = -0.0;
        xyz[1][1] = f64::from_bits(xyz[1][1].to_bits().wrapping_add(1));
        xyz[2][2] = 1.0e-320;
        let rows = pair_rows(1, Path::Scalar, &xyz, &cell, 4.0);
        let mut bytes = Vec::with_capacity(rows.len() * 8);
        for (_, _, _, bits) in rows {
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn golden_isa_hash_matches_scalar_dist2() {
        let empty = sha256(b"");
        assert_eq!(
            hex32(&empty),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let bytes = golden_dist2_bytes();
        let got = hex32(&sha256(&bytes));
        for path in crate::simd::paths_to_compare() {
            let n = 5usize;
            let a = 2.5f64;
            let cell = Cell::ortho(n as f64 * a, n as f64 * a, n as f64 * a).unwrap();
            let mut xyz = Vec::new();
            for iz in 0..n {
                for iy in 0..n {
                    for ix in 0..n {
                        xyz.push([ix as f64 * a, iy as f64 * a, iz as f64 * a]);
                    }
                }
            }
            xyz[0][0] = -0.0;
            xyz[1][1] = f64::from_bits(xyz[1][1].to_bits().wrapping_add(1));
            xyz[2][2] = 1.0e-320;
            let rows = pair_rows(1, path, &xyz, &cell, 4.0);
            let mut raw = Vec::new();
            for (_, _, _, bits) in rows {
                raw.extend_from_slice(&bits.to_le_bytes());
            }
            assert_eq!(hex32(&sha256(&raw)), got, "{path:?}");
        }
        let file = include_str!("../tests/golden/isa-hashes.toml");
        let want = file
            .lines()
            .find_map(|line| {
                line.strip_prefix("sha256 = \"")
                    .map(|rest| rest.trim_end_matches('"'))
            })
            .expect("sha256 entry");
        assert_eq!(got, want, "update tests/golden/isa-hashes.toml");
    }

    #[test]
    fn sort_rows_orders_rows_and_rejects_ragged_columns() {
        let mut cols = PairColumns {
            i: vec![1, 0, 0],
            j: vec![2, 2, 1],
            shift: vec![[0, 0, 0], [0, 0, 1], [0, 0, 0]],
            dist2: vec![3.0, 2.0, 1.0],
        };
        cols.sort_rows().unwrap();
        assert_eq!(cols.i, vec![0, 0, 1]);
        assert_eq!(cols.j, vec![1, 2, 2]);
        assert_eq!(cols.dist2, vec![1.0, 2.0, 3.0]);

        for ragged in 0..4 {
            let mut bad = PairColumns {
                i: vec![1, 0],
                j: vec![2, 2],
                shift: vec![[0; 3], [0; 3]],
                dist2: vec![1.0, 2.0],
            };
            match ragged {
                0 => bad.j.pop(),
                1 => bad.shift.pop().map(|_| 0),
                2 => bad.dist2.pop().map(|_| 0),
                _ => bad.i.pop(),
            };
            let before = (
                bad.i.clone(),
                bad.j.clone(),
                bad.shift.clone(),
                bad.dist2.clone(),
            );
            assert_eq!(bad.sort_rows(), Err(Error::BufferSize));
            assert_eq!((bad.i, bad.j, bad.shift, bad.dist2), before);
        }
    }
}
