//! The pair walk of an open or mixed cell, several slots at a time and on
//! several threads.
//!
//! The walk visits the partner bins of each source bin in stencil order
//! and the atoms of both bins in ascending index, so the hits come out in
//! one order whatever the thread count. It lays the positions out by bin,
//! leaves out a bin whose box lies past the cutoff, and tests the rest in
//! the vectors of `pair_sift.rs`.
//!
//! A vector only picks slots. The distance a hit reports is the one of the
//! scalar expression `r_j + S - r_i` on the positions as given, with `S`
//! the reported shift. Atoms outside their cell take another `S` for each
//! pair, so the vectors then test positions moved into the cell against a
//! cutoff widened by the rounding of that move, and the scalar expression
//! decides.

use std::mem::MaybeUninit;

use super::{each_job, placing_jobs, reported_shift, Frame, Stencil};
use crate::basis::Basis;
use crate::pairs::sift::{
    join, keep_run, Cols, Kept, Kind, Plan, Plans, Probe, Sift, Step, Target, EMPTY_BOX, HOLD,
};
use crate::pairs::{keep_half, room_for, try_hold, walk_threads, work_of, Pair};
use crate::simd::Path;
use crate::spare::Spare;
use crate::tally::Tally;
use crate::{Cell, Error};

/// One hit of a half list: `i < j`, or a self image [`keep_half`] keeps.
#[derive(Clone, Copy)]
pub(crate) struct Hit {
    pub(crate) i: u32,
    pub(crate) j: u32,
    pub(crate) shift: [i32; 3],
    pub(crate) dist2: f64,
}

/// The hits of one search, in walk order over the chunks.
#[derive(Default)]
pub(crate) struct Hits {
    chunks: Vec<Vec<Hit>>,
    /// The number of hits when they were not kept.
    counted: Option<usize>,
}

/// Buffers of the last search.
static CHUNK_POOL: Spare<Vec<Vec<Hit>>> = Spare::new();

impl Drop for Hits {
    fn drop(&mut self) {
        if !self.chunks.is_empty() {
            CHUNK_POOL.give(std::mem::take(&mut self.chunks));
        }
    }
}

impl Hits {
    /// Hits of a search that found them some other way.
    pub(super) fn of(hits: Vec<Hit>, count: Option<Count<'_>>) -> Result<Self, Error> {
        Hits {
            chunks: vec![hits],
            counted: None,
        }
        .settle(0, count)
    }

    /// The hits when `count` lets the caller keep them, or else their number.
    /// `dropped` were counted before.
    fn settle(mut self, dropped: usize, count: Option<Count<'_>>) -> Result<Self, Error> {
        let hits = dropped + self.chunks.iter().map(Vec::len).sum::<usize>();
        if let Some(count) = count.filter(|count| count.tally.past(hits)) {
            for chunk in &mut self.chunks {
                count.off(chunk)?;
            }
            self.counted = Some(hits);
        }
        Ok(self)
    }

    /// Count the shifts along the vectors the caller gave.
    pub(super) fn turn(&mut self, basis: &Basis) -> Result<(), Error> {
        for hit in self.chunks.iter_mut().flatten() {
            hit.shift = basis.given_row(hit.shift, hit.i == hit.j)?.0;
        }
        Ok(())
    }

    /// The hits, a chunk at a time.
    pub(crate) fn chunks(&self) -> &[Vec<Hit>] {
        &self.chunks
    }

    /// Rows of the list: one for each hit, or two when it is not `half`.
    fn rows(&self, half: bool) -> usize {
        let kept = || self.chunks.iter().map(Vec::len).sum();
        let hits: usize = self.counted.unwrap_or_else(kept);
        if half {
            hits
        } else {
            2 * hits
        }
    }

    /// Write [`Hits::rows`] rows to `out`: `(i, j, shift, dist2)` of each
    /// hit, and after it the row seen from the other side unless `half`.
    ///
    /// # Safety
    /// `out` has room for them.
    unsafe fn write<R: Send>(
        &self,
        half: bool,
        out: *mut R,
        row: impl Fn(u32, u32, [i32; 3], f64) -> R + Sync + Send,
    ) {
        let mut at = 0;
        let starts: Vec<usize> = self
            .chunks
            .iter()
            .map(|chunk| {
                let start = at;
                at += if half { chunk.len() } else { 2 * chunk.len() };
                start
            })
            .collect();
        let out = Dest(out);
        each(self.chunks.len(), |t| {
            // Safety: chunk `t` writes its own rows, which are in the room.
            let mut to = unsafe { out.get().add(starts[t]) };
            for hit in &self.chunks[t] {
                unsafe {
                    to.write(row(hit.i, hit.j, hit.shift, hit.dist2));
                    to = to.add(1);
                    if !half {
                        // The walk's shifts have a negation.
                        let back = hit.shift.map(i32::wrapping_neg);
                        to.write(row(hit.j, hit.i, back, hit.dist2));
                        to = to.add(1);
                    }
                }
            }
        });
    }

    /// The rows of the list, in `out` when it is not null and `cap` rows
    /// hold them all. Only their number when the search kept no hit.
    ///
    /// # Safety
    /// A non-null `out` has room for `cap` rows.
    pub(crate) unsafe fn into_rows<R: Send>(
        self,
        half: bool,
        out: &Dest<R>,
        cap: usize,
        row: impl Fn(u32, u32, [i32; 3], f64) -> R + Sync + Send,
    ) -> Result<OpenRows<R>, Error> {
        let rows = self.rows(half);
        if self.counted.is_some() {
            return Ok(OpenRows::Counted(rows));
        }
        if !out.get().is_null() && rows <= cap {
            unsafe { self.write(half, out.get(), row) };
            return Ok(OpenRows::Written(rows));
        }
        let mut owned = Vec::new();
        room_for(&mut owned, rows)?;
        // Safety: `owned` has room for every row, and `write` sets them all.
        unsafe {
            self.write(half, owned.as_mut_ptr(), row);
            owned.set_len(rows);
        }
        Ok(OpenRows::Owned(owned))
    }

    /// The rows as a pair list.
    pub(super) fn into_pairs(self, half: bool) -> Result<Vec<Pair>, Error> {
        let none = Dest(std::ptr::null_mut());
        // Safety: there is no buffer.
        let rows = unsafe {
            self.into_rows(half, &none, 0, |i, j, shift, dist2| Pair {
                i: i as usize,
                j: j as usize,
                shift,
                dist2,
            })
        }?;
        Ok(match rows {
            OpenRows::Owned(pairs) => pairs,
            OpenRows::Written(_) | OpenRows::Counted(_) => Vec::new(),
        })
    }
}

/// Where [`Hits::into_rows`] put the rows.
pub(crate) enum OpenRows<R> {
    /// In the caller's buffer: this many. Only the C ABI passes one.
    Written(#[cfg_attr(not(feature = "capi"), allow(dead_code))] usize),
    /// The caller has no buffer that holds them.
    Owned(Vec<R>),
    /// Nowhere: there are this many, more than a count query keeps.
    Counted(#[cfg_attr(not(feature = "capi"), allow(dead_code))] usize),
}

/// A buffer several jobs write at disjoint slots.
pub(crate) struct Dest<T>(pub(crate) *mut T);
// Safety: jobs write distinct slots.
unsafe impl<T: Send> Send for Dest<T> {}
unsafe impl<T: Send> Sync for Dest<T> {}
impl<T> Dest<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

/// `job(t)` for each `t` in `0..count`.
fn each(count: usize, job: impl Fn(usize) + Sync + Send) {
    #[cfg(feature = "parallel")]
    if count > 1 && crate::pool_width() > 1 {
        use rayon::prelude::*;
        (0..count).into_par_iter().for_each(job);
        return;
    }
    (0..count).for_each(job);
}

/// The atoms of a frame, laid out by bin.
pub(super) struct Slots {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    id: Vec<u32>,
    /// First slot of each bin.
    offsets: Vec<usize>,
    /// Box of the slots of each bin, wide enough for the rounding of the
    /// test they get.
    boxes: Vec<[f64; 6]>,
    /// Positions as given, by slot, when an atom lies outside its cell.
    /// `x`, `y`, and `z` are then moved into it.
    given: Vec<[f64; 3]>,
    /// A slot is in a row when its squared distance is below this.
    cut2: f64,
    /// The bound of the vector test of the pair walk: `cut2`, or more with
    /// `given`.
    screen: f64,
    /// The bound of the vector test of a row, which may read a pair from
    /// its other side: `cut2`, or more with a periodic axis.
    row_screen: f64,
    /// Largest coordinate or shift a test can meet.
    span: f64,
}

impl Slots {
    /// The atoms of `frame`, for pairs with a squared distance below
    /// `cut2`. `None` when some reported shift, or its negation, may not
    /// fit an `i32`.
    pub(super) fn new(
        frame: &Frame,
        cell: &Cell,
        repeats: [i32; 3],
        cut2: f64,
    ) -> Result<Option<Self>, Error> {
        let n = frame.occ.len();
        let mut lo = [0i32; 3];
        let mut hi = [0i32; 3];
        if frame.any_image {
            for image in &frame.image {
                for a in 0..3 {
                    lo[a] = lo[a].min(image[a]);
                    hi[a] = hi[a].max(image[a]);
                }
            }
        }
        let mut span = 0.0f64;
        let h = cell.h();
        for a in 0..3 {
            let far = i64::from(hi[a]) - i64::from(lo[a]) + i64::from(repeats[a]);
            if far >= i64::from(i32::MAX) {
                return Ok(None);
            }
            if far > 0 {
                let edge = h[a].iter().fold(0.0f64, |m, v| m.max(v.abs()));
                span += far as f64 * edge;
            }
        }
        let mut slots = Slots {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            id: Vec::new(),
            offsets: Vec::new(),
            boxes: Vec::new(),
            given: Vec::new(),
            cut2,
            screen: cut2,
            row_screen: cut2,
            span: 0.0,
        };
        let bins = frame.off.len() - 1;
        try_hold(&mut slots.x, n)?;
        try_hold(&mut slots.y, n)?;
        try_hold(&mut slots.z, n)?;
        try_hold(&mut slots.id, n)?;
        try_hold(&mut slots.offsets, bins + 1)?;
        try_hold(&mut slots.boxes, bins)?;
        if frame.any_image {
            try_hold(&mut slots.given, n)?;
        }
        slots.id.extend_from_slice(&frame.occ);
        slots
            .offsets
            .extend(frame.off.iter().map(|&at| at as usize));
        let share = bins.div_ceil(placing_jobs(n)).max(1);
        let mut jobs = Vec::with_capacity(bins.div_ceil(share));
        let mut x = &mut slots.x.spare_capacity_mut()[..n];
        let mut y = &mut slots.y.spare_capacity_mut()[..n];
        let mut z = &mut slots.z.spare_capacity_mut()[..n];
        let mut given = if frame.any_image {
            &mut slots.given.spare_capacity_mut()[..n]
        } else {
            &mut []
        };
        for (t, boxes) in slots.boxes.spare_capacity_mut()[..bins]
            .chunks_mut(share)
            .enumerate()
        {
            let off = &frame.off[t * share..=t * share + boxes.len()];
            let len = (off[boxes.len()] - off[0]) as usize;
            let some = len.min(given.len());
            jobs.push(LayJob {
                off,
                boxes,
                x: cut(&mut x, len),
                y: cut(&mut y, len),
                z: cut(&mut z, len),
                given: cut(&mut given, some),
            });
        }
        let reach = each_job(jobs, |job| job.lay(frame, cell))
            .into_iter()
            .fold(0.0, f64::max);
        // Safety: the jobs together cover every bin and every slot, and each
        // sets all of its own.
        unsafe {
            slots.boxes.set_len(bins);
            slots.x.set_len(n);
            slots.y.set_len(n);
            slots.z.set_len(n);
            if frame.any_image {
                slots.given.set_len(n);
            }
        }
        slots.span = span + reach;
        // Every subtraction of a test, and of the gap to a box, rounds a
        // value of at most twice the span.
        let pad = 8.0 * f64::EPSILON * slots.span;
        for corners in &mut slots.boxes {
            for a in 0..3 {
                corners[a] -= pad;
                corners[3 + a] += pad;
            }
        }
        if span > 0.0 {
            // A shift is three products and two sums, each of at most the
            // span. The moved vector and the one as given meet one shift
            // against three, and their difference stays below 32 roundings
            // of the span on each axis.
            let wide = cut2.sqrt() + 64.0 * f64::EPSILON * slots.span;
            slots.row_screen = wide * wide * (1.0 + 16.0 * f64::EPSILON);
            if frame.any_image {
                slots.screen = slots.row_screen;
            }
        }
        Ok(Some(slots))
    }

    fn cols(&self) -> Cols {
        Cols {
            x: self.x.as_ptr(),
            y: self.y.as_ptr(),
            z: self.z.as_ptr(),
            id: self.id.as_ptr(),
        }
    }

    #[inline(always)]
    fn at(&self, t: usize) -> [f64; 3] {
        [self.x[t], self.y[t], self.z[t]]
    }

    /// The position of slot `t` as given.
    #[inline(always)]
    fn given_at(&self, t: usize) -> [f64; 3] {
        if self.given.is_empty() {
            self.at(t)
        } else {
            self.given[t]
        }
    }

    /// Set `near` to the slots of `from..to` that are not beyond the cutoff
    /// from the box `corners`, ascending.
    #[inline(always)]
    fn near(
        &self,
        from: usize,
        to: usize,
        corners: &[f64; 6],
        limit: f64,
        near: &mut Vec<u32>,
    ) -> Result<(), Error> {
        near.clear();
        try_hold(near, to - from)?;
        let (x, y, z) = (&self.x[from..to], &self.y[from..to], &self.z[from..to]);
        let out = near.as_mut_ptr();
        let mut len = 0;
        for (s, ((&x, &y), &z)) in x.iter().zip(y).zip(z).enumerate() {
            let point = [x, y, z, x, y, z];
            // Safety: `near` has room for every slot, and at most `s` are in
            // it by now.
            unsafe { out.add(len).write((from + s) as u32) };
            len += usize::from(gap2(&point, corners) < limit);
        }
        // Safety: the first `len` are written.
        unsafe { near.set_len(len) };
        Ok(())
    }

    pub(super) fn bins(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Hits a walk expects: each atom meets the density of its own bin.
    fn guess(&self, cutoff: f64, edge: f64) -> usize {
        let around: f64 = self
            .offsets
            .windows(2)
            .map(|bin| ((bin[1] - bin[0]) as f64).powi(2))
            .sum();
        // Half of the cutoff ball, in bins.
        let ball = 2.0944 * (cutoff / edge).powi(3);
        (around * ball).min(1.0e15) as usize
    }
}

/// `r_j + delta - r_i` and its squared length, in the order of operations
/// every walk of an open cell uses.
#[inline(always)]
pub(super) fn image_vector(from: [f64; 3], delta: [f64; 3], to: [f64; 3]) -> ([f64; 3], f64) {
    let d = [
        from[0] + delta[0] - to[0],
        from[1] + delta[1] - to[1],
        from[2] + delta[2] - to[2],
    ];
    (d, d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
}

/// [`Cell::lattice_shift`], and no shift for the cell itself.
#[inline(always)]
pub(super) fn shift_vector(cell: &Cell, s: [i32; 3]) -> [f64; 3] {
    if s == [0; 3] {
        [0.0; 3]
    } else {
        cell.lattice_shift(s[0], s[1], s[2])
    }
}

/// The first `len` values of `rest`, which keeps the others.
fn cut<'a, T>(rest: &mut &'a mut [T], len: usize) -> &'a mut [T] {
    let (head, tail) = std::mem::take(rest).split_at_mut(len);
    *rest = tail;
    head
}

/// Some bins in a row, and the slots of their atoms to set.
struct LayJob<'a> {
    /// First slot of each bin, and of the bin after them.
    off: &'a [u32],
    boxes: &'a mut [MaybeUninit<[f64; 6]>],
    x: &'a mut [MaybeUninit<f64>],
    y: &'a mut [MaybeUninit<f64>],
    z: &'a mut [MaybeUninit<f64>],
    /// Empty when no atom lies outside its cell.
    given: &'a mut [MaybeUninit<[f64; 3]>],
}

impl LayJob<'_> {
    /// Set every box and slot, and return the largest coordinate met.
    fn lay(self, frame: &Frame, cell: &Cell) -> f64 {
        let mut reach = 0.0f64;
        let first = self.off[0];
        for (bin, corners_of) in self.off.windows(2).zip(self.boxes) {
            let mut corners = EMPTY_BOX;
            for slot in bin[0]..bin[1] {
                let atom = frame.occ[slot as usize] as usize;
                let at = (slot - first) as usize;
                let given = frame.pos[atom];
                let mut p = given;
                if frame.any_image {
                    self.given[at].write(given);
                    let [a, b, c] = frame.image[atom];
                    if [a, b, c] != [0; 3] {
                        let back = cell.lattice_shift(a, b, c);
                        p = [p[0] - back[0], p[1] - back[1], p[2] - back[2]];
                    }
                }
                for (v, w) in p.into_iter().zip(given) {
                    reach = reach.max(v.abs()).max(w.abs());
                }
                self.x[at].write(p[0]);
                self.y[at].write(p[1]);
                self.z[at].write(p[2]);
                corners = join(corners, [p[0], p[1], p[2], p[0], p[1], p[2]]);
            }
            corners_of.write(corners);
        }
        reach
    }
}

/// Everything a walk reads.
pub(super) struct Walk<'a> {
    pub(super) frame: &'a Frame,
    pub(super) cell: &'a Cell,
    pub(super) stencil: &'a Stencil,
    pub(super) slots: &'a Slots,
    pub(super) exclude_self: bool,
    pub(super) path: Path,
    /// Set when the caller first wants the number of rows.
    pub(super) count: Option<Count<'a>>,
}

/// How a search for the number of rows treats its hits.
#[derive(Clone, Copy)]
pub(super) struct Count<'a> {
    pub(super) tally: &'a Tally,
    /// What turns the shifts into those of the caller.
    pub(super) basis: Option<&'a Basis>,
}

impl Count<'_> {
    /// Drop `hits`, and return how many there were. A shift that a fill could
    /// not report is the error of the count too.
    fn off(&self, hits: &mut Vec<Hit>) -> Result<usize, Error> {
        if let Some(basis) = self.basis {
            for hit in &*hits {
                basis.given_row(hit.shift, hit.i == hit.j)?;
            }
        }
        let count = hits.len();
        hits.clear();
        Ok(count)
    }
}

/// Chunks per thread, so one with more pairs than its share holds nothing
/// up.
const CHUNKS_PER_THREAD: usize = 8;

impl Walk<'_> {
    /// Hits the search expects.
    pub(super) fn guess(&self, cutoff: f64) -> usize {
        self.slots.guess(cutoff, self.frame.edge)
    }

    /// Length of a search that finds `guess` hits.
    pub(super) fn work(&self, guess: usize) -> usize {
        work_of(self.frame.occ.len(), guess)
    }

    /// Every hit. `guess` hits are expected.
    pub(super) fn hits(&self, guess: usize) -> Result<Hits, Error> {
        let offsets = &self.slots.offsets;
        let bins = offsets.len() - 1;
        let threads = walk_threads(self.work(guess));
        let count = if threads > 1 {
            (threads * CHUNKS_PER_THREAD).min(bins)
        } else {
            1
        };
        // Bin where chunk `t` starts: about as many atoms in each.
        let atoms = offsets[bins];
        let start = |t: usize| offsets[..bins].partition_point(|&at| at < atoms * t / count);
        let mut hits = Hits {
            chunks: CHUNK_POOL.take(),
            counted: None,
        };
        hits.chunks.resize_with(count, Vec::new);
        let mut done: Vec<Result<usize, Error>> = vec![Ok(0); count];
        let (chunks, ends) = (Dest(hits.chunks.as_mut_ptr()), Dest(done.as_mut_ptr()));
        each(count, |t| {
            // Safety: job `t` owns chunk `t` and result `t`.
            let (chunk, done) = unsafe { (&mut *chunks.get().add(t), &mut *ends.get().add(t)) };
            chunk.clear();
            let end = if t + 1 == count { bins } else { start(t + 1) };
            *done = self.range(start(t), end, chunk);
        });
        let dropped = done.into_iter().sum::<Result<usize, Error>>()?;
        hits.settle(dropped, self.count)
    }

    /// Append the hits whose source bin is in `lo..hi`. Returns how many
    /// were counted and not kept, which are none without a tally.
    fn range(&self, lo: usize, hi: usize, out: &mut Vec<Hit>) -> Result<usize, Error> {
        // Safety: `path` is usable here, so its features are on.
        match self.path {
            #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
            Path::Avx512 => unsafe { self.open_range_avx512(lo, hi, out) },
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => unsafe { self.open_range_avx2(lo, hi, out) },
            #[cfg(target_arch = "aarch64")]
            Path::Neon => self.range_w::<2>(lo, hi, out),
            _ => self.range_w::<1>(lo, hi, out),
        }
    }

    /// # Safety
    /// The CPU has AVX-512F, AVX-512VL, and POPCNT.
    #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
    #[target_feature(enable = "avx512f,avx512vl,popcnt")]
    unsafe fn open_range_avx512(
        &self,
        lo: usize,
        hi: usize,
        out: &mut Vec<Hit>,
    ) -> Result<usize, Error> {
        self.range_w::<8>(lo, hi, out)
    }

    /// # Safety
    /// The CPU has AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn open_range_avx2(
        &self,
        lo: usize,
        hi: usize,
        out: &mut Vec<Hit>,
    ) -> Result<usize, Error> {
        self.range_w::<4>(lo, hi, out)
    }

    /// The bins that bin `src` looks into, in walk order, with their
    /// shifts. Empty ones are left out.
    fn partners(&self, src: usize, into: &mut Vec<(usize, [i32; 3])>) {
        let off = &self.slots.offsets;
        into.clear();
        let add = |dst: usize, shift: [i32; 3]| {
            if off[dst] < off[dst + 1] {
                into.push((dst, shift));
            }
        };
        self.stencil.partners(src, self.frame.dims, add);
    }

    #[inline(always)]
    fn range_w<const W: usize>(
        &self,
        lo: usize,
        hi: usize,
        out: &mut Vec<Hit>,
    ) -> Result<usize, Error> {
        let slots = self.slots;
        let off = &slots.offsets[..];
        // Two blocks past the sizes malloc hands from one thread to another.
        // A vector grown from such a block takes the lock of the heap it
        // came from at every step, and all threads then queue for one heap.
        let mut partners = Vec::new();
        try_hold(&mut partners, 128)?;
        let mut near = Vec::new();
        try_hold(&mut near, 512)?;
        let mut held = Held::new();
        // The sum of squares rounds by less.
        let limit = slots.screen * (1.0 + 16.0 * f64::EPSILON);
        for src in lo..hi {
            let (from, to) = (off[src], off[src + 1]);
            if from == to {
                continue;
            }
            self.partners(src, &mut partners);
            let first = slots.id[from];
            for &(dst, shift) in &partners {
                let (mut a, b) = (off[dst], off[dst + 1]);
                // A bin holds its atoms in ascending index.
                if slots.id[b - 1] < first {
                    continue;
                }
                let delta = shift_vector(self.cell, shift);
                let corners = moved(&slots.boxes[dst], delta);
                if gap2(&slots.boxes[src], &corners) >= limit {
                    continue;
                }
                slots.near(from, to, &corners, limit, &mut near)?;
                let link = Link {
                    shift,
                    delta,
                    images: dst == src && shift != [0; 3],
                };
                for &s in &near {
                    let s = s as usize;
                    let i = slots.id[s];
                    // The kernel leaves out the other slots below `i`. A
                    // bin that a loop bound skips whole is a rare branch.
                    while a + SKIP <= b && slots.id[a + SKIP - 1] < i {
                        a += SKIP;
                    }
                    let p = slots.at(s);
                    let test = Target {
                        cols: slots.cols(),
                        offsets: off,
                        steps: &[],
                        near: None,
                        bin: src,
                        p,
                        // An atom is its own image under a shift alone.
                        i: i + u32::from(!link.images),
                        cut2: slots.screen,
                        half: true,
                    };
                    let probe = Probe::onto(p, delta);
                    let mut t = a;
                    while t < b {
                        // Safety: `t..b` are slots, and this is `W`'s path.
                        t = unsafe {
                            if shift != [0; 3] {
                                held.run::<true, W>(&test, &probe, s, t, b)
                            } else {
                                held.run::<false, W>(&test, &probe, s, t, b)
                            }
                        };
                        if t < b {
                            self.flush(&mut held, &link, out)?;
                        }
                    }
                }
                self.flush(&mut held, &link, out)?;
            }
        }
        Ok(held.counted)
    }

    /// Room for the hits held in `out`, which has none left. A search that
    /// may not keep what it has found counts that instead.
    #[cold]
    #[inline(never)]
    fn make_room(&self, held: &mut Held, out: &mut Vec<Hit>) -> Result<(), Error> {
        if let Some(count) = &self.count {
            if count.tally.hold(out.len() - held.told) {
                held.counted += count.off(out)?;
            }
            held.told = out.len();
        }
        if out.capacity() - out.len() < held.len {
            let more = out.capacity().max(4 * HOLD);
            try_hold(out, more)?;
        }
        Ok(())
    }

    /// Append the hits held to `out`, all of them seen through `link`.
    #[inline(always)]
    fn flush(&self, held: &mut Held, link: &Link, out: &mut Vec<Hit>) -> Result<(), Error> {
        let slots = self.slots;
        if out.capacity() - out.len() < held.len {
            self.make_room(held, out)?;
        }
        if slots.given.is_empty() && !link.images {
            let delta = link.delta;
            out.extend(held.pairs().map(|(s, t)| {
                // The vector test decided this one.
                let (_, dist2) = image_vector(slots.at(t), delta, slots.at(s));
                Hit {
                    i: slots.id[s],
                    j: slots.id[t],
                    shift: link.shift,
                    dist2,
                }
            }));
        } else {
            for (s, t) in held.pairs() {
                self.keep(s, t, link, out)?;
            }
        }
        held.len = 0;
        Ok(())
    }

    /// Append the hit of slot `s` with slot `t` when the scalar expression
    /// on the positions as given keeps it.
    #[inline(always)]
    fn keep(&self, s: usize, t: usize, link: &Link, out: &mut Vec<Hit>) -> Result<(), Error> {
        let slots = self.slots;
        let (i, j) = (slots.id[s], slots.id[t]);
        let (mut shift, mut delta) = (link.shift, link.delta);
        if !slots.given.is_empty() {
            let reported = reported_shift(self.frame, i as usize, j as usize, shift)?;
            if reported != shift {
                (shift, delta) = (reported, shift_vector(self.cell, reported));
            }
        }
        let (_, dist2) = image_vector(slots.given_at(t), delta, slots.given_at(s));
        if dist2 >= slots.cut2 {
            return Ok(());
        }
        if i == j && (self.exclude_self || !keep_half(i as usize, i as usize, shift)) {
            return Ok(());
        }
        out.push(Hit { i, j, shift, dist2 });
        Ok(())
    }

    /// `visit(j, shift, vector, dist2)` for every entry of the row of atom
    /// `i` of bin `src`; see [`MixedRows::row`](super::MixedRows::row).
    pub(super) fn row(
        &self,
        i: usize,
        src: usize,
        half: bool,
        plans: &Plans,
        scratch: &mut RowScratch,
        visit: &mut impl FnMut(usize, [i32; 3], [f64; 3], f64) -> bool,
    ) -> Result<bool, Error> {
        let slots = self.slots;
        let plan = match plans.get(src)? {
            Some(kept) => kept,
            None if scratch.bin == Some(src) => &scratch.plan,
            None => {
                self.plan(src, plans, scratch)?;
                match plans.keep(src, std::mem::take(&mut scratch.plan)) {
                    Ok(kept) => kept,
                    Err(plan) => {
                        scratch.plan = plan;
                        scratch.bin = Some(src);
                        &scratch.plan
                    }
                }
            }
        };
        let near = &mut scratch.near;
        let (from, to) = (slots.offsets[src], slots.offsets[src + 1]);
        let at = slots.id[from..to]
            .binary_search(&(i as u32))
            .map_err(|_| Error::Overflow)?;
        let p = slots.at(from + at);
        let pi = slots.given_at(from + at);
        plan.near(p, slots.row_screen, self.path, near)?;
        let test = Target {
            cols: slots.cols(),
            offsets: &slots.offsets,
            steps: &plan.steps,
            near: Some(near),
            bin: src,
            p,
            i: i as u32,
            cut2: slots.row_screen,
            half,
        };
        let folded = !slots.given.is_empty();
        let open = self.stencil.open.is_some();
        let mut sift = Sift::new();
        loop {
            let more = sift.fill(&test, self.path)?;
            for (at, picked) in sift.parts() {
                let step = &plan.steps[at];
                let own = step.shift.map(|v| -v);
                for &t in picked {
                    let t = t as usize;
                    let j = slots.id[t] as usize;
                    if j == i && (step.s == [0; 3] || self.exclude_self) {
                        continue;
                    }
                    let (shift, delta) = if folded {
                        let shift = reported_shift(self.frame, i, j, step.s)?;
                        (shift, shift_vector(self.cell, shift))
                    } else {
                        (step.s, own)
                    };
                    let pj = slots.given_at(t);
                    // The walk tests a pair from its lower atom and a self
                    // image from the side a half list keeps. A row read
                    // from the other side negates that vector. Which side
                    // is a coin toss, so no branch asks. With no shift the
                    // two agree but for the sign of a zero, and the row
                    // has `r_j - r_i`.
                    let upper = (i < j) | (i == j && keep_half(i, i, shift));
                    let ahead = usize::from(upper | open);
                    let (from, to, sign) = [(pi, pj, -1.0), (pj, pi, 1.0)][ahead];
                    let (d, dist2) = image_vector(from, delta.map(|v| sign * v), to);
                    let d = d.map(|v| sign * v);
                    if dist2 >= slots.cut2 {
                        continue;
                    }
                    if half && !upper {
                        continue;
                    }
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

    /// The runs of bin `src`, with their boxes.
    fn plan(&self, src: usize, plans: &Plans, scratch: &mut RowScratch) -> Result<(), Error> {
        scratch.bin = None;
        if scratch.plan.steps.capacity() == 0 {
            scratch.plan = plans.buffers();
        }
        self.partners(src, &mut scratch.partners);
        let steps = &mut scratch.plan.steps;
        steps.clear();
        try_hold(steps, scratch.partners.len())?;
        // The sum of squares rounds by less.
        let limit = self.slots.row_screen * (1.0 + 16.0 * f64::EPSILON);
        let boxes = &self.slots.boxes;
        for &(dst, s) in &scratch.partners {
            // The stencil holds the bins one cutoff away, for a pair that
            // lies on the faces of both.
            let corners = moved(&boxes[dst], shift_vector(self.cell, s));
            if gap2(&boxes[src], &corners) >= limit {
                continue;
            }
            let rel = dst as isize - src as isize;
            if let Some(last) = steps.last_mut() {
                if last.s == s && last.rel + last.bins as isize == rel {
                    last.bins += 1;
                    continue;
                }
            }
            let kind = if s == [0; 3] {
                Kind::Plain
            } else {
                Kind::Target
            };
            steps.push(Step {
                rel,
                bins: 1,
                kind,
                s,
                shift: shift_vector(self.cell, s).map(|v| -v),
            });
        }
        scratch.plan.bound(src, &self.slots.boxes, self.slots.span)
    }
}

/// Slots of a bin passed over at once when all are below the source atom.
const SKIP: usize = 8;

/// How one bin sees another.
struct Link {
    shift: [i32; 3],
    delta: [f64; 3],
    /// The two are images of one bin.
    images: bool,
}

/// Pairs of slots that passed the vector test, before their hits are
/// formed. Forming them in one loop over many source atoms leaves no
/// branch on how many each one has.
struct Held {
    to: Kept,
    from: [MaybeUninit<u32>; HOLD + 2 * SKIP],
    len: usize,
    /// Hits counted and dropped.
    counted: usize,
    /// Hits appended that the tally knows of.
    told: usize,
}

impl Held {
    fn new() -> Self {
        Held {
            to: [MaybeUninit::uninit(); HOLD + 8],
            from: [MaybeUninit::uninit(); HOLD + 2 * SKIP],
            len: 0,
            counted: 0,
            told: 0,
        }
    }

    /// [`keep_run`] of slot `s` against `lo..hi`. Returns the slot to go on
    /// from, which is below `hi` when the pairs must be read first.
    ///
    /// # Safety
    /// As [`keep_run`].
    #[inline(always)]
    unsafe fn run<const SHIFTED: bool, const W: usize>(
        &mut self,
        test: &Target<'_>,
        probe: &Probe,
        s: usize,
        lo: usize,
        hi: usize,
    ) -> usize {
        let (next, len) =
            unsafe { keep_run::<true, SHIFTED, W>(test, probe, lo, hi, &mut self.to, self.len) };
        let mut at = self.len;
        // The store past the last pair is written again by the next slot.
        loop {
            self.from[at..at + SKIP].fill(MaybeUninit::new(s as u32));
            at += SKIP;
            if at >= len {
                break;
            }
        }
        self.len = len;
        next
    }

    /// The pairs, source slot first.
    #[inline(always)]
    fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let pairs = self.from[..self.len].iter().zip(&self.to[..self.len]);
        // Safety: `run` wrote the first `len` of both.
        pairs.map(|(s, t)| unsafe { (s.assume_init() as usize, t.assume_init() as usize) })
    }
}

/// What a visit of rows builds, kept from one row to the next.
#[derive(Default)]
pub(crate) struct RowScratch {
    bin: Option<usize>,
    partners: Vec<(usize, [i32; 3])>,
    plan: Plan,
    near: Vec<u32>,
}

/// The box `corners` moved by `delta`.
#[inline(always)]
fn moved(corners: &[f64; 6], delta: [f64; 3]) -> [f64; 6] {
    std::array::from_fn(|k| corners[k] + delta[k % 3])
}

/// Squared gap between two boxes, 0 when they touch.
#[inline(always)]
fn gap2(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let mut sum = 0.0;
    for k in 0..3 {
        let (below, above) = (b[k] - a[3 + k], a[k] - b[3 + k]);
        let gap = if below > above { below } else { above };
        let gap = if gap > 0.0 { gap } else { 0.0 };
        sum += gap * gap;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::super::{place, stencil_for, strict_cut2, MixedRows, PbcQuery};
    use super::*;
    use crate::cell_for_pbc;

    type Entry = (usize, usize, [i32; 3], [u64; 3], u64);

    /// Whether a half list holds atom `i` with its image at `shift`.
    fn images(exclude_self: bool, i: usize, shift: [i32; 3]) -> bool {
        !exclude_self && shift != [0; 3] && keep_half(i, i, shift)
    }

    /// The hits by a scalar test of every pair of slots of every two
    /// partner bins, with no box and no vector: the order and the bits the
    /// walk promises.
    fn pair_by_pair(walk: &Walk<'_>) -> Vec<Entry> {
        let Frame { pos, off, occ, .. } = walk.frame;
        let atoms = |bin: usize| &occ[off[bin] as usize..off[bin + 1] as usize];
        let mut partners = Vec::new();
        let mut hits = Vec::new();
        for src in 0..off.len() - 1 {
            walk.partners(src, &mut partners);
            for &(dst, shift) in &partners {
                for &i in atoms(src) {
                    for &j in atoms(dst).iter().filter(|&&j| j >= i) {
                        let (i, j) = (i as usize, j as usize);
                        let shift = reported_shift(walk.frame, i, j, shift).unwrap();
                        let (d, dist2) =
                            image_vector(pos[j], shift_vector(walk.cell, shift), pos[i]);
                        let own = i == j && !images(walk.exclude_self, i, shift);
                        if dist2 < walk.slots.cut2 && !own {
                            hits.push((i, j, shift, d.map(f64::to_bits), dist2.to_bits()));
                        }
                    }
                }
            }
        }
        hits
    }

    /// The half list by a scalar test of every pair of atoms in every image
    /// up to `window` cells away.
    fn brute(
        xyz: &[[f64; 3]],
        mask: Option<&[bool]>,
        cell: &Cell,
        window: [i32; 3],
        cut2: f64,
        exclude_self: bool,
    ) -> Vec<Entry> {
        let mut rows = Vec::new();
        for a in -window[0]..=window[0] {
            for b in -window[1]..=window[1] {
                for c in -window[2]..=window[2] {
                    let shift = [a, b, c];
                    let delta = shift_vector(cell, shift);
                    for i in 0..xyz.len() {
                        for j in i..xyz.len() {
                            let own = i == j && !images(exclude_self, i, shift);
                            let masked = mask.is_some_and(|mask| !mask[i] || !mask[j]);
                            let (d, dist2) = image_vector(xyz[j], delta, xyz[i]);
                            if dist2 < cut2 && !own && !masked {
                                rows.push((i, j, shift, d.map(f64::to_bits), dist2.to_bits()));
                            }
                        }
                    }
                }
            }
        }
        rows.sort_unstable();
        rows
    }

    /// Atoms placed on several threads get the frame, the slots, and the
    /// error of one thread.
    #[cfg(feature = "parallel")]
    #[test]
    fn a_pool_places_the_atoms_as_one_thread_does() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let n = super::super::SPLIT_ATOMS + 7;
        let h = [[40.0, 0.0, 0.0], [9.0, 38.0, 0.0], [-5.0, 7.0, 41.0]];
        let mask: Vec<bool> = (0..n).map(|i| i % 7 != 3 && i > 3000).collect();
        for (axes, wide) in [(0, 1.0), (3, 1.0), (4, 3.0), (6, 2.0)] {
            let periodic = [axes & 1 != 0, axes & 2 != 0, axes & 4 != 0];
            let cell = cell_for_pbc(h, [0.25; 3], periodic).unwrap();
            let mut xyz: Vec<[f64; 3]> = (0..n)
                .map(|_| {
                    let f: [f64; 3] = std::array::from_fn(|_| wide * (next() - 0.25));
                    std::array::from_fn(|a| f[0] * h[0][a] + f[1] * h[1][a] + f[2] * h[2][a])
                })
                .collect();
            for mask in [None, Some(&mask[..])] {
                let query = PbcQuery::new(periodic, 4.0).mask(mask);
                let build = || {
                    let frame = place(&xyz, &cell, &query).unwrap();
                    let slots = Slots::new(&frame, &cell, [1; 3], 16.0).unwrap().unwrap();
                    (frame, slots)
                };
                let (one, one_slots) = build();
                let (many, many_slots) = pool.install(build);
                assert_eq!(placing_jobs(n), 1);
                assert_eq!(pool.install(|| placing_jobs(n)), 12);
                assert_eq!(
                    one.n_active,
                    mask.map_or(n, |m| m.iter().filter(|&&m| m).count())
                );
                assert!(one.pos == many.pos && one.image == many.image);
                assert!(one.off == many.off && one.occ == many.occ);
                assert_eq!((one.origin, one.dims), (many.origin, many.dims));
                assert_eq!(
                    (one.n_active, one.any_image),
                    (many.n_active, many.any_image)
                );
                let (a, b) = (one_slots, many_slots);
                assert!(a.x == b.x && a.y == b.y && a.z == b.z && a.id == b.id);
                assert!(a.offsets == b.offsets && a.boxes == b.boxes && a.given == b.given);
                assert_eq!((a.span, a.screen), (b.span, b.screen));
            }
            // The first of two atoms that cannot be placed names the error.
            let query = PbcQuery::new(periodic, 4.0);
            for (first, second) in [(1.0e300, f64::NAN), (f64::NAN, 1.0e300)] {
                xyz[5000] = [first; 3];
                xyz[12000] = [second; 3];
                let one = place(&xyz, &cell, &query).err();
                assert!(one.is_some());
                assert_eq!(pool.install(|| place(&xyz, &cell, &query).err()), one);
            }
        }
    }

    /// Every path finds the hits of the slot by slot walk, in its order and
    /// with its bits, in one piece or in many, and they are the brute-force
    /// pairs. A visit of rows gives the same pairs from both sides.
    #[test]
    fn every_path_finds_the_same_pairs() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Edges, tilt, points, cutoff, bin edge, and cells of origin.
        let cases = [
            ([3.0, 3.0, 3.0], 0.0, 1, 7.0, None, 0.0),
            ([4.0, 5.0, 6.0], 0.3, 5, 8.5, None, 0.0),
            ([9.0, 9.0, 9.0], 0.0, 40, 5.0, Some(2.0), 0.0),
            ([12.0, 12.0, 12.0], -0.4, 90, 6.0, None, 1.0e5),
            ([20.0, 18.0, 23.0], 0.0, 260, 4.0, None, 0.0),
            ([20.0, 18.0, 23.0], 0.4, 260, 4.0, Some(9.0), -7.0),
            ([7.0, 7.0, 7.0], 0.0, 300, 3.0, None, 0.0),
        ];
        let mut entries = 0;
        for (k, (edge, tilt, n, cutoff, hint, far)) in cases.into_iter().enumerate() {
            let h = [
                [edge[0], 0.0, 0.0],
                [tilt * edge[0], edge[1], 0.0],
                [-0.5 * tilt * edge[0], tilt * edge[1], edge[2]],
            ];
            let mask: Vec<bool> = (0..n).map(|i| n == 1 || i % 7 != 3).collect();
            for axes in 0..7 {
                let periodic = [axes & 1 != 0, axes & 2 != 0, axes & 4 != 0];
                let cell = cell_for_pbc(h, [0.25; 3], periodic).unwrap();
                // One in three frames has atoms outside the cell.
                let wide = if axes % 3 == 1 { 3.0 } else { 1.0 };
                let xyz: Vec<[f64; 3]> = (0..n)
                    .map(|_| {
                        let f: [f64; 3] = std::array::from_fn(|_| far + wide * next());
                        std::array::from_fn(|a| {
                            0.25 + f[0] * h[0][a] + f[1] * h[1][a] + f[2] * h[2][a]
                        })
                    })
                    .collect();
                for flags in 0..4 {
                    let (closed, masked) = (flags & 1 != 0, flags & 2 != 0);
                    let query = PbcQuery::new(periodic, cutoff)
                        .cell_hint(hint)
                        .closed(closed)
                        .exclude_self_images(closed)
                        .mask(masked.then_some(&mask[..]));
                    let frame = place(&xyz, &cell, &query).unwrap();
                    let stencil = stencil_for(&frame, &cell, &query).unwrap();
                    let repeats = stencil.key.repeats;
                    let cut2 = strict_cut2(&query);
                    let slots = Slots::new(&frame, &cell, repeats, cut2).unwrap().unwrap();
                    let mut walk = Walk {
                        frame: &frame,
                        cell: &cell,
                        stencil: &stencil,
                        slots: &slots,
                        exclude_self: closed,
                        path: Path::Scalar,
                        count: None,
                    };
                    let want = pair_by_pair(&walk);
                    let apart = |a: usize| {
                        let of = |image: &[i32; 3]| image[a];
                        let hi = frame.image.iter().map(of).max().unwrap();
                        let lo = frame.image.iter().map(of).min().unwrap();
                        i32::from(periodic[a]) * (repeats[a] + 1 + hi.max(0) - lo.min(0))
                    };
                    // Atoms far from the cell are images far apart only when
                    // masked ones stayed at home.
                    let window: [i32; 3] = std::array::from_fn(|a| apart(a).min(9));
                    let mut sorted = want.clone();
                    sorted.sort_unstable();
                    let all = brute(&xyz, query.mask, &cell, window, cut2, closed);
                    assert!(sorted == all, "case {k} axes {axes} flags {flags}");
                    for path in crate::simd::paths_to_compare() {
                        walk.path = path;
                        let name = format!("case {k} axes {axes} flags {flags} on {}", path.name());
                        for guess in [0, 1 << 30] {
                            let hits = walk.hits(guess).unwrap();
                            let got = hits.chunks().iter().flatten();
                            let same = got.clone().count() == want.len()
                                && got.zip(&want).all(|(hit, want)| {
                                    (hit.i as usize, hit.j as usize) == (want.0, want.1)
                                        && (hit.shift, hit.dist2.to_bits()) == (want.2, want.4)
                                });
                            assert!(same, "{name}, {guess} pairs expected");
                        }
                        entries += want.len();
                        let _on = crate::simd::force(path);
                        let rows = MixedRows::build(&xyz, cell.h(), &cell, &query)
                            .unwrap()
                            .unwrap();
                        // The second visit reads the runs the first one kept.
                        for half in [true, false] {
                            let mut scratch = RowScratch::default();
                            let mut got = Vec::new();
                            for i in 0..n {
                                rows.row(i, half, &mut scratch, &mut |j, s, d, dist2| {
                                    // The other side is the walk's vector
                                    // reversed, to the bit.
                                    let turn = !(i < j || (i == j && keep_half(i, i, s)));
                                    let (i, j, s, d) = if turn {
                                        (j, i, s.map(|v| -v), d.map(|v| -v))
                                    } else {
                                        (i, j, s, d)
                                    };
                                    got.push((i, j, s, d.map(f64::to_bits), dist2.to_bits()));
                                    true
                                })
                                .unwrap();
                            }
                            got.sort_unstable();
                            let mut twice = all.clone();
                            if !half {
                                twice.extend_from_slice(&all);
                                twice.sort_unstable();
                            }
                            assert!(got == twice, "{name}, rows, half {half}");
                        }
                    }
                }
            }
        }
        assert!(entries > 200_000, "{entries}");
    }

    /// Runs past what a grid keeps, and pairs at the cutoff and one double
    /// to either side of it, on positions that do not round to a double.
    #[test]
    fn a_box_keeps_every_pair_at_the_cutoff() {
        for (edge, far) in [(4.0, 0.0), (0.7, 0.0), (1.1, 1.0e6), (4.3, -3.0e4)] {
            let step = edge / 4.0;
            let cell = Cell::ortho(edge, edge, edge).unwrap();
            // Every other layer lies one cell on.
            let xyz: Vec<[f64; 3]> = (0..64)
                .map(|k| {
                    let c = [k % 4 + 4 * (k / 16 % 2), k / 4 % 4, k / 16];
                    c.map(|c| far + f64::from(c) * step)
                })
                .collect();
            let exact = 5.0 * step;
            let below = f64::from_bits(exact.to_bits() - 1);
            for cutoff in [below, exact, super::super::next_up(exact)] {
                for (periodic, closed) in [
                    ([false; 3], false),
                    ([false; 3], true),
                    ([true, true, false], false),
                    ([true, true, false], true),
                ] {
                    let query = PbcQuery::new(periodic, cutoff).closed(closed).half(true);
                    let cell = cell_for_pbc(cell.h(), cell.origin(), periodic).unwrap();
                    let mut got: Vec<_> = crate::pairs_within_pbc(&xyz, &cell, &query)
                        .unwrap()
                        .into_iter()
                        .map(|pair| (pair.i, pair.j, pair.shift, pair.dist2.to_bits()))
                        .collect();
                    got.sort_unstable();
                    let window = periodic.map(|on| 4 * i32::from(on));
                    let cut2 = strict_cut2(&query);
                    let want: Vec<_> = brute(&xyz, None, &cell, window, cut2, false)
                        .into_iter()
                        .map(|(i, j, shift, _, dist2)| (i, j, shift, dist2))
                        .collect();
                    assert!(
                        got == want,
                        "edge {edge} cutoff {cutoff} {periodic:?} {closed}"
                    );
                }
            }
        }
    }
}
