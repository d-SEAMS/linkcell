//! Cell-major bins and the certified index-box frontier.
//!
//! Occupants of one bin sit in a contiguous slice (HOOMD / vesin), so the
//! stencil walk is a sequential read. The visited set is a rectangular
//! box in bin index. Every unvisited image lies beyond one of six lattice
//! planes. The perpendicular distance to the nearest of those planes is a
//! lower bound on the unvisited distance, and it is safe to stop once the
//! k-th neighbour is inside it.

use std::sync::Mutex;

use crate::cell::Cell;
use crate::Error;

/// Below this many active points the mesh stays serial. The cubic hot
/// path is 4096 points, and a parallel histogram there costs more than
/// the fold. The fused team query starts at the same count.
#[cfg(all(feature = "parallel", linkcell_openmp))]
pub(crate) const PARALLEL_MESH: usize = 8_192;

const MAX_CELLS: i64 = 16_777_216;
/// Shrink a cutoff slab so a rounded-up plane cannot drop a pair.
const CERT_REL: f64 = 1.0e-8;
const CERT_ABS: f64 = 1.0e-12;

#[derive(Default)]
pub(crate) struct Recycled {
    pub(crate) frac: Vec<[f64; 3]>,
    pub(crate) folded: Vec<[f64; 3]>,
    pub(crate) slot_frac: Vec<[f64; 3]>,
    pub(crate) slot_folded: Vec<[f64; 3]>,
    pub(crate) key: Vec<u32>,
    pub(crate) offsets: Vec<usize>,
    pub(crate) occupants: Vec<usize>,
    pub(crate) counts: Vec<usize>,
    pub(crate) next_slot: Vec<usize>,
    pub(crate) hist: Vec<std::sync::atomic::AtomicUsize>,
}

/// One set of buffers for the process. A search inside a thread pool
/// builds its mesh on whichever worker took the job, so a pool per
/// thread missed on most calls and the next mesh paged in new buffers.
static MESH_POOL: Mutex<Option<Recycled>> = Mutex::new(None);

pub(crate) fn take_recycled() -> Recycled {
    MESH_POOL
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .take()
        .unwrap_or_default()
}

fn recycle(buf: Recycled) {
    const MAX_KEEP: usize = 1 << 20;
    if buf.frac.capacity() > MAX_KEEP || buf.offsets.capacity() > MAX_KEEP {
        return;
    }
    let mut guard = MESH_POOL.lock().unwrap_or_else(|err| err.into_inner());
    if guard.is_none() {
        *guard = Some(buf);
    }
}

/// Fractional bins with cell-major occupants.
pub(crate) struct Mesh {
    pub nx: i32,
    pub ny: i32,
    pub nz: i32,
    pub widths: [f64; 3],
    pub frac: Vec<[f64; 3]>,
    pub folded: Vec<[f64; 3]>,
    /// `frac` and `folded` of each slot's occupant, in slot order: a walk
    /// in bin order reads them in runs whatever order the atoms came in.
    pub(crate) slot_frac: Vec<[f64; 3]>,
    pub(crate) slot_folded: Vec<[f64; 3]>,
    /// Flat bin of each point, in point order.
    pub(crate) key: Vec<u32>,
    pub(crate) offsets: Vec<usize>,
    pub(crate) occupants: Vec<usize>,
    pub(crate) counts: Vec<usize>,
    pub(crate) next_slot: Vec<usize>,
    pub(crate) hist: Vec<std::sync::atomic::AtomicUsize>,
}

impl Drop for Mesh {
    fn drop(&mut self) {
        recycle(Recycled {
            frac: std::mem::take(&mut self.frac),
            folded: std::mem::take(&mut self.folded),
            slot_frac: std::mem::take(&mut self.slot_frac),
            slot_folded: std::mem::take(&mut self.slot_folded),
            key: std::mem::take(&mut self.key),
            offsets: std::mem::take(&mut self.offsets),
            occupants: std::mem::take(&mut self.occupants),
            counts: std::mem::take(&mut self.counts),
            next_slot: std::mem::take(&mut self.next_slot),
            hist: std::mem::take(&mut self.hist),
        });
    }
}

impl Mesh {
    pub(crate) fn build(
        xyz: &[[f64; 3]],
        simbox: &Cell,
        active: Option<&[usize]>,
        edge: f64,
    ) -> Result<Self, Error> {
        let ids = match active {
            Some(list) => Active::List(list),
            None => Active::All(xyz.len()),
        };
        Self::assemble(xyz, simbox, edge, ids)
    }

    fn assemble(
        xyz: &[[f64; 3]],
        simbox: &Cell,
        edge: f64,
        ids: Active<'_>,
    ) -> Result<Self, Error> {
        let widths = simbox.widths();
        let nx = bins_1d(widths[0], edge)?;
        let ny = bins_1d(widths[1], edge)?;
        let nz = bins_1d(widths[2], edge)?;
        let ncell = (i64::from(nx))
            .checked_mul(i64::from(ny))
            .and_then(|v| v.checked_mul(i64::from(nz)))
            .filter(|&v| v > 0 && v <= MAX_CELLS)
            .ok_or(Error::TooManyCells)? as usize;

        let n = xyz.len();
        if let Active::List(list) = ids {
            if list.iter().any(|&i| i >= n) {
                return Err(Error::IndexOutOfRange);
            }
        }
        let n_active = ids.len();
        let mut buf = take_recycled();
        if buf.frac.len() != n {
            buf.frac.resize(n, [0.0; 3]);
            buf.folded.resize(n, [0.0; 3]);
            buf.key.resize(n, 0);
        }
        if buf.offsets.len() != ncell + 1 {
            buf.offsets.clear();
            buf.offsets.resize(ncell + 1, 0);
        }
        buf.occupants.resize(n_active, 0);
        buf.slot_frac.resize(n_active, [0.0; 3]);
        buf.slot_folded.resize(n_active, [0.0; 3]);
        buf.counts.clear();
        buf.counts.resize(ncell, 0);
        buf.next_slot.resize(ncell, 0);

        let _pop = crate::pop::JobTimer::new();
        let mut start = 0usize;
        if let Active::All(len) = ids {
            let path = crate::simd::select();
            let counts = &mut buf.counts;
            start = fold_mesh_at(
                path,
                simbox,
                xyz,
                [nx, ny, nz],
                0,
                len,
                (&mut buf.frac, &mut buf.folded, &mut buf.key),
                |c| counts[c] += 1,
            );
        }
        for slot in start..n_active {
            let i = ids.get(slot);
            let s = simbox.fractional(xyz[i]);
            let b = [
                bin_coord(s[0], nx),
                bin_coord(s[1], ny),
                bin_coord(s[2], nz),
            ];
            let c = flat_cell(b, [nx, ny, nz]);
            buf.frac[i] = s;
            buf.folded[i] = simbox.cartesian(s);
            buf.key[i] = c as u32;
            buf.counts[c] += 1;
        }
        buf.offsets[0] = 0;
        for c in 0..ncell {
            buf.offsets[c + 1] = buf.offsets[c] + buf.counts[c];
        }
        buf.next_slot.copy_from_slice(&buf.offsets[..ncell]);
        for slot in 0..n_active {
            let i = ids.get(slot);
            let c = buf.key[i] as usize;
            let dest = buf.next_slot[c];
            buf.occupants[dest] = i;
            buf.slot_frac[dest] = buf.frac[i];
            buf.slot_folded[dest] = buf.folded[i];
            buf.next_slot[c] = dest + 1;
        }

        Ok(Self {
            nx,
            ny,
            nz,
            widths,
            frac: buf.frac,
            folded: buf.folded,
            slot_frac: buf.slot_frac,
            slot_folded: buf.slot_folded,
            key: buf.key,
            offsets: buf.offsets,
            occupants: buf.occupants,
            counts: buf.counts,
            next_slot: buf.next_slot,
            hist: buf.hist,
        })
    }

    /// Bin index plus the integer image `(na, nb, nc)` of an unfolded cell.
    #[inline(always)]
    pub(crate) fn locate(&self, ix: i32, iy: i32, iz: i32) -> (usize, i32, i32, i32) {
        let (cx, na) = split_axis(ix, self.nx);
        let (cy, nb) = split_axis(iy, self.ny);
        let (cz, nc) = split_axis(iz, self.nz);
        let cell = ((cz * self.ny + cy) * self.nx + cx) as usize;
        (cell, na, nb, nc)
    }

    /// Half-box of bins. The search cap is at least this, and at least
    /// the space diagonal in cell heights.
    pub(crate) fn image_reach(&self) -> i32 {
        self.nx.max(self.ny).max(self.nz) / 2 + 2
    }
}

/// Points per [`MeshStages::fold`] chunk.
const FOLD_CHUNK: usize = 4096;

/// A pointer the stages of one region share. Each stage writes indices
/// no other chunk of that stage writes.
#[derive(Clone, Copy)]
struct Raw<T>(*mut T);

unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

/// [`Mesh::build`] as stages of one [`crate::team`] region: [`fold`]
/// per chunk of points, [`prefix`] once, [`scatter`] per run of bins.
/// The bins, slots, and occupant order are the serial build's: each run
/// of bins is placed by one worker walking the points in order.
///
/// [`fold`]: MeshStages::fold
/// [`prefix`]: MeshStages::prefix
/// [`scatter`]: MeshStages::scatter
pub(crate) struct MeshStages<'a> {
    mesh: Mesh,
    xyz: &'a [[f64; 3]],
    simbox: &'a Cell,
    ids: Active<'a>,
    path: crate::simd::Path,
    parts: usize,
    frac: Raw<[f64; 3]>,
    folded: Raw<[f64; 3]>,
    key: Raw<u32>,
    counts: Raw<usize>,
    offsets: Raw<usize>,
    next: Raw<usize>,
    occupants: Raw<usize>,
    slot_frac: Raw<[f64; 3]>,
    slot_folded: Raw<[f64; 3]>,
    cuts: Raw<usize>,
    _cuts: Vec<usize>,
}

impl<'a> MeshStages<'a> {
    /// Size the buffers. `parts` is the number of scatter runs.
    pub(crate) fn new(
        xyz: &'a [[f64; 3]],
        simbox: &'a Cell,
        active: Option<&'a [usize]>,
        edge: f64,
        parts: usize,
    ) -> Result<Self, Error> {
        let ids = match active {
            Some(list) => Active::List(list),
            None => Active::All(xyz.len()),
        };
        let widths = simbox.widths();
        let nx = bins_1d(widths[0], edge)?;
        let ny = bins_1d(widths[1], edge)?;
        let nz = bins_1d(widths[2], edge)?;
        let ncell = (i64::from(nx))
            .checked_mul(i64::from(ny))
            .and_then(|v| v.checked_mul(i64::from(nz)))
            .filter(|&v| v > 0 && v <= MAX_CELLS)
            .ok_or(Error::TooManyCells)? as usize;
        let n = xyz.len();
        if let Active::List(list) = ids {
            if list.iter().any(|&i| i >= n) {
                return Err(Error::IndexOutOfRange);
            }
        }
        let n_active = ids.len();
        let mut buf = take_recycled();
        if buf.frac.len() != n {
            buf.frac.resize(n, [0.0; 3]);
            buf.folded.resize(n, [0.0; 3]);
            buf.key.resize(n, 0);
        }
        if buf.offsets.len() != ncell + 1 {
            buf.offsets.clear();
            buf.offsets.resize(ncell + 1, 0);
        }
        buf.occupants.resize(n_active, 0);
        buf.slot_frac.resize(n_active, [0.0; 3]);
        buf.slot_folded.resize(n_active, [0.0; 3]);
        buf.counts.clear();
        buf.counts.resize(ncell, 0);
        buf.next_slot.resize(ncell, 0);
        let mut mesh = Mesh {
            nx,
            ny,
            nz,
            widths,
            frac: buf.frac,
            folded: buf.folded,
            slot_frac: buf.slot_frac,
            slot_folded: buf.slot_folded,
            key: buf.key,
            offsets: buf.offsets,
            occupants: buf.occupants,
            counts: buf.counts,
            next_slot: buf.next_slot,
            hist: buf.hist,
        };
        let parts = parts.clamp(1, 32).min(ncell);
        let mut cuts = vec![0usize; parts + 1];
        Ok(MeshStages {
            xyz,
            simbox,
            ids,
            path: crate::simd::select(),
            parts,
            frac: Raw(mesh.frac.as_mut_ptr()),
            folded: Raw(mesh.folded.as_mut_ptr()),
            key: Raw(mesh.key.as_mut_ptr()),
            counts: Raw(mesh.counts.as_mut_ptr()),
            offsets: Raw(mesh.offsets.as_mut_ptr()),
            next: Raw(mesh.next_slot.as_mut_ptr()),
            occupants: Raw(mesh.occupants.as_mut_ptr()),
            slot_frac: Raw(mesh.slot_frac.as_mut_ptr()),
            slot_folded: Raw(mesh.slot_folded.as_mut_ptr()),
            cuts: Raw(cuts.as_mut_ptr()),
            _cuts: cuts,
            mesh,
        })
    }

    /// Bins per axis.
    pub(crate) fn nbin(&self) -> [i32; 3] {
        [self.mesh.nx, self.mesh.ny, self.mesh.nz]
    }

    pub(crate) fn widths(&self) -> [f64; 3] {
        self.mesh.widths
    }

    pub(crate) fn ncell(&self) -> usize {
        self.mesh.counts.len()
    }

    pub(crate) fn n_active(&self) -> usize {
        self.ids.len()
    }

    pub(crate) fn fold_chunks(&self) -> usize {
        self.ids.len().div_ceil(FOLD_CHUNK)
    }

    pub(crate) fn scatter_chunks(&self) -> usize {
        self.parts
    }

    /// Fractional, folded, and bin of the points of chunk `c`, each bin
    /// counted with an atomic add.
    pub(crate) fn fold(&self, c: usize) {
        let n_active = self.ids.len();
        let lo = c * FOLD_CHUNK;
        let hi = (lo + FOLD_CHUNK).min(n_active);
        if lo >= hi {
            return;
        }
        let nbin = self.nbin();
        let [nx, ny, nz] = nbin;
        // SAFETY: `counts` has `ncell` entries and `AtomicUsize` has the
        // layout of `usize`; every write in this stage is atomic.
        let counts = unsafe {
            std::slice::from_raw_parts(
                self.counts.0 as *const std::sync::atomic::AtomicUsize,
                self.ncell(),
            )
        };
        let add = |b: usize| {
            counts[b].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        };
        let simbox = self.simbox;
        match self.ids {
            Active::All(_) => {
                let len = hi - lo;
                let p = &self.xyz[lo..hi];
                // SAFETY: chunk `c` owns points `lo..hi` of these arrays.
                let (f, fold, b) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(self.frac.0.add(lo), len),
                        std::slice::from_raw_parts_mut(self.folded.0.add(lo), len),
                        std::slice::from_raw_parts_mut(self.key.0.add(lo), len),
                    )
                };
                let start = fold_mesh_at(
                    self.path,
                    simbox,
                    p,
                    nbin,
                    0,
                    len,
                    (&mut *f, &mut *fold, &mut *b),
                    add,
                );
                for t in start..len {
                    let s = simbox.fractional(p[t]);
                    let cell = flat_cell(
                        [
                            bin_coord(s[0], nx),
                            bin_coord(s[1], ny),
                            bin_coord(s[2], nz),
                        ],
                        nbin,
                    );
                    f[t] = s;
                    fold[t] = simbox.cartesian(s);
                    b[t] = cell as u32;
                    add(cell);
                }
            }
            Active::List(list) => {
                for &i in &list[lo..hi] {
                    let s = simbox.fractional(self.xyz[i]);
                    let cell = flat_cell(
                        [
                            bin_coord(s[0], nx),
                            bin_coord(s[1], ny),
                            bin_coord(s[2], nz),
                        ],
                        nbin,
                    );
                    // SAFETY: the list holds each point once.
                    unsafe {
                        self.frac.0.add(i).write(s);
                        self.folded.0.add(i).write(simbox.cartesian(s));
                        self.key.0.add(i).write(cell as u32);
                    }
                    add(cell);
                }
            }
        }
    }

    /// Bin offsets, and the runs of bins each [`MeshStages::scatter`]
    /// chunk owns: about `n / parts` points each.
    pub(crate) fn prefix(&self) {
        let ncell = self.ncell();
        let n_active = self.ids.len();
        // SAFETY: one chunk; the fold stage has finished.
        let (counts, offsets, cuts) = unsafe {
            (
                std::slice::from_raw_parts(self.counts.0, ncell),
                std::slice::from_raw_parts_mut(self.offsets.0, ncell + 1),
                std::slice::from_raw_parts_mut(self.cuts.0, self.parts + 1),
            )
        };
        let mut acc = 0usize;
        for c in 0..ncell {
            offsets[c] = acc;
            acc += counts[c];
        }
        offsets[ncell] = acc;
        cuts[0] = 0;
        for t in 1..self.parts {
            let want = (n_active as u128)
                .saturating_mul(t as u128)
                / self.parts as u128;
            let want = want as usize;
            let c = offsets[..ncell].partition_point(|&o| o < want);
            cuts[t] = c.max(cuts[t - 1]);
        }
        cuts[self.parts] = ncell;
    }

    /// Place the points of run `t` of bins, in point order.
    pub(crate) fn scatter(&self, t: usize) {
        let ncell = self.ncell();
        // SAFETY: the prefix stage has finished; run `t` owns bins
        // `lo..hi`, the next free slot of each, and their slots.
        let (lo, hi, offsets, key, frac, folded) = unsafe {
            let cuts = std::slice::from_raw_parts(self.cuts.0, self.parts + 1);
            let n = self.xyz.len();
            (
                cuts[t],
                cuts[t + 1],
                std::slice::from_raw_parts(self.offsets.0, ncell + 1),
                std::slice::from_raw_parts(self.key.0, n),
                std::slice::from_raw_parts(self.frac.0, n),
                std::slice::from_raw_parts(self.folded.0, n),
            )
        };
        if lo >= hi {
            return;
        }
        let own = unsafe { std::slice::from_raw_parts_mut(self.next.0.add(lo), hi - lo) };
        own.copy_from_slice(&offsets[lo..hi]);
        let mut place = |i: usize| {
            let c = key[i] as usize;
            if c >= lo && c < hi {
                let dest = own[c - lo];
                own[c - lo] = dest + 1;
                // SAFETY: slot `dest` lies in this run's bins.
                unsafe {
                    self.occupants.0.add(dest).write(i);
                    self.slot_frac.0.add(dest).write(frac[i]);
                    self.slot_folded.0.add(dest).write(folded[i]);
                }
            }
        };
        match self.ids {
            Active::All(n) => (0..n).for_each(&mut place),
            Active::List(list) => list.iter().for_each(|&i| place(i)),
        }
    }

    /// The mesh, for reads after the scatter stage.
    pub(crate) fn mesh(&self) -> &Mesh {
        &self.mesh
    }
}

pub(crate) fn target_edge(simbox: &Cell, hint: Option<f64>, fallback: f64) -> f64 {
    let mut edge = hint.unwrap_or(fallback);
    if !edge.is_finite() || edge <= 0.0 {
        edge = fallback;
    }
    let w = simbox.widths();
    edge.min(w[0]).min(w[1]).min(w[2])
}

/// Index box grown from `prev` to `reach`. `prev` of `-1` visits the
/// whole box, including the home cell. Later calls visit only the new
/// faces, so a short axis can grow while a long axis stays put.
pub(crate) fn for_new_layer(prev: [i32; 3], reach: [i32; 3], mut visit: impl FnMut(i32, i32, i32)) {
    let [px, py, pz] = [i64::from(prev[0]), i64::from(prev[1]), i64::from(prev[2])];
    let [rx, ry, rz] = [i64::from(reach[0]), i64::from(reach[1]), i64::from(reach[2])];
    // A negative radius is an empty layer. Negating i32::MIN panics.
    if rx < 0 || ry < 0 || rz < 0 {
        return;
    }
    let mut dz = -rz;
    while dz <= rz {
        let mut dy = -ry;
        while dy <= ry {
            let mut dx = -rx;
            while dx <= rx {
                if dx.abs() <= px && dy.abs() <= py && dz.abs() <= pz {
                    dx += 1;
                    continue;
                }
                visit(dx as i32, dy as i32, dz as i32);
                dx += 1;
            }
            dy += 1;
        }
        dz += 1;
    }
}

/// Perpendicular gap from fractional coordinate `s` to the nearest
/// plane just outside an index interval of radius `reach`.
///
/// Bins are half-open, so an unvisited point lies past this plane. A
/// neighbour sitting on the plane is still inside the visited interval.
pub(crate) fn axis_gap(s: f64, bin: i32, reach: i32, n: i32, w: f64) -> f64 {
    if n <= 0 {
        return 0.0;
    }
    let nf = f64::from(n);
    let plus_i = i64::from(bin) + i64::from(reach) + 1;
    let minus_i = i64::from(bin) - i64::from(reach);
    let plus = (plus_i as f64 / nf - s) * w;
    let minus = (s - minus_i as f64 / nf) * w;
    let gap = plus.min(minus);
    // A rounded-up plane is larger than the true gap and stops the walk
    // early. Shrink with the same margin as slab_dist2. A non-positive
    // gap is already inside the visited box, so the bound stays zero.
    if !gap.is_finite() || gap <= 0.0 {
        return 0.0;
    }
    certify(gap)
}

/// Squared lower bound on the distance from `s` to an image bin.
pub(crate) fn slab_dist2(s: [f64; 3], unfolded: [i32; 3], n: [i32; 3], w: [f64; 3]) -> f64 {
    let mut gap = 0.0_f64;
    for a in 0..3 {
        if n[a] <= 0 {
            return 0.0;
        }
        let nf = f64::from(n[a]);
        let u = i64::from(unfolded[a]);
        let lo = u as f64 / nf;
        let hi = (u + 1) as f64 / nf;
        let axis = if s[a] < lo {
            (lo - s[a]) * w[a]
        } else if s[a] > hi {
            (s[a] - hi) * w[a]
        } else {
            0.0
        };
        gap = gap.max(axis);
    }
    let d = certify(gap);
    d * d
}

/// Active ids. `All` is `0..n` without a side buffer. `List` is a mask
/// filter. Each index appears once; the parallel fill writes `frac[i]`
/// from one slot only.
#[derive(Clone, Copy)]
enum Active<'a> {
    All(usize),
    List(&'a [usize]),
}

impl Active<'_> {
    fn len(self) -> usize {
        match self {
            Active::All(n) => n,
            Active::List(list) => list.len(),
        }
    }

    fn get(self, slot: usize) -> usize {
        match self {
            Active::All(_) => slot,
            Active::List(list) => list[slot],
        }
    }
}

fn bins_1d(width: f64, edge: f64) -> Result<i32, Error> {
    // NaN.max(1.0) is 1.0, and a negative edge floors to one bin. Either
    // used to build a mesh that silently dropped pairs.
    if !width.is_finite() || !edge.is_finite() || width <= 0.0 || edge <= 0.0 {
        return Err(Error::TooManyCells);
    }
    let mut n = (width / edge).floor().max(1.0);
    if !n.is_finite() || n > 1_000_000.0 {
        return Err(Error::TooManyCells);
    }
    // An integral width/edge, or a ratio that rounds up to the next
    // integer, leaves the bin no wider than the cutoff. A pair at
    // distance `edge` then sits two bins apart and a +/-1 stencil drops
    // it. Step down until the bin clears the slab margin. n == 1 is the
    // whole box; periodic images cover that case.
    while n > 1.0 {
        let bin_w = width / n;
        if bin_w > edge && (bin_w - edge) > edge * CERT_REL + CERT_ABS {
            break;
        }
        n -= 1.0;
    }
    Ok(n as i32)
}

/// Box constants of the wide fold. AVX-512 uses eight lanes, AVX2 four,
/// NEON two. The values are the scalar cell's.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) struct Fold8 {
    origin: [f64; 3],
    widths: [f64; 3],
    h: [[f64; 3]; 3],
    hinv: [[f64; 3]; 3],
    ortho: bool,
    n: [i32; 3],
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Fold8 {
    pub(crate) fn new(simbox: &Cell, n: [i32; 3]) -> Self {
        Fold8 {
            origin: simbox.origin(),
            widths: simbox.widths(),
            h: simbox.h(),
            hinv: simbox.hinv(),
            ortho: simbox.is_ortho(),
            n,
        }
    }
}

/// Fractional coordinates, folded positions, and bins of the eight
/// packed `x y z` rows at `base`, with [`Cell::fractional`],
/// [`Cell::cartesian`], and the bin truncation of [`Mesh::build`] done
/// lane by lane in the same order (a division, or the `Hinv` product,
/// then `wrap01`; `H` then the origin), so every value is the same bits.
///
/// # Safety
/// AVX-512F is available and `base` is readable for 24 doubles.
#[allow(clippy::incompatible_msrv, clippy::type_complexity)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn fold8(
    f: &Fold8,
    base: *const f64,
) -> ([[f64; 8]; 3], [[f64; 8]; 3], [[i32; 8]; 3]) {
    use std::arch::x86_64::{_mm256_storeu_si256, _mm512_storeu_pd};
    let (s, p, b) = fold8_regs(f, base);
    let mut so = [[0.0f64; 8]; 3];
    let mut po = [[0.0f64; 8]; 3];
    let mut bo = [[0i32; 8]; 3];
    for ax in 0..3 {
        _mm512_storeu_pd(so[ax].as_mut_ptr(), s[ax]);
        _mm512_storeu_pd(po[ax].as_mut_ptr(), p[ax]);
        _mm256_storeu_si256(bo[ax].as_mut_ptr() as *mut _, b[ax]);
    }
    (so, po, bo)
}

/// [`fold8`] in registers.
///
/// # Safety
/// AVX-512F is available and `base` is readable for 24 doubles.
#[allow(clippy::incompatible_msrv, clippy::type_complexity)]
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn fold8_regs(
    f: &Fold8,
    base: *const f64,
) -> (
    [std::arch::x86_64::__m512d; 3],
    [std::arch::x86_64::__m512d; 3],
    [std::arch::x86_64::__m256i; 3],
) {
    use std::arch::x86_64::{
        __m512d, _mm256_max_epi32, _mm256_min_epi32, _mm256_set1_epi32, _mm256_setzero_si256,
        _mm512_add_pd, _mm512_cmp_pd_mask, _mm512_cvttpd_epi32, _mm512_div_pd, _mm512_loadu_pd,
        _mm512_mask_blend_pd, _mm512_mask_permutex2var_pd, _mm512_mul_pd, _mm512_permutex2var_pd,
        _mm512_roundscale_pd, _mm512_set1_pd, _mm512_setr_epi64, _mm512_setzero_pd, _mm512_sub_pd,
        _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ,
    };
    let bc = |v: f64| _mm512_set1_pd(v);
    let one = bc(1.0);
    let (o, w, h, hinv, n) = (f.origin, f.widths, f.h, f.hinv, f.n);
    // `wrap01` follows minimage `floor_fast` on x86_64: trunc toward
    // zero, `-0` becomes `+0`, then one less when that trunc is above
    // the input. A result that rounds to one is zero. The previous
    // round-toward-minus-infinity floor mapped an input of `-0` to a
    // fraction of `+0`. Scalar `floor_fast` keeps that input as `-0`.
    let wrap01 = |s: __m512d| {
        let zero = _mm512_setzero_pd();
        let trunc = _mm512_roundscale_pd::<0x0b>(s);
        let trunc =
            _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_EQ_OQ>(trunc, zero), trunc, zero);
        let floor = _mm512_mask_blend_pd(
            _mm512_cmp_pd_mask::<_CMP_GT_OQ>(trunc, s),
            trunc,
            _mm512_sub_pd(trunc, one),
        );
        let t = _mm512_sub_pd(s, floor);
        _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_GE_OQ>(t, one), t, zero)
    };
    let a = _mm512_loadu_pd(base);
    let b = _mm512_loadu_pd(base.add(8));
    let c = _mm512_loadu_pd(base.add(16));
    let x = _mm512_mask_permutex2var_pd(
        _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), b),
        0xc0,
        _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 10, 13),
        c,
    );
    let y = _mm512_mask_permutex2var_pd(
        _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), b),
        0xe0,
        _mm512_setr_epi64(0, 0, 0, 0, 0, 8, 11, 14),
        c,
    );
    let z = _mm512_mask_permutex2var_pd(
        _mm512_permutex2var_pd(a, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), b),
        0xe0,
        _mm512_setr_epi64(0, 0, 0, 0, 0, 9, 12, 15),
        c,
    );
    let d = [
        _mm512_sub_pd(x, bc(o[0])),
        _mm512_sub_pd(y, bc(o[1])),
        _mm512_sub_pd(z, bc(o[2])),
    ];
    let s = if f.ortho {
        [
            wrap01(_mm512_div_pd(d[0], bc(w[0]))),
            wrap01(_mm512_div_pd(d[1], bc(w[1]))),
            wrap01(_mm512_div_pd(d[2], bc(w[2]))),
        ]
    } else {
        let row = |r: usize| {
            _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(bc(hinv[0][r]), d[0]),
                    _mm512_mul_pd(bc(hinv[1][r]), d[1]),
                ),
                _mm512_mul_pd(bc(hinv[2][r]), d[2]),
            )
        };
        [wrap01(row(0)), wrap01(row(1)), wrap01(row(2))]
    };
    let cart = |r: usize| {
        _mm512_add_pd(
            _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(bc(h[0][r]), s[0]),
                    _mm512_mul_pd(bc(h[1][r]), s[1]),
                ),
                _mm512_mul_pd(bc(h[2][r]), s[2]),
            ),
            bc(o[r]),
        )
    };
    let bin = |ax: usize| {
        let t = _mm512_cvttpd_epi32(_mm512_mul_pd(s[ax], bc(f64::from(n[ax]))));
        _mm256_min_epi32(
            _mm256_max_epi32(t, _mm256_setzero_si256()),
            _mm256_set1_epi32(n[ax] - 1),
        )
    };
    (s, [cart(0), cart(1), cart(2)], [bin(0), bin(1), bin(2)])
}

/// The three per-point arrays of a mesh: fractional, folded, flat bin.
type MeshOut<'a> = (&'a mut [[f64; 3]], &'a mut [[f64; 3]], &'a mut [u32]);

/// Fold one thread's chunk into the matching slices and that thread's histogram.
///
/// `xyz` and `out` cover only this chunk, in the same order. `hist` is the
/// full bin count. `path` was chosen on the calling thread.
#[cfg(all(feature = "parallel", linkcell_openmp))]
pub(crate) fn fold_chunk(
    simbox: &Cell,
    xyz: &[[f64; 3]],
    nbin: [i32; 3],
    out: MeshOut<'_>,
    hist: &mut [usize],
    path: crate::simd::Path,
) {
    let n = xyz.len();
    let [nx, ny, nz] = nbin;
    let (frac, folded, key) = out;
    let start = fold_mesh_at(path, simbox, xyz, nbin, 0, n, (frac, folded, key), |c| {
        hist[c] += 1
    });
    for i in start..n {
        let s = simbox.fractional(xyz[i]);
        let b = [
            bin_coord(s[0], nx),
            bin_coord(s[1], ny),
            bin_coord(s[2], nz),
        ];
        let c = flat_cell(b, nbin);
        frac[i] = s;
        folded[i] = simbox.cartesian(s);
        key[i] = c as u32;
        hist[c] += 1;
    }
}

/// Bin counts and perpendicular widths for `edge`.
#[cfg(all(feature = "parallel", linkcell_openmp))]
pub(crate) fn grid(simbox: &Cell, edge: f64) -> Result<([i32; 3], [f64; 3], usize), Error> {
    let widths = simbox.widths();
    let nx = bins_1d(widths[0], edge)?;
    let ny = bins_1d(widths[1], edge)?;
    let nz = bins_1d(widths[2], edge)?;
    let ncell = (i64::from(nx))
        .checked_mul(i64::from(ny))
        .and_then(|v| v.checked_mul(i64::from(nz)))
        .filter(|&v| v > 0 && v <= MAX_CELLS)
        .ok_or(Error::TooManyCells)? as usize;
    Ok(([nx, ny, nz], widths, ncell))
}

/// Fold `xyz[lo..hi]` with `path`, and add each bin to `count`.
/// Returns the first index left for the scalar fold.
#[allow(clippy::too_many_arguments)]
fn fold_mesh_at(
    path: crate::simd::Path,
    simbox: &Cell,
    xyz: &[[f64; 3]],
    n: [i32; 3],
    lo: usize,
    hi: usize,
    out: MeshOut<'_>,
    count: impl FnMut(usize),
) -> usize {
    match path {
        #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
        crate::simd::Path::Avx512 => fold_mesh_avx512(simbox, xyz, n, lo, hi, out, count),
        #[cfg(target_arch = "x86_64")]
        crate::simd::Path::Avx2 => fold_mesh_avx2(simbox, xyz, n, lo, hi, out, count),
        #[cfg(target_arch = "aarch64")]
        crate::simd::Path::Neon => fold_mesh_neon(simbox, xyz, n, lo, hi, out, count),
        _ => lo,
    }
}

/// Fold `xyz[lo..hi]` into `frac`, `folded`, and `key` at the same
/// indices, eight at a time on AVX-512, and add each to `counts`;
/// returns the first index left for the scalar fold.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
fn fold_mesh_avx512(
    simbox: &Cell,
    xyz: &[[f64; 3]],
    n: [i32; 3],
    lo: usize,
    hi: usize,
    out: MeshOut<'_>,
    mut count: impl FnMut(usize),
) -> usize {
    if !std::is_x86_feature_detected!("avx512f") {
        return lo;
    }
    let (frac, folded, key) = out;
    let f = Fold8::new(simbox, n);
    let flat = xyz.as_ptr() as *const f64;
    let mut k = lo;
    while k + 8 <= hi {
        // Safety: AVX-512F was detected and rows `k..k + 8` are in `xyz`.
        let (s, p, b) = unsafe { fold8(&f, flat.add(3 * k)) };
        for l in 0..8 {
            let i = k + l;
            frac[i] = [s[0][l], s[1][l], s[2][l]];
            folded[i] = [p[0][l], p[1][l], p[2][l]];
            let c = flat_cell([b[0][l], b[1][l], b[2][l]], n);
            key[i] = c as u32;
            count(c);
        }
        k += 8;
    }
    k
}

/// Fractional coordinates, folded positions, and bins of the four
/// packed `x y z` rows at `base`. Lane order matches [`fold8`]: a
/// division, or the `Hinv` product, then `wrap01`; `H` then the origin.
/// Sums are separate multiplies and adds.
///
/// The shuffle control is lane sources, low lane in the low bits:
/// `x` is `(a0, a3, b2, c1)`, `y` is `(a1, b0, b3, c2)`, `z` is
/// `(a2, b1, c0, c3)`, with `a` the first four doubles.
///
/// # Safety
/// AVX2 is available and `base` is readable for 12 doubles.
/// FMA is a selection gate in [`crate::simd`] and is not enabled here.
#[allow(clippy::incompatible_msrv, clippy::type_complexity)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
#[inline]
unsafe fn fold4(f: &Fold8, base: *const f64) -> ([[f64; 4]; 3], [[f64; 4]; 3], [[i32; 4]; 3]) {
    use std::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_blend_pd, _mm256_blendv_pd, _mm256_cmp_pd,
        _mm256_cvttpd_epi32, _mm256_div_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_permute4x64_pd,
        _mm256_round_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
        _mm_max_epi32, _mm_min_epi32, _mm_set1_epi32, _mm_setzero_si128, _mm_storeu_si128,
        _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ,
    };
    let bc = |v: f64| _mm256_set1_pd(v);
    let one = bc(1.0);
    let (o, w, h, hinv, n) = (f.origin, f.widths, f.h, f.hinv, f.n);
    // `wrap01` follows minimage `floor_fast` on x86_64: trunc toward
    // zero, `-0` becomes `+0`, then one less when that trunc is above
    // the input. A result that rounds to one is zero.
    let wrap01 = |s: __m256d| {
        let zero = _mm256_setzero_pd();
        let trunc = _mm256_round_pd::<0x0b>(s);
        let trunc = _mm256_blendv_pd(trunc, zero, _mm256_cmp_pd::<_CMP_EQ_OQ>(trunc, zero));
        let floor = _mm256_blendv_pd(
            trunc,
            _mm256_sub_pd(trunc, one),
            _mm256_cmp_pd::<_CMP_GT_OQ>(trunc, s),
        );
        let t = _mm256_sub_pd(s, floor);
        _mm256_blendv_pd(t, zero, _mm256_cmp_pd::<_CMP_GE_OQ>(t, one))
    };
    let a = _mm256_loadu_pd(base);
    let b = _mm256_loadu_pd(base.add(4));
    let c = _mm256_loadu_pd(base.add(8));
    // a = x0 y0 z0 x1, b = y1 z1 x2 y2, c = z2 x3 y3 z3.
    let x = _mm256_blend_pd::<0b1000>(
        _mm256_blend_pd::<0b0100>(
            _mm256_permute4x64_pd::<0x0c>(a),
            _mm256_permute4x64_pd::<0x20>(b),
        ),
        _mm256_permute4x64_pd::<0x40>(c),
    );
    let y = _mm256_blend_pd::<0b1000>(
        _mm256_blend_pd::<0b0110>(
            _mm256_permute4x64_pd::<0x01>(a),
            _mm256_permute4x64_pd::<0x30>(b),
        ),
        _mm256_permute4x64_pd::<0x80>(c),
    );
    let z = _mm256_blend_pd::<0b1100>(
        _mm256_blend_pd::<0b0010>(
            _mm256_permute4x64_pd::<0x02>(a),
            _mm256_permute4x64_pd::<0x04>(b),
        ),
        _mm256_permute4x64_pd::<0xc5>(c),
    );
    let d = [
        _mm256_sub_pd(x, bc(o[0])),
        _mm256_sub_pd(y, bc(o[1])),
        _mm256_sub_pd(z, bc(o[2])),
    ];
    let s = if f.ortho {
        [
            wrap01(_mm256_div_pd(d[0], bc(w[0]))),
            wrap01(_mm256_div_pd(d[1], bc(w[1]))),
            wrap01(_mm256_div_pd(d[2], bc(w[2]))),
        ]
    } else {
        let row = |r: usize| {
            _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_mul_pd(bc(hinv[0][r]), d[0]),
                    _mm256_mul_pd(bc(hinv[1][r]), d[1]),
                ),
                _mm256_mul_pd(bc(hinv[2][r]), d[2]),
            )
        };
        [wrap01(row(0)), wrap01(row(1)), wrap01(row(2))]
    };
    let cart = |r: usize| {
        _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_mul_pd(bc(h[0][r]), s[0]),
                    _mm256_mul_pd(bc(h[1][r]), s[1]),
                ),
                _mm256_mul_pd(bc(h[2][r]), s[2]),
            ),
            bc(o[r]),
        )
    };
    let bin = |ax: usize| {
        let t = _mm256_cvttpd_epi32(_mm256_mul_pd(s[ax], bc(f64::from(n[ax]))));
        _mm_min_epi32(
            _mm_max_epi32(t, _mm_setzero_si128()),
            _mm_set1_epi32(n[ax] - 1),
        )
    };
    let mut so = [[0.0f64; 4]; 3];
    let mut po = [[0.0f64; 4]; 3];
    let mut bo = [[0i32; 4]; 3];
    let p = [cart(0), cart(1), cart(2)];
    let bins = [bin(0), bin(1), bin(2)];
    for ax in 0..3 {
        _mm256_storeu_pd(so[ax].as_mut_ptr(), s[ax]);
        _mm256_storeu_pd(po[ax].as_mut_ptr(), p[ax]);
        _mm_storeu_si128(bo[ax].as_mut_ptr().cast(), bins[ax]);
    }
    (so, po, bo)
}

/// [`fold_mesh_avx512`] four points at a time.
#[cfg(target_arch = "x86_64")]
fn fold_mesh_avx2(
    simbox: &Cell,
    xyz: &[[f64; 3]],
    n: [i32; 3],
    lo: usize,
    hi: usize,
    out: MeshOut<'_>,
    mut count: impl FnMut(usize),
) -> usize {
    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        return lo;
    }
    let (frac, folded, key) = out;
    let f = Fold8::new(simbox, n);
    let flat = xyz.as_ptr() as *const f64;
    let mut k = lo;
    while k + 4 <= hi {
        // Safety: AVX2 was detected and rows `k..k + 4` are in `xyz`.
        // FMA gates selection only. It is not enabled on `fold4`.
        let (s, p, b) = unsafe { fold4(&f, flat.add(3 * k)) };
        for l in 0..4 {
            let i = k + l;
            frac[i] = [s[0][l], s[1][l], s[2][l]];
            folded[i] = [p[0][l], p[1][l], p[2][l]];
            let c = flat_cell([b[0][l], b[1][l], b[2][l]], n);
            key[i] = c as u32;
            count(c);
        }
        k += 4;
    }
    k
}

/// [`fold4`] for two points. `a` is `x0 y0`, `b` is `z0 x1`, `c` is `y1 z1`.
///
/// # Safety
/// NEON is available and `base` is readable for 6 doubles.
#[allow(clippy::type_complexity)]
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn fold2(f: &Fold8, base: *const f64) -> ([[f64; 2]; 3], [[f64; 2]; 3], [[i32; 2]; 3]) {
    use std::arch::aarch64::{
        float64x2_t, vaddq_f64, vbslq_f64, vceqq_f64, vcgeq_f64, vcgtq_f64, vcombine_f64,
        vcvtq_s64_f64, vdivq_f64, vdupq_n_f64, vget_high_f64, vget_low_f64, vgetq_lane_s64,
        vld1q_f64, vmulq_f64, vrndq_f64, vst1q_f64, vsubq_f64,
    };
    let a = vld1q_f64(base);
    let b = vld1q_f64(base.add(2));
    let c = vld1q_f64(base.add(4));
    let x = vcombine_f64(vget_low_f64(a), vget_high_f64(b));
    let y = vcombine_f64(vget_high_f64(a), vget_low_f64(c));
    let z = vcombine_f64(vget_low_f64(b), vget_high_f64(c));
    let bc = |v: f64| vdupq_n_f64(v);
    let one = bc(1.0);
    let zero = vdupq_n_f64(0.0);
    let (o, w, h, hinv, nbin) = (f.origin, f.widths, f.h, f.hinv, f.n);
    // `wrap01` follows minimage `floor_fast`, which truncates on every
    // architecture: trunc toward zero (`vrndq`), `-0` becomes `+0`, then
    // one less when that trunc is above the input. An input of `-0`
    // keeps a fraction of `-0`. A result that rounds to one is zero.
    let wrap01 = |s: float64x2_t| {
        let trunc = vrndq_f64(s);
        let trunc = vbslq_f64(vceqq_f64(trunc, zero), zero, trunc);
        let floor = vbslq_f64(vcgtq_f64(trunc, s), vsubq_f64(trunc, one), trunc);
        let t = vsubq_f64(s, floor);
        vbslq_f64(vcgeq_f64(t, one), zero, t)
    };
    let d = [
        vsubq_f64(x, bc(o[0])),
        vsubq_f64(y, bc(o[1])),
        vsubq_f64(z, bc(o[2])),
    ];
    let s = if f.ortho {
        [
            wrap01(vdivq_f64(d[0], bc(w[0]))),
            wrap01(vdivq_f64(d[1], bc(w[1]))),
            wrap01(vdivq_f64(d[2], bc(w[2]))),
        ]
    } else {
        let row = |r: usize| {
            vaddq_f64(
                vaddq_f64(
                    vmulq_f64(bc(hinv[0][r]), d[0]),
                    vmulq_f64(bc(hinv[1][r]), d[1]),
                ),
                vmulq_f64(bc(hinv[2][r]), d[2]),
            )
        };
        [wrap01(row(0)), wrap01(row(1)), wrap01(row(2))]
    };
    let cart = |r: usize| {
        vaddq_f64(
            vaddq_f64(
                vaddq_f64(vmulq_f64(bc(h[0][r]), s[0]), vmulq_f64(bc(h[1][r]), s[1])),
                vmulq_f64(bc(h[2][r]), s[2]),
            ),
            bc(o[r]),
        )
    };
    let mut so = [[0.0f64; 2]; 3];
    let mut po = [[0.0f64; 2]; 3];
    let mut bo = [[0i32; 2]; 3];
    let p = [cart(0), cart(1), cart(2)];
    for ax in 0..3 {
        vst1q_f64(so[ax].as_mut_ptr(), s[ax]);
        vst1q_f64(po[ax].as_mut_ptr(), p[ax]);
        let raw = vcvtq_s64_f64(vmulq_f64(s[ax], bc(f64::from(nbin[ax]))));
        bo[ax][0] = bin_i64(vgetq_lane_s64::<0>(raw), nbin[ax]);
        bo[ax][1] = bin_i64(vgetq_lane_s64::<1>(raw), nbin[ax]);
    }
    (so, po, bo)
}

/// `(s * n) as i32` for a truncated lane, then the [`bin_coord`] clamp.
#[cfg(target_arch = "aarch64")]
fn bin_i64(v: i64, n: i32) -> i32 {
    let mut c = if v > i64::from(i32::MAX) {
        i32::MAX
    } else if v < i64::from(i32::MIN) {
        i32::MIN
    } else {
        v as i32
    };
    if c < 0 {
        c = 0;
    }
    if c >= n {
        c = n - 1;
    }
    c
}

/// [`fold_mesh_avx512`] two points at a time.
#[cfg(target_arch = "aarch64")]
fn fold_mesh_neon(
    simbox: &Cell,
    xyz: &[[f64; 3]],
    n: [i32; 3],
    lo: usize,
    hi: usize,
    out: MeshOut<'_>,
    mut count: impl FnMut(usize),
) -> usize {
    // NEON is baseline on aarch64. A runtime check would not change this.
    if !cfg!(target_feature = "neon") {
        return lo;
    }
    let (frac, folded, key) = out;
    let f = Fold8::new(simbox, n);
    let flat = xyz.as_ptr() as *const f64;
    let mut k = lo;
    while k + 2 <= hi {
        // Safety: NEON is a target feature and rows `k..k + 2` are in `xyz`.
        let (s, p, b) = unsafe { fold2(&f, flat.add(3 * k)) };
        for l in 0..2 {
            let i = k + l;
            frac[i] = [s[0][l], s[1][l], s[2][l]];
            folded[i] = [p[0][l], p[1][l], p[2][l]];
            let c = flat_cell([b[0][l], b[1][l], b[2][l]], n);
            key[i] = c as u32;
            count(c);
        }
        k += 2;
    }
    k
}

/// Bins per axis for `edge`, with the same cell cap as [`Mesh::build`].
pub(crate) fn grid_dims(simbox: &Cell, edge: f64) -> Result<[i32; 3], Error> {
    let w = simbox.widths();
    let n = [
        bins_1d(w[0], edge)?,
        bins_1d(w[1], edge)?,
        bins_1d(w[2], edge)?,
    ];
    i64::from(n[0])
        .checked_mul(i64::from(n[1]))
        .and_then(|v| v.checked_mul(i64::from(n[2])))
        .filter(|&v| v > 0 && v <= MAX_CELLS)
        .ok_or(Error::TooManyCells)?;
    Ok(n)
}

/// Folded Cartesian position and bin of `r`, the values [`Mesh::build`]
/// stores, so a cutoff row sees the same coordinates.
#[inline]
pub(crate) fn fold_point(simbox: &Cell, r: [f64; 3], n: [i32; 3]) -> ([f64; 3], [i32; 3]) {
    let s = simbox.fractional(r);
    let b = [
        bin_coord(s[0], n[0]),
        bin_coord(s[1], n[1]),
        bin_coord(s[2], n[2]),
    ];
    (simbox.cartesian(s), b)
}

/// Flat index of an in-range bin.
#[inline]
pub(crate) fn flat_cell(b: [i32; 3], n: [i32; 3]) -> usize {
    ((b[2] * n[1] + b[1]) * n[0] + b[0]) as usize
}

/// Flat index of any bin, folded into the box.
pub(crate) fn wrap_cell(b: [i32; 3], n: [i32; 3]) -> usize {
    cell_index(b[0], b[1], b[2], n[0], n[1], n[2])
}

fn bin_coord(s: f64, n: i32) -> i32 {
    let mut c = (s * f64::from(n)) as i32;
    if c < 0 {
        c = 0;
    }
    if c >= n {
        c = n - 1;
    }
    c
}

#[inline(always)]
fn split_axis(i: i32, n: i32) -> (i32, i32) {
    if i >= 0 && i < n {
        (i, 0)
    } else {
        (i.rem_euclid(n), i.div_euclid(n))
    }
}

fn cell_index(ix: i32, iy: i32, iz: i32, nx: i32, ny: i32, nz: i32) -> usize {
    let (cx, _) = split_axis(ix, nx);
    let (cy, _) = split_axis(iy, ny);
    let (cz, _) = split_axis(iz, nz);
    ((cz * ny + cy) * nx + cx) as usize
}

pub(crate) fn certify(dist: f64) -> f64 {
    if dist <= 0.0 || !dist.is_finite() {
        return 0.0;
    }
    let d = dist - dist * CERT_REL - CERT_ABS;
    if d > 0.0 {
        d
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_fill_keeps_every_point_once() {
        let nside = 22usize;
        let a = 3.125;
        let boxl = nside as f64 * a;
        let cell = crate::Cell::ortho(boxl, boxl, boxl).unwrap();
        let mut xyz = Vec::with_capacity(nside * nside * nside);
        for iz in 0..nside {
            for iy in 0..nside {
                for ix in 0..nside {
                    xyz.push([ix as f64 * a, iy as f64 * a, iz as f64 * a]);
                }
            }
        }
        let mesh = Mesh::build(&xyz, &cell, None, 3.0).unwrap();
        assert_eq!(mesh.offsets[mesh.offsets.len() - 1], xyz.len());
        let mut occ = mesh.occupants.clone();
        occ.sort_unstable();
        occ.dedup();
        assert_eq!(occ.len(), xyz.len());
        let all: Vec<usize> = (0..xyz.len()).collect();
        let listed = Mesh::build(&xyz, &cell, Some(&all), 3.0).unwrap();
        let mut listed_occ = listed.occupants.clone();
        listed_occ.sort_unstable();
        assert_eq!(listed_occ, all);
    }

    /// The staged build bins the points as the serial build does at every
    /// width: the same offsets, the same occupants in ascending order
    /// within each bin, and the same slot coordinates, for clustered points
    /// in shuffled order, with and without an active list, and with more
    /// bins than points.
    #[cfg(feature = "parallel")]
    #[test]
    fn every_pool_width_bins_like_one_thread() {
        let cell = crate::Cell::ortho(61.0, 47.0, 53.0).unwrap();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut xyz = sample_points(&cell, 30_000, &mut state);
        for p in xyz.iter_mut().take(12_000) {
            p[0] *= 0.1;
            p[1] *= 0.2;
        }
        for i in (1..xyz.len()).rev() {
            let j = (xorshift(&mut state) % (i as u64 + 1)) as usize;
            xyz.swap(i, j);
        }
        let list: Vec<usize> = (0..xyz.len()).filter(|i| i % 3 != 1).collect();
        let take = |mesh: &Mesh| {
            (
                mesh.offsets.clone(),
                mesh.occupants.clone(),
                mesh.slot_frac
                    .iter()
                    .copied()
                    .map(bits3)
                    .collect::<Vec<_>>(),
                mesh.slot_folded
                    .iter()
                    .copied()
                    .map(bits3)
                    .collect::<Vec<_>>(),
            )
        };
        let build = |width: usize, active: Option<&[usize]>, edge: f64| {
            if width == 1 {
                return take(&Mesh::build(&xyz, &cell, active, edge).unwrap());
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(width)
                .build()
                .unwrap();
            let stages = MeshStages::new(&xyz, &cell, active, edge, width).unwrap();
            let fold = |_: &mut (), c: usize| stages.fold(c);
            let prefix = |_: &mut (), _: usize| stages.prefix();
            let scatter = |_: &mut (), t: usize| stages.scatter(t);
            let spawn = |job: Box<dyn FnOnce() + Send + 'static>| pool.spawn(job);
            crate::team::run(
                width,
                Some(&spawn),
                &[
                    crate::team::Stage {
                        chunks: stages.fold_chunks(),
                        run: &fold,
                    },
                    crate::team::Stage {
                        chunks: 1,
                        run: &prefix,
                    },
                    crate::team::Stage {
                        chunks: stages.scatter_chunks(),
                        run: &scatter,
                    },
                ],
            );
            take(stages.mesh())
        };
        for edge in [3.0, 0.9] {
            for active in [None, Some(&list[..])] {
                let one = build(1, active, edge);
                for c in 0..one.0.len() - 1 {
                    let bin = &one.1[one.0[c]..one.0[c + 1]];
                    assert!(bin.windows(2).all(|w| w[0] < w[1]), "bin {c} order");
                }
                for width in [2, 3, 8] {
                    assert!(
                        build(width, active, edge) == one,
                        "width {width} edge {edge}"
                    );
                }
            }
        }
    }

    #[test]
    fn new_layer_is_the_cube_then_one_face() {
        let mut first = Vec::new();
        for_new_layer([-1, -1, -1], [1, 1, 1], |dx, dy, dz| {
            first.push((dx, dy, dz));
        });
        assert_eq!(first.len(), 27);
        let mut grown = Vec::new();
        for_new_layer([1, 1, 1], [1, 2, 1], |dx, dy, dz| {
            grown.push((dx, dy, dz));
        });
        assert_eq!(grown.len(), 2 * 3 * 3);
        assert!(grown.iter().all(|(_, y, _)| y.abs() == 2));
    }

    fn bits3(v: [f64; 3]) -> [u64; 3] {
        [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
    }

    fn xorshift(state: &mut u64) -> u64 {
        let mut s = *state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *state = s;
        s
    }

    fn sample_points(cell: &crate::Cell, n: usize, state: &mut u64) -> Vec<[f64; 3]> {
        let mut xyz = Vec::with_capacity(n);
        for i in 0..n {
            let unit = |state: &mut u64| (xorshift(state) >> 11) as f64 / (1u64 << 53) as f64;
            let s = [unit(state), unit(state), unit(state)];
            let mut p = cell.cartesian(s);
            if i % 11 == 0 {
                p[0] -= cell.widths()[0];
            }
            if i % 13 == 0 {
                p[1] += 2.0 * cell.widths()[1];
            }
            if i % 17 == 0 {
                p[2] = -0.0;
            }
            xyz.push(p);
        }
        if n > 0 {
            xyz[0] = [0.0, 0.0, 0.0];
        }
        xyz
    }

    #[test]
    fn every_simd_path_folds_like_scalar() {
        let cells = [
            crate::Cell::ortho(25.0, 18.0, 30.0).unwrap(),
            crate::Cell::ortho_origin(25.0, 18.0, 30.0, [1.5, -2.0, 0.25]).unwrap(),
            crate::Cell::from_vectors(
                [25.0, 0.0, 0.0],
                [4.0, 24.0, 0.0],
                [-3.0, 2.0, 24.5],
                [0.5, -0.5, 1.0],
            )
            .unwrap(),
            crate::Cell::from_vectors(
                [24.0, 3.0, -2.0],
                [2.5, 23.5, 3.0],
                [-1.5, 2.0, 24.0],
                [0.0; 3],
            )
            .unwrap(),
        ];
        let mut state = 0x853c_49e6_748f_ea9bu64;
        for cell in &cells {
            for &n in &[1usize, 3, 7, 8, 17, 64, 257] {
                let xyz = sample_points(cell, n, &mut state);
                compare_mesh(cell, &xyz);
            }
        }
        let big = sample_points(&cells[0], 9_000, &mut state);
        compare_mesh(&cells[0], &big);
    }

    fn compare_mesh(cell: &crate::Cell, xyz: &[[f64; 3]]) {
        let scalar = {
            let _guard = crate::simd::force(crate::simd::Path::Scalar);
            Mesh::build(xyz, cell, None, 3.0).unwrap()
        };
        for path in crate::simd::paths_to_compare() {
            let got = {
                let _guard = crate::simd::force(path);
                Mesh::build(xyz, cell, None, 3.0).unwrap()
            };
            assert_eq!((got.nx, got.ny, got.nz), (scalar.nx, scalar.ny, scalar.nz));
            for i in 0..xyz.len() {
                assert_eq!(
                    bits3(got.frac[i]),
                    bits3(scalar.frac[i]),
                    "{path:?} frac {i}"
                );
                assert_eq!(
                    bits3(got.folded[i]),
                    bits3(scalar.folded[i]),
                    "{path:?} folded {i}"
                );
                assert_eq!(got.key[i], scalar.key[i], "{path:?} key {i}");
            }
            assert_eq!(got.offsets, scalar.offsets, "{path:?} offsets");
            assert_eq!(got.occupants, scalar.occupants, "{path:?} occupants");
        }
    }

    /// `s = -0`, a tiny negative, one ulp below 1, `2^52`, and NaN.
    /// Each wide path must match scalar `floor_fast`.
    #[test]
    fn fold_edges_match_scalar_on_every_path() {
        let cell = crate::Cell::ortho(1.0, 1.0, 1.0).unwrap();
        let neg0 = -0.0f64;
        let frac = cell.fractional([neg0, 0.0, 0.0]);
        assert_eq!(frac[0].to_bits(), neg0.to_bits());
        let tiny = -1.0e-20;
        let below1 = f64::from_bits(1.0f64.to_bits() - 1);
        let big = 4_503_599_627_370_496.0;
        let nan = f64::NAN;
        let edges = [neg0, tiny, below1, big, nan, 0.25, neg0, below1];
        let xyz: Vec<[f64; 3]> = edges.iter().map(|&s| [s, 0.5, s]).collect();
        compare_mesh(&cell, &xyz);
    }

    #[test]
    fn frontier_is_at_least_the_min_cell_bound() {
        // Bin 2 of 8 covers fractional [0.25, 0.375). The source sits inside it.
        let s = [0.30, 0.30, 0.30];
        let bin = [2, 2, 2];
        let n = [8, 8, 8];
        let w = [10.0, 10.0, 10.0];
        let h = w[0] / f64::from(n[0]);
        for reach in 1..=3 {
            let gap = axis_gap(s[0], bin[0], reach, n[0], w[0])
                .min(axis_gap(s[1], bin[1], reach, n[1], w[1]))
                .min(axis_gap(s[2], bin[2], reach, n[2], w[2]));
            let bound = gap * gap;
            let loose = (f64::from(reach) * h) * (f64::from(reach) * h);
            assert!(
                bound + 1e-9 >= loose * (1.0 - 2.0 * CERT_REL),
                "reach {reach}: {bound} vs {loose}"
            );
        }
    }
}
