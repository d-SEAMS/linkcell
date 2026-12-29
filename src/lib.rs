//! Periodic linked-cell k-nearest neighbour search.
//!
//! vesin builds cutoff pair lists. nanoflann builds Euclidean KD-trees
//! without a minimum-image convention. This crate is the missing piece:
//! Allen and Tildesley's linked cells, a k-heap per source, and an
//! index box that grows one axis at a time until the k-th neighbour
//! cannot lie past an unvisited face. The pair itself is Rapaport's
//! cell shift, not a per-pair nearest integer. [`pairs_within`] is the
//! cutoff pair list with integer cell shifts (vesin/tonari `ijS`);
//! [`knearest`] unique-indexes.
//!
//! # Algorithm
//!
//! 1. **Fold** every position into the primary cell
//!    ([`Cell::fractional`], then [`Cell::cartesian`]).
//! 2. **Bin** the folded points on a fractional mesh. The bin count
//!    along each axis uses the perpendicular face width, so a sheared
//!    dump is not treated as orthogonal.
//! 3. **Grow an index box** of linked cells. The first visit is the
//!    3×3×3 around the home bin. After that, only an axis whose
//!    unvisited plane is still inside the k-th neighbour grows.
//!    Occupants are stored in cell order. A neighbour cell whose slab
//!    cannot beat the worst heap entry is skipped. The cap is the
//!    space diagonal over the minimum cell height, so a shift outside
//!    `{-1,0,1}` is still visited when it is the Euclidean image.
//!
//! The walk basis depends on the cell. An orthorhombic box, including
//! a rectangular film, is used as stored. A restricted triclinic box
//! (LAMMPS dump bounds, a CON angle, a hexagonal prism) is
//! tilt-reduced in place and the shift is triangular. A general
//! orientation is Minkowski-reduced. If either reduction fails, the
//! walk keeps the caller's cell. [`pairs_within`] searches the vectors of
//! the cell, except that a very slanted cell is searched in its short
//! vectors.
//!
//! Every shift of a Rust search fits [`Cell::lattice_shift`]: a row is
//! `r_j - r_i + cell.lattice_shift(s0, s1, s2)` apart, for every cell and
//! with every set of open axes. So a shift counts along the vectors that
//! [`Cell::h`] returns. A [`Cell`] built from a box with a negative edge
//! holds that edge positive, and its shifts count the positive edge. The C
//! calls and the Python module count along the vectors they were given.
//!
//! Pair distances in the walk are not a per-pair minimum-image wrap.
//! After the fold, a neighbour stencil `(jx, jy, jz)` contributes
//! [`Cell::lattice_shift`] and [`Cell::dist2_shifted`]: a Cartesian
//! subtract plus one lattice vector (the vesin / LAMMPS ghost trick).
//! Orthorhombic boxes set the [`Cell::is_ortho`] flag and skip the two
//! 3x3 matvecs: three independent wraps, and the shift is a scaled
//! diagonal. The Highway batch ([`dist2_ortho_diffs`]) is that wrap
//! for a raw difference. [`knearest_brute`] uses it on an orthorhombic
//! box. [`pairs_within`] keeps the stencil image and does not wrap
//! the shifted difference again.
//!
//! # Why a unique-cell stamp is wrong
//!
//! A stamp that visits each linked cell once, with a **single** shift
//! for every occupant, is not a minimum-image convention. Occupants of
//! one cell can need **different** images of the same source (a wide
//! bin, or a source near a face). The walk keys on the integer stencil
//! `(jx, jy, jz)`, including wraps: the same `rem_euclid` bin may
//! appear with more than one [`Cell::lattice_shift`].
//!
//! # Output
//!
//! [`knearest`] returns one [`Neighbors`] row per input point, nearest
//! first. [`knearest_into`] writes a packed `n * k` index buffer
//! (`-1` in unused slots), the same layout as `lc_knearest`.
//!
//! # Cost
//!
//! Binning is linear in the active points plus the bin count. More
//! than 1,000,000 bins on one axis, or more than 16,777,216 bins in
//! the mesh, is [`Error::TooManyCells`].
//!
//! [`pairs_within`] searches the vectors of the [`Cell`], or the short
//! vectors of the same lattice when the cell's volume is at least 8 times the
//! product of its face widths. With one open axis [`pairs_within_pbc`] does the
//! same to the two periodic vectors. A shift that does not fit in `i32` along
//! the vectors of the cell is [`Error::Overflow`]. The image count is the
//! product of `2 * ceil(cutoff / width) + 1` over the axes searched, and
//! a count above 2^24 is [`Error::TooManyImages`]. Those caps, and a
//! checked reservation of the estimated rows, run before any buffer is
//! reserved. Rows that do not fit in memory are
//! [`Error::OutOfMemory`]. A face width that is zero or non-finite is
//! [`Error::Degenerate`]. A positive finite width is not rejected by
//! its ratio to the longest edge. The image count depends on the
//! cutoff. An axis shorter than the mesh edge is one bin. When the
//! cutoff spans more than 16 times the shortest width, the edge is
//! clamped to that width, so a face much shorter than the other edges
//! can exceed the bin cap. When both caps hold, the search returns the pairs. The
//! partner stencil is capped at 2^31 slots, enough for a reach of two
//! bins on every axis of a mesh at the bin cap; a larger reach box is
//! [`Error::TooManyImages`] and is not stored. With the default
//! bin edge the reach is at most a small constant (the occupancy
//! integer is clamped to `1..=6`) whenever that edge is shorter than
//! every box width. One bin that holds every point makes the candidate
//! tests quadratic.
//!
//! [`knearest`] takes no cutoff. Each source keeps a heap of `k`
//! entries (`k <= 16` stays on the stack) and grows an index box until
//! the worst entry is at most the squared gap to every unvisited plane,
//! or until the radius reaches the space diagonal of the walk cell in
//! units of the shortest bin edge. A filled lattice stops in the first
//! shells. `k = n - 1`, or every point in a few bins, reads every other
//! point.
//!
//! # Features
//!
//! `parallel` is on by default. An unmasked k-nearest query of at least
//! 8192 points runs on one linkcell thread team when this build has it: bin,
//! count, scan, fill, and select, with a private histogram and scratch
//! on each thread. Masked and smaller queries use rayon.
//! `--no-default-features` drops rayon and serializes the walk (re-enable
//! `capi` if the C ABI is still required). The per-source k-heap
//! (`KHeap`) stays on the stack for `k <= 16`; larger `k` spills to the
//! heap.
//!
//! The mesh fold, the k-nearest SoA scan, and cutoff pairs use AVX-512
//! (eight lanes), AVX2 (four lanes), or NEON (two lanes) when the CPU
//! has that path. AVX-512 also requires AVX-512VL, POPCNT, and FMA.
//! AVX2 is selected only when FMA is present too. Stored sums are
//! separate multiplies and adds, in the scalar order, so every stored
//! value matches the scalar path bit for bit. Pair screening may use
//! FMA inside its margin test. The value it stores is the direct sum
//! of squares. The fold stores `+0` for every fraction of zero.
//! `LINKCELL_SIMD` forces `scalar`, `avx2`, `avx512`, or `neon`.
//! [`simd_path`] reports the path in use. Neighbour rows, pair rows, and
//! the fold are bitwise identical across thread counts. The `timing`
//! feature exports `SimdTiming` for benchmark counters.
//!
//! # Examples
//!
//! Periodic image, not the raw Cartesian vector:
//!
//! ```
//! use linkcell::{knearest, Cell};
//!
//! # fn main() -> Result<(), linkcell::Error> {
//! let sim = Cell::ortho(10.0, 10.0, 10.0)?;
//! let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
//! let rows = knearest(&xyz, &sim, 1, None, None)?;
//! assert_eq!(rows[0].indices, vec![1]);
//! assert!((rows[0].dist2[0] - 0.64).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! Two occupants of one linked cell (the whole box is a single bin)
//! need different images of the source. A unique-cell stamp with one
//! shift cannot serve both.
//!
//! ```
//! use linkcell::{knearest, Cell};
//!
//! # fn main() -> Result<(), linkcell::Error> {
//! let sim = Cell::ortho(10.0, 10.0, 10.0)?;
//! let xyz = [[0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [9.8, 0.0, 0.0]];
//! let rows = knearest(&xyz, &sim, 2, None, Some(10.0))?;
//! assert_eq!(rows[0].indices, vec![2, 1]);
//! assert!((rows[0].dist2[0] - 0.09).abs() < 1e-12);
//! assert!((rows[0].dist2[1] - 0.81).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! Packed `n * k` indices, unused slots `-1`:
//!
//! ```
//! use linkcell::{knearest_into, Cell};
//!
//! # fn main() -> Result<(), linkcell::Error> {
//! let sim = Cell::ortho(10.0, 10.0, 10.0)?;
//! let xyz = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
//! let mut out = [0; 4];
//! knearest_into(&xyz, &sim, 2, None, None, &mut out)?;
//! assert_eq!(out, [1, -1, 0, -1]);
//! # Ok(())
//! # }
//! ```
//!
//! The C ABI (`lc_*`) is the hourglass waist: packed `n * k` indices,
//! matching squared distances, and `lc_pairs_within` for a cutoff
//! list with the caller's shift. C++ lives in `include/linkcell.hpp`
//! as a RAII header over that ABI.

#![deny(missing_docs)]

mod basis;
mod bins;
mod cell;
mod error;
mod knearest;
mod nd;
mod open_cell;
mod pairs;
mod partition;
#[cfg(any(feature = "capi", test))]
mod place;
mod pop;
mod replica;
mod replica_exact_predicate;
#[cfg(feature = "request")]
#[allow(missing_docs, dead_code, clippy::all)]
#[rustfmt::skip]
mod neighbor_capnp;
#[cfg(feature = "parallel")]
mod pool;
#[cfg(feature = "request")]
mod request;
mod simd;
mod skin;
mod skin_simd;
mod spare;
mod tally;
mod team;
#[cfg(feature = "capi")]
mod vesin_abi;
#[doc(hidden)]
pub use basis::shifts_as_given;
#[cfg(feature = "capi")]
pub use vesin_abi::{NeighborCalc, VesinOptions};

pub use cell::{
    dist2_many, dist2_ortho_diffs, dist2_pairs, open_dist2_many, open_pair_distances, reduce_pairs,
    reduce_pairs_packed, wrap_many, Cell,
};
pub use error::Error;
pub use knearest::{
    knearest, knearest_brute, knearest_csr, knearest_into, knearest_into_d2, knearest_into_many,
    knearest_team_threads, pin_knearest_to_least_loaded, shutdown_knearest_team, Neighbors,
};
pub use nd::{
    ContiguousSpace, DbscanResult, Euclidean, ExactDist2, Metric, NeighborHit, NeighbourIndex,
    OwnedContiguousSpace, PairHit, PeriodicEuclidean, PeriodicSpace, Space, VpTreeIndex,
};
pub use open_cell::{cell_for_pbc, pairs_open, pairs_within_pbc, stencil_builds, PbcQuery};
pub use pairs::RowClip;
pub use pairs::{
    pairs_within, pairs_within_columns, pairs_within_count, pairs_within_csr, pairs_within_into,
    Pair, PairColumns, PairCsr, Row, RowCursor, RowGrid,
};
pub use partition::{
    cell_graph, cell_grid, curve_split_device, derived_balance, derived_balance_f64, edge_cut,
    exclusive_prefix, fused_masks, halo, halo_width, hilbert_key, histogram, mark_reached,
    mesh_cut, morton_cmp, morton_key, owned_cells, partition, partition_graph, prefix_assign,
    profile_ns, profile_reset, rank_mask, replicate_graph, score, timer_resolution_ns, CellGraph,
    CellGrid, MeshCut, Method, PartRequest, PartScore, RankMask, DEFAULT_METHOD,
};
pub use pop::{
    efficiencies as pop_efficiencies, engage as pop_engage, prepare as pop_prepare,
    reset as pop_reset, snapshot as pop_snapshot,
};
pub use replica::ReplicaList;
pub use simd::{avx512_ready, simd_path};
#[cfg(feature = "timing")]
pub use simd::{simd_timing, SimdTiming};
pub use skin::SkinList;

/// Thread-local slots that std marks destroyed.
///
/// A `const` thread-local whose value does not need drop is a bare
/// `#[thread_local]` static. [`std::thread::LocalKey::try_with`] then
/// never fails, including while the thread is being torn down.
/// [`Slot`] holds an empty `Box` so the value needs drop. std registers
/// a destructor, and a later read returns [`std::thread::AccessError`]
/// instead of panicking in [`std::thread::LocalKey::with`].
pub(crate) mod tls {
    use std::ops::Deref;

    pub(crate) struct Slot<T> {
        value: T,
        // Empty, and only here so `needs_drop::<Slot<T>>()` is true.
        _drop: Option<Box<u8>>,
    }

    impl<T> Slot<T> {
        pub(crate) const fn new(value: T) -> Self {
            Self { value, _drop: None }
        }
    }

    impl<T> Deref for Slot<T> {
        type Target = T;

        fn deref(&self) -> &T {
            &self.value
        }
    }
}

#[cfg(feature = "parallel")]
thread_local! {
    /// The width a search on this thread was asked for: zero is unset, one
    /// is this thread alone, and more is a pool that `pairs::in_pool`
    /// enters once the search is long enough to pay for waking it.
    static ASKED: tls::Slot<std::cell::Cell<usize>> =
        const { tls::Slot::new(std::cell::Cell::new(0)) };
}

/// The width asked for on this thread, zero when it is unset. One when the
/// slot has already been destroyed.
#[cfg(feature = "parallel")]
pub(crate) fn asked_width() -> usize {
    ASKED.try_with(|width| width.get()).unwrap_or(1)
}

/// True while a search asked to run on one thread is on the calling thread,
/// or one asked to run on more has not entered its pool.
///
/// Also true when that slot has already been destroyed, so a search
/// started from a thread-local destructor stays on this thread.
///
/// A pool worker never reads the slot, so it registers no destructor.
#[cfg(feature = "parallel")]
pub(crate) fn on_caller() -> bool {
    if rayon::current_thread_index().is_some() {
        return false;
    }
    asked_width() != 0
}

/// Threads the walk may split over. A one-thread search on the caller is
/// one: asked from outside a pool, rayon builds its global pool at
/// `RAYON_NUM_THREADS` or the cpu count, and the walk then splits over it.
///
/// One, and no pool, when this thread's slot has already been destroyed or
/// the global pool cannot start.
#[cfg(feature = "parallel")]
pub(crate) fn pool_width() -> usize {
    if on_caller() || !pool::usable() {
        1
    } else {
        rayon::current_num_threads()
    }
}

/// Runs `work` on this thread as a one-thread search.
///
/// When the slot is already gone, `work` still runs on this thread.
#[cfg(all(feature = "parallel", feature = "capi"))]
pub(crate) fn run_on_caller<R>(work: impl FnOnce() -> R) -> R {
    run_asking(1, work)
}

/// Runs `work` on this thread as a search asked to run on `width` threads.
/// It is on this thread alone until `pairs::in_pool` enters the pool.
#[cfg(all(feature = "parallel", feature = "capi"))]
pub(crate) fn run_asking<R>(width: usize, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(prev) = self.0.take() {
                let _ = ASKED.try_with(|asked| asked.set(prev));
            }
        }
    }
    let prev = ASKED.try_with(|asked| asked.replace(width)).ok();
    let _restore = Restore(prev);
    work()
}

#[cfg(feature = "capi")]
mod capi;
#[cfg(feature = "tune")]
mod tune;
#[cfg(feature = "capi")]
pub use capi::*;

mod tls_teardown {
    #![cfg(test)]
    #![cfg(feature = "parallel")]
    use std::sync::mpsc::{self, Sender};

    struct Report {
        live_on_caller: bool,
        live_width: usize,
        live_path: &'static str,
        live_pairs: Vec<crate::Pair>,
        at_exit: Result<Outcome, String>,
    }

    struct Outcome {
        on_caller: bool,
        width: usize,
        path: &'static str,
        pairs: Vec<crate::Pair>,
    }

    struct Probe {
        tx: Sender<Report>,
        live_on_caller: bool,
        live_width: usize,
        live_path: &'static str,
        live_pairs: Vec<crate::Pair>,
        xyz: [[f64; 3]; 2],
        cell: crate::Cell,
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Outcome {
                on_caller: crate::on_caller(),
                width: crate::pool_width(),
                path: crate::simd::select().name(),
                pairs: crate::pairs_within(&self.xyz, &self.cell, 1.0, None, None, true)
                    .expect("teardown search"),
            }));
            let _ = self.tx.send(Report {
                live_on_caller: self.live_on_caller,
                live_width: self.live_width,
                live_path: self.live_path,
                live_pairs: self.live_pairs.clone(),
                at_exit: caught.map_err(panic_text),
            });
        }
    }

    fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
        payload
            .downcast_ref::<&str>()
            .copied()
            .map(str::to_string)
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "non-string panic".to_string())
    }

    #[cfg(feature = "capi")]
    #[test]
    fn run_on_caller_is_one_thread_until_it_returns() {
        assert!(!crate::on_caller());
        let width = crate::pool_width();
        assert!(width >= 1);
        crate::run_on_caller(|| {
            assert!(crate::on_caller());
            assert_eq!(crate::pool_width(), 1);
        });
        assert!(!crate::on_caller());
        assert_eq!(crate::pool_width(), width);
    }

    /// The probe is registered before the library slots, so its destructor
    /// runs after those slots have been destroyed.
    #[test]
    fn a_search_during_thread_teardown_runs_on_the_caller() {
        let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
        let cell = crate::Cell::ortho(10.0, 10.0, 10.0).expect("cell");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            thread_local! {
                static AT_EXIT: std::cell::RefCell<Option<Probe>> =
                    const { std::cell::RefCell::new(None) };
            }
            AT_EXIT.with(|_| {});
            let live_on_caller = crate::on_caller();
            let live_width = crate::pool_width();
            let live_path = crate::simd::select().name();
            let live_pairs =
                crate::pairs_within(&xyz, &cell, 1.0, None, None, true).expect("live search");
            AT_EXIT.with(|slot| {
                *slot.borrow_mut() = Some(Probe {
                    tx,
                    live_on_caller,
                    live_width,
                    live_path,
                    live_pairs,
                    xyz,
                    cell,
                });
            });
        })
        .join()
        .expect("worker panicked before its thread-local destructor");
        let report = rx.recv().expect("teardown destructor did not run");
        assert!(!report.live_on_caller);
        assert!(report.live_width >= 1);
        let at_exit = report
            .at_exit
            .unwrap_or_else(|msg| panic!("teardown search panicked: {msg}"));
        assert!(at_exit.on_caller);
        assert_eq!(at_exit.width, 1);
        assert_eq!(at_exit.path, report.live_path);
        assert_eq!(at_exit.pairs, report.live_pairs);
        assert_eq!(at_exit.pairs.len(), 1);
        assert_eq!((at_exit.pairs[0].i, at_exit.pairs[0].j), (0, 1));
    }
}
