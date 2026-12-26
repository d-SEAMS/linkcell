//! C ABI. Prefix `lc_`. Caller owns every buffer.

#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::open_cell::{Dest, OpenRows};
use crate::pairs::Count;
use crate::tally::Tally;
use crate::{Cell, Error, NeighbourIndex};

/// How many Rayon threads the next search should use. Zero is unset: the
/// search runs from the calling thread with rayon's and OpenMP's own
/// defaults. One runs on the calling thread alone.
static WANTED_THREADS: AtomicUsize = AtomicUsize::new(0);

/// One pool for the process. A different width drops the previous pool
/// before the new one starts, so two widths never run together. The
/// workers sleep on a condvar between searches (rayon's idle path),
/// which is the passive wait. A one-thread search starts no pool, builds
/// no global pool and starts no OpenMP team.
#[cfg(not(feature = "parallel"))]
fn with_threads<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    work()
}

#[cfg(feature = "parallel")]
struct Slot {
    n: usize,
    pool: rayon::ThreadPool,
}

#[cfg(feature = "parallel")]
static CACHE: std::sync::Mutex<Option<Slot>> = std::sync::Mutex::new(None);

#[cfg(feature = "parallel")]
fn with_threads<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    let n = WANTED_THREADS.load(Ordering::Relaxed);
    if n == 0 {
        return work();
    }
    if n == 1 {
        return crate::run_on_caller(work);
    }
    if rayon::current_thread_index().is_some() && rayon::current_num_threads() == n {
        return work();
    }
    on_pool(n, work)
}

/// Run a search that enters the pool itself, through `pairs::in_pool`, once
/// it is long enough to pay for waking the workers. Everything before that,
/// and all of a short search, runs on the calling thread.
#[cfg(not(feature = "parallel"))]
fn with_late_threads<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    work()
}

#[cfg(feature = "parallel")]
fn with_late_threads<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    let n = WANTED_THREADS.load(Ordering::Relaxed);
    if n <= 1 || rayon::current_thread_index().is_some() {
        return with_threads(work);
    }
    crate::run_asking(n, work)
}

/// Run `work` on a worker of the pool of `n` threads. On the calling
/// thread when no pool can be made.
#[cfg(feature = "parallel")]
pub(crate) fn on_pool<R: Send>(n: usize, work: impl FnOnce() -> R + Send) -> R {
    let mut guard = CACHE.lock().unwrap_or_else(|err| err.into_inner());
    if guard.as_ref().map(|slot| slot.n) != Some(n) {
        *guard = None;
        match crate::place::build_pool(n) {
            Some(pool) => *guard = Some(Slot { n, pool }),
            None => {
                drop(guard);
                return crate::run_on_caller(work);
            }
        }
    }
    let Some(slot) = guard.as_ref() else {
        drop(guard);
        return crate::run_on_caller(work);
    };
    // The host can call while its Rayon thread-local latch is being destroyed.
    // Wait on the scope's latch and run the search on the selected pool.
    let pool = &slot.pool;
    let mut result = None;
    pool.in_place_scope(|scope| {
        scope.spawn(|_| result = Some(work()));
    });
    match result {
        Some(value) => value,
        None => unreachable!("scoped search returned"),
    }
}

/// Run a k-nearest search on the calling thread, with the workers of the
/// pool [`lc_set_threads`] chose joining it (see `team`). The caller does
/// not hand the search to a pool thread and sleep: it is one of the
/// workers, and the call returns when the last stage closes.
#[cfg(not(feature = "parallel"))]
fn with_team<R>(work: impl FnOnce() -> R) -> R {
    work()
}

#[cfg(feature = "parallel")]
fn with_team<R>(work: impl FnOnce() -> R) -> R {
    let n = WANTED_THREADS.load(Ordering::Relaxed);
    if n == 0 || (rayon::current_thread_index().is_some() && rayon::current_num_threads() == n) {
        return work();
    }
    if n == 1 {
        return crate::run_on_caller(|| crate::team::install(1, &|job| job(), work));
    }
    let mut guard = CACHE.lock().unwrap_or_else(|err| err.into_inner());
    if guard.as_ref().map(|slot| slot.n) != Some(n) {
        *guard = None;
        match crate::place::build_pool(n) {
            Some(pool) => *guard = Some(Slot { n, pool }),
            None => {
                drop(guard);
                return crate::run_on_caller(|| crate::team::install(1, &|job| job(), work));
            }
        }
    }
    let Some(slot) = guard.as_ref() else {
        drop(guard);
        return crate::run_on_caller(|| crate::team::install(1, &|job| job(), work));
    };
    let pool = &slot.pool;
    crate::team::install(n, &|job| pool.spawn(job), work)
}

/// Choose the Rayon width for later searches. `n == 0` leaves it unset:
/// the search starts on the calling thread with Rayon's and OpenMP's own
/// widths. `n == 1` runs the whole search on the calling thread and
/// starts no thread. `n < 0` selects one thread. With more threads, a
/// cutoff search that is too short to pay for waking them still runs on
/// the calling thread. The rows do not depend on it.
///
/// With the width unset, a search that needs threads the system refuses
/// returns nonzero with "the threads of the pool cannot start" in
/// `lc_last_error`, or `LC_STATUS_NO_THREADS` from a row-grid call. The
/// default pool is tried once in a process. A chosen width whose threads
/// cannot start runs on the calling thread.
#[no_mangle]
pub extern "C" fn lc_set_threads(n: c_int) {
    let n = if n < 0 { 1 } else { n as usize };
    WANTED_THREADS.store(n, Ordering::Relaxed);
}

/// Width selected by [`lc_set_threads`], or the global pool when unset.
/// One when the threads of the global pool cannot start.
#[no_mangle]
pub extern "C" fn lc_num_threads() -> c_int {
    let n = WANTED_THREADS.load(Ordering::Relaxed);
    if n == 0 {
        default_width() as c_int
    } else {
        n as c_int
    }
}

/// Width of the global Rayon pool. One thread without `parallel`, or when
/// the threads of that pool cannot start.
fn default_width() -> usize {
    #[cfg(feature = "parallel")]
    {
        if crate::pool::usable() {
            rayon::current_num_threads()
        } else {
            1
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

#[derive(Clone, Copy)]
struct Continuation {
    ctx: usize,
    cb: usize,
}

thread_local! {
    /// A callback the calling thread's next search runs before its pool
    /// goes idle, so the CSR merge does not pay a second wake. Each thread
    /// sets and clears its own hook, so concurrent searches on different
    /// threads never run each other's callback.
    static CONTINUATION: std::cell::Cell<Option<Continuation>> = const { std::cell::Cell::new(None) };
}

/// The hook the calling thread set, read before the search enters the pool.
fn take_continuation() -> Option<Continuation> {
    CONTINUATION.try_with(|slot| slot.get()).ok().flatten()
}

fn run_continuation(cont: Option<Continuation>) {
    let Some(cont) = cont else {
        return;
    };
    let cb: extern "C" fn(*mut std::ffi::c_void) = unsafe { std::mem::transmute(cont.cb) };
    cb(cont.ctx as *mut std::ffi::c_void);
}

/// Run `cb` at the end of this thread's next `lc_knearest`, still inside
/// its pool. A null `cb` clears it. The hook belongs to the calling
/// thread; a search started on another thread does not run it. The search
/// clears nothing by itself: the caller drops the hook when the call
/// returns.
#[no_mangle]
pub extern "C" fn lc_set_continuation(
    ctx: *mut std::ffi::c_void,
    cb: Option<extern "C" fn(*mut std::ffi::c_void)>,
) {
    let _ = CONTINUATION.try_with(|slot| {
        slot.set(cb.map(|cb| Continuation {
            ctx: ctx as usize,
            cb: cb as usize,
        }))
    });
}

/// Install the device curve split used by the `device` partition. The
/// GPU library calls this from a static initializer when it is loaded. A
/// null `f` removes it, and the device partition then reports no device.
#[no_mangle]
pub extern "C" fn lc_set_gpu_curve_split(
    f: Option<
        unsafe extern "C" fn(
            atom_bin: *const u32,
            natom: usize,
            coords: *const u32,
            ncell: usize,
            parts: u32,
            assign: *mut u32,
            out_weight: *mut u64,
            method: u8,
        ) -> i32,
    >,
) {
    crate::partition::register_device_curve(f);
}

/// Run `cb(ctx, begin, end)` over disjoint spans of `0..n` on the pool
/// selected by [`lc_set_threads`]. One thread runs the whole span on the
/// caller. The spans cover `0..n` exactly once.
#[no_mangle]
pub extern "C" fn lc_for_slabs(
    n: c_int,
    ctx: *mut std::ffi::c_void,
    cb: Option<extern "C" fn(*mut std::ffi::c_void, c_int, c_int)>,
) {
    let Some(cb) = cb else {
        return;
    };
    if n <= 0 {
        return;
    }
    let ctx_bits = ctx as usize;
    let cb_bits = cb as usize;
    with_threads(move || {
        let call = |begin: c_int, end: c_int| {
            let ctx = ctx_bits as *mut std::ffi::c_void;
            let cb: extern "C" fn(*mut std::ffi::c_void, c_int, c_int) =
                unsafe { std::mem::transmute(cb_bits) };
            cb(ctx, begin, end);
        };
        #[cfg(not(feature = "parallel"))]
        call(0, n);
        #[cfg(feature = "parallel")]
        if WANTED_THREADS.load(Ordering::Relaxed) <= 1 || rayon::current_thread_index().is_none() {
            // One thread was asked for, or no pool could be made.
            call(0, n);
        } else {
            rayon::broadcast(move |worker| {
                let workers = worker.num_threads().max(1);
                let t = worker.index();
                let begin = (n as usize) * t / workers;
                let end = (n as usize) * (t + 1) / workers;
                call(begin as c_int, end as c_int);
            });
        }
    });
}

/// Workers an [`lc_team_run`] started now may use: the `worker` index it
/// passes is below this.
#[no_mangle]
pub extern "C" fn lc_team_width() -> usize {
    with_team(|| {
        crate::team::with_current(|width, spawn| if spawn.is_some() { width.max(1) } else { 1 })
    })
}

/// Run `nstages` stages in one parallel region on the pool selected by
/// [`lc_set_threads`], the caller one of the workers (see `team`). Stage
/// `s` is `chunks[s]` calls of `fn_(ctx, s, chunk, worker)`, in any order
/// and on any worker; every chunk of a stage returns before any chunk of
/// the next starts. `worker` is fixed for one worker thread during the
/// call and below [`lc_team_width`], so it can index per-worker scratch.
/// No worker that has not started holds up a stage or the return.
///
/// # Safety
///
/// `chunks` is readable for `nstages` sizes. `fn_` does not unwind and
/// may be called from any thread of the pool until the call returns.
#[no_mangle]
pub unsafe extern "C" fn lc_team_run(
    nstages: usize,
    chunks: *const usize,
    fn_: Option<extern "C" fn(*mut std::ffi::c_void, usize, usize, usize)>,
    ctx: *mut std::ffi::c_void,
) -> c_int {
    let Some(fn_) = fn_ else {
        return fail_msg("null pointer");
    };
    if nstages == 0 {
        clear_error();
        return 0;
    }
    if chunks.is_null() {
        return fail_msg("null pointer");
    }
    let sizes = unsafe { std::slice::from_raw_parts(chunks, nstages) }.to_vec();
    let ctx_bits = ctx as usize;
    let workers = AtomicUsize::new(0);
    let runs: Vec<_> = (0..nstages)
        .map(|stage| {
            let workers = &workers;
            move |worker: &mut Option<usize>, chunk: usize| {
                let w = *worker.get_or_insert_with(|| workers.fetch_add(1, Ordering::Relaxed));
                fn_(ctx_bits as *mut std::ffi::c_void, stage, chunk, w);
            }
        })
        .collect();
    let stages: Vec<crate::team::Stage<'_, Option<usize>>> = sizes
        .iter()
        .zip(&runs)
        .map(|(&chunks, run)| crate::team::Stage { chunks, run })
        .collect();
    with_team(|| crate::team::with_current(|width, spawn| crate::team::run(width, spawn, &stages)));
    clear_error();
    0
}

/// Periodic parallelepiped. Lattice vectors are a, b, c (same as vesin rows).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lc_cell {
    /// Lattice vector a, x.
    pub ax: f64,
    /// Lattice vector a, y.
    pub ay: f64,
    /// Lattice vector a, z.
    pub az: f64,
    /// Lattice vector b, x.
    pub bx: f64,
    /// Lattice vector b, y.
    pub by: f64,
    /// Lattice vector b, z.
    pub bz: f64,
    /// Lattice vector c, x.
    pub cx: f64,
    /// Lattice vector c, y.
    pub cy: f64,
    /// Lattice vector c, z.
    pub cz: f64,
    /// Origin x.
    pub ox: f64,
    /// Origin y.
    pub oy: f64,
    /// Origin z.
    pub oz: f64,
}

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

// A host may call from a destructor that runs while its thread is torn
// down, after this slot has been destroyed. The call still returns its
// status then; only the message is lost.
fn set_error(msg: &str) {
    let _ = LAST_ERROR.try_with(|slot| {
        let cstr = CString::new(msg).unwrap_or_else(|_| c"error message contained NUL".to_owned());
        *slot.borrow_mut() = Some(cstr);
    });
}

fn clear_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn fail(err: Error) -> c_int {
    set_error(&err.to_string());
    1
}

fn fail_msg(msg: &str) -> c_int {
    set_error(msg);
    1
}

/// Thread-local last-error string shared by the status-returning `lc_*`
/// calls in `linkcell.h`.
///
/// Returns a pointer to a NUL-terminated UTF-8 C string, or `NULL` if
/// the last such call on this thread succeeded, or if none has failed
/// yet. [`lc_version`], `lc_abi_compatible`, and the `free` operation
/// of a row grid do not read or write the slot.
/// Distinct threads have independent slots. The pointer is valid until
/// the next `lc_*` call on this thread, an operation of [`lc_row_ops`]
/// included. Do not free it.
///
/// A call made while its thread is being torn down, after the slot is
/// gone, still returns its status, and this function then returns `NULL`.
#[no_mangle]
pub extern "C" fn lc_last_error() -> *const c_char {
    LAST_ERROR
        .try_with(|slot| {
            slot.borrow()
                .as_ref()
                .map(|s| s.as_ptr())
                .unwrap_or(ptr::null())
        })
        .unwrap_or(ptr::null())
}

/// Library version string. Process-static, NUL-terminated. Do not free.
#[no_mangle]
pub extern "C" fn lc_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

struct NdHandle {
    tree: crate::VpTreeIndex<crate::OwnedContiguousSpace, crate::PeriodicSpace>,
}

/// Opaque N-dimensional neighbour index handle.
///
/// Callers only ever hold a pointer returned by `lc_nd_build`. The byte
/// makes this a complete object type in C99 and C++17. A zero-length array
/// is not one.
#[repr(C)]
pub struct lc_nd_index {
    _private: u8,
}

unsafe fn nd_ref<'a>(ptr: *const lc_nd_index) -> Result<&'a NdHandle, c_int> {
    if ptr.is_null() {
        return Err(fail_msg("null pointer"));
    }
    Ok(unsafe { &*(ptr as *const NdHandle) })
}

/// Build an N-dimensional exact neighbour index from row-major `n * d` data.
///
/// `periods` is null for a fully open space, or length `d` with
/// `periods[k] > 0` for periodic axis `k`, `periods[k] == 0` for open axis,
/// and `periods[k] < 0` rejected.
/// The index owns a copy of `data` and is released by [`lc_nd_free`].
/// On failure, `*out` is set to null.
///
/// The period table is one optional period per axis, 16 bytes. `d` greater
/// than what fits in `isize::MAX` bytes fails with `the period table does
/// not fit in isize::MAX bytes` before any allocation. A `d` that passes
/// that check still fails with `the period table could not be allocated`
/// when the allocator refuses the table. `n * d` that does not fit in
/// `usize` fails with `n * d overflows` before the coordinates are read.
///
/// # Safety
///
/// When `n * d` fits in `usize`, `data` is readable for that many doubles.
/// `periods`, if non-null, is readable for `d` doubles. `out` is writable
/// for one pointer.
#[no_mangle]
pub unsafe extern "C" fn lc_nd_build(
    data: *const f64,
    n: usize,
    d: usize,
    periods: *const f64,
    out: *mut *mut lc_nd_index,
) -> c_int {
    if out.is_null() {
        return fail_msg("null pointer");
    }
    unsafe {
        *out = ptr::null_mut();
    }
    if data.is_null() || d == 0 {
        return fail_msg("null pointer");
    }
    let max_d = (isize::MAX as usize) / std::mem::size_of::<Option<f64>>();
    if d > max_d {
        return fail_msg("the period table does not fit in isize::MAX bytes");
    }
    let Some(len) = n.checked_mul(d) else {
        return fail(Error::NdProduct);
    };
    let raw = unsafe { std::slice::from_raw_parts(data, len) };
    if !raw.iter().all(|v| v.is_finite()) {
        return fail(Error::NonFinite);
    }
    let mut period_vec = Vec::new();
    if period_vec.try_reserve_exact(d).is_err() {
        return fail_msg("the period table could not be allocated");
    }
    if periods.is_null() {
        period_vec.resize(d, None);
    } else {
        let p = unsafe { std::slice::from_raw_parts(periods, d) };
        if p.iter().any(|&v| v.is_nan() || v < 0.0) {
            return fail(Error::BadPeriod);
        }
        for &v in p {
            period_vec.push(if v > 0.0 { Some(v) } else { None });
        }
    }
    let space = match crate::OwnedContiguousSpace::from_row_major(raw, n, d) {
        Ok(space) => space,
        Err(err) => return fail(err),
    };
    let metric = match crate::PeriodicSpace::new(period_vec) {
        Ok(metric) => metric,
        Err(err) => return fail(err),
    };
    let tree = match crate::VpTreeIndex::new(space, metric) {
        Ok(tree) => tree,
        Err(err) => return fail(err),
    };
    let boxed = Box::new(NdHandle { tree });
    unsafe {
        *out = Box::into_raw(boxed) as *mut lc_nd_index;
    }
    clear_error();
    0
}

/// Number of indexed points in an N-dimensional index.
///
/// # Safety
///
/// `index` is null or a valid pointer returned by [`lc_nd_build`].
#[no_mangle]
pub unsafe extern "C" fn lc_nd_len(index: *const lc_nd_index) -> usize {
    match unsafe { nd_ref(index) } {
        Ok(h) => h.tree.len(),
        Err(_) => 0,
    }
}

/// Point dimensionality of an N-dimensional index.
///
/// # Safety
///
/// `index` is null or a valid pointer returned by [`lc_nd_build`].
#[no_mangle]
pub unsafe extern "C" fn lc_nd_dims(index: *const lc_nd_index) -> usize {
    match unsafe { nd_ref(index) } {
        Ok(h) => h.tree.dims(),
        Err(_) => 0,
    }
}

/// Free an index built by [`lc_nd_build`]. Null is accepted.
///
/// # Safety
///
/// `index` is null or a pointer returned by [`lc_nd_build`] and not already
/// freed.
#[no_mangle]
pub unsafe extern "C" fn lc_nd_free(index: *mut lc_nd_index) {
    if index.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(index as *mut NdHandle));
    }
}

/// k-nearest neighbours for one query point.
///
/// Writes exactly `k` slots: found neighbours first, then `-1` / `NaN`.
///
/// # Safety
///
/// `query` is readable for `lc_nd_dims(index)` doubles. `out_idx` is writable
/// for `k` ints. `out_d2`, if non-null, is writable for `k` doubles.
#[no_mangle]
pub unsafe extern "C" fn lc_nd_knn(
    index: *const lc_nd_index,
    query: *const f64,
    k: usize,
    out_idx: *mut c_int,
    out_d2: *mut f64,
) -> c_int {
    if query.is_null() || out_idx.is_null() {
        return fail_msg("null pointer");
    }
    let h = match unsafe { nd_ref(index) } {
        Ok(h) => h,
        Err(code) => return code,
    };
    let d = h.tree.dims();
    let q = unsafe { std::slice::from_raw_parts(query, d) };
    let hits = match with_threads(|| h.tree.knn(q, k)) {
        Ok(hits) => hits,
        Err(err) => return fail(err),
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_idx, k) };
    out.fill(-1);
    let mut d2_out = if out_d2.is_null() {
        None
    } else {
        let s = unsafe { std::slice::from_raw_parts_mut(out_d2, k) };
        s.fill(f64::NAN);
        Some(s)
    };
    for (slot, hit) in hits.iter().take(k).enumerate() {
        if hit.index > c_int::MAX as usize {
            return fail(Error::Overflow);
        }
        out[slot] = hit.index as c_int;
        if let Some(buf) = d2_out.as_deref_mut() {
            buf[slot] = hit.dist2;
        }
    }
    clear_error();
    0
}

/// Radius neighbours for one query point.
///
/// Null `out_idx` (and `out_d2`) queries `*out_count`.
///
/// # Safety
///
/// `query` is readable for `lc_nd_dims(index)` doubles. `out_count` is writable.
/// On a fill, `out_idx` is writable for `cap` ints and `out_d2`, if non-null,
/// for `cap` doubles.
#[no_mangle]
pub unsafe extern "C" fn lc_nd_within(
    index: *const lc_nd_index,
    query: *const f64,
    radius: f64,
    out_idx: *mut c_int,
    out_d2: *mut f64,
    cap: usize,
    out_count: *mut usize,
) -> c_int {
    if query.is_null() || out_count.is_null() {
        return fail_msg("null pointer");
    }
    let h = match unsafe { nd_ref(index) } {
        Ok(h) => h,
        Err(code) => return code,
    };
    let d = h.tree.dims();
    let q = unsafe { std::slice::from_raw_parts(query, d) };
    let hits = match with_threads(|| h.tree.within(q, radius)) {
        Ok(hits) => hits,
        Err(err) => return fail(err),
    };
    unsafe {
        *out_count = hits.len();
    }
    if out_idx.is_null() {
        clear_error();
        return 0;
    }
    if cap < hits.len() {
        return fail_msg("radius buffer is shorter than the neighbour count");
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_idx, cap) };
    for (slot, hit) in hits.iter().enumerate() {
        if hit.index > c_int::MAX as usize {
            return fail(Error::Overflow);
        }
        out[slot] = hit.index as c_int;
    }
    if !out_d2.is_null() {
        let d2 = unsafe { std::slice::from_raw_parts_mut(out_d2, cap) };
        for (slot, hit) in hits.iter().enumerate() {
            d2[slot] = hit.dist2;
        }
    }
    clear_error();
    0
}

/// All index pairs `i < j` within radius.
///
/// Null `out_i`, `out_j`, and `out_d2` queries `*out_count`.
///
/// # Safety
///
/// `out_count` is writable. On a fill, `out_i`/`out_j` are writable for `cap`
/// ints and `out_d2`, if non-null, for `cap` doubles.
#[no_mangle]
pub unsafe extern "C" fn lc_nd_pairs_within(
    index: *const lc_nd_index,
    radius: f64,
    out_i: *mut c_int,
    out_j: *mut c_int,
    out_d2: *mut f64,
    cap: usize,
    out_count: *mut usize,
) -> c_int {
    if out_count.is_null() {
        return fail_msg("null pointer");
    }
    let h = match unsafe { nd_ref(index) } {
        Ok(h) => h,
        Err(code) => return code,
    };
    let pairs = match with_threads(|| h.tree.pairs_within(radius)) {
        Ok(rows) => rows,
        Err(err) => return fail(err),
    };
    unsafe {
        *out_count = pairs.len();
    }
    if out_i.is_null() && out_j.is_null() && out_d2.is_null() {
        clear_error();
        return 0;
    }
    if out_i.is_null() || out_j.is_null() {
        return fail_msg("null pointer");
    }
    if cap < pairs.len() {
        return fail_msg("pair buffer is shorter than the pair count");
    }
    let i_out = unsafe { std::slice::from_raw_parts_mut(out_i, cap) };
    let j_out = unsafe { std::slice::from_raw_parts_mut(out_j, cap) };
    let mut d2_out = if out_d2.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts_mut(out_d2, cap) })
    };
    for (slot, row) in pairs.iter().enumerate() {
        if row.i > c_int::MAX as usize || row.j > c_int::MAX as usize {
            return fail(Error::Overflow);
        }
        i_out[slot] = row.i as c_int;
        j_out[slot] = row.j as c_int;
        if let Some(buf) = d2_out.as_deref_mut() {
            buf[slot] = row.dist2;
        }
    }
    clear_error();
    0
}

/// Deterministic DBSCAN over the indexed points.
///
/// `min_pts` includes the point itself.
///
/// # Safety
///
/// `out_labels` and `out_core` are writable for `lc_nd_len(index)` entries.
/// `out_clusters`, if non-null, is writable for one count.
#[no_mangle]
pub unsafe extern "C" fn lc_nd_dbscan(
    index: *const lc_nd_index,
    eps: f64,
    min_pts: usize,
    out_labels: *mut c_int,
    out_core: *mut c_int,
    out_clusters: *mut usize,
) -> c_int {
    if out_labels.is_null() || out_core.is_null() {
        return fail_msg("null pointer");
    }
    let h = match unsafe { nd_ref(index) } {
        Ok(h) => h,
        Err(code) => return code,
    };
    let res = match with_threads(|| h.tree.dbscan(eps, min_pts)) {
        Ok(res) => res,
        Err(err) => return fail(err),
    };
    let labels = unsafe { std::slice::from_raw_parts_mut(out_labels, res.labels.len()) };
    let core = unsafe { std::slice::from_raw_parts_mut(out_core, res.core.len()) };
    for (i, &v) in res.labels.iter().enumerate() {
        labels[i] = v;
    }
    for (i, &v) in res.core.iter().enumerate() {
        core[i] = if v { 1 } else { 0 };
    }
    if !out_clusters.is_null() {
        unsafe {
            *out_clusters = res.clusters;
        }
    }
    clear_error();
    0
}

/// k-nearest neighbours for `n` points.
///
/// `xyz` is packed row-major `n` triples `(x, y, z)` (`n * 3` doubles).
/// `n` is the point count (`size_t`); `0` is an error.
/// `simbox` is the periodic cell (lattice vectors a, b, c and origin).
/// `k` is neighbours per source (`size_t`); `0` is an error.
/// `mask` of `NULL` includes every point; otherwise `n` ints, nonzero to
/// include that point as both source and candidate.
/// `cell_hint` is the target cell edge. Values `<= 0` select the default
/// (3.0 in the box units).
/// `out_nn` is caller-owned output. Neighbours of source `i` occupy
/// `out_nn[i*k + t]`, nearest first. Missing slots are `-1`. Length is
/// `n * k` ints.
///
/// `xyz`, `simbox`, and `out_nn` must be non-null when `n > 0` and
/// `k > 0`. `mask` may be `NULL`.
///
/// Returns `0` on success. Nonzero on failure. Read `lc_last_error()` on
/// the same thread. The last-error string is thread-local: it is not
/// shared across threads, is valid until the next `lc_*` call on this
/// thread, and must not be freed.
///
/// # Safety
///
/// `xyz` is aligned for `double` and readable for `n * 3` doubles.
/// `simbox` is aligned and points at one valid `lc_cell`.
/// `out_nn` is aligned for `int` and writable for `n * k` ints.
/// `mask`, if non-null, is aligned for `int` and readable for `n` ints.
/// `n * 3` and `n * k` fit in `size_t`.
#[no_mangle]
pub unsafe extern "C" fn lc_knearest(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    k: usize,
    mask: *const c_int,
    cell_hint: f64,
    out_nn: *mut c_int,
) -> c_int {
    // SAFETY: same contract as lc_knearest_d2 with a single frame and
    // no distance buffer.
    unsafe {
        lc_knearest_many(
            xyz,
            n,
            1,
            simbox,
            k,
            mask,
            cell_hint,
            out_nn,
            ptr::null_mut(),
        )
    }
}

/// Like [`lc_knearest`], and write squared distances into `out_d2`.
///
/// `out_d2` is caller-owned, length `n * k`. Unused slots are `NaN`.
/// `out_d2` may be `NULL` to skip distances (same as [`lc_knearest`]).
///
/// # Safety
///
/// Same pointer contract as [`lc_knearest`]. `out_d2`, if non-null,
/// is aligned for `double` and writable for `n * k` doubles.
#[no_mangle]
pub unsafe extern "C" fn lc_knearest_d2(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    k: usize,
    mask: *const c_int,
    cell_hint: f64,
    out_nn: *mut c_int,
    out_d2: *mut f64,
) -> c_int {
    unsafe { lc_knearest_many(xyz, n, 1, simbox, k, mask, cell_hint, out_nn, out_d2) }
}

/// Frame-major batch. `xyz` is `n_frames * n` packed triples.
/// `out_nn` / `out_d2` are `n_frames * n * k`. One shared cell.
/// `mask` is length `n` or `NULL`. `out_d2` may be `NULL`.
///
/// # Safety
///
/// `xyz` is readable for `n_frames * n * 3` doubles. `out_nn` is
/// writable for `n_frames * n * k` ints. `out_d2`, if non-null, is
/// writable for `n_frames * n * k` doubles. `simbox` and `mask`
/// follow [`lc_knearest`].
#[no_mangle]
pub unsafe extern "C" fn lc_knearest_many(
    xyz: *const f64,
    n: usize,
    n_frames: usize,
    simbox: *const lc_cell,
    k: usize,
    mask: *const c_int,
    cell_hint: f64,
    out_nn: *mut c_int,
    out_d2: *mut f64,
) -> c_int {
    if n == 0 || n_frames == 0 {
        return fail(Error::Empty);
    }
    if k == 0 {
        return fail(Error::ZeroK);
    }
    if xyz.is_null() || simbox.is_null() || out_nn.is_null() {
        return fail_msg("null pointer");
    }
    let Some(n_pts) = n.checked_mul(n_frames) else {
        return fail(Error::Overflow);
    };
    let Some(need) = n_pts.checked_mul(k) else {
        return fail(Error::Overflow);
    };
    let max_xyz = (isize::MAX as usize) / 3;
    let max_out = (isize::MAX as usize) / std::mem::size_of::<c_int>();
    if n_pts > max_xyz || need > max_out {
        return fail(Error::Overflow);
    }
    let box_c = unsafe { *simbox };
    let sim = match Cell::from_vectors(
        [box_c.ax, box_c.ay, box_c.az],
        [box_c.bx, box_c.by, box_c.bz],
        [box_c.cx, box_c.cy, box_c.cz],
        [box_c.ox, box_c.oy, box_c.oz],
    ) {
        Ok(b) => b,
        Err(e) => {
            set_error(&e.to_string());
            return 1;
        }
    };
    let pts: &[[f64; 3]] = unsafe { std::slice::from_raw_parts(xyz.cast::<[f64; 3]>(), n_pts) };
    let mask_vec: Option<Vec<bool>> = if mask.is_null() {
        None
    } else {
        let raw = unsafe { std::slice::from_raw_parts(mask, n) };
        Some(raw.iter().map(|&v| v != 0).collect())
    };
    let hint = if cell_hint > 0.0 {
        Some(cell_hint)
    } else {
        None
    };
    let nn = unsafe { std::slice::from_raw_parts_mut(out_nn, need) };
    let d2_store;
    let d2 = if out_d2.is_null() {
        None
    } else {
        d2_store = unsafe { std::slice::from_raw_parts_mut(out_d2, need) };
        Some(&mut d2_store[..])
    };
    let cont = take_continuation();
    let err = with_team(|| {
        let found = if n_frames == 1 {
            crate::knearest_into_d2(pts, &sim, k, mask_vec.as_deref(), hint, nn, d2)
        } else {
            crate::knearest_into_many(pts, n, n_frames, &sim, k, mask_vec.as_deref(), hint, nn, d2)
        };
        if found.is_ok() {
            run_continuation(cont);
        }
        found
    });
    if let Err(e) = err {
        set_error(&e.to_string());
        return 1;
    }
    clear_error();
    0
}

/// The k-nearest graph of `n` points as CSR.
///
/// Inputs are those of [`lc_knearest`]. Row `i` of the nominations is
/// its `k` nearest, nearest first. With `mutual` nonzero, row `i` holds
/// every `j` that row `i` lists and that lists `i`: the lower indices
/// ascending, then the higher ones nearest first. Otherwise each edge
/// comes from one nomination slot `s = i * k + t`: the lower index's
/// when both rows list each other, the only one that names it when one
/// does. A row holds its edges in slot order: edges from lower rows
/// ascending, then its own nearest first, then edges from higher rows
/// ascending.
///
/// `out_offsets` is caller-owned, `n + 1` ints. `alloc(ctx, total)` is
/// called once, from any thread of the search, and returns `total`
/// writable ints for the columns; null fails the call. The search, the
/// degrees, and the fill run in one parallel region.
///
/// # Safety
///
/// Same pointer contract as [`lc_knearest`]. `out_offsets` is writable
/// for `n + 1` ints. `alloc` returns null or `total` writable ints and
/// does not unwind.
#[no_mangle]
pub unsafe extern "C" fn lc_knearest_csr(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    k: usize,
    mask: *const c_int,
    cell_hint: f64,
    mutual: c_int,
    out_offsets: *mut c_int,
    alloc: Option<extern "C" fn(*mut std::ffi::c_void, usize) -> *mut c_int>,
    ctx: *mut std::ffi::c_void,
) -> c_int {
    if n == 0 {
        return fail(Error::Empty);
    }
    if k == 0 {
        return fail(Error::ZeroK);
    }
    let Some(alloc) = alloc else {
        return fail_msg("null pointer");
    };
    if xyz.is_null() || simbox.is_null() || out_offsets.is_null() {
        return fail_msg("null pointer");
    }
    let Some(need) = n.checked_mul(k) else {
        return fail(Error::Overflow);
    };
    if n > (isize::MAX as usize) / 3 || need > (isize::MAX as usize) / std::mem::size_of::<c_int>()
    {
        return fail(Error::Overflow);
    }
    let box_c = unsafe { *simbox };
    let sim = match Cell::from_vectors(
        [box_c.ax, box_c.ay, box_c.az],
        [box_c.bx, box_c.by, box_c.bz],
        [box_c.cx, box_c.cy, box_c.cz],
        [box_c.ox, box_c.oy, box_c.oz],
    ) {
        Ok(b) => b,
        Err(e) => return fail_msg(&e.to_string()),
    };
    let pts: &[[f64; 3]] = unsafe { std::slice::from_raw_parts(xyz.cast::<[f64; 3]>(), n) };
    let mask_vec: Option<Vec<bool>> = if mask.is_null() {
        None
    } else {
        let raw = unsafe { std::slice::from_raw_parts(mask, n) };
        Some(raw.iter().map(|&v| v != 0).collect())
    };
    let hint = if cell_hint > 0.0 {
        Some(cell_hint)
    } else {
        None
    };
    let offsets = unsafe { std::slice::from_raw_parts_mut(out_offsets, n + 1) };
    let ctx_bits = ctx as usize;
    let get = move |total: usize| alloc(ctx_bits as *mut std::ffi::c_void, total);
    let found = with_team(|| {
        crate::knearest::knearest_graph(
            pts,
            &sim,
            k,
            mask_vec.as_deref(),
            hint,
            mutual != 0,
            offsets,
            &get,
        )
    });
    if let Err(e) = found {
        return fail(e);
    }
    clear_error();
    0
}

/// Cutoff pairs with the vesin / tonari shift `S`.
///
/// Each row is one atom-image: `out_i[t]`, `out_j[t]`,
/// `out_shift[3*t + 0..3]` = `(na, nb, nc)`, and `out_d2[t]`.
/// Displacement is `r_j - r_i + S H` in the caller's basis.
/// `dist2` is strictly below `cutoff` squared. `half` nonzero keeps
/// the canonical side of `(i, j, S)` versus `(j, i, -S)`.
///
/// Pass null `out_i`, `out_j`, `out_shift`, and `out_d2` to query.
/// `*out_count` receives the row count and the return is 0.
/// Otherwise all four buffers are required and `cap` is their row
/// capacity. A short buffer sets `*out_count` to the needed row count
/// and returns nonzero without writing.
///
/// A query, or a short buffer, keeps its search on the calling thread.
/// The next call on that thread takes it when every input is the same
/// bit for bit (`xyz`, the box, `cutoff`, `mask`, `cell_hint`, `half`)
/// and writes the rows without searching again. Any other call drops
/// it. A fill that writes does not keep anything. A query that finds
/// more pairs than fit in 32 MiB, and more than 512 for each point in
/// the half list, only counts them, so its memory does not grow with
/// the count, and the next call searches again.
///
/// # Safety
///
/// `xyz` is readable for `n * 3` doubles. `simbox` points at one
/// `lc_cell`. `mask`, if non-null, is readable for `n` ints.
/// `out_count` is writable. On a fill, `out_i` and `out_j` are
/// writable for `cap` ints, `out_shift` for `cap * 3` ints, and
/// `out_d2` for `cap` doubles.
#[no_mangle]
pub unsafe extern "C" fn lc_pairs_within(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    half: c_int,
    out_i: *mut c_int,
    out_j: *mut c_int,
    out_shift: *mut c_int,
    out_d2: *mut f64,
    cap: usize,
    out_count: *mut usize,
) -> c_int {
    if out_count.is_null() {
        return fail_msg("null pointer");
    }
    // Safety: the caller gave `cap >= rows` slots in each buffer and
    // three times that in `out_shift`.
    let cols = ColumnOut(out_i, out_j, out_shift, out_d2);
    let query = out_i.is_null() && out_j.is_null() && out_shift.is_null() && out_d2.is_null();
    let whole = !(out_i.is_null() || out_j.is_null() || out_shift.is_null() || out_d2.is_null());
    let fits = move |rows: usize| {
        whole
            && cap >= rows
            && rows
                .checked_mul(3)
                .is_some_and(|v| v <= isize::MAX as usize)
    };
    let write = move |found: &crate::pairs::Found| {
        let (i, j, s, d) = cols.get();
        unsafe { found.write_columns(i, j, s, d) }
    };
    let made = unsafe {
        pairs_call(
            xyz, n, simbox, cutoff, mask, cell_hint, half, query, fits, write,
        )
    };
    let (key, found) = match made {
        Ok(v) => v,
        Err(code) => return code,
    };
    let rows = found.rows();
    unsafe {
        *out_count = rows;
    }
    if query {
        park(&key, found);
        clear_error();
        return 0;
    }
    if out_i.is_null() || out_j.is_null() || out_shift.is_null() || out_d2.is_null() {
        return fail_msg("null pointer");
    }
    if cap < rows {
        park(&key, found);
        return fail_msg("pair buffer is shorter than the pair count");
    }
    if rows.checked_mul(3).is_none_or(|v| v > isize::MAX as usize) {
        return fail(Error::Overflow);
    }
    clear_error();
    0
}

/// One cutoff row: source `i`, target `j`, shift `S`, squared distance.
/// The C++ `linkcell::ShiftedPair` has this layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct lc_pair {
    /// Source index.
    pub i: c_int,
    /// Target index.
    pub j: c_int,
    /// Integer cell shift `(na, nb, nc)` applied to the target.
    pub shift: [c_int; 3],
    /// Squared distance after the shift.
    pub dist2: f64,
}

/// [`lc_pairs_within`] with one array of [`lc_pair`] rows.
///
/// Null `out` is a query: `*out_count` receives the row count and the
/// return is 0. Otherwise `out` holds `cap` rows. A short buffer sets
/// `*out_count` to the needed count and returns nonzero without
/// writing. A query or a short buffer keeps its search on the calling
/// thread for the next call with the same inputs, as in
/// [`lc_pairs_within`].
///
/// # Safety
///
/// `xyz` is readable for `n * 3` doubles. `simbox` points at one
/// `lc_cell`. `mask`, if non-null, is readable for `n` ints.
/// `out_count` is writable. On a fill, `out` is writable for `cap`
/// rows.
#[no_mangle]
pub unsafe extern "C" fn lc_pairs_within_rows(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    half: c_int,
    out: *mut lc_pair,
    cap: usize,
    out_count: *mut usize,
) -> c_int {
    if out_count.is_null() {
        return fail_msg("null pointer");
    }
    let rows_out = RowOut(out);
    let query = out.is_null();
    let whole = !query;
    let fits = move |rows: usize| whole && cap >= rows;
    // Safety: the caller gave `cap >= rows` rows.
    let write = move |found: &crate::pairs::Found| unsafe { rows_out.write(found) };
    let made = unsafe {
        pairs_call(
            xyz, n, simbox, cutoff, mask, cell_hint, half, query, fits, write,
        )
    };
    let (key, found) = match made {
        Ok(v) => v,
        Err(code) => return code,
    };
    let rows = found.rows();
    unsafe {
        *out_count = rows;
    }
    if query {
        park(&key, found);
        clear_error();
        return 0;
    }
    if cap < rows {
        park(&key, found);
        return fail_msg("pair buffer is shorter than the pair count");
    }
    clear_error();
    0
}

/// Major version of the C ABI. A library serves a host compiled against
/// the same major.
pub const LC_ABI_MAJOR: u16 = 1;
/// Minor version of the C ABI. It grows when an operation or a
/// capability is added, and it is informational: a host finds out what a
/// library has from the null members of [`lc_row_ops`] and from
/// [`lc_caps`], never from this number.
pub const LC_ABI_MINOR: u16 = 3;
/// Revision of the frozen layouts the row-grid calls pass: `lc_row`,
/// `lc_row_cursor`, `lc_cell`, and `lc_abi`. A library serves a host
/// compiled against the same revision. `lc_caps`, `lc_row_ops`,
/// `lc_row_build`, `lc_row_request`, and `lc_row_info` carry their own
/// size and are not part of it.
pub const LC_ABI_LAYOUT_REVISION: u16 = 2;

/// Success.
pub const LC_STATUS_OK: i32 = 0;
/// The visitor of a walk returned nonzero and the walk stopped. No other
/// outcome returns this value.
pub const LC_STATUS_STOPPED: i32 = 1;
/// The mesh would exceed the bin cap: a periodic cell far longer than
/// its shortest width. The geometry is valid, and a host can still take
/// every pair as a candidate.
pub const LC_STATUS_TOO_MANY_CELLS: i32 = 2;
/// A coordinate or an image offset does not fit a bin index: points too
/// far apart. A host can still take every pair as a candidate.
pub const LC_STATUS_OVERFLOW: i32 = 3;
/// The radius needs more periodic images, or a larger partner stencil,
/// than the caps allow.
pub const LC_STATUS_TOO_MANY_IMAGES: i32 = 4;
/// A coordinate is not finite.
pub const LC_STATUS_NON_FINITE: i32 = 5;
/// The cell is singular, has a determinant outside the accepted range,
/// or has a zero or non-finite periodic face width.
pub const LC_STATUS_BAD_CELL: i32 = 6;
/// There are no points.
pub const LC_STATUS_EMPTY: i32 = 7;
/// The cutoff is not finite and positive, or the skin is not finite and
/// non-negative.
pub const LC_STATUS_BAD_CUTOFF: i32 = 8;
/// A buffer the call needs does not fit in memory. The geometry is
/// valid.
pub const LC_STATUS_OUT_OF_MEMORY: i32 = 9;
/// The rounding of the cell and of the positions leaves the nearest
/// image undecided. The cell itself is usable.
pub const LC_STATUS_UNDECIDED: i32 = 10;
/// The system refused a thread of the default pool, which the call
/// needs. The geometry is valid, and the call can run after
/// `lc_set_threads(1)`.
pub const LC_STATUS_NO_THREADS: i32 = 11;
/// A required pointer is null.
pub const LC_STATUS_NULL: i32 = -1;
/// A size-prefixed struct is smaller than the members the call reads.
pub const LC_STATUS_BAD_SIZE: i32 = -2;
/// The point count is above `INT32_MAX`, or a byte count does not fit
/// `size_t`.
pub const LC_STATUS_TOO_LARGE: i32 = -3;
/// A point index is past the grid, a range has its begin past its end,
/// or a cursor is past the end of its read.
pub const LC_STATUS_RANGE: i32 = -4;
/// The cursor was made before the grid was last built or updated, or
/// for another grid.
pub const LC_STATUS_STALE: i32 = -5;
/// An update was called while a walk or a fill of the same grid was
/// running, on this thread from a visitor or on another thread.
pub const LC_STATUS_BUSY: i32 = -6;
/// The call needs something this library does not have: a capability
/// [`lc_caps`] reports as 0, or a request this entry does not serve.
pub const LC_STATUS_UNSUPPORTED: i32 = -7;
/// An argument is outside its domain: an unknown boundary, or a request
/// that does not decode or contradicts the call.
pub const LC_STATUS_BAD_ARGUMENT: i32 = -8;
/// A defect in the library, a panic included. A read leaves the grid as
/// it was. After an update that returns this the grid still holds the
/// bins it held before.
pub const LC_STATUS_INTERNAL: i32 = -9;

/// Rows have `dist2 < radius²`.
pub const LC_BOUNDARY_STRICT: u32 = 0;
/// Rows have `dist2 <= radius²`.
pub const LC_BOUNDARY_CLOSED: u32 = 1;

/// Stores `msg` for `lc_last_error` and returns `status`.
fn row_status(status: i32, msg: &str) -> i32 {
    set_error(msg);
    status
}

/// The status of a row-grid call that failed with `err`, with the
/// message stored for `lc_last_error`.
fn row_fail(err: Error) -> i32 {
    set_error(&err.to_string());
    match err {
        Error::TooManyCells => LC_STATUS_TOO_MANY_CELLS,
        Error::Overflow => LC_STATUS_OVERFLOW,
        Error::TooManyImages => LC_STATUS_TOO_MANY_IMAGES,
        Error::OutOfMemory => LC_STATUS_OUT_OF_MEMORY,
        Error::NoThreads => LC_STATUS_NO_THREADS,
        Error::NonFinite => LC_STATUS_NON_FINITE,
        Error::UndecidedImage => LC_STATUS_UNDECIDED,
        Error::BadBox | Error::Degenerate => LC_STATUS_BAD_CELL,
        Error::Empty => LC_STATUS_EMPTY,
        Error::BadCutoff => LC_STATUS_BAD_CUTOFF,
        Error::IndexOutOfRange => LC_STATUS_RANGE,
        Error::MaskLen => LC_STATUS_BAD_ARGUMENT,
        _ => LC_STATUS_INTERNAL,
    }
}

const NULL_POINTER: &str = "null pointer";

/// The bytes a host declared in the `size` member a struct starts with.
///
/// # Safety
///
/// `ptr` is readable for four bytes.
unsafe fn declared_size<T>(ptr: *const T) -> usize {
    unsafe { ptr.cast::<u32>().read_unaligned() as usize }
}

/// Reads a size-prefixed argument struct. Members past the host's size
/// are zero. `need` is the size of the members this call cannot do
/// without.
///
/// # Safety
///
/// `arg` is null or readable for the bytes its `size` member declares.
/// All-zero bytes are a valid `T`.
unsafe fn read_sized<T: Copy>(arg: *const T, need: usize) -> Result<T, i32> {
    if arg.is_null() {
        return Err(row_status(LC_STATUS_NULL, NULL_POINTER));
    }
    let host = unsafe { declared_size(arg) };
    if host < need {
        return Err(row_status(
            LC_STATUS_BAD_SIZE,
            "argument struct is smaller than the members this call reads",
        ));
    }
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // Safety: the host declared `host` readable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            arg.cast::<u8>(),
            value.as_mut_ptr().cast::<u8>(),
            host.min(std::mem::size_of::<T>()),
        );
        Ok(value.assume_init())
    }
}

/// Writes a size-prefixed result struct: every byte the host declared is
/// zeroed, then the members that fit are written and `size` is set to
/// the bytes they take. A member the host knows and this library does
/// not is therefore zero.
///
/// # Safety
///
/// `out` is null or writable for the bytes its `size` member declares.
/// `T` starts with a `u32` size.
unsafe fn write_sized<T: Copy>(out: *mut T, value: &T) -> i32 {
    if out.is_null() {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    }
    let host = unsafe { declared_size(out) };
    if host < std::mem::size_of::<u32>() {
        return row_status(
            LC_STATUS_BAD_SIZE,
            "result struct is smaller than its size member",
        );
    }
    let wrote = host.min(std::mem::size_of::<T>());
    // Safety: the host declared `host >= wrote` writable bytes.
    unsafe {
        std::ptr::write_bytes(out.cast::<u8>(), 0, host);
        std::ptr::copy_nonoverlapping((value as *const T).cast::<u8>(), out.cast::<u8>(), wrote);
        out.cast::<u32>().write_unaligned(wrote as u32);
    }
    clear_error();
    LC_STATUS_OK
}

/// The C ABI a header or a library was built for.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lc_abi {
    /// Bytes of this struct: in, the host's; out, those written.
    pub size: u32,
    /// `LC_ABI_MAJOR`.
    pub major: u16,
    /// `LC_ABI_MINOR`.
    pub minor: u16,
    /// `LC_ABI_LAYOUT_REVISION`.
    pub layout_revision: u16,
    /// Zero.
    pub reserved: u16,
}

/// Write the ABI this library was built for to `*out`.
///
/// The host sets `out->size` to `sizeof(lc_abi)` first. Returns
/// `LC_STATUS_OK`, `LC_STATUS_NULL` for a null `out`, or
/// `LC_STATUS_BAD_SIZE` when `out->size` is smaller than the `size`
/// member.
///
/// # Safety
///
/// `out` is null or writable for `out->size` bytes, which the host set.
#[no_mangle]
pub unsafe extern "C" fn lc_abi_stamp(out: *mut lc_abi) -> i32 {
    let stamp = lc_abi {
        size: 0,
        major: LC_ABI_MAJOR,
        minor: LC_ABI_MINOR,
        layout_revision: LC_ABI_LAYOUT_REVISION,
        reserved: 0,
    };
    unsafe { write_sized(out, &stamp) }
}

/// 1 when this library serves a host compiled against `*host`: the same
/// major and the same layout revision. The minor is not compared. 0
/// otherwise, for a null `host`, and for a `host->size` that does not
/// reach `layout_revision`. Does not touch `lc_last_error`.
///
/// # Safety
///
/// `host` is null or readable for `host->size` bytes.
#[no_mangle]
pub unsafe extern "C" fn lc_abi_compatible(host: *const lc_abi) -> i32 {
    if host.is_null() {
        return 0;
    }
    let declared = unsafe { declared_size(host) };
    if declared < std::mem::offset_of!(lc_abi, reserved) {
        return 0;
    }
    let mut value = lc_abi::default();
    // Safety: the host declared `declared` readable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            host.cast::<u8>(),
            std::ptr::addr_of_mut!(value).cast::<u8>(),
            declared.min(std::mem::size_of::<lc_abi>()),
        );
    }
    i32::from(value.major == LC_ABI_MAJOR && value.layout_revision == LC_ABI_LAYOUT_REVISION)
}

/// What this library does, for a host to read before it calls.
///
/// These are the behaviours a null member of [`lc_row_ops`] cannot
/// express. Each flag is 1 when supported and 0 when not. A call that
/// needs a capability this library reports as 0 returns
/// `LC_STATUS_UNSUPPORTED`; it never returns a different list.
///
/// The host sets `size` to `sizeof(lc_caps)` as it compiled it. The
/// library zeroes that many bytes, writes the members that fit, and sets
/// `size` to the bytes they take.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lc_caps {
    /// Bytes of this struct: in, the host's; out, those written.
    pub size: u32,
    /// A build accepts a cell with an open axis.
    pub open_axes: i32,
    /// A build accepts `LC_BOUNDARY_CLOSED` on a fully periodic cell.
    pub closed_periodic: i32,
    /// A nonzero return of the visitor stops a walk.
    pub row_stop: i32,
    /// Binning may run on the pool `lc_set_threads` sets.
    pub threads: i32,
    /// How many fields of `NeighborRequest` the request entry knows,
    /// counted from ordinal 0, or 0 without request support. A field
    /// past that count is ignored, as Cap'n Proto ignores a field a
    /// reader does not know.
    pub request_fields: i32,
}

/// The capabilities of this build. The checks in the calls read the
/// same value [`lc_caps`] reports.
const fn row_caps() -> lc_caps {
    lc_caps {
        size: 0,
        open_axes: 1,
        closed_periodic: 1,
        row_stop: 1,
        threads: cfg!(feature = "parallel") as i32,
        request_fields: if cfg!(feature = "request") { 16 } else { 0 },
    }
}

/// `capabilities` of [`lc_row_ops`].
unsafe extern "C" fn row_capabilities(out: *mut lc_caps) -> i32 {
    unsafe { write_sized(out, &row_caps()) }
}

/// Runs the body of an operation. A panic does not cross into C: it
/// becomes `LC_STATUS_INTERNAL` with `lc_last_error` set.
fn no_unwind(body: impl FnOnce() -> i32) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(code) => code,
        Err(_) => row_status(
            LC_STATUS_INTERNAL,
            "internal error: a panic was caught at the C boundary",
        ),
    }
}

/// Epochs are drawn from one counter for the process, so no two builds
/// or updates, of one grid or of two, share one.
static NEXT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_epoch() -> u64 {
    NEXT_EPOCH.fetch_add(1, Ordering::Relaxed)
}

struct RowHandle {
    grid: crate::RowGrid,
    /// The bins of the grid before the last update, kept so the next
    /// update bins into their buffers while `grid` stays readable.
    spare: Option<crate::RowGrid>,
    epoch: u64,
    boundary: u32,
    exclude_self: bool,
    /// Walks and fills running on this handle.
    readers: AtomicUsize,
}

/// Counts one walk or fill on a handle for as long as it lives.
struct Reading<'a>(&'a AtomicUsize);

impl<'a> Reading<'a> {
    fn new(handle: &'a RowHandle) -> Self {
        handle.readers.fetch_add(1, Ordering::AcqRel);
        Reading(&handle.readers)
    }
}

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Opaque handle of the bins of one cutoff search. A host only ever
/// holds a pointer the `build` or `build_request` operation wrote, and
/// releases it with the `free` operation and nothing else.
#[allow(non_camel_case_types)]
pub struct lc_row_grid {
    _opaque: [u8; 0],
}

/// One entry of a row: an image of point `j` within the radius of point
/// `i`. The layout is frozen: 56 bytes, `vector` at offset 24.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct lc_row {
    /// Source index: the point the row belongs to.
    pub i: i32,
    /// Target index.
    pub j: i32,
    /// Integer cell shift `(na, nb, nc)` applied to the target.
    pub shift: [i32; 3],
    /// Zero.
    pub reserved: i32,
    /// `r_j - r_i` with the shift applied, always written.
    pub vector: [f64; 3],
    /// Squared distance after the shift: the value the radius test
    /// compared. It is the squared length of `vector` up to rounding.
    pub dist2: f64,
}

/// Receives one row entry from the `rows` or `point` operation. `user`
/// is the pointer given to that call. `row` points at storage of this
/// one invocation and is valid until the callback returns. Return 0 to
/// go on; any other value stops the walk, and the operation returns
/// `LC_STATUS_STOPPED`.
///
/// The callback must not unwind, and must not call `update` or `free` on
/// the grid it is visiting. An `update` from inside it returns
/// `LC_STATUS_BUSY` and changes nothing. It may read that grid or any
/// other, and build other grids; each such call sets or clears
/// `lc_last_error`, and the outer operation sets or clears it again when
/// it returns.
#[allow(non_camel_case_types)]
pub type lc_row_visit = Option<unsafe extern "C" fn(user: *mut c_void, row: *const lc_row) -> i32>;

/// What a row grid is built for: the one argument of the `build` and
/// `update` operations.
///
/// The host zeroes the struct, sets `size` to `sizeof(lc_row_build)` as
/// it compiled it, and fills the members. A member past the host's size
/// reads as zero. The grid copies what it needs from `xyz`, `cell`, and
/// `mask` before the operation returns and keeps no pointer of the host.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lc_row_build {
    /// Bytes of this struct as the host compiled it.
    pub size: u32,
    /// `LC_BOUNDARY_STRICT` or `LC_BOUNDARY_CLOSED`. This member alone
    /// decides whether a pair exactly at the radius is a row.
    pub boundary: u32,
    /// `n` packed `x y z` triples, aligned as `double`.
    pub xyz: *const f64,
    /// Number of points, at most `INT32_MAX`.
    pub n: u64,
    /// The lattice. Not read, and may be null, when every axis is open.
    pub cell: *const lc_cell,
    /// Null, or `n` flags, nonzero to keep the point. A masked point has
    /// an empty row and is in no row.
    pub mask: *const i32,
    /// Pair cutoff, in the length unit of `xyz` and `cell`.
    pub cutoff: f64,
    /// Added to the cutoff: the rows are tested against the radius
    /// `cutoff + skin`. It widens the search and changes nothing else.
    pub skin: f64,
    /// Edge of the bins. Zero or less leaves it to the library, which
    /// then uses the radius.
    pub bin_edge: f64,
    /// Nonzero for an axis that takes periodic images, for a, b, c.
    pub periodic: [i32; 3],
    /// Nonzero drops every row with `i == j`, the images of a point
    /// itself. The pair of a point with itself at zero shift is never a
    /// row.
    pub exclude_self_images: i32,
}

/// The argument of the `build_request` operation: the buffers that
/// travel beside a serialized `NeighborRequest`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct lc_row_request {
    /// Bytes of this struct as the host compiled it.
    pub size: u32,
    /// Zero.
    pub reserved: u32,
    /// `n` packed `x y z` triples.
    pub xyz: *const f64,
    /// Number of points, at most `INT32_MAX`.
    pub n: u64,
    /// Null, or `n` flags, nonzero to keep the point.
    pub mask: *const i32,
    /// One message in the standard stream framing, not packed, whose
    /// root is a `NeighborRequest`.
    pub request: *const u8,
    /// Bytes at `request`.
    pub request_len: u64,
}

/// What a grid was bound to, as the `info` operation reports it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct lc_row_info {
    /// Bytes of this struct: in, the host's; out, those written.
    pub size: u32,
    /// `LC_BOUNDARY_STRICT` or `LC_BOUNDARY_CLOSED`.
    pub boundary: u32,
    /// Number of points, masked ones included. Rows are numbered from
    /// zero up to this.
    pub points: u64,
    /// Number of bins held.
    pub bins: u64,
    /// The epoch of the bins: a value no other build or update in this
    /// process has. A cursor carries it.
    pub epoch: u64,
    /// The radius the rows are tested against, `cutoff + skin`.
    pub radius: f64,
    /// The periodic axes.
    pub periodic: [i32; 3],
    /// Whether rows with `i == j` are dropped.
    pub exclude_self_images: i32,
}

/// Where a buffered read of rows stands: the next entry is entry
/// `entry` of the row of point `point`. The `cursor` operation makes
/// one, and the `fill` operation moves it. The layout is frozen: 32
/// bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct lc_row_cursor {
    /// Point whose row is read next.
    pub point: u64,
    /// Entries of that row already read.
    pub entry: u64,
    /// The epoch of the grid the cursor was made for.
    pub epoch: u64,
    /// Nonzero for the half list.
    pub half: u32,
    /// Zero.
    pub reserved: u32,
}

const _: () = {
    assert!(std::mem::size_of::<lc_row>() == 56);
    assert!(std::mem::offset_of!(lc_row, vector) == 24);
    assert!(std::mem::offset_of!(lc_row, dist2) == 48);
    assert!(std::mem::size_of::<lc_row_cursor>() == 32);
    assert!(std::mem::size_of::<lc_cell>() == 96);
    assert!(std::mem::size_of::<lc_abi>() == 12);
    assert!(std::mem::size_of::<lc_pair>() == 32);
};

/// A resolved build: the points, the cell, and the query.
struct Bound<'a> {
    pts: &'a [[f64; 3]],
    /// The host's lattice, which the shifts are counted along.
    given: [[f64; 3]; 3],
    /// The cell built from it.
    cell: Cell,
    periodic: [bool; 3],
    radius: f64,
    closed: bool,
    exclude_self: bool,
    bin_edge: Option<f64>,
    mask: Option<Vec<bool>>,
}

impl Bound<'_> {
    fn query(&self) -> crate::PbcQuery<'_> {
        let mut query = crate::PbcQuery::new(self.periodic, self.radius)
            .cell_hint(self.bin_edge)
            .closed(self.closed)
            .exclude_self_images(self.exclude_self);
        query.mask = self.mask.as_deref();
        query
    }

    fn boundary(&self) -> u32 {
        if self.closed {
            LC_BOUNDARY_CLOSED
        } else {
            LC_BOUNDARY_STRICT
        }
    }
}

/// Checks the points both builds share and views them as triples.
unsafe fn row_points<'a>(xyz: *const f64, n: u64) -> Result<&'a [[f64; 3]], i32> {
    if n == 0 {
        return Err(row_fail(Error::Empty));
    }
    if n > i32::MAX as u64 || n > (isize::MAX as u64) / 24 {
        return Err(row_status(
            LC_STATUS_TOO_LARGE,
            "the point count is above INT32_MAX",
        ));
    }
    if xyz.is_null() {
        return Err(row_status(LC_STATUS_NULL, NULL_POINTER));
    }
    Ok(unsafe { std::slice::from_raw_parts(xyz.cast::<[f64; 3]>(), n as usize) })
}

unsafe fn row_mask(mask: *const i32, n: usize) -> Option<Vec<bool>> {
    if mask.is_null() {
        return None;
    }
    let raw = unsafe { std::slice::from_raw_parts(mask, n) };
    Some(raw.iter().map(|&v| v != 0).collect())
}

/// Refuses what [`row_caps`] says this build does not do.
fn row_supported(periodic: [bool; 3], closed: bool) -> Result<(), i32> {
    let caps = row_caps();
    if periodic != [true, true, true] && caps.open_axes == 0 {
        return Err(row_status(
            LC_STATUS_UNSUPPORTED,
            "this library does not bin a cell with an open axis",
        ));
    }
    if periodic == [true, true, true] && closed && caps.closed_periodic == 0 {
        return Err(row_status(
            LC_STATUS_UNSUPPORTED,
            "this library has no closed boundary on a periodic cell",
        ));
    }
    Ok(())
}

fn row_lattice(lattice: [[f64; 3]; 3], origin: [f64; 3], periodic: [bool; 3]) -> Result<Cell, i32> {
    if periodic == [false, false, false] {
        return Cell::ortho(1.0, 1.0, 1.0).map_err(|err| row_fail(err.into()));
    }
    crate::cell_for_pbc(lattice, origin, periodic).map_err(row_fail)
}

/// Reads and checks the argument of `build` and `update`.
unsafe fn resolve_build<'a>(args: *const lc_row_build) -> Result<Bound<'a>, i32> {
    let args = unsafe { read_sized(args, std::mem::size_of::<lc_row_build>()) }?;
    let pts = unsafe { row_points(args.xyz, args.n) }?;
    let closed = match args.boundary {
        LC_BOUNDARY_STRICT => false,
        LC_BOUNDARY_CLOSED => true,
        _ => {
            return Err(row_status(
                LC_STATUS_BAD_ARGUMENT,
                "boundary is neither LC_BOUNDARY_STRICT nor LC_BOUNDARY_CLOSED",
            ))
        }
    };
    let periodic = args.periodic.map(|flag| flag != 0);
    row_supported(periodic, closed)?;
    if !(args.cutoff.is_finite() && args.cutoff > 0.0) {
        return Err(row_fail(Error::BadCutoff));
    }
    if !(args.skin.is_finite() && args.skin >= 0.0) {
        return Err(row_status(
            LC_STATUS_BAD_CUTOFF,
            "skin must be finite and not negative",
        ));
    }
    let (given, origin) = if periodic == [false, false, false] {
        ([[0.0; 3]; 3], [0.0; 3])
    } else {
        if args.cell.is_null() {
            return Err(row_status(LC_STATUS_NULL, NULL_POINTER));
        }
        let raw = unsafe { *args.cell };
        (vectors(&raw), [raw.ox, raw.oy, raw.oz])
    };
    Ok(Bound {
        pts,
        given,
        cell: row_lattice(given, origin, periodic)?,
        periodic,
        radius: args.cutoff + args.skin,
        closed,
        exclude_self: args.exclude_self_images != 0,
        bin_edge: (args.bin_edge > 0.0).then_some(args.bin_edge),
        mask: unsafe { row_mask(args.mask, pts.len()) },
    })
}

/// Reads and checks the argument of `build_request`. The second value is
/// the shell the request declares, `true` for a half list.
#[cfg(feature = "request")]
unsafe fn resolve_request<'a>(args: *const lc_row_request) -> Result<(Bound<'a>, bool), i32> {
    let args = unsafe { read_sized(args, std::mem::size_of::<lc_row_request>()) }?;
    let pts = unsafe { row_points(args.xyz, args.n) }?;
    if args.request.is_null() {
        return Err(row_status(LC_STATUS_NULL, NULL_POINTER));
    }
    if args.request_len > isize::MAX as u64 {
        return Err(row_status(
            LC_STATUS_TOO_LARGE,
            "the request length does not fit size_t",
        ));
    }
    let bytes = unsafe { std::slice::from_raw_parts(args.request, args.request_len as usize) };
    let decoded = crate::request::decode(bytes, pts.len())
        .map_err(|msg| row_status(LC_STATUS_BAD_ARGUMENT, &msg))?;
    row_supported(decoded.periodic, decoded.closed)?;
    let h = decoded.lattice;
    let given = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
    let cell = row_lattice(given, decoded.origin, decoded.periodic)?;
    Ok((
        Bound {
            pts,
            given,
            cell,
            periodic: decoded.periodic,
            radius: decoded.cutoff,
            closed: decoded.closed,
            exclude_self: decoded.exclude_self,
            bin_edge: decoded.cell_hint,
            mask: unsafe { row_mask(args.mask, pts.len()) },
        },
        decoded.half,
    ))
}

/// Bins `bound` into a new handle and writes it to `*out`.
unsafe fn row_new(bound: &Bound<'_>, out: *mut *mut lc_row_grid) -> i32 {
    let query = bound.query();
    let build = || crate::RowGrid::build_for(bound.pts, bound.given, &bound.cell, &query);
    match with_late_threads(build) {
        Ok(grid) => {
            let handle = RowHandle {
                grid,
                spare: None,
                epoch: next_epoch(),
                boundary: bound.boundary(),
                exclude_self: bound.exclude_self,
                readers: AtomicUsize::new(0),
            };
            unsafe {
                *out = Box::into_raw(Box::new(handle)) as *mut lc_row_grid;
            }
            clear_error();
            LC_STATUS_OK
        }
        Err(err) => row_fail(err),
    }
}

/// `build` of [`lc_row_ops`].
unsafe extern "C" fn row_build(args: *const lc_row_build, out: *mut *mut lc_row_grid) -> i32 {
    if out.is_null() {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    }
    unsafe {
        *out = ptr::null_mut();
    }
    no_unwind(|| match unsafe { resolve_build(args) } {
        Ok(bound) => unsafe { row_new(&bound, out) },
        Err(code) => code,
    })
}

/// `build_request` of [`lc_row_ops`].
#[cfg(feature = "request")]
unsafe extern "C" fn row_build_request(
    args: *const lc_row_request,
    out_half: *mut i32,
    out: *mut *mut lc_row_grid,
) -> i32 {
    if out.is_null() {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    }
    unsafe {
        *out = ptr::null_mut();
    }
    no_unwind(|| match unsafe { resolve_request(args) } {
        Ok((bound, half)) => {
            let code = unsafe { row_new(&bound, out) };
            if code == LC_STATUS_OK && !out_half.is_null() {
                unsafe { *out_half = i32::from(half) };
            }
            code
        }
        Err(code) => code,
    })
}

/// `update` of [`lc_row_ops`].
unsafe extern "C" fn row_update(grid: *mut lc_row_grid, args: *const lc_row_build) -> i32 {
    if grid.is_null() {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    }
    no_unwind(|| {
        let bound = match unsafe { resolve_build(args) } {
            Ok(bound) => bound,
            Err(code) => return code,
        };
        if unsafe { &*(grid as *const RowHandle) }
            .readers
            .load(Ordering::Acquire)
            != 0
        {
            return row_status(
                LC_STATUS_BUSY,
                "the grid is being read: an update cannot run during a walk or a fill",
            );
        }
        // The new bins go into the spare grid, so a failure leaves the
        // grid the host is reading from as it was.
        let handle = unsafe { &mut *(grid as *mut RowHandle) };
        let query = bound.query();
        let mut next = handle.spare.take();
        let binned = with_late_threads(|| match next.as_mut() {
            Some(spare) => spare.update_for(bound.pts, bound.given, &bound.cell, &query),
            None => crate::RowGrid::build_for(bound.pts, bound.given, &bound.cell, &query).map(
                |built| {
                    next = Some(built);
                },
            ),
        });
        match binned {
            Ok(()) => {
                let Some(fresh) = next.take() else {
                    unreachable!("a successful bin leaves a grid");
                };
                handle.spare = Some(std::mem::replace(&mut handle.grid, fresh));
                handle.epoch = next_epoch();
                handle.boundary = bound.boundary();
                handle.exclude_self = bound.exclude_self;
                clear_error();
                LC_STATUS_OK
            }
            Err(err) => {
                handle.spare = next;
                row_fail(err)
            }
        }
    })
}

/// `free` of [`lc_row_ops`].
unsafe extern "C" fn row_free(grid: *mut lc_row_grid) {
    if grid.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| unsafe {
        drop(Box::from_raw(grid as *mut RowHandle));
    });
}

unsafe fn row_ref<'a>(grid: *const lc_row_grid) -> Result<&'a RowHandle, i32> {
    if grid.is_null() {
        return Err(row_status(LC_STATUS_NULL, NULL_POINTER));
    }
    Ok(unsafe { &*(grid as *const RowHandle) })
}

/// `info` of [`lc_row_ops`].
unsafe extern "C" fn row_info(grid: *const lc_row_grid, out: *mut lc_row_info) -> i32 {
    let handle = match unsafe { row_ref(grid) } {
        Ok(handle) => handle,
        Err(code) => return code,
    };
    no_unwind(|| {
        let info = lc_row_info {
            size: 0,
            boundary: handle.boundary,
            points: handle.grid.points() as u64,
            bins: handle.grid.bins() as u64,
            epoch: handle.epoch,
            radius: handle.grid.cutoff(),
            periodic: handle.grid.periodic().map(i32::from),
            exclude_self_images: i32::from(handle.exclude_self),
        };
        unsafe { write_sized(out, &info) }
    })
}

/// `bound` of [`lc_row_ops`].
unsafe extern "C" fn row_bound(grid: *const lc_row_grid, out: *mut u64) -> i32 {
    let handle = match unsafe { row_ref(grid) } {
        Ok(handle) => handle,
        Err(code) => return code,
    };
    if out.is_null() {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    }
    no_unwind(|| match handle.grid.candidate_bound() {
        Ok(bound) => {
            unsafe { *out = bound };
            clear_error();
            LC_STATUS_OK
        }
        Err(err) => row_fail(err),
    })
}

fn row_entry(row: &crate::Row) -> lc_row {
    lc_row {
        i: row.i as i32,
        j: row.j as i32,
        shift: row.shift,
        reserved: 0,
        vector: row.vector,
        dist2: row.dist2,
    }
}

/// Checks a range of points against the grid.
fn row_range(handle: &RowHandle, begin: u64, end: u64) -> Result<std::ops::Range<usize>, i32> {
    let points = handle.grid.points() as u64;
    if begin > end {
        return Err(row_status(LC_STATUS_RANGE, "the range begins past its end"));
    }
    if end > points {
        return Err(row_fail(Error::IndexOutOfRange));
    }
    Ok(begin as usize..end as usize)
}

/// `rows` of [`lc_row_ops`].
unsafe extern "C" fn row_rows(
    grid: *const lc_row_grid,
    begin: u64,
    end: u64,
    half: i32,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    unsafe { row_walk::<false>(grid, begin, end, half, visit, user) }
}

/// `rows_by_index` of [`lc_row_ops`].
unsafe extern "C" fn row_rows_by_index(
    grid: *const lc_row_grid,
    begin: u64,
    end: u64,
    half: i32,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    unsafe { row_walk::<true>(grid, begin, end, half, visit, user) }
}

/// The rows of a range, in bin order or `BY_INDEX`.
unsafe fn row_walk<const BY_INDEX: bool>(
    grid: *const lc_row_grid,
    begin: u64,
    end: u64,
    half: i32,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    let handle = match unsafe { row_ref(grid) } {
        Ok(handle) => handle,
        Err(code) => return code,
    };
    let Some(visit) = visit else {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    };
    no_unwind(|| {
        let range = match row_range(handle, begin, end) {
            Ok(range) => range,
            Err(code) => return code,
        };
        let _reading = Reading::new(handle);
        let visit = |row: &crate::Row| {
            let entry = row_entry(row);
            match unsafe { visit(user, &entry) } {
                0 => std::ops::ControlFlow::Continue(()),
                _ => std::ops::ControlFlow::Break(()),
            }
        };
        let walked = if BY_INDEX {
            handle.grid.try_for_rows_by_index(range, half != 0, visit)
        } else {
            handle.grid.try_for_rows(range, half != 0, visit)
        };
        match walked {
            Ok(std::ops::ControlFlow::Continue(())) => {
                clear_error();
                LC_STATUS_OK
            }
            Ok(std::ops::ControlFlow::Break(())) => {
                clear_error();
                LC_STATUS_STOPPED
            }
            Err(err) => row_fail(err),
        }
    })
}

/// `point` of [`lc_row_ops`].
unsafe extern "C" fn row_point(
    grid: *const lc_row_grid,
    i: u64,
    half: i32,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    if i == u64::MAX {
        return row_fail(Error::IndexOutOfRange);
    }
    let handle = match unsafe { row_ref(grid) } {
        Ok(handle) => handle,
        Err(code) => return code,
    };
    if i >= handle.grid.points() as u64 {
        return row_fail(Error::IndexOutOfRange);
    }
    unsafe { row_rows(grid, i, i + 1, half, visit, user) }
}

/// Visit point `i` as [`lc_row_ops`].`point` does, at a finite positive
/// radius up to the grid's cutoff. This reuses the grid, including its
/// boundary convention and lattice shifts. An invalid radius returns
/// `LC_STATUS_BAD_CUTOFF`.
///
/// # Safety
/// `grid` is null or a live row grid. The callback and its `user`
/// pointer are valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn lc_row_point_within(
    grid: *const lc_row_grid,
    i: u64,
    radius: f64,
    half: i32,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    unsafe { row_point_radius(grid, i, (None, radius), half, None, visit, user) }
}

/// [`lc_row_point_within`] that skips bins unable to cut the box
/// `[lower, upper]`.
///
/// The box is in the `site - image` frame. A null `lower` or `upper`,
/// or a NaN in either, walks every bin. The three doubles are copied
/// for this call and are not kept on the thread. A grid that is not
/// fully periodic ignores the box.
///
/// # Safety
/// `grid` is null or a live row grid. A non-null bound is readable for
/// three doubles. The callback and its `user` pointer are valid for the
/// duration of the call.
#[no_mangle]
pub unsafe extern "C" fn lc_row_point_within_clip(
    grid: *const lc_row_grid,
    i: u64,
    radius: f64,
    half: i32,
    lower: *const f64,
    upper: *const f64,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    let clip = unsafe { clip_of(lower, upper) };
    unsafe { row_point_radius(grid, i, (None, radius), half, clip, visit, user) }
}

/// As [`lc_row_point_within`], restricted to hits whose squared distance
/// exceeds `inner_squared`. A negative, nonfinite, or out-of-range
/// inner bound returns `LC_STATUS_BAD_CUTOFF`.
///
/// # Safety
/// `grid` is null or a live row grid. The callback and its `user`
/// pointer are valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn lc_row_point_shell(
    grid: *const lc_row_grid,
    i: u64,
    inner_squared: f64,
    radius: f64,
    half: i32,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    unsafe {
        row_point_radius(
            grid,
            i,
            (Some(inner_squared), radius),
            half,
            None,
            visit,
            user,
        )
    }
}

/// [`lc_row_point_shell`] that skips bins unable to cut `[lower, upper]`.
///
/// The bounds follow [`lc_row_point_within_clip`]: copied for this call,
/// dropped when it returns, and ignored on a grid that is not fully
/// periodic. A null or NaN bound walks every bin.
///
/// # Safety
/// `grid` is null or a live row grid. A non-null bound is readable for
/// three doubles. The callback and its `user` pointer are valid for the
/// duration of the call.
#[no_mangle]
pub unsafe extern "C" fn lc_row_point_shell_clip(
    grid: *const lc_row_grid,
    i: u64,
    inner_squared: f64,
    radius: f64,
    half: i32,
    lower: *const f64,
    upper: *const f64,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    let clip = unsafe { clip_of(lower, upper) };
    unsafe {
        row_point_radius(
            grid,
            i,
            (Some(inner_squared), radius),
            half,
            clip,
            visit,
            user,
        )
    }
}

/// [`lc_row_ops`].`point` that skips bins unable to cut `[lower, upper]`.
///
/// The bounds follow [`lc_row_point_within_clip`]. A null or NaN bound
/// is the unclipped point walk.
///
/// # Safety
/// `grid` is null or a live row grid. A non-null bound is readable for
/// three doubles. The callback and its `user` pointer are valid for the
/// duration of the call.
#[no_mangle]
pub unsafe extern "C" fn lc_row_point_clip(
    grid: *const lc_row_grid,
    i: u64,
    half: i32,
    lower: *const f64,
    upper: *const f64,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    if i == u64::MAX {
        return row_fail(Error::IndexOutOfRange);
    }
    let handle = match unsafe { row_ref(grid) } {
        Ok(handle) => handle,
        Err(code) => return code,
    };
    if i >= handle.grid.points() as u64 {
        return row_fail(Error::IndexOutOfRange);
    }
    let clip = unsafe { clip_of(lower, upper) };
    let Some(visit) = visit else {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    };
    no_unwind(|| {
        let _reading = Reading::new(handle);
        let call = |row: &crate::Row| {
            if unsafe { visit(user, &row_entry(row)) } == 0 {
                std::ops::ControlFlow::Continue(())
            } else {
                std::ops::ControlFlow::Break(())
            }
        };
        let walked = if let Some(bounds) = clip {
            handle
                .grid
                .try_for_point_clip(i as usize, half != 0, bounds, call)
        } else {
            handle.grid.try_for_point(i as usize, half != 0, call)
        };
        match walked {
            Ok(stop) => {
                clear_error();
                if stop.is_break() {
                    LC_STATUS_STOPPED
                } else {
                    LC_STATUS_OK
                }
            }
            Err(err) => row_fail(err),
        }
    })
}

/// # Safety
/// A non-null pointer is readable for three doubles.
unsafe fn clip_of(lower: *const f64, upper: *const f64) -> Option<crate::RowClip> {
    if lower.is_null() || upper.is_null() {
        return None;
    }
    let lower = unsafe { std::slice::from_raw_parts(lower, 3) };
    let upper = unsafe { std::slice::from_raw_parts(upper, 3) };
    Some(crate::RowClip {
        lower: [lower[0], lower[1], lower[2]],
        upper: [upper[0], upper[1], upper[2]],
    })
}

unsafe fn row_point_radius(
    grid: *const lc_row_grid,
    i: u64,
    (inner_squared, radius): (Option<f64>, f64),
    half: i32,
    clip: Option<crate::RowClip>,
    visit: lc_row_visit,
    user: *mut c_void,
) -> i32 {
    let handle = match unsafe { row_ref(grid) } {
        Ok(handle) => handle,
        Err(code) => return code,
    };
    if i >= handle.grid.points() as u64 {
        return row_fail(Error::IndexOutOfRange);
    }
    let Some(visit) = visit else {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    };
    no_unwind(|| {
        let _reading = Reading::new(handle);
        let call = |row: &crate::Row| {
            if unsafe { visit(user, &row_entry(row)) } == 0 {
                std::ops::ControlFlow::Continue(())
            } else {
                std::ops::ControlFlow::Break(())
            }
        };
        let walked = match (inner_squared, clip) {
            (Some(inner), Some(bounds)) => handle.grid.try_for_point_shell_clip(
                i as usize,
                inner,
                radius,
                half != 0,
                bounds,
                call,
            ),
            (Some(inner), None) => {
                handle
                    .grid
                    .try_for_point_shell(i as usize, inner, radius, half != 0, call)
            }
            (None, Some(bounds)) => {
                handle
                    .grid
                    .try_for_point_within_clip(i as usize, radius, half != 0, bounds, call)
            }
            (None, None) => handle
                .grid
                .try_for_point_within(i as usize, radius, half != 0, call),
        };
        match walked {
            Ok(stop) => {
                clear_error();
                if stop.is_break() {
                    LC_STATUS_STOPPED
                } else {
                    LC_STATUS_OK
                }
            }
            Err(err) => row_fail(err),
        }
    })
}

/// `cursor` of [`lc_row_ops`].
unsafe extern "C" fn row_cursor(
    grid: *const lc_row_grid,
    begin: u64,
    half: i32,
    out: *mut lc_row_cursor,
) -> i32 {
    let handle = match unsafe { row_ref(grid) } {
        Ok(handle) => handle,
        Err(code) => return code,
    };
    if out.is_null() {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    }
    if begin > handle.grid.points() as u64 {
        return row_fail(Error::IndexOutOfRange);
    }
    unsafe {
        *out = lc_row_cursor {
            point: begin,
            entry: 0,
            epoch: handle.epoch,
            half: u32::from(half != 0),
            reserved: 0,
        };
    }
    clear_error();
    LC_STATUS_OK
}

/// `fill` of [`lc_row_ops`].
unsafe extern "C" fn row_fill(
    grid: *const lc_row_grid,
    cursor: *mut lc_row_cursor,
    end: u64,
    out: *mut lc_row,
    cap: u64,
    count: *mut u64,
) -> i32 {
    let handle = match unsafe { row_ref(grid) } {
        Ok(handle) => handle,
        Err(code) => return code,
    };
    if cursor.is_null() || count.is_null() || (cap > 0 && out.is_null()) {
        return row_status(LC_STATUS_NULL, NULL_POINTER);
    }
    no_unwind(|| {
        unsafe { *count = 0 };
        let start = unsafe { *cursor };
        if start.epoch != handle.epoch {
            return row_status(
                LC_STATUS_STALE,
                "the cursor was made before the grid was last built or updated",
            );
        }
        let range = match row_range(handle, start.point, end) {
            Ok(range) => range,
            Err(code) => return code,
        };
        let end = range.end;
        let half = start.half != 0;
        let cap = usize::try_from(cap).unwrap_or(usize::MAX);
        let _reading = Reading::new(handle);
        let mut at = crate::RowCursor {
            point: range.start,
            entry: usize::try_from(start.entry).unwrap_or(usize::MAX),
        };
        // The rows are read in blocks on the stack and copied out, so
        // the caller's buffer needs no initial value.
        let mut block = [crate::Row {
            i: 0,
            j: 0,
            shift: [0; 3],
            vector: [0.0; 3],
            dist2: 0.0,
        }; 64];
        let mut written = 0usize;
        while written < cap && at.point < end {
            let want = block.len().min(cap - written);
            let got = match handle
                .grid
                .fill_rows(&mut at, end, half, &mut block[..want])
            {
                Ok(got) => got,
                Err(err) => return row_fail(err),
            };
            for (k, row) in block[..got].iter().enumerate() {
                unsafe { out.add(written + k).write(row_entry(row)) };
            }
            written += got;
            unsafe {
                *cursor = lc_row_cursor {
                    point: at.point as u64,
                    entry: at.entry as u64,
                    ..start
                };
                *count = written as u64;
            }
        }
        clear_error();
        LC_STATUS_OK
    })
}

/// The row-grid operations of this library, as function pointers.
///
/// A host resolves three symbols by name, [`lc_abi_stamp`],
/// [`lc_abi_compatible`], and [`lc_row_ops_get`], and takes every
/// row-grid operation from this table. The library exports no other
/// row-grid symbol.
///
/// The host zeroes the struct and sets `size` to `sizeof(lc_row_ops)` as
/// it compiled it. The library zeroes that many bytes, writes the
/// members that fit, and sets `size` to the bytes they take. A null
/// member is an operation this library does not have: one the host's
/// header knows and an older library lacks, or `build_request` in a
/// library built without request support. A member is appended and never
/// changes its signature.
///
/// # Status
///
/// Every operation but `free` and `last_error` returns an `int32_t`:
/// `LC_STATUS_OK`; `LC_STATUS_STOPPED`, from `rows`, `rows_by_index`,
/// and `point` only, when the visitor stopped the walk; a larger
/// positive `LC_STATUS_*` for a geometry the call cannot serve or a buffer that does not fit,
/// which leaves every grid as it was; or a negative `LC_STATUS_*` for a
/// call that breaks this contract. A host decides on the code.
/// `last_error` is a sentence for a person, and its wording is not part
/// of the ABI.
///
/// # The message
///
/// An operation that returns `LC_STATUS_OK` or `LC_STATUS_STOPPED`
/// clears the message of the calling thread, and any other return sets
/// it. `free` and `last_error` leave it alone. The pointer `last_error`
/// returns is valid until the next `lc_*` call on the same thread.
///
/// # Ownership
///
/// The host owns every buffer it passes, and may release or change it
/// as soon as the operation returns: a grid copies what it needs from
/// the positions, the cell, the periodic flags, and the mask before
/// `build`, `build_request`, or `update` returns. The library owns the
/// grid; `free` is the only way to release it.
///
/// # Threads
///
/// `rows`, `rows_by_index`, `point`, `fill`, `cursor`, `info`, and
/// `bound` read a grid and change no row of it. Any number of threads may run them on one
/// grid at once, on disjoint or overlapping ranges, each `fill` with its
/// own cursor. `update` and `free` need the grid to themselves: no other
/// thread may be in any operation on it. Operations on different grids
/// never share state, `build` included; binning may run on the pool
/// `lc_set_threads` sets, which is one per process. The message is one
/// per thread.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct lc_row_ops {
    /// Bytes of this struct: in, the host's; out, those written.
    pub size: u32,
    /// Zero.
    pub reserved: u32,
    /// Bin the points of `*args` and write the handle to `*out`.
    ///
    /// On any failure `*out` is null. `LC_STATUS_TOO_MANY_CELLS` and
    /// `LC_STATUS_OVERFLOW` are a valid geometry this library cannot
    /// bin. The other codes: `LC_STATUS_EMPTY` for `n == 0`,
    /// `LC_STATUS_BAD_CUTOFF`, `LC_STATUS_BAD_CELL`,
    /// `LC_STATUS_NON_FINITE`, `LC_STATUS_UNDECIDED`, `LC_STATUS_TOO_MANY_IMAGES`,
    /// `LC_STATUS_OUT_OF_MEMORY`, `LC_STATUS_NO_THREADS`, `LC_STATUS_NULL`,
    /// `LC_STATUS_BAD_SIZE`, `LC_STATUS_TOO_LARGE`,
    /// `LC_STATUS_BAD_ARGUMENT`, and `LC_STATUS_UNSUPPORTED` for a
    /// boundary or an open axis [`lc_caps`] reports as 0.
    pub build:
        Option<unsafe extern "C" fn(args: *const lc_row_build, out: *mut *mut lc_row_grid) -> i32>,
    /// `build` from a serialized `NeighborRequest` of the shared
    /// potential schema, or null without request support.
    ///
    /// The request is read as its schema defines it. `cut` is the
    /// boundary: `neighborCutStrict` keeps `dist2 < cutoff²` and takes
    /// no skin; `neighborCutLoose` keeps `dist2 < (cutoff + skin)²`, or
    /// `dist2 <= cutoff²` when the skin is zero, which is
    /// `LC_BOUNDARY_CLOSED`. `periodic` is empty for a fully periodic
    /// cell or three flags. `systems` holds exactly one system, with
    /// `count == n` and `box` the nine lattice entries, rows a, b, c;
    /// the box may be empty when every axis is open. `binEdge`,
    /// `origin`, and `excludeSelfImages` are `bin_edge`, the cell
    /// origin, and `exclude_self_images` of [`lc_row_build`]. `format`
    /// must be pairs and `mode` must not be 0. `shifts`, `vectors`,
    /// `distances`, `cursor`, and `limit` describe a stored reply and
    /// are not read. A field past [`lc_caps`]`.request_fields` is
    /// ignored.
    ///
    /// `*out_half`, when `out_half` is not null, receives 1 for a half
    /// shell and 0 for a full one, for the host to pass to each read;
    /// the grid serves both. A request that does not decode, or that
    /// this entry does not serve, is `LC_STATUS_BAD_ARGUMENT`. The
    /// other codes are those of `build`.
    pub build_request: Option<
        unsafe extern "C" fn(
            args: *const lc_row_request,
            out_half: *mut i32,
            out: *mut *mut lc_row_grid,
        ) -> i32,
    >,
    /// Bin the points of `*args` into an existing grid and give it a
    /// new epoch, which makes every cursor of the grid stale.
    ///
    /// On any nonzero return the grid is unchanged: it holds the bins
    /// and the epoch it held before. The first update of a grid
    /// allocates a second set of bins; a later one reuses the buffers
    /// of the set before last and allocates only when the points or the
    /// bins grow. `LC_STATUS_BUSY` when a walk or a fill of this grid
    /// is running. The other codes are those of `build`.
    pub update:
        Option<unsafe extern "C" fn(grid: *mut lc_row_grid, args: *const lc_row_build) -> i32>,
    /// Release a grid. Null is accepted. It returns nothing because it
    /// cannot fail: a pointer that is not null must be a live handle of
    /// this library, which the library cannot check.
    pub free: Option<unsafe extern "C" fn(grid: *mut lc_row_grid)>,
    /// Write what the grid was bound to: the point and bin counts, the
    /// epoch, the radius, the boundary, and the periodic axes.
    /// `LC_STATUS_NULL` for a null grid or `out`.
    pub info: Option<unsafe extern "C" fn(grid: *const lc_row_grid, out: *mut lc_row_info) -> i32>,
    /// Write an upper bound on the entries of every full row together,
    /// from the bin occupancy alone: for each point, the points in the
    /// bins its row reads, less itself. No distance is computed. The
    /// half list holds at most `bound / 2 + bound % 2` entries. The sum
    /// saturates at `UINT64_MAX`.
    pub bound: Option<unsafe extern "C" fn(grid: *const lc_row_grid, out: *mut u64) -> i32>,
    /// Visit the rows of points `begin .. end`, in ascending point
    /// order, without storing them.
    ///
    /// `visit(user, row)` runs on the calling thread once for every
    /// image of `row->j` within the radius of `row->i`. `half` nonzero
    /// keeps the entries the half list has under `i`: `j > i`, and the
    /// images of `i` itself whose first nonzero shift is negative.
    /// Entries of one row come in bin order, not sorted by `j` as in
    /// `rows_by_index`; that order depends on the grid alone and not on how the points are
    /// split into ranges. `visit` and `user` are not kept after the
    /// call.
    ///
    /// `begin == end` visits nothing and is `LC_STATUS_OK`.
    /// `LC_STATUS_RANGE` before any visit when `begin > end` or `end`
    /// is past the points. `LC_STATUS_STOPPED` when `visit` returned
    /// nonzero.
    pub rows: Option<
        unsafe extern "C" fn(
            grid: *const lc_row_grid,
            begin: u64,
            end: u64,
            half: i32,
            visit: lc_row_visit,
            user: *mut c_void,
        ) -> i32,
    >,
    /// `rows` on `i .. i + 1`. `LC_STATUS_RANGE` when `i` is not a
    /// point.
    pub point: Option<
        unsafe extern "C" fn(
            grid: *const lc_row_grid,
            i: u64,
            half: i32,
            visit: lc_row_visit,
            user: *mut c_void,
        ) -> i32,
    >,
    /// Write a cursor at the first entry of the row of point `begin`,
    /// for the half list when `half` is nonzero, with the epoch of the
    /// grid. `LC_STATUS_RANGE` when `begin` is past the points.
    pub cursor: Option<
        unsafe extern "C" fn(
            grid: *const lc_row_grid,
            begin: u64,
            half: i32,
            out: *mut lc_row_cursor,
        ) -> i32,
    >,
    /// Copy row entries into `out`, from `*cursor` up to the row of
    /// point `end`, and move `*cursor` past them.
    ///
    /// The entries are those `rows` visits over `cursor->point .. end`
    /// for the cursor's list, less the first `cursor->entry` of the
    /// first row, in the same order. `*count` receives how many were
    /// written, at most `cap`. A point with no entry is passed over, so
    /// a call with `cap > 0` either writes an entry or leaves
    /// `cursor->point == end`, which ends the read.
    ///
    /// `cap == 0` is a probe: `out` may be null, nothing is written,
    /// `*count` is 0, the cursor does not move, and the cursor and the
    /// range are still checked. `LC_STATUS_STALE` when the cursor's
    /// epoch is not the grid's; `LC_STATUS_RANGE` when `end` is past
    /// the points or `cursor->point` is past `end`. On a nonzero return
    /// the cursor is where the last written entry left it.
    pub fill: Option<
        unsafe extern "C" fn(
            grid: *const lc_row_grid,
            cursor: *mut lc_row_cursor,
            end: u64,
            out: *mut lc_row,
            cap: u64,
            count: *mut u64,
        ) -> i32,
    >,
    /// [`lc_last_error`].
    pub last_error: Option<extern "C" fn() -> *const c_char>,
    /// Write the capabilities of this library; see [`lc_caps`].
    pub capabilities: Option<unsafe extern "C" fn(out: *mut lc_caps) -> i32>,
    /// `rows` with each row in ascending order of `j`, and the images of
    /// one `j` in ascending order of `shift`, compared axis by axis.
    ///
    /// The entries are the same, with the same bits, and so are the
    /// arguments and the codes. The order depends on the pairs alone and
    /// not on the bins. One row is held at a time while it is put in
    /// order, and `LC_STATUS_OUT_OF_MEMORY` also covers that row. Null
    /// before minor version 3.
    pub rows_by_index: Option<
        unsafe extern "C" fn(
            grid: *const lc_row_grid,
            begin: u64,
            end: u64,
            half: i32,
            visit: lc_row_visit,
            user: *mut c_void,
        ) -> i32,
    >,
}

/// Write the row-grid operations of this library to `*out`; see
/// [`lc_row_ops`]. Returns `LC_STATUS_OK`, `LC_STATUS_NULL` for a null
/// `out`, or `LC_STATUS_BAD_SIZE` when `out->size` is smaller than the
/// `size` member.
///
/// # Safety
///
/// `out` is null or writable for `out->size` bytes, which the host set.
#[no_mangle]
pub unsafe extern "C" fn lc_row_ops_get(out: *mut lc_row_ops) -> i32 {
    #[cfg(feature = "request")]
    let build_request: Option<
        unsafe extern "C" fn(*const lc_row_request, *mut i32, *mut *mut lc_row_grid) -> i32,
    > = Some(row_build_request);
    #[cfg(not(feature = "request"))]
    let build_request = None;
    let ops = lc_row_ops {
        size: 0,
        reserved: 0,
        build: Some(row_build),
        build_request,
        update: Some(row_update),
        free: Some(row_free),
        info: Some(row_info),
        bound: Some(row_bound),
        rows: Some(row_rows),
        point: Some(row_point),
        cursor: Some(row_cursor),
        fill: Some(row_fill),
        last_error: Some(lc_last_error),
        capabilities: Some(row_capabilities),
        rows_by_index: Some(row_rows_by_index),
    };
    unsafe { write_sized(out, &ops) }
}

/// How many partner stencils have been built in this process.
///
/// A reused stencil does not increment the count. The periodic list and
/// the open-cell list share the counter.
#[no_mangle]
pub extern "C" fn lc_stencil_builds() -> u64 {
    crate::stencil_builds()
}

/// Cartesian half pair list of an open cluster.
///
/// Every axis is open. Each row has `i < j`, shift `(0, 0, 0)`, and
/// `dist2` strictly below `cutoff` squared. Null `out` queries
/// `*out_count`. A short buffer sets `*out_count` and returns nonzero
/// without writing. The bins are the occupied Cartesian cells. Their
/// partner stencil depends on the cutoff and `cell_hint` alone, so it is
/// reused by frames that occupy other bins.
///
/// # Safety
///
/// `xyz` is readable for `n * 3` doubles. `out_count` is writable.
/// On a fill, `out` is writable for `cap` rows.
#[no_mangle]
pub unsafe extern "C" fn lc_pairs_open(
    xyz: *const f64,
    n: usize,
    cutoff: f64,
    cell_hint: f64,
    out: *mut lc_pair,
    cap: usize,
    out_count: *mut usize,
) -> c_int {
    let periodic = [0, 0, 0];
    unsafe {
        lc_pairs_within_pbc(
            xyz,
            n,
            std::ptr::null(),
            periodic.as_ptr(),
            cutoff,
            std::ptr::null(),
            cell_hint,
            1,
            0,
            0,
            out,
            cap,
            out_count,
        )
    }
}

/// [`lc_pairs_within_rows`] with a periodicity mask.
///
/// `pbc` is three ints. Nonzero means that axis is periodic. A null
/// `pbc` is fully periodic. An open axis is replaced by a unit normal
/// of the periodic rows, however long the stored row is, and is binned
/// on the occupied Cartesian cells of that lattice. A fully periodic
/// cell whose face width is zero or non-finite returns nonzero;
/// `lc_last_error` is
/// "periodic cell is degenerate: a face width is zero or non-finite".
/// A positive finite width that needs more than 2^24 images, or a
/// partner stencil of more than 2^31 slots, returns nonzero with
/// "periodic image count exceeds 2^24". Rows that do not fit in memory
/// return "a buffer of the search does not fit in memory". A mesh past
/// the bin cap returns "linked-cell mesh is too fine". `closed`
/// nonzero keeps `dist2 <= cutoff²`, on a periodic cell too.
/// `exclude_self_images` nonzero drops `i == j`.
///
/// Null `out` is a count query. Otherwise `out` holds `cap` rows.
/// A query or a short buffer keeps its rows on the calling thread for
/// the next call with the same inputs bit for bit. A query that finds
/// very many rows only counts them, as in [`lc_pairs_within`], and the
/// next call searches again.
///
/// # Safety
///
/// `xyz` is readable for `n * 3` doubles. `simbox`, if any axis is
/// periodic, points at one `lc_cell`. `pbc`, if non-null, is three
/// ints. `mask`, if non-null, is readable for `n` ints (caller
/// precondition: C passes no mask length, and passing a shorter buffer
/// is undefined behaviour). `out_count` is writable. On a fill, `out`
/// is writable for `cap` rows.
#[no_mangle]
pub unsafe extern "C" fn lc_pairs_within_pbc(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    pbc: *const c_int,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    half: c_int,
    closed: c_int,
    exclude_self_images: c_int,
    out: *mut lc_pair,
    cap: usize,
    out_count: *mut usize,
) -> c_int {
    if out_count.is_null() {
        return fail_msg("null pointer");
    }
    let periodic = if pbc.is_null() {
        [true, true, true]
    } else {
        let flags = unsafe { [*pbc, *pbc.add(1), *pbc.add(2)] };
        [flags[0] != 0, flags[1] != 0, flags[2] != 0]
    };
    if n == 0 {
        unsafe { *out_count = 0 };
        clear_error();
        return 0;
    }
    if xyz.is_null() || (periodic != [false, false, false] && simbox.is_null()) {
        return fail_msg("null pointer");
    }
    if n > c_int::MAX as usize || n > (isize::MAX as usize) / 3 {
        return fail(Error::Overflow);
    }
    let hint = if cell_hint > 0.0 {
        Some(cell_hint)
    } else {
        None
    };
    let pts = unsafe { std::slice::from_raw_parts(xyz.cast::<[f64; 3]>(), n) };
    let mask_raw: Option<&[c_int]> = if mask.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(mask, n) })
    };
    let key = || OpenKey {
        xyz: xyz_bits(pts),
        periodic,
        cutoff: cutoff.to_bits(),
        mask: mask_raw.map(|m| m.iter().map(|&v| v != 0).collect()),
        cell_hint: hint.map(f64::to_bits),
        half: half != 0,
        closed: closed != 0,
        exclude_self: exclude_self_images != 0,
        box_bits: if periodic == [false, false, false] || simbox.is_null() {
            [0; 12]
        } else {
            box_bits(unsafe { &*simbox })
        },
    };
    let list = if let Some(parked) = take_open(key) {
        // Safety: a non-null `out` is writable for `cap` rows.
        if let Err(err) = unsafe { parked.fill(out, cap) } {
            return fail(err);
        }
        parked
    } else {
        let mask_vec: Option<Vec<bool>> = mask_raw.map(|m| m.iter().map(|&v| v != 0).collect());
        let mut query = crate::PbcQuery::new(periodic, cutoff)
            .cell_hint(hint)
            .half(half != 0)
            .closed(closed != 0)
            .exclude_self_images(exclude_self_images != 0);
        query.mask = mask_vec.as_deref();
        // Safety: a non-null `out` is writable for `cap` rows.
        match unsafe { open_rows(pts, simbox, &query, out, cap) } {
            Ok(list) => list,
            Err(code) => return code,
        }
    };
    let rows = list.len();
    unsafe { *out_count = rows };
    if out.is_null() {
        if list.whole() {
            park_open(key(), list);
        }
        clear_error();
        return 0;
    }
    if cap < rows {
        park_open(key(), list);
        return fail_msg("pair buffer is shorter than the pair count");
    }
    clear_error();
    0
}

/// The list of one search, as the search left it.
enum OpenList {
    /// This many rows, all in the caller's buffer.
    Written(usize),
    /// This many rows, too many for a query to keep.
    Counted(usize),
    /// The rows of a cell with an open axis.
    Rows(Vec<lc_pair>),
    /// The hits of a fully periodic cell. No row is written before the
    /// caller has a buffer for it.
    Hits(crate::pairs::Found),
}

impl OpenList {
    fn len(&self) -> usize {
        match self {
            Self::Written(rows) | Self::Counted(rows) => *rows,
            Self::Rows(rows) => rows.len(),
            Self::Hits(found) => found.rows(),
        }
    }

    /// Whether a later call can take its rows from here.
    fn whole(&self) -> bool {
        match self {
            Self::Written(_) | Self::Counted(_) => false,
            Self::Rows(_) => true,
            Self::Hits(found) => found.whole(),
        }
    }

    /// Every row in `out`, when it is not null and `cap` rows hold them.
    ///
    /// # Safety
    /// A non-null `out` is writable for `cap` rows.
    unsafe fn fill(&self, out: *mut lc_pair, cap: usize) -> Result<(), Error> {
        if out.is_null() || cap < self.len() {
            return Ok(());
        }
        match self {
            Self::Written(_) | Self::Counted(_) => {}
            Self::Rows(rows) => unsafe {
                std::ptr::copy_nonoverlapping(rows.as_ptr(), out, rows.len());
            },
            Self::Hits(found) => {
                let out = RowOut(out);
                with_late_threads(move || {
                    crate::pairs::in_pool(found.writing(), move || unsafe { out.write(found) })
                })?;
            }
        }
        Ok(())
    }
}

#[derive(PartialEq)]
struct OpenKey {
    xyz: Vec<u64>,
    periodic: [bool; 3],
    cutoff: u64,
    mask: Option<Vec<bool>>,
    cell_hint: Option<u64>,
    half: bool,
    closed: bool,
    exclude_self: bool,
    box_bits: [u64; 12],
}

struct ParkedOpen {
    key: OpenKey,
    list: OpenList,
}

thread_local! {
    static PARKED_OPEN: RefCell<Option<ParkedOpen>> = const { RefCell::new(None) };
}

fn xyz_bits(xyz: &[[f64; 3]]) -> Vec<u64> {
    let mut bits = Vec::with_capacity(xyz.len() * 3);
    for point in xyz {
        bits.push(point[0].to_bits());
        bits.push(point[1].to_bits());
        bits.push(point[2].to_bits());
    }
    bits
}

/// The rows of a query or a short fill with the same inputs. `key` is not
/// formed when this thread holds none.
fn take_open(key: impl FnOnce() -> OpenKey) -> Option<OpenList> {
    let parked = PARKED_OPEN
        .try_with(|slot| slot.borrow_mut().take())
        .ok()
        .flatten()?;
    (parked.key == key()).then_some(parked.list)
}

fn park_open(key: OpenKey, list: OpenList) {
    let _ = PARKED_OPEN.try_with(|slot| {
        *slot.borrow_mut() = Some(ParkedOpen { key, list });
    });
}

/// The rows of `query`, straight into `out` when it holds them.
///
/// # Safety
/// `simbox` is readable when an axis is periodic. A non-null `out` is
/// writable for `cap` rows.
unsafe fn open_rows(
    pts: &[[f64; 3]],
    simbox: *const lc_cell,
    query: &crate::PbcQuery<'_>,
    out: *mut lc_pair,
    cap: usize,
) -> Result<OpenList, c_int> {
    let (given, origin) = if query.periodic == [false, false, false] {
        ([[0.0; 3]; 3], [0.0; 3])
    } else {
        let raw = unsafe { *simbox };
        (vectors(&raw), [raw.ox, raw.oy, raw.oz])
    };
    let cell = crate::cell_for_pbc(given, origin, query.periodic).map_err(fail)?;
    // The caller refused a point count past `c_int`.
    if query.periodic == [true, true, true] {
        let to = RowOut(out);
        let whole = !out.is_null();
        let tally = (!whole).then(|| Tally::query(pts.len(), crate::pairs::HIT_BYTES));
        let cell = &cell;
        let found = with_late_threads(move || {
            crate::open_cell::check(pts, query)?;
            crate::open_cell::periodic_hits(pts, given, cell, query, tally, move |found| {
                if whole && found.rows() <= cap {
                    // Safety: `out` holds the rows.
                    unsafe { to.write(found) };
                }
            })
        })
        .map_err(fail)?;
        return Ok(OpenList::Hits(found));
    }
    // A query holds a hit and both its rows at once.
    let bytes = std::mem::size_of::<crate::open_cell::Hit>() + 2 * std::mem::size_of::<lc_pair>();
    let tally = out.is_null().then(|| Tally::query(pts.len(), bytes));
    let out = Dest(out);
    with_late_threads(|| {
        crate::open_cell::check(pts, query)?;
        let amount = crate::open_cell::open_work(pts.len());
        crate::open_cell::open_hits(pts, given, &cell, query, amount, tally.as_ref(), |hits| {
            let row = |i: u32, j: u32, shift: [c_int; 3], dist2: f64| lc_pair {
                i: i as c_int,
                j: j as c_int,
                shift,
                dist2,
            };
            // Safety: `out` is null or writable for `cap` rows.
            unsafe { hits.into_rows(query.half, &out, cap, row) }
        })?
    })
    .map(|rows| match rows {
        OpenRows::Written(rows) => OpenList::Written(rows),
        OpenRows::Owned(rows) => OpenList::Rows(rows),
        OpenRows::Counted(rows) => OpenList::Counted(rows),
    })
    .map_err(fail)
}

/// Cutoff neighbours of every point as CSR rows.
///
/// Row `i` is `out_cols[out_offsets[i] .. out_offsets[i + 1]]`: every
/// `j != i` with an image whose squared distance is strictly below
/// `cutoff` squared, once, ascending. On a periodic axis that is the
/// minimum-image distance, also past half the box, where one atom meets
/// another through several images. A periodic image of `i` is not
/// listed. `half` nonzero keeps `j > i` only. `out_d2`, if non-null,
/// receives the squared distance of the nearest image of each column.
///
/// `pbc` is three ints, nonzero for a periodic axis, or null for a fully
/// periodic cell; `simbox` may be null when every axis is open. `mask`
/// and `cell_hint` are those of [`lc_pairs_within_pbc`]. A masked-out
/// point has an empty row and appears in no row. The rows and distances
/// are the same bits at every [`lc_set_threads`] width and SIMD path.
///
/// Sizing: every call sets `*need_offsets` (`n + 1`) and `*need_cols`.
/// Null `out_offsets`, `out_cols`, and `out_d2` is a query and returns
/// 0. Otherwise `out_offsets` holds `cap_offsets` ints and `out_cols`
/// (and `out_d2` if non-null) `cap_cols` values. A short buffer returns
/// nonzero without writing. A query or a short buffer keeps its rows on
/// the calling thread, and the next call there with the same inputs bit
/// for bit copies them out without searching again; a short buffer with
/// null `out_d2` keeps no distances, so a next call that asks for them
/// searches again. A buffer large enough on the first call takes the
/// rows straight from the search, and computes distances only when
/// `out_d2` is non-null.
///
/// `n == 0` succeeds with one offset, `0`. A cutoff that is not finite
/// and positive, a coordinate that is not finite, or more columns than
/// `INT_MAX` returns nonzero with [`lc_last_error`] set.
///
/// # Safety
///
/// `xyz` is readable for `n * 3` doubles. `simbox`, if any axis is
/// periodic, points at one `lc_cell`. `pbc`, if non-null, is three ints.
/// `mask`, if non-null, is `n` ints. `need_offsets` and `need_cols` are
/// writable. On a fill, `out_offsets` is writable for `cap_offsets`
/// ints, `out_cols` for `cap_cols` ints, and `out_d2`, if non-null, for
/// `cap_cols` doubles.
#[no_mangle]
pub unsafe extern "C" fn lc_pairs_within_csr(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    pbc: *const c_int,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    half: c_int,
    out_offsets: *mut c_int,
    cap_offsets: usize,
    out_cols: *mut c_int,
    out_d2: *mut f64,
    cap_cols: usize,
    need_offsets: *mut usize,
    need_cols: *mut usize,
) -> c_int {
    if need_offsets.is_null() || need_cols.is_null() {
        return fail_msg("null pointer");
    }
    let query_only = out_offsets.is_null() && out_cols.is_null() && out_d2.is_null();
    if !query_only && (out_offsets.is_null() || out_cols.is_null()) {
        return fail_msg("null pointer");
    }
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return fail(Error::BadCutoff);
    }
    let periodic = if pbc.is_null() {
        [true, true, true]
    } else {
        let flags = unsafe { [*pbc, *pbc.add(1), *pbc.add(2)] };
        [flags[0] != 0, flags[1] != 0, flags[2] != 0]
    };
    if n == 0 {
        unsafe {
            *need_offsets = 1;
            *need_cols = 0;
        }
        if query_only {
            clear_error();
            return 0;
        }
        if cap_offsets < 1 {
            return fail_msg(CSR_SHORT);
        }
        unsafe { *out_offsets = 0 };
        clear_error();
        return 0;
    }
    if xyz.is_null() || (periodic != [false, false, false] && simbox.is_null()) {
        return fail_msg("null pointer");
    }
    if n > c_int::MAX as usize || n > (isize::MAX as usize) / 3 {
        return fail(Error::Overflow);
    }
    let hint = if cell_hint > 0.0 {
        Some(cell_hint)
    } else {
        None
    };
    let pts = unsafe { std::slice::from_raw_parts(xyz.cast::<[f64; 3]>(), n) };
    let mask_raw: Option<&[c_int]> = if mask.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(mask, n) })
    };
    let mask_vec: Option<Vec<bool>> = mask_raw.map(|m| m.iter().map(|&v| v != 0).collect());
    let mut query = crate::PbcQuery::new(periodic, cutoff)
        .cell_hint(hint)
        .half(half != 0);
    query.mask = mask_vec.as_deref();
    if let Err(err) = crate::pairs::csr_check(pts, &query) {
        return fail(err);
    }
    let key = || OpenKey {
        xyz: xyz_bits(pts),
        periodic,
        cutoff: cutoff.to_bits(),
        mask: mask_vec.clone(),
        cell_hint: hint.map(f64::to_bits),
        half: half != 0,
        closed: false,
        exclude_self: true,
        box_bits: if periodic == [false, false, false] {
            [0; 12]
        } else {
            box_bits(unsafe { &*simbox })
        },
    };
    let out = CsrOut {
        offsets: out_offsets,
        cap_offsets,
        cols: out_cols,
        d2: out_d2,
        cap_cols,
        query_only,
    };
    if let Some(parked) = take_csr(key, out) {
        return unsafe { deliver_csr(key, parked, out, need_offsets, need_cols) };
    }
    let cell = if periodic == [false, false, false] {
        match Cell::ortho(1.0, 1.0, 1.0) {
            Ok(cell) => cell,
            Err(err) => return fail(err.into()),
        }
    } else {
        let raw = unsafe { *simbox };
        match crate::cell_for_pbc(
            [
                [raw.ax, raw.ay, raw.az],
                [raw.bx, raw.by, raw.bz],
                [raw.cx, raw.cy, raw.cz],
            ],
            [raw.ox, raw.oy, raw.oz],
            periodic,
        ) {
            Ok(cell) => cell,
            Err(err) => return fail(err),
        }
    };
    let dest = crate::pairs::CsrDest {
        offsets: out_offsets,
        cols: out_cols,
        dist2: out_d2,
    };
    let room = move |need: usize| {
        (!out.query_only && out.cap_offsets > n && out.cap_cols >= need).then_some(dest)
    };
    // A query's parked rows carry distances: the next call may ask for them.
    let dist2 = query_only || !out_d2.is_null();
    let made = with_late_threads(|| crate::pairs::csr_rows(pts, &cell, &query, dist2, room));
    match made {
        Ok(crate::pairs::CsrWrite::Direct(need)) => {
            unsafe {
                *need_offsets = n + 1;
                *need_cols = need;
            }
            clear_error();
            0
        }
        Ok(crate::pairs::CsrWrite::Owned(rows)) => unsafe {
            deliver_csr(key, rows, out, need_offsets, need_cols)
        },
        Err(err) => fail(err),
    }
}

const CSR_SHORT: &str = "CSR buffer is shorter than the row count";

/// Caller buffers of one [`lc_pairs_within_csr`] call.
#[derive(Clone, Copy)]
struct CsrOut {
    offsets: *mut c_int,
    cap_offsets: usize,
    cols: *mut c_int,
    d2: *mut f64,
    cap_cols: usize,
    query_only: bool,
}
// Safety: only the sizes and the query flag are read off the calling
// thread; the buffers are written through `CsrDest`.
unsafe impl Send for CsrOut {}
unsafe impl Sync for CsrOut {}

/// Rows a query or a short buffer left for the next matching call.
struct ParkedCsr {
    key: OpenKey,
    rows: crate::PairCsr,
}

thread_local! {
    static PARKED_CSR: RefCell<Option<ParkedCsr>> = const { RefCell::new(None) };
}

/// The parked rows when every input matches and they hold the
/// distances `out` asks for. Any other call drops them.
fn take_csr(key: impl FnOnce() -> OpenKey, out: CsrOut) -> Option<crate::PairCsr> {
    let parked = PARKED_CSR
        .try_with(|slot| slot.borrow_mut().take())
        .ok()
        .flatten()?;
    let d2 = out.d2.is_null() || parked.rows.dist2.len() == parked.rows.cols.len();
    (d2 && parked.key == key()).then_some(parked.rows)
}

/// Report the sizes of `rows`, then park them (a query or a short
/// buffer) or copy them out.
///
/// # Safety
///
/// `need_offsets` and `need_cols` are writable, and `out` follows the
/// contract of [`lc_pairs_within_csr`].
unsafe fn deliver_csr(
    key: impl FnOnce() -> OpenKey,
    rows: crate::PairCsr,
    out: CsrOut,
    need_offsets: *mut usize,
    need_cols: *mut usize,
) -> c_int {
    unsafe {
        *need_offsets = rows.offsets.len();
        *need_cols = rows.cols.len();
    }
    if out.query_only {
        let _ =
            PARKED_CSR.try_with(|slot| *slot.borrow_mut() = Some(ParkedCsr { key: key(), rows }));
        clear_error();
        return 0;
    }
    if out.cap_offsets < rows.offsets.len() || out.cap_cols < rows.cols.len() {
        let _ =
            PARKED_CSR.try_with(|slot| *slot.borrow_mut() = Some(ParkedCsr { key: key(), rows }));
        return fail_msg(CSR_SHORT);
    }
    unsafe {
        ptr::copy_nonoverlapping(rows.offsets.as_ptr(), out.offsets, rows.offsets.len());
        ptr::copy_nonoverlapping(rows.cols.as_ptr(), out.cols, rows.cols.len());
        if !out.d2.is_null() {
            ptr::copy_nonoverlapping(rows.dist2.as_ptr(), out.d2, rows.dist2.len());
        }
    }
    clear_error();
    0
}

/// Check the inputs, then take the parked search or run a new one, which
/// may only count the rows for a `query`. The rows go through `write` when
/// `room` holds their count, on the thread that searched, so that a call
/// enters the pool once.
#[allow(clippy::too_many_arguments)]
unsafe fn pairs_call<'a>(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    half: c_int,
    query: bool,
    room: impl Fn(usize) -> bool + Sync,
    write: impl FnOnce(&crate::pairs::Found) + Send,
) -> Result<(PairKey<'a>, crate::pairs::Found), c_int> {
    if n == 0 {
        return Err(fail(Error::Empty));
    }
    if xyz.is_null() || simbox.is_null() {
        return Err(fail_msg("null pointer"));
    }
    if n > c_int::MAX as usize || n > (isize::MAX as usize) / 3 {
        return Err(fail(Error::Overflow));
    }
    let box_c = unsafe { *simbox };
    let given = vectors(&box_c);
    let [a, b, c] = given;
    let sim = Cell::from_vectors(a, b, c, [box_c.ox, box_c.oy, box_c.oz]).map_err(|e| {
        set_error(&e.to_string());
        1
    })?;
    let pts: &'a [[f64; 3]] = unsafe { std::slice::from_raw_parts(xyz.cast::<[f64; 3]>(), n) };
    let mask_raw: Option<&'a [c_int]> = if mask.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(mask, n) })
    };
    let hint = if cell_hint > 0.0 {
        Some(cell_hint)
    } else {
        None
    };
    let key = PairKey {
        xyz: pts,
        simbox: box_c,
        cutoff,
        mask: mask_raw,
        cell_hint: hint,
        half: half != 0,
    };
    if let Some(found) = take_parked(&key) {
        if room(found.rows()) {
            with_late_threads(|| crate::pairs::in_pool(found.writing(), || write(&found)))
                .map_err(fail)?;
        }
        return Ok((key, found));
    }
    let mask_vec: Option<Vec<bool>> = mask_raw.map(|m| m.iter().map(|&v| v != 0).collect());
    let found = with_late_threads(|| {
        crate::pairs::in_pool(crate::pairs::search_work(n, &sim, cutoff), || {
            let (mask, half) = (mask_vec.as_deref(), half != 0);
            let found = if query {
                let count = Count::all(Tally::query(n, crate::pairs::HIT_BYTES));
                crate::pairs::count(pts, given, &sim, cutoff, mask, hint, half, &count)?
            } else {
                crate::pairs::search(pts, given, &sim, cutoff, mask, hint, half)?
            };
            if room(found.rows()) {
                write(&found);
            }
            Ok(found)
        })?
    });
    match found {
        Ok(found) => Ok((key, found)),
        Err(e) => Err(fail(e)),
    }
}

/// Caller buffers moved onto a pool thread for the fill. The caller
/// owns them, so the fill can run where the search ran.
#[derive(Clone, Copy)]
struct ColumnOut(*mut c_int, *mut c_int, *mut c_int, *mut f64);
unsafe impl Send for ColumnOut {}
impl ColumnOut {
    fn get(self) -> (*mut c_int, *mut c_int, *mut c_int, *mut f64) {
        (self.0, self.1, self.2, self.3)
    }
}

#[derive(Clone, Copy)]
struct RowOut(*mut lc_pair);
unsafe impl Send for RowOut {}
impl RowOut {
    /// # Safety
    /// The buffer has room for every row of `found`.
    unsafe fn write(self, found: &crate::pairs::Found) {
        unsafe { found.write_rows(self.0, |i, j, shift, dist2| lc_pair { i, j, shift, dist2 }) }
    }
}

/// Inputs of one [`lc_pairs_within`] call, compared bit for bit.
struct PairKey<'a> {
    xyz: &'a [[f64; 3]],
    simbox: lc_cell,
    cutoff: f64,
    mask: Option<&'a [c_int]>,
    cell_hint: Option<f64>,
    half: bool,
}

/// A query's search, kept until the matching fill on the same thread.
struct ParkedPairs {
    xyz: Vec<[f64; 3]>,
    simbox: [u64; 12],
    cutoff: u64,
    mask: Option<Vec<bool>>,
    cell_hint: Option<u64>,
    half: bool,
    found: crate::pairs::Found,
}

thread_local! {
    static PARKED_PAIRS: RefCell<Option<ParkedPairs>> = const { RefCell::new(None) };
}

/// The lattice vectors as rows.
fn vectors(c: &lc_cell) -> [[f64; 3]; 3] {
    [[c.ax, c.ay, c.az], [c.bx, c.by, c.bz], [c.cx, c.cy, c.cz]]
}

fn box_bits(c: &lc_cell) -> [u64; 12] {
    [
        c.ax.to_bits(),
        c.ay.to_bits(),
        c.az.to_bits(),
        c.bx.to_bits(),
        c.by.to_bits(),
        c.bz.to_bits(),
        c.cx.to_bits(),
        c.cy.to_bits(),
        c.cz.to_bits(),
        c.ox.to_bits(),
        c.oy.to_bits(),
        c.oz.to_bits(),
    ]
}

fn same_bits(a: &[[f64; 3]], b: &[[f64; 3]]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(p, q)| {
            p[0].to_bits() == q[0].to_bits()
                && p[1].to_bits() == q[1].to_bits()
                && p[2].to_bits() == q[2].to_bits()
        })
}

/// The parked search when every input matches. Any other call drops it,
/// so a parked search never outlives the next call on this thread.
fn take_parked(key: &PairKey<'_>) -> Option<crate::pairs::Found> {
    let parked = PARKED_PAIRS
        .try_with(|slot| slot.borrow_mut().take())
        .ok()
        .flatten()?;
    let mask_same = match (&parked.mask, key.mask) {
        (None, None) => true,
        (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x == (y != 0)),
        _ => false,
    };
    let same = parked.half == key.half
        && parked.cutoff == key.cutoff.to_bits()
        && parked.cell_hint == key.cell_hint.map(f64::to_bits)
        && parked.simbox == box_bits(&key.simbox)
        && mask_same
        && same_bits(&parked.xyz, key.xyz);
    if same {
        Some(parked.found)
    } else {
        None
    }
}

fn park(key: &PairKey<'_>, found: crate::pairs::Found) {
    if !found.whole() {
        return;
    }
    let parked = ParkedPairs {
        xyz: key.xyz.to_vec(),
        simbox: box_bits(&key.simbox),
        cutoff: key.cutoff.to_bits(),
        mask: key.mask.map(|m| m.iter().map(|&v| v != 0).collect()),
        cell_hint: key.cell_hint.map(f64::to_bits),
        half: key.half,
        found,
    };
    let _ = PARKED_PAIRS.try_with(|slot| *slot.borrow_mut() = Some(parked));
}

#[allow(clippy::type_complexity)]
unsafe fn load_frame<'a>(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    mask: *const c_int,
    cell_hint: f64,
) -> Result<(&'a [[f64; 3]], Cell, Option<Vec<bool>>, Option<f64>), c_int> {
    if n == 0 {
        return Err(fail(Error::Empty));
    }
    if xyz.is_null() || simbox.is_null() {
        return Err(fail_msg("null pointer"));
    }
    if n > c_int::MAX as usize || n > (isize::MAX as usize) / 3 {
        return Err(fail(Error::Overflow));
    }
    let box_c = unsafe { *simbox };
    let sim = Cell::from_vectors(
        [box_c.ax, box_c.ay, box_c.az],
        [box_c.bx, box_c.by, box_c.bz],
        [box_c.cx, box_c.cy, box_c.cz],
        [box_c.ox, box_c.oy, box_c.oz],
    )
    .map_err(|err| fail(err.into()))?;
    let pts: &'a [[f64; 3]] = unsafe { std::slice::from_raw_parts(xyz.cast::<[f64; 3]>(), n) };
    let mask_vec = if mask.is_null() {
        None
    } else {
        let raw = unsafe { std::slice::from_raw_parts(mask, n) };
        Some(raw.iter().map(|&v| v != 0).collect())
    };
    let hint = if cell_hint > 0.0 {
        Some(cell_hint)
    } else {
        None
    };
    Ok((pts, sim, mask_vec, hint))
}

fn write_grid_head(grid: &crate::CellGrid, out_nxyz: *mut c_int, out_width: *mut f64) {
    if !out_nxyz.is_null() {
        unsafe {
            *out_nxyz = grid.nx;
            *out_nxyz.add(1) = grid.ny;
            *out_nxyz.add(2) = grid.nz;
        }
    }
    if !out_width.is_null() {
        unsafe {
            *out_width = grid.bin_width[0];
            *out_width.add(1) = grid.bin_width[1];
            *out_width.add(2) = grid.bin_width[2];
        }
    }
}

/// Point counts on the linked-cell mesh.
///
/// `out_nxyz` receives `nx, ny, nz`. `out_width` receives the three bin
/// widths. `out_weight` receives one count per cell, in the order
/// `((iz * ny) + iy) * nx + ix`. A null `out_weight` is a query:
/// `*out_ncell` is the cell count and the return is 0.
///
/// # Safety
///
/// `xyz` is readable for `n * 3` doubles. `simbox` points at one
/// `lc_cell`. `mask`, if non-null, is readable for `n` ints.
/// `out_ncell` is writable. On a fill, `out_nxyz` is writable for 3
/// ints, `out_width` for 3 doubles, and `out_weight` for `*out_ncell`
/// counts.
#[no_mangle]
pub unsafe extern "C" fn lc_cell_grid(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    out_nxyz: *mut c_int,
    out_width: *mut f64,
    out_weight: *mut u64,
    cap: usize,
    out_ncell: *mut usize,
) -> c_int {
    if out_ncell.is_null() {
        return fail_msg("null pointer");
    }
    let (pts, sim, mask_vec, hint) = match unsafe { load_frame(xyz, n, simbox, mask, cell_hint) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let grid = match with_threads(|| crate::cell_grid(pts, &sim, cutoff, mask_vec.as_deref(), hint))
    {
        Ok(grid) => grid,
        Err(err) => return fail(err),
    };
    let ncell = grid.ncell();
    unsafe { *out_ncell = ncell };
    if out_weight.is_null() {
        clear_error();
        return 0;
    }
    if cap < ncell || out_nxyz.is_null() || out_width.is_null() {
        return fail_msg("cell grid buffer is shorter than the cell count");
    }
    write_grid_head(&grid, out_nxyz, out_width);
    unsafe {
        std::ptr::copy_nonoverlapping(grid.weight.as_ptr(), out_weight, ncell);
    }
    clear_error();
    0
}

/// Periodic cell adjacency. Edge weights are pair counts from
/// `lc_pairs_within` with `half` set.
///
/// A null `out_weight` queries `*out_ncell` and `*out_arcs` and
/// returns 0. Otherwise every output buffer is required. `cap_weight`
/// is the cell capacity and `cap_arcs` is the arc capacity.
/// `out_offsets` has length `ncell + 1`.
///
/// # Safety
///
/// Same point contract as [`lc_cell_grid`]. On a fill, `out_offsets`
/// is writable for `ncell + 1` counts, `out_neighbor` and `out_edge`
/// for `out_arcs` entries.
#[no_mangle]
pub unsafe extern "C" fn lc_cell_graph(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    out_nxyz: *mut c_int,
    out_width: *mut f64,
    out_weight: *mut u64,
    out_offsets: *mut u32,
    out_neighbor: *mut u32,
    out_edge: *mut u64,
    cap_weight: usize,
    cap_arcs: usize,
    out_ncell: *mut usize,
    out_arcs: *mut usize,
) -> c_int {
    if out_ncell.is_null() || out_arcs.is_null() {
        return fail_msg("null pointer");
    }
    let (pts, sim, mask_vec, hint) = match unsafe { load_frame(xyz, n, simbox, mask, cell_hint) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let graph =
        match with_threads(|| crate::cell_graph(pts, &sim, cutoff, mask_vec.as_deref(), hint)) {
            Ok(graph) => graph,
            Err(err) => return fail(err),
        };
    let ncell = graph.grid.ncell();
    let arcs = graph.neighbor.len();
    unsafe {
        *out_ncell = ncell;
        *out_arcs = arcs;
    }
    if out_weight.is_null() {
        clear_error();
        return 0;
    }
    if cap_weight < ncell
        || cap_arcs < arcs
        || out_nxyz.is_null()
        || out_width.is_null()
        || out_offsets.is_null()
        || out_neighbor.is_null()
        || out_edge.is_null()
    {
        return fail_msg("cell graph buffer is shorter than the graph");
    }
    write_grid_head(&graph.grid, out_nxyz, out_width);
    unsafe {
        std::ptr::copy_nonoverlapping(graph.grid.weight.as_ptr(), out_weight, ncell);
        std::ptr::copy_nonoverlapping(graph.offsets.as_ptr(), out_offsets, ncell + 1);
        if arcs > 0 {
            std::ptr::copy_nonoverlapping(graph.neighbor.as_ptr(), out_neighbor, arcs);
            std::ptr::copy_nonoverlapping(graph.edge_weight.as_ptr(), out_edge, arcs);
        }
    }
    clear_error();
    0
}

/// Domain id of each cell.
///
/// `method` is 0 Morton, 1 Hilbert, 2 recursive coordinate bisection,
/// 3 Hilbert plus Fiduccia-Mattheyses, 4 bisection plus that pass,
/// 5 Scotch, 6 multilevel, 7 PT-Scotch. `balance <= 0` (including
/// `-INFINITY`) selects `1 + parts * w_max / total`, where `w_max` is
/// the heaviest cell weight and `total` is the sum of the cell weights.
/// `NaN`, `+INFINITY`, a value in `(0, 1)`, or a value that scales past
/// `UINT64_MAX` fails. `device` nonzero runs the
/// curve split on the CUDA device and returns nonzero when no device is
/// loaded, the device call failed, the method is not a curve, the split
/// disagrees with the host weights, or a domain id is greater than or
/// equal to `parts`. A null `out_domain` queries
/// `*out_ncell`.
///
/// # Safety
///
/// Same point contract as [`lc_cell_grid`]. On a fill, `out_domain` is
/// writable for `ncell` ints.
#[no_mangle]
pub unsafe extern "C" fn lc_partition(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    parts: usize,
    method: u8,
    balance: f64,
    device: c_int,
    out_domain: *mut c_int,
    cap: usize,
    out_ncell: *mut usize,
) -> c_int {
    if out_ncell.is_null() {
        return fail_msg("null pointer");
    }
    if parts == 0 || parts > u32::MAX as usize {
        return fail(Error::BadPartition);
    }
    let (pts, sim, mask_vec, hint) = match unsafe { load_frame(xyz, n, simbox, mask, cell_hint) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let method = match crate::partition::method_from_c(method) {
        Ok(method) => method,
        Err(err) => return fail(err),
    };
    let balance = if balance <= 0.0 { None } else { Some(balance) };
    let request = crate::PartRequest {
        parts: parts as u32,
        method,
        balance,
        device: device != 0,
    };
    let assign = match with_threads(|| {
        crate::partition(pts, &sim, cutoff, mask_vec.as_deref(), hint, request)
    }) {
        Ok(assign) => assign,
        Err(err) => return fail(err),
    };
    unsafe { *out_ncell = assign.len() };
    if out_domain.is_null() {
        clear_error();
        return 0;
    }
    if cap < assign.len() {
        return fail_msg("partition buffer is shorter than the cell count");
    }
    for (i, &domain) in assign.iter().enumerate() {
        if domain > c_int::MAX as u32 {
            return fail(Error::Overflow);
        }
        unsafe { *out_domain.add(i) = domain as c_int };
    }
    clear_error();
    0
}

/// Bin radii for `cutoff * depth`. `out_width` receives three counts.
///
/// Nonzero when `bin_width` or `out_width` is null, `cutoff` is not
/// finite or is negative, `cutoff * depth` is not finite, or a
/// positive length divided by a positive width is not finite or its
/// ceiling does not fit in `uint32_t`.
///
/// # Safety
///
/// `bin_width` is readable for 3 doubles. `out_width` is writable for
/// 3 counts.
#[no_mangle]
pub unsafe extern "C" fn lc_halo_width(
    cutoff: f64,
    depth: u32,
    bin_width: *const f64,
    out_width: *mut u32,
) -> c_int {
    if bin_width.is_null() || out_width.is_null() {
        return fail_msg("null pointer");
    }
    let width = unsafe { [*bin_width, *bin_width.add(1), *bin_width.add(2)] };
    match crate::halo_width(cutoff, depth, width) {
        Ok(radius) => {
            unsafe {
                *out_width = radius[0];
                *out_width.add(1) = radius[1];
                *out_width.add(2) = radius[2];
            }
            clear_error();
            0
        }
        Err(err) => fail(err),
    }
}

/// Ghost cells of `domain`. A null `out_ghost` queries `*out_count`.
///
/// # Safety
///
/// `nxyz` is readable for 3 ints. `assign` is readable for `ncell`
/// ints. `width` is readable for 3 counts. On a fill, `out_ghost` is
/// writable for `*out_count` ints.
#[no_mangle]
pub unsafe extern "C" fn lc_halo(
    nxyz: *const c_int,
    assign: *const c_int,
    ncell: usize,
    domain: c_int,
    width: *const u32,
    out_ghost: *mut c_int,
    cap: usize,
    out_count: *mut usize,
) -> c_int {
    if nxyz.is_null() || assign.is_null() || width.is_null() || out_count.is_null() {
        return fail_msg("null pointer");
    }
    if domain < 0 {
        return fail(Error::BadPartition);
    }
    let nxyz = unsafe { [*nxyz, *nxyz.add(1), *nxyz.add(2)] };
    if nxyz[0] <= 0 || nxyz[1] <= 0 || nxyz[2] <= 0 {
        return fail(Error::BadGraph);
    }
    let expect = (nxyz[0] as usize)
        .saturating_mul(nxyz[1] as usize)
        .saturating_mul(nxyz[2] as usize);
    if expect != ncell {
        return fail(Error::BadGraph);
    }
    let raw = unsafe { std::slice::from_raw_parts(assign, ncell) };
    let mut owned = Vec::with_capacity(ncell);
    for &v in raw {
        if v < 0 {
            return fail(Error::BadPartition);
        }
        owned.push(v as u32);
    }
    let grid = crate::CellGrid {
        nx: nxyz[0],
        ny: nxyz[1],
        nz: nxyz[2],
        bin_width: [0.0; 3],
        weight: vec![0; ncell],
    };
    let radius = unsafe { [*width, *width.add(1), *width.add(2)] };
    let ghosts = match with_threads(|| crate::halo(&grid, &owned, domain as u32, radius)) {
        Ok(ghosts) => ghosts,
        Err(err) => return fail(err),
    };
    unsafe { *out_count = ghosts.len() };
    if out_ghost.is_null() {
        clear_error();
        return 0;
    }
    if cap < ghosts.len() {
        return fail_msg("halo buffer is shorter than the ghost count");
    }
    for (i, &cell) in ghosts.iter().enumerate() {
        unsafe { *out_ghost.add(i) = cell as c_int };
    }
    clear_error();
    0
}

/// Domain of each cell and the bin of each point, from one mesh cut.
///
/// `method` and `balance` follow [`lc_partition`]. A null `out_domain`
/// queries `*out_ncell` and does not write. On a fill, `out_nxyz` is
/// three ints, `out_width` is three bin widths, `out_domain` is one
/// domain per cell, and `out_point_cell` is one bin per point.
///
/// # Safety
///
/// Same point contract as [`lc_cell_grid`]. On a fill, `out_domain` is
/// writable for `*out_ncell` ints and `out_point_cell` for `n` ints.
#[no_mangle]
pub unsafe extern "C" fn lc_mesh_cut(
    xyz: *const f64,
    n: usize,
    simbox: *const lc_cell,
    cutoff: f64,
    mask: *const c_int,
    cell_hint: f64,
    parts: usize,
    method: u8,
    balance: f64,
    device: c_int,
    out_nxyz: *mut c_int,
    out_width: *mut f64,
    out_domain: *mut c_int,
    out_point_cell: *mut c_int,
    cap_cell: usize,
    cap_point: usize,
    out_ncell: *mut usize,
) -> c_int {
    if out_ncell.is_null() {
        return fail_msg("null pointer");
    }
    if parts == 0 || parts > u32::MAX as usize {
        return fail(Error::BadPartition);
    }
    let (pts, sim, mask_vec, hint) = match unsafe { load_frame(xyz, n, simbox, mask, cell_hint) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let method = match crate::partition::method_from_c(method) {
        Ok(method) => method,
        Err(err) => return fail(err),
    };
    let request = crate::PartRequest {
        parts: parts as u32,
        method,
        balance: if balance <= 0.0 { None } else { Some(balance) },
        device: device != 0,
    };
    let cut = match with_threads(|| {
        crate::mesh_cut(pts, &sim, cutoff, mask_vec.as_deref(), hint, request)
    }) {
        Ok(cut) => cut,
        Err(err) => return fail(err),
    };
    let ncell = cut.assign.len();
    unsafe { *out_ncell = ncell };
    if out_domain.is_null() {
        clear_error();
        return 0;
    }
    if out_nxyz.is_null()
        || out_width.is_null()
        || out_point_cell.is_null()
        || cap_cell < ncell
        || cap_point < n
    {
        return fail_msg("mesh cut buffer is shorter than the cell count");
    }
    write_grid_head(&cut.grid, out_nxyz, out_width);
    for (i, &domain) in cut.assign.iter().enumerate() {
        if domain > c_int::MAX as u32 {
            return fail(Error::Overflow);
        }
        unsafe { *out_domain.add(i) = domain as c_int };
    }
    for (i, &cell) in cut.point_cell.iter().enumerate() {
        if cell > c_int::MAX as u32 {
            return fail(Error::Overflow);
        }
        unsafe { *out_point_cell.add(i) = cell as c_int };
    }
    clear_error();
    0
}

/// Domain of each cell from caller-supplied weights.
///
/// `nxyz` is `nx, ny, nz`. `weight` has one count per cell, in the
/// order `((iz * ny) + iy) * nx + ix`. `method` and `balance` follow
/// [`lc_partition`]. A plain bisection reads the weights and not the
/// pair arcs. `out_domain` receives one domain per cell.
///
/// # Safety
///
/// `nxyz` is readable for 3 ints. `weight` is readable for `ncell`
/// counts. `out_domain` is writable for `ncell` ints.
#[no_mangle]
pub unsafe extern "C" fn lc_partition_weights(
    nxyz: *const c_int,
    weight: *const u64,
    ncell: usize,
    parts: usize,
    method: u8,
    balance: f64,
    out_domain: *mut c_int,
) -> c_int {
    if nxyz.is_null() || weight.is_null() || out_domain.is_null() {
        return fail_msg("null pointer");
    }
    if parts == 0 || parts > u32::MAX as usize {
        return fail(Error::BadPartition);
    }
    let nxyz = unsafe { [*nxyz, *nxyz.add(1), *nxyz.add(2)] };
    if nxyz[0] <= 0 || nxyz[1] <= 0 || nxyz[2] <= 0 {
        return fail(Error::BadGraph);
    }
    let expect = (nxyz[0] as usize)
        .saturating_mul(nxyz[1] as usize)
        .saturating_mul(nxyz[2] as usize);
    if expect != ncell {
        return fail(Error::BadGraph);
    }
    let method = match crate::partition::method_from_c(method) {
        Ok(method) => method,
        Err(err) => return fail(err),
    };
    let raw = unsafe { std::slice::from_raw_parts(weight, ncell) };
    let graph = crate::CellGraph {
        grid: crate::CellGrid {
            nx: nxyz[0],
            ny: nxyz[1],
            nz: nxyz[2],
            bin_width: [1.0; 3],
            weight: raw.to_vec(),
        },
        offsets: vec![0u32; ncell + 1],
        neighbor: Vec::new(),
        edge_weight: Vec::new(),
    };
    let request = crate::PartRequest {
        parts: parts as u32,
        method,
        balance: if balance <= 0.0 { None } else { Some(balance) },
        device: false,
    };
    let assign = match with_threads(|| crate::partition_graph(&graph, request)) {
        Ok(assign) => assign,
        Err(err) => return fail(err),
    };
    for (i, &domain) in assign.iter().enumerate() {
        if domain > c_int::MAX as u32 {
            return fail(Error::Overflow);
        }
        unsafe { *out_domain.add(i) = domain as c_int };
    }
    clear_error();
    0
}

/// Owned points are 2. Ghosts within `reach` of an owned atom are 1.
///
/// # Safety
///
/// `xyz` is readable for `n * 3` doubles. `lengths` and `nxyz` are
/// readable for 3 entries. `assign` is readable for `ncell` ints.
/// `point_cell` is readable for `n` ints. `hwidth` is readable for 3
/// counts. `out_hit` is writable for `n` ints.
#[no_mangle]
pub unsafe extern "C" fn lc_within_reach(
    xyz: *const f64,
    n: usize,
    lengths: *const f64,
    nxyz: *const c_int,
    assign: *const c_int,
    ncell: usize,
    point_cell: *const c_int,
    hwidth: *const u32,
    domain: c_int,
    reach: f64,
    out_hit: *mut c_int,
) -> c_int {
    if xyz.is_null()
        || lengths.is_null()
        || nxyz.is_null()
        || assign.is_null()
        || point_cell.is_null()
        || hwidth.is_null()
        || out_hit.is_null()
        || domain < 0
    {
        return fail_msg("null pointer");
    }
    let pts: Vec<[f64; 3]> =
        unsafe { std::slice::from_raw_parts(xyz.cast::<[f64; 3]>(), n) }.to_vec();
    let lengths = unsafe { [*lengths, *lengths.add(1), *lengths.add(2)] };
    let nxyz = unsafe { [*nxyz, *nxyz.add(1), *nxyz.add(2)] };
    let hwidth = unsafe { [*hwidth, *hwidth.add(1), *hwidth.add(2)] };
    let assign_raw = unsafe { std::slice::from_raw_parts(assign, ncell) };
    let mut owned = Vec::with_capacity(ncell);
    for &v in assign_raw {
        if v < 0 {
            return fail(Error::BadPartition);
        }
        owned.push(v as u32);
    }
    let cells_raw = unsafe { std::slice::from_raw_parts(point_cell, n) };
    let mut cells = Vec::with_capacity(n);
    for &v in cells_raw {
        if v < 0 {
            return fail(Error::BadPartition);
        }
        cells.push(v as u32);
    }
    let hit = match with_threads(|| {
        crate::mark_reached(
            &pts,
            lengths,
            nxyz,
            &owned,
            &cells,
            hwidth,
            domain as u32,
            reach,
        )
    }) {
        Ok(hit) => hit,
        Err(err) => return fail(err),
    };
    for (i, &flag) in hit.iter().enumerate() {
        unsafe { *out_hit.add(i) = flag as c_int };
    }
    clear_error();
    0
}

/// Owned points are 2. Points in a cell painted from the owned walk are 1.
///
/// The stencil is the one [`crate::rank_mask`] paints while it visits the
/// cells of `domain`. `width` is three bin radii.
///
/// # Safety
///
/// `nxyz` is readable for 3 ints. `assign` is readable for `ncell` ints.
/// `point_cell` is readable for `n` ints. `width` is readable for 3
/// counts. `out_hit` is writable for `n` ints.
#[no_mangle]
pub unsafe extern "C" fn lc_owned_mask(
    nxyz: *const c_int,
    assign: *const c_int,
    ncell: usize,
    point_cell: *const c_int,
    n: usize,
    domain: c_int,
    width: *const u32,
    out_hit: *mut c_int,
) -> c_int {
    if nxyz.is_null()
        || assign.is_null()
        || point_cell.is_null()
        || width.is_null()
        || out_hit.is_null()
        || domain < 0
    {
        return fail_msg("null pointer");
    }
    let nxyz = unsafe { [*nxyz, *nxyz.add(1), *nxyz.add(2)] };
    if nxyz[0] <= 0 || nxyz[1] <= 0 || nxyz[2] <= 0 {
        return fail(Error::BadGraph);
    }
    let expect = (nxyz[0] as usize)
        .saturating_mul(nxyz[1] as usize)
        .saturating_mul(nxyz[2] as usize);
    if expect != ncell {
        return fail(Error::BadGraph);
    }
    let assign_raw = unsafe { std::slice::from_raw_parts(assign, ncell) };
    let mut owned_assign = Vec::with_capacity(ncell);
    let mut owned_cells = Vec::new();
    for (cell, &v) in assign_raw.iter().enumerate() {
        if v < 0 {
            return fail(Error::BadPartition);
        }
        let domain_id = v as u32;
        if domain_id == domain as u32 {
            owned_cells.push(cell as u32);
        }
        owned_assign.push(domain_id);
    }
    let cells_raw = unsafe { std::slice::from_raw_parts(point_cell, n) };
    let mut point_bins = Vec::with_capacity(n);
    for &v in cells_raw {
        if v < 0 || v as usize >= ncell {
            return fail(Error::BadPartition);
        }
        point_bins.push(v as u32);
    }
    let width = unsafe { [*width, *width.add(1), *width.add(2)] };
    let grid = crate::CellGrid {
        nx: nxyz[0],
        ny: nxyz[1],
        nz: nxyz[2],
        bin_width: [1.0; 3],
        weight: vec![0; ncell],
    };
    let view = with_threads(|| {
        crate::rank_mask(
            &grid,
            &owned_assign,
            &point_bins,
            &owned_cells,
            domain as u32,
            width,
        )
    });
    for (i, &painted) in view.mask.iter().enumerate() {
        let flag = if !painted {
            0
        } else if owned_assign[point_bins[i] as usize] == domain as u32 {
            2
        } else {
            1
        };
        unsafe { *out_hit.add(i) = flag };
    }
    clear_error();
    0
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;

    struct Tally {
        sizes: [usize; 3],
        hits: Vec<Vec<AtomicUsize>>,
        closed: [AtomicUsize; 3],
        early: AtomicUsize,
        widest: AtomicUsize,
    }

    extern "C" fn tally(ctx: *mut std::ffi::c_void, stage: usize, chunk: usize, worker: usize) {
        let t = unsafe { &*ctx.cast::<Tally>() };
        if stage > 0 && t.closed[stage - 1].load(Ordering::SeqCst) != t.sizes[stage - 1] {
            t.early.fetch_add(1, Ordering::SeqCst);
        }
        t.widest.fetch_max(worker + 1, Ordering::SeqCst);
        t.hits[stage][chunk].fetch_add(1, Ordering::SeqCst);
        t.closed[stage].fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn a_team_runs_every_chunk_once_and_the_stages_in_order() {
        for threads in [1, 4] {
            lc_set_threads(threads);
            let sizes = [97, 0, 13];
            let t = Tally {
                sizes,
                hits: sizes
                    .iter()
                    .map(|&n| (0..n).map(|_| AtomicUsize::new(0)).collect())
                    .collect(),
                closed: Default::default(),
                early: AtomicUsize::new(0),
                widest: AtomicUsize::new(0),
            };
            let code = unsafe {
                lc_team_run(
                    3,
                    sizes.as_ptr(),
                    Some(tally),
                    (&t as *const Tally).cast_mut().cast(),
                )
            };
            lc_set_threads(0);
            assert_eq!(code, 0);
            assert_eq!(t.early.load(Ordering::SeqCst), 0);
            assert!(t
                .hits
                .iter()
                .flatten()
                .all(|h| h.load(Ordering::SeqCst) == 1));
            let bound = (threads as usize).max(rayon::current_num_threads());
            assert!(t.widest.load(Ordering::SeqCst) <= bound);
        }
        assert_ne!(
            unsafe { lc_team_run(1, ptr::null(), Some(tally), ptr::null_mut()) },
            0
        );
        assert_ne!(
            unsafe { lc_team_run(1, [1].as_ptr(), None, ptr::null_mut()) },
            0
        );
    }
}

#[cfg(test)]
mod status_tests {
    use super::*;
    use std::ffi::CStr;

    /// A host that sees this code can retry with less, which a code for
    /// the geometry would not tell it.
    #[test]
    fn a_refused_allocation_has_its_own_status() {
        assert_eq!(row_fail(Error::OutOfMemory), 9);
        // Safety: the failure above set this thread's message.
        let text = unsafe { CStr::from_ptr(lc_last_error()) };
        assert_eq!(
            text.to_str(),
            Ok("a buffer of the search does not fit in memory")
        );
        assert_eq!(row_fail(Error::UndecidedImage), LC_STATUS_UNDECIDED);
        // Safety: the failure above set this thread's message.
        let text = unsafe { CStr::from_ptr(lc_last_error()) };
        assert_eq!(
            text.to_str(),
            Ok("the rounding of the cell and the positions leaves the nearest image undecided")
        );
        assert_eq!(row_fail(Error::NoThreads), 11);
        // Safety: the failure above set this thread's message.
        let text = unsafe { CStr::from_ptr(lc_last_error()) };
        assert_eq!(text.to_str(), Ok("the threads of the pool cannot start"));
    }
}
