#![cfg(all(target_os = "linux", target_env = "gnu"))]
//! A program whose threads the system refuses gets an error from the calls
//! that need the default pool, and goes on. This executable defines
//! `pthread_create`, which refuses every thread once the test asks it to.
//! The pool is tried once in a process, so this file holds one test.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

use linkcell::{lc_cell, lc_pair, lc_row_build, lc_row_ops, Error};

static REFUSE: AtomicBool = AtomicBool::new(false);
static ASKED: AtomicUsize = AtomicUsize::new(0);

type Start = extern "C" fn(*mut c_void) -> *mut c_void;
type Create = unsafe extern "C" fn(*mut c_void, *const c_void, Start, *mut c_void) -> c_int;

extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn abort() -> !;
}

const RTLD_NEXT: *mut c_void = -1isize as *mut c_void;
const EAGAIN: c_int = 11;

/// `EAGAIN` once threads are refused, and libc's `pthread_create` before.
///
/// # Safety
///
/// The arguments are those of `pthread_create(3)`.
#[no_mangle]
pub unsafe extern "C" fn pthread_create(
    thread: *mut c_void,
    attr: *const c_void,
    start: Start,
    arg: *mut c_void,
) -> c_int {
    if REFUSE.load(SeqCst) {
        ASKED.fetch_add(1, SeqCst);
        return EAGAIN;
    }
    let real = dlsym(RTLD_NEXT, c"pthread_create".as_ptr());
    if real.is_null() {
        abort();
    }
    let real: Create = std::mem::transmute(real);
    real(thread, attr, start, arg)
}

/// A jittered lattice of `side` points along each axis, 2 apart.
fn frame(side: usize) -> (Vec<[f64; 3]>, lc_cell) {
    let xyz = (0..side * side * side)
        .map(|i| {
            [i % side, i / side % side, i / (side * side)]
                .map(|k| 2.0 * k as f64 + 0.01 * (i % 37) as f64)
        })
        .collect();
    let edge = 2.0 * side as f64;
    let cell = lc_cell {
        ax: edge,
        ay: 0.0,
        az: 0.0,
        bx: 0.0,
        by: edge,
        bz: 0.0,
        cx: 0.0,
        cy: 0.0,
        cz: edge,
        ox: 0.0,
        oy: 0.0,
        oz: 0.0,
    };
    (xyz, cell)
}

fn message() -> String {
    // Safety: the pointer is valid until the next call on this thread.
    unsafe { CStr::from_ptr(linkcell::lc_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// The code and the count of `lc_pairs_within_pbc` with room for `cap` rows.
fn pairs(xyz: &[[f64; 3]], cell: &lc_cell, pbc: [c_int; 3], cap: usize) -> (c_int, usize) {
    let empty = lc_pair::default();
    let mut out = vec![empty; cap];
    let mut count = 0;
    let to = if cap == 0 {
        ptr::null_mut()
    } else {
        out.as_mut_ptr()
    };
    let rc = unsafe {
        linkcell::lc_pairs_within_pbc(
            xyz.as_ptr().cast(),
            xyz.len(),
            cell,
            pbc.as_ptr(),
            4.5,
            ptr::null(),
            0.0,
            1,
            0,
            0,
            to,
            cap,
            &mut count,
        )
    };
    (rc, count)
}

fn csr(xyz: &[[f64; 3]], cell: &lc_cell) -> c_int {
    let (mut starts, mut cols) = (0, 0);
    unsafe {
        linkcell::lc_pairs_within_csr(
            xyz.as_ptr().cast(),
            xyz.len(),
            cell,
            ptr::null(),
            4.5,
            ptr::null(),
            0.0,
            0,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut starts,
            &mut cols,
        )
    }
}

/// The code and the neighbours of `lc_knearest`.
fn nearest(xyz: &[[f64; 3]], cell: &lc_cell) -> (c_int, Vec<c_int>) {
    let mut out = vec![-1; 4 * xyz.len()];
    let (n, none) = (xyz.len(), ptr::null());
    let rc = unsafe {
        linkcell::lc_knearest(xyz.as_ptr().cast(), n, cell, 4, none, 0.0, out.as_mut_ptr())
    };
    (rc, out)
}

/// The status of a row grid of the points.
fn grid(xyz: &[[f64; 3]], cell: &lc_cell) -> i32 {
    let mut ops = lc_row_ops {
        size: std::mem::size_of::<lc_row_ops>() as u32,
        ..Default::default()
    };
    assert_eq!(unsafe { linkcell::lc_row_ops_get(&mut ops) }, 0);
    let args = lc_row_build {
        size: std::mem::size_of::<lc_row_build>() as u32,
        boundary: linkcell::LC_BOUNDARY_STRICT,
        xyz: xyz.as_ptr().cast(),
        n: xyz.len() as u64,
        cell,
        mask: ptr::null(),
        cutoff: 4.5,
        skin: 0.0,
        bin_edge: 0.0,
        periodic: [1; 3],
        exclude_self_images: 0,
    };
    let mut grid = ptr::null_mut();
    let rc = unsafe { ops.build.unwrap()(&args, &mut grid) };
    assert_eq!(grid.is_null(), rc != 0);
    unsafe { ops.free.unwrap()(grid) };
    rc
}

extern "C" fn mark(ctx: *mut c_void, begin: c_int, end: c_int) {
    // Safety: the test passes a vector that holds every index.
    let seen = unsafe { &mut *ctx.cast::<Vec<u8>>() };
    seen[begin as usize..end as usize]
        .iter_mut()
        .for_each(|v| *v += 1);
}

fn slabs() {
    let mut seen = vec![0u8; 100];
    linkcell::lc_for_slabs(100, ptr::from_mut(&mut seen).cast(), Some(mark));
    assert!(seen.iter().all(|&v| v == 1));
}

#[test]
fn a_program_without_threads_goes_on() {
    let (few, small) = frame(3);
    let (many, large) = frame(26);
    let xyz = many.as_slice();
    linkcell::lc_set_threads(1);
    let want = pairs(xyz, &large, [1; 3], 0);
    let open = pairs(xyz, &large, [1, 1, 0], 0);
    let short = pairs(&few, &small, [1; 3], 0);
    let near = nearest(xyz, &large);
    assert_eq!(near.0, 0);
    assert!(want.0 == 0 && open.0 == 0 && short.0 == 0 && short.1 > 0);

    REFUSE.store(true, SeqCst);
    linkcell::lc_set_threads(0);
    // A short search does not ask for a thread.
    assert_eq!(pairs(&few, &small, [1; 3], 0), short);
    assert_eq!(pairs(&few, &small, [1; 3], short.1), short);
    assert_eq!(ASKED.load(SeqCst), 0);

    // A long one is refused, each time.
    let refused = "the threads of the pool cannot start";
    for pbc in [[1, 1, 1], [1, 1, 0], [0, 0, 0]] {
        for cap in [0, want.1] {
            assert_ne!(pairs(xyz, &large, pbc, cap).0, 0, "{pbc:?} {cap}");
            assert_eq!(message(), refused, "{pbc:?} {cap}");
        }
    }
    assert!(ASKED.load(SeqCst) > 0);
    assert_ne!(csr(xyz, &large), 0);
    assert_eq!(message(), refused);
    assert_ne!(nearest(&few, &small).0, 0);
    assert_eq!(message(), refused);
    // With OpenMP a large k-nearest search has a team of its own, not the
    // pool, and goes on with this thread when the team cannot start.
    if cfg!(linkcell_openmp) {
        assert_eq!(nearest(xyz, &large), near);
    } else {
        assert_ne!(nearest(xyz, &large).0, 0);
        assert_eq!(message(), refused);
    }
    assert_eq!(grid(xyz, &large), linkcell::LC_STATUS_NO_THREADS);
    assert_eq!(message(), refused);
    let cell = linkcell::Cell::ortho(large.ax, large.by, large.cz).unwrap();
    let rows = linkcell::pairs_within(xyz, &cell, 4.5, None, None, true);
    assert_eq!(rows.err(), Some(Error::NoThreads));
    let count = linkcell::pairs_within_count(xyz, &cell, 4.5, None, None, true);
    assert_eq!(count, Err(Error::NoThreads));

    // What has no code for it runs on this thread.
    assert_eq!(linkcell::lc_num_threads(), 1);
    assert_eq!(linkcell::lc_team_width(), 1);
    slabs();

    // A caller that asks for one thread, or for a number that cannot start,
    // gets every search on its own.
    for threads in [1, 4] {
        linkcell::lc_set_threads(threads);
        assert_eq!(pairs(xyz, &large, [1; 3], 0), want, "{threads}");
        assert_eq!(pairs(xyz, &large, [1; 3], want.1), want, "{threads}");
        assert_eq!(pairs(xyz, &large, [1, 1, 0], 0), open, "{threads}");
        assert_eq!(csr(xyz, &large), 0, "{threads}");
        assert_eq!(nearest(xyz, &large), near, "{threads}");
        assert_eq!(grid(xyz, &large), 0, "{threads}");
        slabs();
    }
    linkcell::lc_set_threads(0);
    REFUSE.store(false, SeqCst);
}
