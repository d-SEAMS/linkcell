//! A C count query of very many pairs takes no memory for them, and the fill
//! after it finds the same rows as one after a count that is kept.

use std::alloc::{GlobalAlloc, Layout, System};
use std::os::raw::c_int;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use linkcell::{lc_cell, lc_pair};

static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// The system allocator, with the bytes held and the most held at once.
struct Counted;

// Safety: every call goes to `System` unchanged.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), Relaxed) + layout.size();
        PEAK.fetch_max(held, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counted = Counted;

/// Bytes `work` held at its peak beyond those held before it.
fn peak(work: impl FnOnce()) -> usize {
    let before = HELD.load(Relaxed);
    PEAK.store(before, Relaxed);
    work();
    PEAK.load(Relaxed) - before
}

/// Four points in a cube of `edge`.
fn cube(edge: f64) -> ([f64; 12], lc_cell) {
    let at = [0.1, 0.2, 0.3, 0.6, 0.7, 0.2, 0.3, 0.9, 0.8, 0.8, 0.4, 0.6];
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
    (at.map(|v| v * edge), cell)
}

const EMPTY: lc_pair = lc_pair {
    i: -1,
    j: -1,
    shift: [0; 3],
    dist2: -1.0,
};

/// The calls that count with a null buffer.
#[derive(Clone, Copy, Debug)]
enum Call {
    Columns,
    Rows,
    Pbc([c_int; 3]),
}

/// `call` with `out`, or a query without it. The row count.
fn pairs(call: Call, edge: f64, cutoff: f64, half: c_int, out: Option<&mut Vec<lc_pair>>) -> usize {
    let (xyz, cell) = cube(edge);
    let (xyz, n, mask) = (xyz.as_ptr(), 4, ptr::null());
    let (to, cap) = out.map_or((ptr::null_mut(), 0), |out| (out.as_mut_ptr(), out.len()));
    let mut count = 0;
    let rc = unsafe {
        match call {
            Call::Columns => {
                assert!(to.is_null());
                let none = ptr::null_mut::<c_int>();
                linkcell::lc_pairs_within(
                    xyz,
                    n,
                    &cell,
                    cutoff,
                    mask,
                    0.0,
                    half,
                    none,
                    none,
                    none,
                    ptr::null_mut(),
                    0,
                    &mut count,
                )
            }
            Call::Rows => linkcell::lc_pairs_within_rows(
                xyz, n, &cell, cutoff, mask, 0.0, half, to, cap, &mut count,
            ),
            Call::Pbc(pbc) => linkcell::lc_pairs_within_pbc(
                xyz,
                n,
                &cell,
                pbc.as_ptr(),
                cutoff,
                mask,
                0.0,
                half,
                0,
                0,
                to,
                cap,
                &mut count,
            ),
        }
    };
    assert_eq!(rc, 0, "{call:?}");
    count
}

#[test]
fn a_count_takes_no_memory_for_its_pairs() {
    let (slab, whole) = ([1, 1, 0], [1; 3]);
    // Half lists of 15 and 2 million pairs. Their hits would take 240 MB
    // there and, with their rows, 200 MB here.
    for (call, edge, cutoff) in [
        (Call::Columns, 0.13, 10.0),
        (Call::Rows, 0.13, 10.0),
        (Call::Pbc(whole), 0.13, 10.0),
        (Call::Pbc(slab), 0.035, 10.0),
    ] {
        for threads in [1, 4] {
            linkcell::lc_set_threads(threads);
            let mut count = 0;
            let bytes = peak(|| count = pairs(call, edge, cutoff, 1, None));
            assert!(count > 2_000_000, "{call:?}: {count} pairs");
            assert!(
                bytes < 110 << 20,
                "{call:?} on {threads}: {count} pairs in {} MB",
                bytes >> 20
            );
        }
    }
    linkcell::lc_set_threads(1);

    // The fill after a count too long to keep, and after one that is kept.
    for edge in [0.2, 0.9] {
        for call in [Call::Rows, Call::Pbc(whole)] {
            // The search before this one is dropped.
            pairs(call, 5.0, 1.0, 1, None);
            let count = pairs(call, edge, 10.0, 1, None);
            let mut rows = vec![EMPTY; count];
            assert_eq!(pairs(call, edge, 10.0, 1, Some(&mut rows)), count);
            let (xyz, cell) = cube(edge);
            let xyz: Vec<[f64; 3]> = xyz.chunks(3).map(|p| [p[0], p[1], p[2]]).collect();
            let cell = linkcell::Cell::ortho(cell.ax, cell.by, cell.cz).unwrap();
            let want = linkcell::pairs_within(&xyz, &cell, 10.0, None, None, true).unwrap();
            assert_eq!(want.len(), count);
            let same = rows.iter().zip(&want).all(|(row, want)| {
                (row.i as usize, row.j as usize) == (want.i, want.j)
                    && row.shift == want.shift
                    && row.dist2.to_bits() == want.dist2.to_bits()
            });
            assert!(same, "{call:?} at {edge}");
        }
    }
    linkcell::lc_set_threads(0);
}
