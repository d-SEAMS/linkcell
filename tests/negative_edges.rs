//! Shifts of a box with a negative edge, from every C call that returns one.
//!
//! `linkcell.h` counts a shift along the vectors of the `lc_cell` it was
//! given: the pair is `r_j - r_i + S H` apart. The library stores a box with
//! its vectors turned to positive diagonal entries, so a call has to turn the
//! count back. Each row is compared with a scan over the images in the
//! vectors given.

use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::OnceLock;

use linkcell::{lc_cell, lc_pair, lc_row, lc_row_build, lc_row_cursor, lc_row_grid, lc_row_ops};
use linkcell::{pairs_within, pairs_within_pbc, Cell, PbcQuery, RowGrid, VesinOptions};
use minimage::{filter_shifted, FilterOut};

#[cfg(feature = "request")]
#[path = "common/request.rs"]
mod request;

type Lattice = [[f64; 3]; 3];
type Key = (usize, usize, [i32; 3]);

const PPP: [bool; 3] = [true; 3];
/// Short of every edge, and past all of them.
const CUTOFFS: [f64; 2] = [2.6, 7.4];
const EDGES: [f64; 3] = [7.0, 6.1, 5.3];

/// The box with every set of negative edges, with nothing beside the
/// diagonal and with entries that rounding leaves there. The vectors are
/// turned at a size of the entries that depends on the cell, so the last
/// lattice has some that keep it from being a box.
fn lattices() -> Vec<Lattice> {
    let mut out = Vec::new();
    for turned in 0..8usize {
        for beside in [0.0, 1.0e-13, -1.0e-13, 1.0e-9] {
            out.push(std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    if r != c {
                        beside
                    } else if turned >> r & 1 == 1 {
                        -EDGES[r]
                    } else {
                        EDGES[r]
                    }
                })
            }));
        }
    }
    // One entry alone, on either side of the diagonal.
    for (r, c) in [(1, 0), (0, 1), (2, 1)] {
        let mut h = [[-EDGES[0], 0.0, 0.0], [0.0, EDGES[1], 0.0], [0.0; 3]];
        h[2][2] = -EDGES[2];
        h[r][c] = 1.0e-13;
        out.push(h);
    }
    out
}

/// Points in and around the cell.
fn points(h: Lattice, n: usize) -> Vec<[f64; 3]> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let s: [f64; 3] = std::array::from_fn(|_| -0.6 + 2.2 * next());
            std::array::from_fn(|a| (0..3).map(|r| s[r] * h[r][a]).sum())
        })
        .collect()
}

/// `r_j - r_i + S H`.
fn apart(xyz: &[[f64; 3]], h: Lattice, (i, j, s): Key) -> [f64; 3] {
    std::array::from_fn(|a| {
        xyz[j][a] - xyz[i][a] + (0..3).map(|r| f64::from(s[r]) * h[r][a]).sum::<f64>()
    })
}

fn norm2(v: [f64; 3]) -> f64 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

/// The rows within `cutoff`, in order, from a scan over the images.
fn scan(xyz: &[[f64; 3]], h: Lattice, periodic: [bool; 3], cutoff: f64, half: bool) -> Vec<Key> {
    let reach: [i32; 3] = std::array::from_fn(|a| {
        if periodic[a] {
            (cutoff / EDGES[a]).ceil() as i32 + 3
        } else {
            0
        }
    });
    let mut out = Vec::new();
    for i in 0..xyz.len() {
        for j in if half { i } else { 0 }..xyz.len() {
            for a in -reach[0]..=reach[0] {
                for b in -reach[1]..=reach[1] {
                    for c in -reach[2]..=reach[2] {
                        let s = [a, b, c];
                        if i == j && (s == [0; 3] || (half && s > [0; 3])) {
                            continue;
                        }
                        if norm2(apart(xyz, h, (i, j, s))) < cutoff * cutoff {
                            out.push((i, j, s));
                        }
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out
}

/// The rows of a call are those of the scan, each as far apart as it says.
fn assert_rows(
    name: &str,
    xyz: &[[f64; 3]],
    h: Lattice,
    got: &[(Key, f64, Option<[f64; 3]>)],
    want: &[Key],
) {
    assert!(!want.is_empty(), "{name}");
    for &(key, dist2, vector) in got {
        let d = apart(xyz, h, key);
        assert!(
            (norm2(d) - dist2).abs() < 1.0e-9,
            "{name}: row {key:?} is {} apart, not {dist2}, in {h:?}",
            norm2(d)
        );
        if let Some(v) = vector {
            let off = norm2([v[0] - d[0], v[1] - d[1], v[2] - d[2]]);
            assert!(off < 1.0e-18, "{name}: {key:?} has {v:?}, not {d:?}");
        }
    }
    let mut keys: Vec<Key> = got.iter().map(|row| row.0).collect();
    keys.sort_unstable();
    assert_eq!(keys, want, "{name}: {h:?}");
}

fn raw(h: Lattice) -> lc_cell {
    let [a, b, c] = h;
    lc_cell {
        ax: a[0],
        ay: a[1],
        az: a[2],
        bx: b[0],
        by: b[1],
        bz: b[2],
        cx: c[0],
        cy: c[1],
        cz: c[2],
        ox: 0.0,
        oy: 0.0,
        oz: 0.0,
    }
}

/// A search and the rows that a scan finds for it.
struct Case {
    h: Lattice,
    periodic: [bool; 3],
    cutoff: f64,
    xyz: Vec<[f64; 3]>,
    full: Vec<Key>,
    half: Vec<Key>,
}

impl Case {
    fn new(h: Lattice, periodic: [bool; 3], cutoff: f64) -> Self {
        let xyz = points(h, if cutoff < EDGES[2] { 24 } else { 9 });
        let [full, half] = [false, true].map(|half| scan(&xyz, h, periodic, cutoff, half));
        Case {
            h,
            periodic,
            cutoff,
            xyz,
            full,
            half,
        }
    }

    fn each(cases: &[Case], mut check: impl FnMut(&Case, bool, &[Key])) {
        for case in cases {
            check(case, false, &case.full);
            check(case, true, &case.half);
        }
    }
}

/// `check(h, xyz, cutoff, half, want)` for every lattice, with the rows of
/// the scan.
fn each_case(mut check: impl FnMut(Lattice, &[[f64; 3]], f64, bool, &[Key])) {
    static CASES: OnceLock<Vec<Case>> = OnceLock::new();
    let cases = CASES.get_or_init(|| {
        let of = |h| CUTOFFS.map(|cutoff| Case::new(h, PPP, cutoff));
        lattices().into_iter().flat_map(of).collect()
    });
    Case::each(cases, |c, half, want| {
        check(c.h, &c.xyz, c.cutoff, half, want)
    });
}

fn of_pair(row: &lc_pair) -> (Key, f64, Option<[f64; 3]>) {
    ((row.i as usize, row.j as usize, row.shift), row.dist2, None)
}

const PAIR: lc_pair = lc_pair {
    i: -1,
    j: -1,
    shift: [0; 3],
    dist2: 0.0,
};

/// The two atoms of the report: one apart across the face at `x = 0`.
#[test]
fn two_atoms_across_a_negative_edge() {
    let cell = raw([[-10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
    let xyz = [[-0.5, 0.0, 0.0], [-9.5, 0.0, 0.0]];
    let mut out = [PAIR; 2];
    let mut count = 0;
    let rc = unsafe {
        linkcell::lc_pairs_within_rows(
            xyz.as_ptr().cast(),
            2,
            &cell,
            2.0,
            ptr::null(),
            0.0,
            1,
            out.as_mut_ptr(),
            2,
            &mut count,
        )
    };
    assert_eq!((rc, count), (0, 1));
    assert_eq!((out[0].i, out[0].j, out[0].shift), (0, 1, [-1, 0, 0]));
    assert!((out[0].dist2 - 1.0).abs() < 1.0e-12);
}

/// With a buffer at once, and after a query that keeps its search.
#[test]
fn lc_pairs_within_counts_the_vectors_given() {
    each_case(|h, xyz, cutoff, half, want| {
        let cell = raw(h);
        for query in [false, true] {
            let cap = want.len() + 3;
            let (mut i, mut j) = (vec![0 as c_int; cap], vec![0 as c_int; cap]);
            let (mut s, mut d) = (vec![0 as c_int; 3 * cap], vec![0.0; cap]);
            let mut count = 0;
            let mut call = |i: *mut c_int, j: *mut c_int, s: *mut c_int, d: *mut f64, cap| {
                let rc = unsafe {
                    linkcell::lc_pairs_within(
                        xyz.as_ptr().cast(),
                        xyz.len(),
                        &cell,
                        cutoff,
                        ptr::null(),
                        0.0,
                        c_int::from(half),
                        i,
                        j,
                        s,
                        d,
                        cap,
                        &mut count,
                    )
                };
                assert_eq!((rc, count), (0, want.len()));
            };
            if query {
                let (none, no_d) = (ptr::null_mut(), ptr::null_mut());
                call(none, none, none, no_d, 0);
            }
            let (pi, pj) = (i.as_mut_ptr(), j.as_mut_ptr());
            call(pi, pj, s.as_mut_ptr(), d.as_mut_ptr(), cap);
            let rows: Vec<_> = (0..want.len())
                .map(|t| {
                    let shift = [s[3 * t], s[3 * t + 1], s[3 * t + 2]];
                    ((i[t] as usize, j[t] as usize, shift), d[t], None)
                })
                .collect();
            assert_rows("lc_pairs_within", xyz, h, &rows, want);
        }
    });
}

#[test]
fn lc_pairs_within_rows_counts_the_vectors_given() {
    each_case(|h, xyz, cutoff, half, want| {
        let cell = raw(h);
        for query in [false, true] {
            let mut out = vec![PAIR; want.len()];
            let mut count = 0;
            let mut call = |out: *mut lc_pair, cap| {
                let rc = unsafe {
                    linkcell::lc_pairs_within_rows(
                        xyz.as_ptr().cast(),
                        xyz.len(),
                        &cell,
                        cutoff,
                        ptr::null(),
                        0.0,
                        c_int::from(half),
                        out,
                        cap,
                        &mut count,
                    )
                };
                assert_eq!((rc, count), (0, want.len()));
            };
            if query {
                call(ptr::null_mut(), 0);
            }
            call(out.as_mut_ptr(), want.len());
            let rows: Vec<_> = out.iter().map(of_pair).collect();
            assert_rows("lc_pairs_within_rows", xyz, h, &rows, want);
        }
    });
}

fn pbc_rows(
    xyz: &[[f64; 3]],
    h: Lattice,
    periodic: [bool; 3],
    cutoff: f64,
    half: bool,
    query: bool,
) -> Vec<lc_pair> {
    let cell = raw(h);
    let pbc = periodic.map(c_int::from);
    let mut out: Vec<lc_pair> = Vec::new();
    let mut count = 0;
    let mut call = |out: *mut lc_pair, cap| unsafe {
        linkcell::lc_pairs_within_pbc(
            xyz.as_ptr().cast(),
            xyz.len(),
            &cell,
            pbc.as_ptr(),
            cutoff,
            ptr::null(),
            0.0,
            c_int::from(half),
            0,
            0,
            out,
            cap,
            &mut count,
        )
    };
    if query {
        assert_eq!(call(ptr::null_mut(), 0), 0);
    }
    out.resize(20_000, PAIR);
    assert_eq!(call(out.as_mut_ptr(), out.len()), 0);
    out.truncate(count);
    out
}

#[test]
fn lc_pairs_within_pbc_counts_the_vectors_given() {
    each_case(|h, xyz, cutoff, half, want| {
        for query in [false, true] {
            let rows = pbc_rows(xyz, h, PPP, cutoff, half, query);
            let rows: Vec<_> = rows.iter().map(of_pair).collect();
            assert_rows("lc_pairs_within_pbc", xyz, h, &rows, want);
        }
    });
}

const MIXED: [[bool; 3]; 6] = [
    [true, true, false],
    [true, false, true],
    [false, true, true],
    [true, false, false],
    [false, true, false],
    [false, false, true],
];

/// The lattices for `periodic`. An open vector is replaced before the
/// search, so a cell whose only slant is along it is a box after all.
fn open_lattices(periodic: [bool; 3]) -> Vec<Lattice> {
    let mut out = lattices();
    for turned in 1..8usize {
        let mut h = [[0.0; 3]; 3];
        for r in 0..3 {
            h[r][r] = if turned >> r & 1 == 1 {
                -EDGES[r]
            } else {
                EDGES[r]
            };
            if !periodic[r] {
                h[r][(r + 1) % 3] = 3.0;
            }
        }
        out.push(h);
    }
    out
}

/// [`each_case`] with open axes.
fn each_open_case(mut check: impl FnMut(Lattice, &[[f64; 3]], [bool; 3], f64, bool, &[Key])) {
    static CASES: OnceLock<Vec<Case>> = OnceLock::new();
    let cases = CASES.get_or_init(|| {
        let mut out = Vec::new();
        for periodic in MIXED {
            for h in open_lattices(periodic) {
                out.extend(CUTOFFS.map(|cutoff| Case::new(h, periodic, cutoff)));
            }
        }
        out
    });
    Case::each(cases, |c, half, want| {
        check(c.h, &c.xyz, c.periodic, c.cutoff, half, want)
    });
}

#[test]
fn lc_pairs_within_pbc_with_open_axes_counts_the_vectors_given() {
    each_open_case(|h, xyz, periodic, cutoff, half, want| {
        for query in [false, true] {
            let rows = pbc_rows(xyz, h, periodic, cutoff, half, query);
            let rows: Vec<_> = rows.iter().map(of_pair).collect();
            assert_rows("lc_pairs_within_pbc, open", xyz, h, &rows, want);
        }
    });
}

/// The CSR call returns no shift: its columns and nearest distances are
/// those of the scan.
#[test]
fn lc_pairs_within_csr_has_the_rows_of_the_lattice() {
    each_case(|h, xyz, cutoff, half, want| {
        let cell = raw(h);
        let n = xyz.len();
        let (mut offsets, mut cols) = (vec![0 as c_int; n + 1], vec![0 as c_int; n * n]);
        let mut d2 = vec![0.0; n * n];
        let (mut need_offsets, mut need_cols) = (0, 0);
        let rc = unsafe {
            linkcell::lc_pairs_within_csr(
                xyz.as_ptr().cast(),
                n,
                &cell,
                ptr::null(),
                cutoff,
                ptr::null(),
                0.0,
                c_int::from(half),
                offsets.as_mut_ptr(),
                offsets.len(),
                cols.as_mut_ptr(),
                d2.as_mut_ptr(),
                cols.len(),
                &mut need_offsets,
                &mut need_cols,
            )
        };
        assert_eq!(rc, 0);
        let mut nearest = std::collections::BTreeMap::new();
        for &key in want.iter().filter(|key| key.0 != key.1) {
            let d = norm2(apart(xyz, h, key));
            let least = nearest.entry((key.0, key.1)).or_insert(d);
            *least = d.min(*least);
        }
        let mut got = Vec::new();
        for i in 0..n {
            for t in offsets[i] as usize..offsets[i + 1] as usize {
                got.push(((i, cols[t] as usize), d2[t]));
            }
        }
        assert_eq!(got.len(), nearest.len());
        for ((pair, d), (want_pair, want_d)) in got.into_iter().zip(nearest) {
            assert_eq!(pair, want_pair);
            assert!((d - want_d).abs() < 1.0e-9);
        }
    });
}

fn ops() -> lc_row_ops {
    let mut ops: lc_row_ops = unsafe { std::mem::zeroed() };
    ops.size = std::mem::size_of::<lc_row_ops>() as u32;
    assert_eq!(unsafe { linkcell::lc_row_ops_get(&mut ops) }, 0);
    ops
}

type Seen = Vec<(Key, f64, Option<[f64; 3]>)>;

fn of_row(row: &lc_row) -> (Key, f64, Option<[f64; 3]>) {
    (
        (row.i as usize, row.j as usize, row.shift),
        row.dist2,
        Some(row.vector),
    )
}

unsafe extern "C" fn collect(user: *mut c_void, row: *const lc_row) -> i32 {
    unsafe { (*user.cast::<Seen>()).push(of_row(&*row)) };
    0
}

/// The rows that `walk(callback data)` visits.
fn seen(walk: impl FnOnce(*mut c_void) -> i32) -> Seen {
    let mut rows = Seen::new();
    assert_eq!(walk((&mut rows as *mut Seen).cast()), 0);
    rows
}

fn build_args(xyz: &[[f64; 3]], cell: &lc_cell, periodic: [bool; 3], cutoff: f64) -> lc_row_build {
    lc_row_build {
        size: std::mem::size_of::<lc_row_build>() as u32,
        boundary: linkcell::LC_BOUNDARY_STRICT,
        xyz: xyz.as_ptr().cast(),
        n: xyz.len() as u64,
        cell,
        mask: ptr::null(),
        cutoff,
        skin: 0.0,
        bin_edge: 0.0,
        periodic: periodic.map(i32::from),
        exclude_self_images: 0,
    }
}

struct Grid(*mut lc_row_grid);

impl Drop for Grid {
    fn drop(&mut self) {
        unsafe { ops().free.unwrap()(self.0) };
    }
}

fn grid(xyz: &[[f64; 3]], h: Lattice, periodic: [bool; 3], cutoff: f64) -> Grid {
    let cell = raw(h);
    let mut out = ptr::null_mut();
    let args = build_args(xyz, &cell, periodic, cutoff);
    assert_eq!(unsafe { ops().build.unwrap()(&args, &mut out) }, 0);
    Grid(out)
}

fn all_rows(grid: &Grid, n: usize, half: bool) -> Seen {
    let rows = ops().rows.unwrap();
    let half = i32::from(half);
    seen(|user| unsafe { rows(grid.0, 0, n as u64, half, Some(collect), user) })
}

/// The rows of `call(i, callback data)` for every point `i`.
fn by_point(n: usize, call: impl Fn(u64, *mut c_void) -> i32) -> Seen {
    (0..n as u64)
        .flat_map(|i| seen(|user| call(i, user)))
        .collect()
}

/// `check(name, lattice, points, grid, cutoff, half, want)` for the kept
/// grid of every lattice, without and with open axes.
fn each_grid(
    mut check: impl FnMut(&str, Lattice, &[[f64; 3]], [bool; 3], &Grid, f64, bool, &[Key]),
) {
    each_case(|h, xyz, cutoff, half, want| {
        let grid = grid(xyz, h, PPP, cutoff);
        check("periodic", h, xyz, PPP, &grid, cutoff, half, want);
    });
    each_open_case(|h, xyz, periodic, cutoff, half, want| {
        let grid = grid(xyz, h, periodic, cutoff);
        check("open", h, xyz, periodic, &grid, cutoff, half, want);
    });
}

#[test]
fn rows_counts_the_vectors_given() {
    each_grid(|name, h, xyz, _, grid, _, half, want| {
        assert_rows(name, xyz, h, &all_rows(grid, xyz.len(), half), want);
    });
}

/// The rows by index stay in ascending order of the shift that is returned.
#[test]
fn rows_by_index_counts_the_vectors_given_in_order() {
    let walk = ops().rows_by_index.unwrap();
    each_grid(|name, h, xyz, _, grid, _, half, want| {
        let (n, half) = (xyz.len() as u64, i32::from(half));
        let rows = seen(|user| unsafe { walk(grid.0, 0, n, half, Some(collect), user) });
        assert_rows(name, xyz, h, &rows, want);
        assert!(rows.windows(2).all(|w| w[0].0 < w[1].0), "{name}: {h:?}");
    });
}

#[test]
fn point_counts_the_vectors_given() {
    let point = ops().point.unwrap();
    each_grid(|name, h, xyz, _, grid, _, half, want| {
        let half = i32::from(half);
        let rows = by_point(xyz.len(), |i, user| unsafe {
            point(grid.0, i, half, Some(collect), user)
        });
        assert_rows(name, xyz, h, &rows, want);
    });
}

#[test]
fn fill_counts_the_vectors_given() {
    let (cursor, fill) = (ops().cursor.unwrap(), ops().fill.unwrap());
    each_grid(|name, h, xyz, _, grid, _, half, want| {
        let n = xyz.len() as u64;
        let mut at = lc_row_cursor::default();
        let half = i32::from(half);
        assert_eq!(unsafe { cursor(grid.0, 0, half, &mut at) }, 0);
        let mut rows = Seen::new();
        let mut block: [lc_row; 7] = unsafe { std::mem::zeroed() };
        while at.point < n {
            let mut count = 0;
            let rc = unsafe { fill(grid.0, &mut at, n, block.as_mut_ptr(), 7, &mut count) };
            assert_eq!(rc, 0);
            rows.extend(block[..count as usize].iter().map(of_row));
        }
        assert_rows(name, xyz, h, &rows, want);
    });
}

/// A grid that is kept takes the signs of each new cell.
#[test]
fn update_takes_the_signs_of_the_new_cell() {
    let update = ops().update.unwrap();
    for (periodic, cutoff) in [(PPP, 2.6), (PPP, 7.4), ([true, false, true], 7.4)] {
        let xyz = points(lattices()[0], 9);
        let mut kept = None;
        for h in lattices() {
            let cell = raw(h);
            let args = build_args(&xyz, &cell, periodic, cutoff);
            match &kept {
                None => kept = Some(grid(&xyz, h, periodic, cutoff)),
                Some(Grid(handle)) => assert_eq!(unsafe { update(*handle, &args) }, 0),
            }
            for half in [false, true] {
                let want = scan(&xyz, h, periodic, cutoff, half);
                let rows = all_rows(kept.as_ref().unwrap(), xyz.len(), half);
                assert_rows("update", &xyz, h, &rows, &want);
            }
        }
    }
}

#[cfg(feature = "request")]
#[test]
fn build_request_counts_the_vectors_given() {
    let build = ops().build_request.unwrap();
    let check = |h: Lattice, xyz: &[[f64; 3]], periodic, cutoff, half: bool, want: &[Key]| {
        let n = xyz.len() as u32;
        let flat = std::array::from_fn(|k| h[k / 3][k % 3]);
        let bytes = request::request_words(cutoff, 0.0, 0, !half, false, periodic, flat, n);
        let args = linkcell::lc_row_request {
            size: std::mem::size_of::<linkcell::lc_row_request>() as u32,
            reserved: 0,
            xyz: xyz.as_ptr().cast(),
            n: u64::from(n),
            mask: ptr::null(),
            request: bytes.as_ptr(),
            request_len: bytes.len() as u64,
        };
        let (mut out, mut out_half) = (ptr::null_mut(), -1);
        assert_eq!(unsafe { build(&args, &mut out_half, &mut out) }, 0);
        let rows = all_rows(&Grid(out), xyz.len(), half);
        assert_rows("build_request", xyz, h, &rows, want);
    };
    each_case(|h, xyz, cutoff, half, want| check(h, xyz, PPP, cutoff, half, want));
    each_open_case(|h, xyz, periodic, cutoff, half, want| {
        check(h, xyz, periodic, cutoff, half, want)
    });
}

/// `r` of the rows wanted at the grid's cutoff, for the calls that take a
/// shorter one.
fn nearer(xyz: &[[f64; 3]], h: Lattice, want: &[Key], r: f64) -> Vec<Key> {
    want.iter()
        .copied()
        .filter(|&key| norm2(apart(xyz, h, key)) < r * r)
        .collect()
}

#[test]
fn lc_row_point_within_counts_the_vectors_given() {
    each_grid(|name, h, xyz, _, grid, cutoff, half, want| {
        let (r, half) = (0.8 * cutoff, i32::from(half));
        let rows = by_point(xyz.len(), |i, user| unsafe {
            linkcell::lc_row_point_within(grid.0, i, r, half, Some(collect), user)
        });
        assert_rows(name, xyz, h, &rows, &nearer(xyz, h, want, r));
    });
}

#[test]
fn lc_row_point_shell_counts_the_vectors_given() {
    each_grid(|name, h, xyz, _, grid, cutoff, half, want| {
        let (inner, half) = (0.5 * cutoff, i32::from(half));
        let rows = by_point(xyz.len(), |i, user| unsafe {
            let inner2 = inner * inner;
            linkcell::lc_row_point_shell(grid.0, i, inner2, cutoff, half, Some(collect), user)
        });
        let near = nearer(xyz, h, want, inner);
        let mut want = want.to_vec();
        want.retain(|key| near.binary_search(key).is_err());
        assert_rows(name, xyz, h, &rows, &want);
    });
}

/// A box wide enough to be cut by every point within the cutoff.
const WIDE: ([f64; 3], [f64; 3]) = ([-50.0; 3], [50.0; 3]);

#[test]
fn lc_row_point_clip_counts_the_vectors_given() {
    let (lo, hi) = WIDE;
    each_grid(|name, h, xyz, _, grid, _, half, want| {
        let half = i32::from(half);
        let rows = by_point(xyz.len(), |i, user| unsafe {
            let visit = Some(collect as _);
            linkcell::lc_row_point_clip(grid.0, i, half, lo.as_ptr(), hi.as_ptr(), visit, user)
        });
        assert_rows(name, xyz, h, &rows, want);
    });
}

#[test]
fn lc_row_point_within_clip_counts_the_vectors_given() {
    let (lo, hi) = (WIDE.0.as_ptr(), WIDE.1.as_ptr());
    each_grid(|name, h, xyz, _, grid, cutoff, half, want| {
        let (r, half) = (0.8 * cutoff, i32::from(half));
        let rows = by_point(xyz.len(), |i, user| unsafe {
            let visit = Some(collect as _);
            linkcell::lc_row_point_within_clip(grid.0, i, r, half, lo, hi, visit, user)
        });
        assert_rows(name, xyz, h, &rows, &nearer(xyz, h, want, r));
    });
}

#[test]
fn lc_row_point_shell_clip_counts_the_vectors_given() {
    let (lo, hi) = (WIDE.0.as_ptr(), WIDE.1.as_ptr());
    each_grid(|name, h, xyz, _, grid, cutoff, half, want| {
        let half = i32::from(half);
        let rows = by_point(xyz.len(), |i, user| unsafe {
            let visit = Some(collect as _);
            linkcell::lc_row_point_shell_clip(grid.0, i, 0.0, cutoff, half, lo, hi, visit, user)
        });
        assert_rows(name, xyz, h, &rows, want);
    });
}

/// `VesinDevice` and `VesinNeighborList` of `linkcell_vesin.h`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Device {
    kind: i32,
    device_id: i32,
}

#[repr(C)]
struct List {
    length: usize,
    device: Device,
    pairs: *mut [usize; 2],
    shifts: *mut [i32; 3],
    distances: *mut f64,
    vectors: *mut [f64; 3],
    opaque: *mut c_void,
}

extern "C" {
    fn lc_vesin_neighbors(
        points: *const [f64; 3],
        n_points: usize,
        box_: *const Lattice,
        periodic: *const [bool; 3],
        device: Device,
        options: VesinOptions,
        neighbors: *mut List,
        error_message: *mut *const std::ffi::c_char,
    ) -> i32;
    fn lc_vesin_free(neighbors: *mut List);
}

/// One list serves every lattice, so its kept rows meet edges that change
/// their sign from one call to the next.
#[test]
fn lc_vesin_neighbors_counts_the_vectors_given() {
    for skin in [0.0, 0.4] {
        for padded_to in [0usize, 400] {
            let mut list: List = unsafe { std::mem::zeroed() };
            each_case(|h, xyz, cutoff, half, want| {
                if padded_to > 0 && half {
                    return;
                }
                let mut opt = VesinOptions::cpu(cutoff, !half, skin, 1, true, true, true);
                opt.padded_to = padded_to;
                let mut message = ptr::null();
                let device = Device {
                    kind: 1,
                    device_id: 0,
                };
                let rc = unsafe {
                    lc_vesin_neighbors(
                        xyz.as_ptr(),
                        xyz.len(),
                        &h,
                        &PPP,
                        device,
                        opt,
                        &mut list,
                        &mut message,
                    )
                };
                assert_eq!(rc, 0);
                let rows: Seen = (0..list.length)
                    .map(|t| unsafe {
                        let [i, j] = *list.pairs.add(t);
                        let d = *list.distances.add(t);
                        let key = (i, j, *list.shifts.add(t));
                        (key, d * d, Some(*list.vectors.add(t)))
                    })
                    .filter(|row| row.0 .1 != usize::MAX)
                    .collect();
                assert_rows("lc_vesin_neighbors", xyz, h, &rows, want);
            });
            unsafe { lc_vesin_free(&mut list) };
        }
    }
}

/// In Rust a shift counts the vectors the [`Cell`] holds. With an open axis
/// the search builds its own cell, which may store one the other way round.
#[test]
fn a_rust_shift_counts_the_vectors_of_the_cell() {
    each_open_case(|h, xyz, periodic, cutoff, half, _| {
        let cell = Cell::from_vectors(h[0], h[1], h[2], [0.0; 3]).unwrap();
        let want = scan(xyz, cell.h(), periodic, cutoff, half);
        let query = PbcQuery::new(periodic, cutoff).half(half);
        let rows: Seen = pairs_within_pbc(xyz, &cell, &query)
            .unwrap()
            .iter()
            .map(|p| ((p.i, p.j, p.shift), p.dist2, None))
            .collect();
        assert_rows("pairs_within_pbc", xyz, cell.h(), &rows, &want);
        let mut rows = Seen::new();
        let grid = RowGrid::build(xyz, &cell, &query).unwrap();
        grid.for_rows(0..xyz.len(), half, |r| {
            rows.push(((r.i, r.j, r.shift), r.dist2, Some(r.vector)))
        })
        .unwrap();
        assert_rows("RowGrid", xyz, cell.h(), &rows, &want);
    });
}

/// How many rows `minimage::filter_shifted` keeps when it gets their shifts as
/// they are.
fn kept_by_minimage(cell: &Cell, xyz: &[[f64; 3]], rows: &[(Key, f64)], cutoff: f64) -> usize {
    let i: Vec<u32> = rows.iter().map(|((i, ..), _)| *i as u32).collect();
    let j: Vec<u32> = rows.iter().map(|((_, j, _), _)| *j as u32).collect();
    let shift: Vec<[i32; 3]> = rows.iter().map(|((.., s), _)| *s).collect();
    let mut out = FilterOut::default();
    filter_shifted(cell, xyz, &i, &j, &shift, cutoff * cutoff, false, &mut out).unwrap();
    out.i.len()
}

#[test]
fn minimage_keeps_the_pair_across_a_negative_edge() {
    let cell = Cell::from_vectors(
        [-10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
        [0.0; 3],
    )
    .unwrap();
    let xyz = [[-0.5, 5.0, 5.0], [-9.5, 5.0, 5.0]];
    let rows: Vec<(Key, f64)> = pairs_within(&xyz, &cell, 2.0, None, None, true)
        .unwrap()
        .iter()
        .map(|p| ((p.i, p.j, p.shift), p.dist2))
        .collect();
    assert_eq!(rows.len(), 1);
    assert_eq!(kept_by_minimage(&cell, &xyz, &rows, 2.0), 1);
}

/// The rule of every Rust row, over random cells: `r_j - r_i` plus
/// [`Cell::lattice_shift`] of the shift is as long as the row says. The
/// rows are also those of a scan, so none is missing.
#[test]
fn every_rust_row_fits_lattice_shift() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let masks = [PPP].into_iter().cycle().take(2).chain(MIXED);
    let masks: Vec<[bool; 3]> = masks.collect();
    // Cells whose negative edge is kept as given, and those where it is not.
    let (mut kept, mut turned) = (0, 0);
    for case in 0..960 {
        let periodic = masks[case % masks.len()];
        let slant = case / masks.len() % 5;
        let mut h = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                let size = if r == c {
                    3.0 + 5.0 * next()
                } else {
                    match slant {
                        0 => 0.0,
                        1 => 2.0e-13 * next(),
                        // The vector of the open axis alone, up to steep.
                        2 if !periodic[r] => 12.0 * next(),
                        2 => 0.0,
                        // The periodic vectors towards the open axis alone.
                        3 if periodic[r] && !periodic[c] => 3.0 * next(),
                        3 => 0.0,
                        _ => 2.0 * next(),
                    }
                };
                h[r][c] = if next() < 0.5 { -size } else { size };
            }
        }
        let Ok(cell) = Cell::from_vectors(h[0], h[1], h[2], [0.0; 3]) else {
            continue;
        };
        if (0..3).any(|a| periodic[a] && h[a][a] < 0.0) {
            if cell.h() == h {
                kept += 1;
            } else {
                turned += 1;
            }
        }
        let xyz: Vec<[f64; 3]> = (0..8)
            .map(|_| std::array::from_fn(|_| -6.0 + 12.0 * next()))
            .collect();
        let cutoff = 2.0 + 5.0 * next();

        let ends = |(i, j, s): Key| {
            let t = cell.lattice_shift(s[0], s[1], s[2]);
            std::array::from_fn(|a| xyz[j][a] - xyz[i][a] + t[a])
        };
        let reach = images_within(cell.h(), periodic, cutoff + 12.0 * 3.0f64.sqrt());
        for half in [false, true] {
            let mut want = Vec::new();
            for i in 0..xyz.len() {
                for j in if half { i } else { 0 }..xyz.len() {
                    for a in -reach[0]..=reach[0] {
                        for b in -reach[1]..=reach[1] {
                            for c in -reach[2]..=reach[2] {
                                let s = [a, b, c];
                                if i == j && (s == [0; 3] || (half && s > [0; 3])) {
                                    continue;
                                }
                                if norm2(ends((i, j, s))) < cutoff * cutoff {
                                    want.push((i, j, s));
                                }
                            }
                        }
                    }
                }
            }
            let query = PbcQuery::new(periodic, cutoff).half(half);
            let mut calls = vec![("pairs_within_pbc", Vec::new()), ("RowGrid", Vec::new())];
            for p in pairs_within_pbc(&xyz, &cell, &query).unwrap() {
                calls[0].1.push(((p.i, p.j, p.shift), p.dist2));
            }
            let grid = RowGrid::build(&xyz, &cell, &query).unwrap();
            grid.for_rows(0..xyz.len(), half, |r| {
                calls[1].1.push(((r.i, r.j, r.shift), r.dist2));
            })
            .unwrap();
            if periodic == PPP {
                let rows = pairs_within(&xyz, &cell, cutoff, None, None, half).unwrap();
                let rows = rows.iter().map(|p| ((p.i, p.j, p.shift), p.dist2));
                calls.push(("pairs_within", rows.collect()));
            }
            for (name, rows) in calls {
                assert_eq!(
                    kept_by_minimage(&cell, &xyz, &rows, cutoff),
                    rows.len(),
                    "minimage drops rows of {name} in {h:?} {periodic:?}"
                );
                for &(key, dist2) in &rows {
                    let d2 = norm2(ends(key));
                    assert!(
                        (d2 - dist2).abs() < 1.0e-9,
                        "{name}: row {key:?} is {d2} apart, not {dist2}, in {h:?} {periodic:?}"
                    );
                }
                let mut keys: Vec<Key> = rows.iter().map(|row| row.0).collect();
                keys.sort_unstable();
                assert_eq!(keys, want, "{name}: {h:?} {periodic:?} {cutoff}");
            }
        }
    }
    assert!(kept > 100 && turned > 100, "{kept} kept, {turned} turned");
}

/// The most images of a periodic axis that reach a point `far` away: `far`
/// over the length of its vector across the other periodic ones.
fn images_within(h: Lattice, periodic: [bool; 3], far: f64) -> [i32; 3] {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let less = |v: [f64; 3], along: [f64; 3]| -> [f64; 3] {
        let t = dot(v, along) / norm2(along);
        std::array::from_fn(|a| v[a] - t * along[a])
    };
    std::array::from_fn(|axis| {
        if !periodic[axis] {
            return 0;
        }
        let others: Vec<[f64; 3]> = (0..3)
            .filter(|&r| r != axis && periodic[r])
            .map(|r| h[r])
            .collect();
        let across = match others[..] {
            [] => h[axis],
            [b] => less(h[axis], b),
            [b, c, ..] => less(less(h[axis], b), less(c, b)),
        };
        (far / norm2(across).sqrt()).ceil() as i32
    })
}
