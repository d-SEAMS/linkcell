//! Rows read from a kept grid: every row against the pair list, on
//! orthorhombic, triclinic, skewed, open, and mixed cells, over split
//! ranges, from several threads, and through the C ABI.

use std::ops::ControlFlow;

use linkcell::{
    pairs_within, pairs_within_pbc, Cell, Error, Pair, PbcQuery, Row as Entry, RowCursor, RowGrid,
};

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` points with fractional coordinates drawn from `[lo, hi)` of the
/// lattice `h`, so a range past `[0, 1)` leaves points outside the cell.
fn points(h: [[f64; 3]; 3], n: usize, lo: f64, hi: f64, seed: u64) -> Vec<[f64; 3]> {
    let mut next = rng(seed);
    (0..n)
        .map(|_| {
            let s = [
                lo + (hi - lo) * next(),
                lo + (hi - lo) * next(),
                lo + (hi - lo) * next(),
            ];
            std::array::from_fn(|a| s[0] * h[0][a] + s[1] * h[1][a] + s[2] * h[2][a])
        })
        .collect()
}

fn ortho(lx: f64, ly: f64, lz: f64) -> [[f64; 3]; 3] {
    [[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz]]
}

/// A lower-triangular cell of edge `edge` with tilts `tilt * edge`.
fn tilted(edge: f64, tilt: [f64; 3]) -> [[f64; 3]; 3] {
    [
        [edge, 0.0, 0.0],
        [tilt[0] * edge, edge, 0.0],
        [tilt[1] * edge, tilt[2] * edge, edge],
    ]
}

/// A cell with no zero entry and no axis along a Cartesian one.
fn skewed(edge: f64) -> [[f64; 3]; 3] {
    [
        [edge, 0.21 * edge, -0.13 * edge],
        [-0.34 * edge, 0.93 * edge, 0.17 * edge],
        [0.27 * edge, -0.41 * edge, 1.08 * edge],
    ]
}

fn cell_of(h: [[f64; 3]; 3]) -> Cell {
    Cell::from_vectors(h[0], h[1], h[2], [0.0; 3]).unwrap()
}

type Row = (usize, usize, [i32; 3], u64);

/// Name, lattice, point count, fractional range, cutoff, and bin edge.
type PeriodicCase = (
    &'static str,
    [[f64; 3]; 3],
    usize,
    (f64, f64),
    f64,
    Option<f64>,
);

/// Name, lattice, and periodic axes.
type ThreadCase = (&'static str, [[f64; 3]; 3], [bool; 3]);

fn entry_key(row: &Entry) -> Row {
    (row.i, row.j, row.shift, row.dist2.to_bits())
}

fn key(pair: &Pair) -> Row {
    (pair.i, pair.j, pair.shift, pair.dist2.to_bits())
}

/// The rows of `0..n` in visit order.
fn visited(grid: &RowGrid, half: bool) -> Vec<Row> {
    let mut rows = Vec::new();
    grid.for_rows(0..grid.points(), half, |row| rows.push(entry_key(row)))
        .unwrap();
    rows
}

fn query_of(
    periodic: [bool; 3],
    cutoff: f64,
    mask: Option<&[bool]>,
    hint: Option<f64>,
    closed: bool,
    no_self: bool,
) -> PbcQuery<'_> {
    PbcQuery::new(periodic, cutoff)
        .mask(mask)
        .cell_hint(hint)
        .closed(closed)
        .exclude_self_images(no_self)
}

/// The grid's rows, half and full, are the pair list's rows: the same
/// sources, targets, and shifts, and the same bits in every distance.
/// Split ranges, single points, and the whole range visit each row with
/// the same entries in the same order. Returns the full row count.
#[allow(clippy::too_many_arguments)]
fn assert_rows(
    name: &str,
    xyz: &[[f64; 3]],
    cell: &Cell,
    periodic: [bool; 3],
    cutoff: f64,
    mask: Option<&[bool]>,
    hint: Option<f64>,
    closed: bool,
    no_self: bool,
) -> usize {
    let query = query_of(periodic, cutoff, mask, hint, closed, no_self);
    let grid = RowGrid::build(xyz, cell, &query).unwrap();
    assert_eq!(grid.points(), xyz.len(), "{name}");
    assert_eq!(grid.cutoff(), cutoff, "{name}");
    assert_eq!(grid.periodic(), periodic, "{name}");
    let mut full_rows = 0;
    for half in [false, true] {
        let listed = query_of(periodic, cutoff, mask, hint, closed, no_self).half(half);
        let mut want: Vec<Row> = pairs_within_pbc(xyz, cell, &listed)
            .unwrap()
            .iter()
            .map(key)
            .collect();
        want.sort_unstable();
        let whole = visited(&grid, half);
        let mut got = whole.clone();
        got.sort_unstable();
        assert_eq!(got.len(), want.len(), "{name} half={half}: row count");
        assert_eq!(got, want, "{name} half={half}");
        if !half {
            full_rows = got.len();
        }
        assert_vectors(name, xyz, cell, periodic, &grid, half);
        assert_by_index(name, &grid, half);
        // Rows come in ascending point order.
        assert!(whole.windows(2).all(|w| w[0].0 <= w[1].0), "{name}");
        // Disjoint ranges, in order, are the whole walk.
        let n = xyz.len();
        for parts in [2usize, 3, 7] {
            let mut joined = Vec::new();
            for part in 0..parts {
                let (lo, hi) = (part * n / parts, (part + 1) * n / parts);
                grid.for_rows(lo..hi, half, |row| {
                    assert!((lo..hi).contains(&row.i));
                    joined.push(entry_key(row));
                })
                .unwrap();
            }
            assert_eq!(joined, whole, "{name} half={half} parts={parts}");
        }
        // One point at a time is the same walk.
        let mut single = Vec::new();
        for i in 0..n {
            grid.for_point(i, half, |row| {
                assert_eq!(row.i, i);
                single.push(entry_key(row))
            })
            .unwrap();
        }
        assert_eq!(single, whole, "{name} half={half}: for_point");
        // Buffers of any length, also shorter than a row, read the same
        // entries in the same order.
        for cap in [1usize, 3, 64, whole.len() + 5] {
            let blank = Entry {
                i: 0,
                j: 0,
                shift: [0; 3],
                vector: [0.0; 3],
                dist2: 0.0,
            };
            let mut buffer = vec![blank; cap];
            let mut cursor = RowCursor::at(0);
            let mut filled = Vec::new();
            let mut calls = 0;
            while cursor.point < n {
                let got = grid.fill_rows(&mut cursor, n, half, &mut buffer).unwrap();
                assert!(got <= cap);
                assert!(
                    got > 0 || cursor.point == n,
                    "{name}: an empty read before the end"
                );
                filled.extend(buffer[..got].iter().map(entry_key));
                calls += 1;
                assert!(
                    calls <= whole.len() + n + 2,
                    "{name}: the read does not advance"
                );
            }
            assert_eq!(cursor, RowCursor::at(n));
            assert_eq!(filled, whole, "{name} half={half} cap={cap}: fill_rows");
        }
    }
    full_rows
}

/// The rows by index are the rows in bin order, put in order of source,
/// target, and shift, with the same bits in every vector and distance.
/// Split ranges give the same rows.
fn assert_by_index(name: &str, grid: &RowGrid, half: bool) {
    let n = grid.points();
    let bits = |row: &Entry| (entry_key(row), row.vector.map(f64::to_bits));
    let mut want = Vec::new();
    grid.for_rows(0..n, half, |row| want.push(bits(row)))
        .unwrap();
    want.sort_unstable();
    for parts in [1usize, 3] {
        let mut got = Vec::new();
        for part in 0..parts {
            let range = part * n / parts..(part + 1) * n / parts;
            grid.for_rows_by_index(range, half, |row| got.push(bits(row)))
                .unwrap();
        }
        assert!(got == want, "{name} half={half} parts={parts}: by index");
    }
}

/// Every vector squares to its `dist2` bit for bit and is `r_j - r_i`
/// with the shift applied. On a full list the two entries of a pair hold
/// opposite shifts, opposite vectors, and the same distance.
fn assert_vectors(
    name: &str,
    xyz: &[[f64; 3]],
    cell: &Cell,
    periodic: [bool; 3],
    grid: &RowGrid,
    half: bool,
) {
    let mut seen = std::collections::BTreeMap::new();
    // The fold of a point far outside the cell rounds at the scale of
    // its coordinates.
    let scale = xyz
        .iter()
        .flatten()
        .fold(1.0f64, |most, v| most.max(v.abs()));
    grid.for_rows(0..grid.points(), half, |row| {
        let v = row.vector;
        let squared = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        assert_eq!(squared.to_bits(), row.dist2.to_bits(), "{name}: |vector|^2");
        let lattice = if periodic == [false; 3] {
            [0.0; 3]
        } else {
            cell.lattice_shift(row.shift[0], row.shift[1], row.shift[2])
        };
        for a in 0..3 {
            let want = xyz[row.j][a] + lattice[a] - xyz[row.i][a];
            assert!(
                (v[a] - want).abs() <= 1.0e-12 * scale,
                "{name}: vector {v:?} of row {row:?}, expected component {a} = {want}"
            );
        }
        let bits = v.map(|x| (x + 0.0).to_bits());
        assert!(
            seen.insert((row.i, row.j, row.shift), bits).is_none(),
            "{name}: row {row:?} twice"
        );
    })
    .unwrap();
    if half {
        return;
    }
    for (&(i, j, shift), bits) in &seen {
        let back = seen
            .get(&(j, i, [-shift[0], -shift[1], -shift[2]]))
            .unwrap_or_else(|| panic!("{name}: no reverse of ({i}, {j}, {shift:?})"));
        let negated = bits.map(|b| (0.0 - f64::from_bits(b)).to_bits());
        assert_eq!(
            *back, negated,
            "{name}: reverse vector of ({i}, {j}, {shift:?})"
        );
    }
}

const PPP: [bool; 3] = [true, true, true];

#[test]
fn periodic_rows_match_the_pair_list() {
    let cases: Vec<PeriodicCase> = vec![
        ("ortho", ortho(21.0, 23.0, 19.0), 600, (0.0, 1.0), 3.5, None),
        (
            "ortho outside",
            ortho(21.0, 23.0, 19.0),
            600,
            (-1.3, 2.4),
            3.5,
            None,
        ),
        (
            "ortho fine bins",
            ortho(21.0, 23.0, 19.0),
            600,
            (0.0, 1.0),
            3.5,
            Some(1.2),
        ),
        (
            "ortho two bins",
            ortho(8.0, 8.5, 9.0),
            150,
            (-0.2, 1.2),
            3.5,
            None,
        ),
        (
            "ortho past half",
            ortho(6.0, 6.5, 7.0),
            60,
            (0.0, 1.0),
            4.0,
            None,
        ),
        (
            "ortho several images",
            ortho(3.0, 3.5, 4.0),
            12,
            (-0.5, 1.5),
            7.5,
            None,
        ),
        (
            "slab-like",
            ortho(30.0, 4.0, 30.0),
            300,
            (0.0, 1.0),
            3.0,
            None,
        ),
        (
            "triclinic",
            tilted(20.0, [0.3, -0.2, 0.25]),
            600,
            (0.0, 1.0),
            3.5,
            None,
        ),
        (
            "triclinic outside",
            tilted(20.0, [0.3, -0.2, 0.25]),
            600,
            (-1.1, 2.1),
            3.5,
            None,
        ),
        (
            "triclinic past half",
            tilted(6.5, [0.4, 0.3, -0.35]),
            70,
            (-0.1, 1.1),
            4.5,
            None,
        ),
        ("skewed", skewed(18.0), 500, (0.0, 1.0), 3.5, None),
        (
            "skewed outside",
            skewed(18.0),
            500,
            (-2.2, 3.1),
            3.5,
            Some(2.0),
        ),
        ("skewed small", skewed(5.0), 40, (-0.3, 1.3), 4.0, None),
    ];
    for (k, (name, h, n, (lo, hi), cutoff, hint)) in cases.into_iter().enumerate() {
        let cell = cell_of(h);
        let xyz = points(h, n, lo, hi, 0x9e37_79b9 + k as u64);
        let rows = assert_rows(name, &xyz, &cell, PPP, cutoff, None, hint, false, false);
        assert!(rows > 0, "{name} has no rows");
        // The same rows through the fully periodic entry.
        let grid =
            RowGrid::build(&xyz, &cell, &PbcQuery::periodic(cutoff).cell_hint(hint)).unwrap();
        for half in [false, true] {
            let mut want: Vec<Row> = pairs_within(&xyz, &cell, cutoff, None, hint, half)
                .unwrap()
                .iter()
                .map(key)
                .collect();
            want.sort_unstable();
            let mut got = visited(&grid, half);
            got.sort_unstable();
            assert_eq!(got, want, "{name} half={half}: pairs_within");
        }
        assert_rows(name, &xyz, &cell, PPP, cutoff, None, hint, false, true);
        assert_rows(name, &xyz, &cell, PPP, cutoff, None, hint, true, false);
        let mask: Vec<bool> = (0..n).map(|i| i % 3 != 1).collect();
        assert_rows(
            name,
            &xyz,
            &cell,
            PPP,
            cutoff,
            Some(&mask),
            hint,
            false,
            false,
        );
    }
}

#[test]
fn open_and_mixed_rows_match_the_pair_list() {
    let lattices: Vec<(&str, [[f64; 3]; 3])> = vec![
        ("ortho", ortho(14.0, 15.0, 13.0)),
        ("triclinic", tilted(14.0, [0.3, -0.2, 0.25])),
        ("skewed", skewed(12.0)),
        ("narrow", ortho(5.0, 5.5, 6.0)),
    ];
    let masks = [
        [false, false, false],
        [true, false, false],
        [false, true, false],
        [false, false, true],
        [true, true, false],
        [true, false, true],
        [false, true, true],
    ];
    let mut seed = 0x5151_u64;
    for (lattice, h) in &lattices {
        let cell = cell_of(*h);
        for periodic in masks {
            for (lo, hi) in [(0.0, 1.0), (-0.7, 1.6)] {
                seed += 1;
                let n = if *lattice == "narrow" { 50 } else { 160 };
                let xyz = points(*h, n, lo, hi, seed);
                let name = format!("{lattice} {periodic:?} [{lo}, {hi})");
                let cutoff = 3.5;
                let rows = assert_rows(
                    &name, &xyz, &cell, periodic, cutoff, None, None, false, false,
                );
                assert!(rows > 0, "{name} has no rows");
                if *lattice == "triclinic" {
                    let fine = Some(2.0);
                    assert_rows(
                        &name, &xyz, &cell, periodic, cutoff, None, fine, false, false,
                    );
                }
                assert_rows(&name, &xyz, &cell, periodic, cutoff, None, None, true, true);
                let mask: Vec<bool> = (0..n).map(|i| i % 4 != 2).collect();
                assert_rows(
                    &name,
                    &xyz,
                    &cell,
                    periodic,
                    cutoff,
                    Some(&mask),
                    None,
                    false,
                    false,
                );
            }
        }
    }
}

/// A pair exactly at the cutoff is kept only by a closed query on an open
/// cell, as in the pair list.
#[test]
fn closed_keeps_the_boundary_on_an_open_cell() {
    let xyz = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let cell = Cell::ortho(1.0, 1.0, 1.0).unwrap();
    let open = RowGrid::build(&xyz, &cell, &PbcQuery::open(2.0)).unwrap();
    let closed = RowGrid::build(&xyz, &cell, &PbcQuery::open(2.0).closed(true)).unwrap();
    assert_eq!(visited(&open, true).len(), 1);
    assert_eq!(visited(&closed, true).len(), 2);
    assert_rows(
        "boundary", &xyz, &cell, [false; 3], 2.0, None, None, true, false,
    );
}

/// The same on a periodic cell: a pair at the cutoff, directly and through
/// an image, is kept by a closed query and dropped by a strict one, as in
/// the pair list.
#[test]
fn closed_keeps_the_boundary_on_a_periodic_cell() {
    // 0-1 are 2 apart inside the cell, 0-2 are 2 apart through the x face,
    // and 0-3 are 2.5 apart.
    let xyz = [
        [1.0, 1.0, 1.0],
        [3.0, 1.0, 1.0],
        [9.0, 1.0, 1.0],
        [1.0, 3.5, 1.0],
    ];
    for h in [ortho(10.0, 12.0, 14.0), tilted(10.0, [0.0, 0.3, 0.2])] {
        let cell = cell_of(h);
        let strict = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(2.0)).unwrap();
        let closed = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(2.0).closed(true)).unwrap();
        assert!(visited(&strict, true).is_empty());
        // Entries of a row come in bin order, so sort them by target.
        let mut kept = visited(&closed, true);
        kept.sort_unstable();
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert_eq!((kept[0].0, kept[0].1, kept[0].2), (0, 1, [0, 0, 0]));
        assert_eq!((kept[1].0, kept[1].1, kept[1].2), (0, 2, [-1, 0, 0]));
        assert!(kept.iter().all(|row| f64::from_bits(row.3) == 4.0));
        assert_eq!(visited(&closed, false).len(), 4);
        assert_eq!(strict.cutoff(), closed.cutoff());
        assert_rows("boundary", &xyz, &cell, PPP, 2.0, None, None, true, false);
        // One double below the distance, a closed cutoff drops them again.
        let below = f64::from_bits(2.0f64.to_bits() - 1);
        let short = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(below).closed(true)).unwrap();
        assert!(visited(&short, true).is_empty());
    }
}

/// The candidate bound counts, for each point, the points its row reads:
/// it is never below the number of full-row entries, it needs no distance,
/// and it is zero without points.
#[test]
fn the_candidate_bound_covers_every_row() {
    let cases: Vec<ThreadCase> = vec![
        ("periodic", tilted(20.0, [0.2, 0.1, -0.3]), PPP),
        ("periodic small", ortho(7.0, 7.5, 8.0), PPP),
        ("mixed", ortho(18.0, 16.0, 17.0), [true, true, false]),
        ("open", ortho(18.0, 16.0, 17.0), [false; 3]),
    ];
    for (name, h, periodic) in cases {
        let cell = cell_of(h);
        let n = if name == "periodic small" { 150 } else { 600 };
        let xyz = points(h, n, 0.0, 1.0, 0x51ed);
        let grid = RowGrid::build(&xyz, &cell, &PbcQuery::new(periodic, 3.5)).unwrap();
        let rows = visited(&grid, false).len() as u64;
        let bound = grid.candidate_bound().unwrap();
        assert!(rows > 0, "{name}");
        assert!(bound >= rows, "{name}: bound {bound} below {rows} rows");
        // A stencil of bins no finer than the cutoff holds a bounded
        // multiple of the cutoff sphere.
        assert!(
            bound <= 64 * rows + (n * n) as u64,
            "{name}: bound {bound} for {rows} rows"
        );
        assert!(grid.bins() > 0);
    }
    let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let xyz = [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]];
    let off = [false, false];
    let masked = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(1.5).mask(Some(&off))).unwrap();
    assert_eq!(masked.candidate_bound(), Ok(0));
    let pair = RowGrid::build(&xyz, &cell, &PbcQuery::open(1.5)).unwrap();
    assert_eq!(pair.candidate_bound(), Ok(2));
}

/// A point sees its own periodic images, on the half list from one side.
#[test]
fn self_images_are_rows() {
    let xyz = [[0.5, 0.5, 0.5]];
    let cell = Cell::ortho(2.0, 2.0, 2.0).unwrap();
    let grid = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(3.0)).unwrap();
    let full = visited(&grid, false);
    // Six faces at 2 and twelve edges at 2 sqrt 2 are below 3; the corners
    // at 2 sqrt 3 are not.
    assert_eq!(full.len(), 18);
    assert!(full
        .iter()
        .all(|row| row.0 == 0 && row.1 == 0 && row.2 != [0, 0, 0]));
    assert_eq!(visited(&grid, true).len(), 9);
    let none = RowGrid::build(
        &xyz,
        &cell,
        &PbcQuery::periodic(3.0).exclude_self_images(true),
    )
    .unwrap();
    assert!(visited(&none, false).is_empty());
    assert_rows("self", &xyz, &cell, PPP, 3.0, None, None, false, false);
}

/// Threads walking disjoint ranges of one grid visit what one thread
/// visits, row for row.
#[test]
fn disjoint_ranges_on_several_threads_are_the_whole_walk() {
    let cases: Vec<ThreadCase> = vec![
        ("periodic", tilted(26.0, [0.2, 0.1, -0.3]), PPP),
        ("periodic small", ortho(7.0, 7.5, 8.0), PPP),
        ("mixed", ortho(26.0, 24.0, 22.0), [true, true, false]),
        ("open", ortho(26.0, 24.0, 22.0), [false; 3]),
    ];
    for (name, h, periodic) in cases {
        let cell = cell_of(h);
        let n = if name == "periodic small" { 200 } else { 2500 };
        let xyz = points(h, n, -0.2, 1.2, 0xabcdef);
        let grid = RowGrid::build(&xyz, &cell, &PbcQuery::new(periodic, 3.5)).unwrap();
        for half in [false, true] {
            let whole = visited(&grid, half);
            assert!(!whole.is_empty(), "{name}");
            for threads in [2usize, 5, 8] {
                let grid = &grid;
                let parts: Vec<Vec<Row>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..threads)
                        .map(|t| {
                            scope.spawn(move || {
                                let mut rows = Vec::new();
                                // Each thread also reads single points of
                                // its range while the others walk theirs.
                                let (lo, hi) = (t * n / threads, (t + 1) * n / threads);
                                let mid = lo + (hi - lo) / 2;
                                grid.for_rows(lo..mid, half, |row| rows.push(entry_key(row)))
                                    .unwrap();
                                for i in mid..hi {
                                    grid.for_point(i, half, |row| rows.push(entry_key(row)))
                                        .unwrap();
                                }
                                rows
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let joined: Vec<Row> = parts.into_iter().flatten().collect();
                assert_eq!(joined, whole, "{name} half={half} threads={threads}");
            }
        }
    }
}

/// An update bins new points in place and reads the rows a new grid
/// would. A failed update leaves no rows.
#[test]
fn update_replaces_the_bins() {
    let h = ortho(15.0, 16.0, 17.0);
    let cell = cell_of(h);
    let first = points(h, 300, 0.0, 1.0, 11);
    let second = points(h, 420, -0.5, 1.5, 12);
    let mut grid = RowGrid::build(&first, &cell, &PbcQuery::periodic(3.0)).unwrap();
    let bins = grid.bins();
    assert!(bins > 0);
    grid.update(&second, &cell, &PbcQuery::periodic(3.0))
        .unwrap();
    assert_eq!(grid.points(), 420);
    let fresh = RowGrid::build(&second, &cell, &PbcQuery::periodic(3.0)).unwrap();
    assert_eq!(visited(&grid, false), visited(&fresh, false));
    // The same grid, now with an open axis and another cutoff.
    let mixed = PbcQuery::new([true, false, true], 2.5);
    grid.update(&first, &cell, &mixed).unwrap();
    let fresh = RowGrid::build(&first, &cell, &mixed).unwrap();
    assert_eq!(grid.points(), 300);
    assert_eq!(grid.cutoff(), 2.5);
    assert_eq!(visited(&grid, true), visited(&fresh, true));
    assert_eq!(
        grid.update(&second, &cell, &PbcQuery::periodic(-1.0)),
        Err(Error::BadCutoff)
    );
    assert_eq!(grid.points(), 0);
    assert_eq!(grid.bins(), 0);
    assert_eq!(
        grid.for_rows(0..1, false, |_| ()),
        Err(Error::IndexOutOfRange)
    );
    grid.update(&second, &cell, &PbcQuery::periodic(3.0))
        .unwrap();
    grid.clear();
    assert_eq!(grid.points(), 0);
}

/// A visit that breaks ends the walk at that entry and hands its value
/// back.
#[test]
fn a_visit_can_stop_the_walk() {
    for periodic in [PPP, [true, false, true], [false; 3]] {
        let h = ortho(12.0, 13.0, 14.0);
        let cell = cell_of(h);
        let xyz = points(h, 200, 0.0, 1.0, 99);
        let grid = RowGrid::build(&xyz, &cell, &PbcQuery::new(periodic, 3.5)).unwrap();
        let whole = visited(&grid, false);
        assert!(whole.len() > 20);
        for stop_at in [0usize, 1, 7, whole.len() - 1] {
            let mut seen = Vec::new();
            let walked = grid
                .try_for_rows(0..grid.points(), false, |row| {
                    seen.push(entry_key(row));
                    if seen.len() == stop_at + 1 {
                        ControlFlow::Break(seen.len())
                    } else {
                        ControlFlow::Continue(())
                    }
                })
                .unwrap();
            assert_eq!(walked, ControlFlow::Break(stop_at + 1));
            assert_eq!(seen, whole[..=stop_at]);
        }
        let walked = grid
            .try_for_rows(0..grid.points(), false, |_| ControlFlow::<()>::Continue(()))
            .unwrap();
        assert_eq!(walked, ControlFlow::Continue(()));
        // The rows by index stop alike.
        let mut sorted = whole.clone();
        sorted.sort_unstable();
        let mut seen = Vec::new();
        let walked = grid
            .try_for_rows_by_index(0..grid.points(), false, |row| {
                seen.push(entry_key(row));
                if seen.len() == 8 {
                    ControlFlow::Break("full")
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert_eq!(walked, ControlFlow::Break("full"));
        assert_eq!(seen, sorted[..8]);
        let past = grid.for_rows_by_index(0..grid.points() + 1, false, |_| panic!("a visit"));
        assert_eq!(past, Err(Error::IndexOutOfRange));
        // One point: stop at its first entry.
        let first = whole[0].0;
        let mut calls = 0;
        let walked = grid
            .try_for_point(first, false, |row| {
                calls += 1;
                ControlFlow::Break(row.j)
            })
            .unwrap();
        assert_eq!(walked, ControlFlow::Break(whole[0].1));
        assert_eq!(calls, 1);
    }
}

/// A diagonal cell with a negative periodic edge names the lattice of
/// the cell with that edge positive, and the cell stores it that way:
/// every search returns the rows of the cell with the lengths, with the
/// same shifts and the same bits in every distance. Where an edge was
/// once refused, and before that returned a part of the pairs, the rows
/// are also those of a brute-force scan over the images.
#[test]
fn a_negative_edge_on_a_diagonal_cell_is_its_length() {
    let turned = Cell::from_vectors(
        [-15.0, 0.0, 0.0],
        [0.0, -15.0, 0.0],
        [0.0, 0.0, 15.0],
        [0.0; 3],
    )
    .unwrap();
    let lengths = Cell::ortho(15.0, 15.0, 15.0).unwrap();
    assert_eq!(turned.h(), lengths.h(), "the stored basis is the lengths");
    let xyz = points(ortho(15.0, 15.0, 15.0), 300, -1.0, 1.0, 0x77);
    let cutoff = 3.0;
    let sorted = |rows: Vec<Pair>| {
        let mut keys: Vec<Row> = rows.iter().map(key).collect();
        keys.sort_unstable();
        keys
    };

    // The fully periodic list, half and full.
    for half in [true, false] {
        let want = sorted(pairs_within(&xyz, &lengths, cutoff, None, None, half).unwrap());
        assert!(!want.is_empty());
        let got = sorted(pairs_within(&xyz, &turned, cutoff, None, None, half).unwrap());
        assert_eq!(got, want, "pairs_within, half {half}");
    }

    // The query list, the CSR list, and the row grid, on the periodic
    // cell and with open axes, where the cell is rebuilt around the
    // periodic rows.
    for periodic in [
        [true, true, true],
        [true, false, true],
        [false, true, false],
        [true, true, false],
    ] {
        for half in [true, false] {
            let query = PbcQuery::new(periodic, cutoff).half(half);
            let want = sorted(pairs_within_pbc(&xyz, &lengths, &query).unwrap());
            assert!(!want.is_empty(), "{periodic:?}");
            let got = sorted(pairs_within_pbc(&xyz, &turned, &query).unwrap());
            assert_eq!(got, want, "pairs_within_pbc {periodic:?} half {half}");

            let mut csr_want = linkcell::PairCsr::default();
            let mut csr_got = linkcell::PairCsr::default();
            linkcell::pairs_within_csr(&xyz, &lengths, &query, true, &mut csr_want).unwrap();
            linkcell::pairs_within_csr(&xyz, &turned, &query, true, &mut csr_got).unwrap();
            assert_eq!(
                csr_got.offsets, csr_want.offsets,
                "csr {periodic:?} half {half}"
            );
            assert_eq!(csr_got.cols, csr_want.cols, "csr {periodic:?} half {half}");
            let bits = |csr: &linkcell::PairCsr| -> Vec<u64> {
                csr.dist2.iter().map(|d| d.to_bits()).collect()
            };
            assert_eq!(
                bits(&csr_got),
                bits(&csr_want),
                "csr {periodic:?} half {half}"
            );

            let grid = RowGrid::build(&xyz, &turned, &query).unwrap();
            let mut rows = visited(&grid, half);
            rows.sort_unstable();
            assert_eq!(rows, want, "row grid {periodic:?} half {half}");
        }
    }

    // The lengths: every pair of a scan over the images.
    let found = pairs_within(&xyz, &turned, cutoff, None, None, true).unwrap();
    let mut brute = 0usize;
    for i in 0..xyz.len() {
        for j in i + 1..xyz.len() {
            for a in -2i32..=2 {
                for b in -2i32..=2 {
                    for c in -2i32..=2 {
                        let d = [
                            xyz[j][0] + 15.0 * f64::from(a) - xyz[i][0],
                            xyz[j][1] + 15.0 * f64::from(b) - xyz[i][1],
                            xyz[j][2] + 15.0 * f64::from(c) - xyz[i][2],
                        ];
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < cutoff * cutoff {
                            brute += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(brute > 100);
    assert_eq!(found.len(), brute);
}

#[test]
fn bad_arguments_are_errors() {
    let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let xyz = [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]];
    let built = |xyz: &[[f64; 3]], query: &PbcQuery<'_>| RowGrid::build(xyz, &cell, query).err();
    assert_eq!(
        built(&xyz, &PbcQuery::periodic(0.0)),
        Some(Error::BadCutoff)
    );
    assert_eq!(
        built(&xyz, &PbcQuery::periodic(f64::NAN)),
        Some(Error::BadCutoff)
    );
    assert_eq!(built(&[], &PbcQuery::periodic(1.0)), Some(Error::Empty));
    assert_eq!(built(&[], &PbcQuery::open(1.0)), Some(Error::Empty));
    let short = [true];
    assert_eq!(
        built(&xyz, &PbcQuery::periodic(1.0).mask(Some(&short))),
        Some(Error::MaskLen)
    );
    let bad = [[1.0, f64::INFINITY, 1.0], [2.0, 1.0, 1.0]];
    assert_eq!(
        built(&bad, &PbcQuery::periodic(1.0)),
        Some(Error::NonFinite)
    );
    assert_eq!(built(&bad, &PbcQuery::open(1.0)), Some(Error::NonFinite));

    let grid = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(1.5)).unwrap();
    let mut calls = 0;
    assert_eq!(
        grid.for_rows(0..3, false, |_| calls += 1),
        Err(Error::IndexOutOfRange)
    );
    assert_eq!(
        grid.for_point(2, false, |_| calls += 1),
        Err(Error::IndexOutOfRange)
    );
    assert_eq!(calls, 0);
    let mut cursor = RowCursor::at(0);
    assert_eq!(
        grid.fill_rows(&mut cursor, 3, false, &mut []),
        Err(Error::IndexOutOfRange)
    );
    let mut cursor = RowCursor::at(2);
    assert_eq!(
        grid.fill_rows(&mut cursor, 1, false, &mut []),
        Err(Error::IndexOutOfRange)
    );
    assert_eq!(
        grid.fill_rows(&mut RowCursor::at(0), 2, false, &mut []),
        Ok(0)
    );
    // An empty or reversed range visits nothing, wherever it starts.
    #[allow(clippy::reversed_empty_ranges)]
    {
        grid.for_rows(2..2, false, |_| calls += 1).unwrap();
        grid.for_rows(9..3, false, |_| calls += 1).unwrap();
    }
    assert_eq!(calls, 0);
    // No active point: every row is empty.
    let off = [false, false];
    let masked = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(1.5).mask(Some(&off))).unwrap();
    assert_eq!(masked.points(), 2);
    assert!(visited(&masked, false).is_empty());
    let masked = RowGrid::build(&xyz, &cell, &PbcQuery::open(1.5).mask(Some(&off))).unwrap();
    assert!(visited(&masked, false).is_empty());
}

#[cfg(feature = "capi")]
mod c_abi {
    use super::*;
    use std::ffi::{c_char, c_int, c_void, CStr};

    // The structs and codes are written out here as a C host compiles
    // them, and not taken from the crate, so a change of layout or of a
    // value fails a test.
    const OK: i32 = 0;
    const STOPPED: i32 = 1;
    const TOO_MANY_CELLS: i32 = 2;
    const OVERFLOW: i32 = 3;
    const TOO_MANY_IMAGES: i32 = 4;
    const NON_FINITE: i32 = 5;
    const BAD_CELL: i32 = 6;
    const EMPTY: i32 = 7;
    const BAD_CUTOFF: i32 = 8;
    const NULL: i32 = -1;
    const BAD_SIZE: i32 = -2;
    const TOO_LARGE: i32 = -3;
    const RANGE: i32 = -4;
    const STALE: i32 = -5;
    const BUSY: i32 = -6;
    const BAD_ARGUMENT: i32 = -8;
    const STRICT: u32 = 0;
    const CLOSED: u32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LcCell {
        h: [f64; 9],
        origin: [f64; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LcRow {
        i: i32,
        j: i32,
        shift: [i32; 3],
        reserved: i32,
        vector: [f64; 3],
        dist2: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct LcAbi {
        size: u32,
        major: u16,
        minor: u16,
        layout_revision: u16,
        reserved: u16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct LcCaps {
        size: u32,
        open_axes: i32,
        closed_periodic: i32,
        row_stop: i32,
        threads: i32,
        request_fields: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct LcRowCursor {
        point: u64,
        entry: u64,
        epoch: u64,
        half: u32,
        reserved: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LcRowBuild {
        size: u32,
        boundary: u32,
        xyz: *const f64,
        n: u64,
        cell: *const LcCell,
        mask: *const i32,
        cutoff: f64,
        skin: f64,
        bin_edge: f64,
        periodic: [i32; 3],
        exclude_self_images: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LcRowRequest {
        size: u32,
        reserved: u32,
        xyz: *const f64,
        n: u64,
        mask: *const i32,
        request: *const u8,
        request_len: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct LcRowInfo {
        size: u32,
        boundary: u32,
        points: u64,
        bins: u64,
        epoch: u64,
        radius: f64,
        periodic: [i32; 3],
        exclude_self_images: i32,
    }

    #[repr(C)]
    struct LcRowGrid {
        _opaque: [u8; 0],
    }

    type Visit = Option<unsafe extern "C" fn(*mut c_void, *const LcRow) -> i32>;

    /// `lc_row_ops` as a host compiled it.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LcRowOps {
        size: u32,
        reserved: u32,
        build: Option<unsafe extern "C" fn(*const LcRowBuild, *mut *mut LcRowGrid) -> i32>,
        build_request:
            Option<unsafe extern "C" fn(*const LcRowRequest, *mut i32, *mut *mut LcRowGrid) -> i32>,
        update: Option<unsafe extern "C" fn(*mut LcRowGrid, *const LcRowBuild) -> i32>,
        free: Option<unsafe extern "C" fn(*mut LcRowGrid)>,
        info: Option<unsafe extern "C" fn(*const LcRowGrid, *mut LcRowInfo) -> i32>,
        bound: Option<unsafe extern "C" fn(*const LcRowGrid, *mut u64) -> i32>,
        rows: Option<
            unsafe extern "C" fn(*const LcRowGrid, u64, u64, i32, Visit, *mut c_void) -> i32,
        >,
        point: Option<unsafe extern "C" fn(*const LcRowGrid, u64, i32, Visit, *mut c_void) -> i32>,
        cursor: Option<unsafe extern "C" fn(*const LcRowGrid, u64, i32, *mut LcRowCursor) -> i32>,
        fill: Option<
            unsafe extern "C" fn(
                *const LcRowGrid,
                *mut LcRowCursor,
                u64,
                *mut LcRow,
                u64,
                *mut u64,
            ) -> i32,
        >,
        last_error: Option<unsafe extern "C" fn() -> *const c_char>,
        capabilities: Option<unsafe extern "C" fn(*mut LcCaps) -> i32>,
        rows_by_index: Option<
            unsafe extern "C" fn(*const LcRowGrid, u64, u64, i32, Visit, *mut c_void) -> i32,
        >,
    }

    extern "C" {
        fn lc_last_error() -> *const c_char;
        fn lc_abi_stamp(out: *mut LcAbi) -> i32;
        fn lc_abi_compatible(host: *const LcAbi) -> i32;
        fn lc_row_ops_get(out: *mut LcRowOps) -> i32;
        fn lc_set_threads(n: c_int);
    }

    /// The operations table, every member this file calls checked.
    struct Ops {
        build: unsafe extern "C" fn(*const LcRowBuild, *mut *mut LcRowGrid) -> i32,
        update: unsafe extern "C" fn(*mut LcRowGrid, *const LcRowBuild) -> i32,
        free: unsafe extern "C" fn(*mut LcRowGrid),
        info: unsafe extern "C" fn(*const LcRowGrid, *mut LcRowInfo) -> i32,
        bound: unsafe extern "C" fn(*const LcRowGrid, *mut u64) -> i32,
        rows: unsafe extern "C" fn(*const LcRowGrid, u64, u64, i32, Visit, *mut c_void) -> i32,
        point: unsafe extern "C" fn(*const LcRowGrid, u64, i32, Visit, *mut c_void) -> i32,
        cursor: unsafe extern "C" fn(*const LcRowGrid, u64, i32, *mut LcRowCursor) -> i32,
        fill: unsafe extern "C" fn(
            *const LcRowGrid,
            *mut LcRowCursor,
            u64,
            *mut LcRow,
            u64,
            *mut u64,
        ) -> i32,
        capabilities: unsafe extern "C" fn(*mut LcCaps) -> i32,
        raw: LcRowOps,
    }

    fn ops() -> Ops {
        let mut raw = LcRowOps {
            size: std::mem::size_of::<LcRowOps>() as u32,
            ..LcRowOps::default()
        };
        assert_eq!(unsafe { lc_row_ops_get(&mut raw) }, OK);
        assert_eq!(raw.size as usize, std::mem::size_of::<LcRowOps>());
        Ops {
            build: raw.build.unwrap(),
            update: raw.update.unwrap(),
            free: raw.free.unwrap(),
            info: raw.info.unwrap(),
            bound: raw.bound.unwrap(),
            rows: raw.rows.unwrap(),
            point: raw.point.unwrap(),
            cursor: raw.cursor.unwrap(),
            fill: raw.fill.unwrap(),
            capabilities: raw.capabilities.unwrap(),
            raw,
        }
    }

    /// Rows and the vectors that came with them.
    #[derive(Default)]
    struct Seen {
        rows: Vec<Row>,
        vectors: Vec<[u64; 3]>,
        /// Stop once this many rows are held; zero never stops.
        stop_after: usize,
    }

    fn key_of(row: &LcRow) -> Row {
        assert_eq!(row.reserved, 0);
        (
            row.i as usize,
            row.j as usize,
            row.shift,
            row.dist2.to_bits(),
        )
    }

    unsafe extern "C" fn collect(user: *mut c_void, row: *const LcRow) -> i32 {
        let seen = unsafe { &mut *(user as *mut Seen) };
        let row = unsafe { *row };
        seen.rows.push(key_of(&row));
        seen.vectors.push(row.vector.map(f64::to_bits));
        if seen.rows.len() == seen.stop_after {
            7
        } else {
            0
        }
    }

    fn no_error() -> bool {
        unsafe { lc_last_error() }.is_null()
    }

    fn last_error() -> String {
        let msg = unsafe { lc_last_error() };
        assert!(!msg.is_null());
        unsafe { CStr::from_ptr(msg) }.to_str().unwrap().to_owned()
    }

    fn raw(h: [[f64; 3]; 3]) -> LcCell {
        LcCell {
            h: [
                h[0][0], h[0][1], h[0][2], h[1][0], h[1][1], h[1][2], h[2][0], h[2][1], h[2][2],
            ],
            origin: [0.0; 3],
        }
    }

    fn args(xyz: &[[f64; 3]], cell: &LcCell, periodic: [bool; 3], cutoff: f64) -> LcRowBuild {
        LcRowBuild {
            size: std::mem::size_of::<LcRowBuild>() as u32,
            boundary: STRICT,
            xyz: xyz.as_ptr().cast(),
            n: xyz.len() as u64,
            cell,
            mask: std::ptr::null(),
            cutoff,
            skin: 0.0,
            bin_edge: 0.0,
            periodic: periodic.map(i32::from),
            exclude_self_images: 0,
        }
    }

    /// A grid, freed when dropped.
    struct Grid<'a> {
        ops: &'a Ops,
        ptr: *mut LcRowGrid,
    }

    impl Drop for Grid<'_> {
        fn drop(&mut self) {
            unsafe { (self.ops.free)(self.ptr) };
        }
    }

    impl<'a> Grid<'a> {
        fn build(ops: &'a Ops, args: &LcRowBuild) -> Result<Self, i32> {
            // A value the call must overwrite on every path.
            let mut ptr = std::ptr::NonNull::<LcRowGrid>::dangling().as_ptr();
            let code = unsafe { (ops.build)(args, &mut ptr) };
            if code == OK {
                assert!(!ptr.is_null());
                assert!(no_error());
                Ok(Grid { ops, ptr })
            } else {
                assert!(ptr.is_null());
                assert!(!no_error());
                Err(code)
            }
        }

        fn info(&self) -> LcRowInfo {
            let mut info = LcRowInfo {
                size: std::mem::size_of::<LcRowInfo>() as u32,
                ..LcRowInfo::default()
            };
            assert_eq!(unsafe { (self.ops.info)(self.ptr, &mut info) }, OK);
            assert_eq!(info.size as usize, std::mem::size_of::<LcRowInfo>());
            info
        }

        fn cursor(&self, begin: u64, half: bool) -> LcRowCursor {
            let mut cursor = LcRowCursor::default();
            let code = unsafe { (self.ops.cursor)(self.ptr, begin, i32::from(half), &mut cursor) };
            assert_eq!(code, OK);
            cursor
        }

        fn rows(&self, begin: u64, end: u64, half: bool, seen: &mut Seen) -> i32 {
            let user = (seen as *mut Seen).cast();
            unsafe { (self.ops.rows)(self.ptr, begin, end, i32::from(half), Some(collect), user) }
        }

        /// Every entry from `cursor` to `end`, read `cap` at a time.
        fn drain(&self, cursor: &mut LcRowCursor, end: u64, cap: usize) -> Vec<Row> {
            let mut block = vec![LcRow::default(); cap];
            let mut out = Vec::new();
            while cursor.point < end {
                let mut count = 0u64;
                let code = unsafe {
                    (self.ops.fill)(
                        self.ptr,
                        cursor,
                        end,
                        block.as_mut_ptr(),
                        cap as u64,
                        &mut count,
                    )
                };
                assert_eq!(code, OK, "{}", last_error());
                assert!(count as usize <= cap);
                assert!(count > 0 || cursor.point == end);
                out.extend(block[..count as usize].iter().map(key_of));
            }
            out
        }
    }

    #[test]
    fn the_layouts_are_the_frozen_ones() {
        assert_eq!(std::mem::size_of::<LcRow>(), 56);
        assert_eq!(std::mem::offset_of!(LcRow, vector), 24);
        assert_eq!(std::mem::size_of::<LcRowCursor>(), 32);
        assert_eq!(std::mem::size_of::<LcCell>(), 96);
        assert_eq!(std::mem::size_of::<LcAbi>(), 12);
        assert_eq!(std::mem::size_of::<LcRowBuild>(), 80);
        assert_eq!(std::mem::size_of::<LcRowRequest>(), 48);
        assert_eq!(std::mem::size_of::<LcRowInfo>(), 56);
        assert_eq!(std::mem::size_of::<LcCaps>(), 24);
    }

    #[test]
    fn c_rows_are_the_rust_rows() {
        let ops = ops();
        let h = tilted(16.0, [0.25, -0.15, 0.2]);
        let cell = cell_of(h);
        let c_cell = raw(h);
        let xyz = points(h, 400, -0.6, 1.6, 77);
        let n = xyz.len() as u64;
        for periodic in [PPP, [true, false, true], [false; 3]] {
            let grid = Grid::build(&ops, &args(&xyz, &c_cell, periodic, 3.5)).unwrap();
            let info = grid.info();
            assert_eq!(info.points, n);
            assert_eq!(info.radius, 3.5);
            assert_eq!(info.boundary, STRICT);
            assert_eq!(info.periodic, periodic.map(i32::from));
            let rust = RowGrid::build(&xyz, &cell, &PbcQuery::new(periodic, 3.5)).unwrap();
            assert_eq!(info.bins as usize, rust.bins());
            let mut bound = 0u64;
            assert_eq!(unsafe { (ops.bound)(grid.ptr, &mut bound) }, OK);
            assert_eq!(bound, rust.candidate_bound().unwrap());
            for half in [false, true] {
                let want = visited(&rust, half);
                assert!(!want.is_empty());
                // A range, single points, and a range again.
                let mut got = Seen::default();
                let (a, b) = (n / 3, 2 * n / 3);
                assert_eq!(grid.rows(0, a, half, &mut got), OK);
                assert!(no_error());
                for i in a..b {
                    let user = (&mut got as *mut Seen).cast();
                    let code =
                        unsafe { (ops.point)(grid.ptr, i, i32::from(half), Some(collect), user) };
                    assert_eq!(code, OK);
                }
                assert_eq!(grid.rows(b, n, half, &mut got), OK);
                assert_eq!(got.rows, want, "{periodic:?} half={half}");
                // The vectors are those of the Rust walk, bit for bit.
                let mut vectors = Vec::new();
                rust.for_rows(0..xyz.len(), half, |row| {
                    vectors.push(row.vector.map(f64::to_bits))
                })
                .unwrap();
                assert_eq!(got.vectors, vectors);
                // The same entries through buffers of several sizes.
                for cap in [1usize, 7, 64, 1000] {
                    let mut cursor = grid.cursor(0, half);
                    assert_eq!(
                        cursor,
                        LcRowCursor {
                            point: 0,
                            entry: 0,
                            epoch: info.epoch,
                            half: u32::from(half),
                            reserved: 0
                        }
                    );
                    assert_eq!(grid.drain(&mut cursor, n, cap), want, "cap {cap}");
                }
                // A visitor's nonzero return, whatever its value, is a stop.
                let mut some = Seen {
                    stop_after: 5,
                    ..Seen::default()
                };
                assert_eq!(grid.rows(0, n, half, &mut some), STOPPED);
                assert!(no_error());
                assert_eq!(some.rows, want[..5]);
                // The rows by index, whole, stopped, and out of range.
                let by_index = |end: u64, seen: &mut Seen| {
                    let call = ops.raw.rows_by_index.unwrap();
                    let user = (seen as *mut Seen).cast();
                    unsafe { call(grid.ptr, 0, end, i32::from(half), Some(collect), user) }
                };
                let mut sorted = want.clone();
                sorted.sort_unstable();
                let mut ordered = Seen::default();
                assert_eq!(by_index(n, &mut ordered), OK);
                assert!(no_error());
                assert_eq!(ordered.rows, sorted, "{periodic:?} half={half}");
                let mut some = Seen {
                    stop_after: 5,
                    ..Seen::default()
                };
                assert_eq!(by_index(n, &mut some), STOPPED);
                assert_eq!(some.rows, sorted[..5]);
                assert_eq!(by_index(n + 1, &mut some), RANGE);
                assert_eq!(some.rows.len(), 5);
            }
        }
    }

    #[test]
    fn the_stamp_the_table_and_the_capabilities() {
        // The stamp is written through a pointer, into the bytes the
        // host declared and no further.
        let mut stamp = [LcAbi {
            size: 0,
            major: 0xffff,
            minor: 0xffff,
            layout_revision: 0xffff,
            reserved: 0xffff,
        }; 2];
        stamp[0].size = std::mem::size_of::<LcAbi>() as u32;
        assert_eq!(unsafe { lc_abi_stamp(&mut stamp[0]) }, OK);
        assert_eq!(stamp[0].size, 12);
        assert_eq!(stamp[0].reserved, 0);
        assert_eq!(stamp[1].major, 0xffff, "the next struct is not touched");
        let lib = stamp[0];
        assert_eq!((lib.major, lib.layout_revision), (1, 2));
        assert_eq!(unsafe { lc_abi_stamp(std::ptr::null_mut()) }, NULL);
        let mut short = LcAbi {
            size: 2,
            ..LcAbi::default()
        };
        assert_eq!(unsafe { lc_abi_stamp(&mut short) }, BAD_SIZE);
        // A host that knows only the major gets the major.
        let mut prefix = LcAbi {
            size: 6,
            major: 0,
            minor: 0xffff,
            layout_revision: 0xffff,
            reserved: 0xffff,
        };
        assert_eq!(unsafe { lc_abi_stamp(&mut prefix) }, OK);
        assert_eq!((prefix.size, prefix.major), (6, lib.major));
        assert_eq!(prefix.layout_revision, 0xffff);

        // Major and layout revision decide; the minor does not.
        let serves = |host: LcAbi| unsafe { lc_abi_compatible(&host) };
        assert_eq!(serves(lib), 1);
        assert_eq!(serves(LcAbi { minor: 0, ..lib }), 1);
        assert_eq!(
            serves(LcAbi {
                minor: lib.minor + 9,
                ..lib
            }),
            1
        );
        assert_eq!(
            serves(LcAbi {
                major: lib.major + 1,
                ..lib
            }),
            0
        );
        assert_eq!(
            serves(LcAbi {
                layout_revision: lib.layout_revision + 1,
                ..lib
            }),
            0
        );
        assert_eq!(serves(LcAbi { size: 8, ..lib }), 0);
        assert_eq!(unsafe { lc_abi_compatible(std::ptr::null()) }, 0);

        // The table: a host with a larger struct reads null for the
        // members this library does not have, without clearing first.
        #[repr(C)]
        struct Wide {
            known: LcRowOps,
            later: [usize; 3],
        }
        let mut wide = Wide {
            known: LcRowOps::default(),
            later: [usize::MAX; 3],
        };
        wide.known.size = std::mem::size_of::<Wide>() as u32;
        assert_eq!(unsafe { lc_row_ops_get(&mut wide.known) }, OK);
        assert_eq!(wide.known.size as usize, std::mem::size_of::<LcRowOps>());
        assert_eq!(wide.later, [0; 3]);
        // A host with a smaller struct gets the members that fit.
        let mut small = LcRowOps {
            size: 16,
            ..LcRowOps::default()
        };
        assert_eq!(unsafe { lc_row_ops_get(&mut small) }, OK);
        assert_eq!(small.size, 16);
        assert!(small.build.is_some() && small.build_request.is_none());
        assert_eq!(unsafe { lc_row_ops_get(std::ptr::null_mut()) }, NULL);
        assert_eq!(last_error(), "null pointer");
        let mut tiny = LcRowOps {
            size: 3,
            ..LcRowOps::default()
        };
        assert_eq!(unsafe { lc_row_ops_get(&mut tiny) }, BAD_SIZE);

        let ops = ops();
        assert_eq!(
            ops.raw.build_request.is_some(),
            cfg!(feature = "request"),
            "build_request is null exactly when the library cannot decode a request"
        );
        let mut caps = [LcCaps {
            size: 0,
            open_axes: -1,
            closed_periodic: -1,
            row_stop: -1,
            threads: -1,
            request_fields: -1,
        }; 2];
        caps[0].size = std::mem::size_of::<LcCaps>() as u32;
        assert_eq!(unsafe { (ops.capabilities)(&mut caps[0]) }, OK);
        assert_eq!(caps[1].open_axes, -1);
        let caps = caps[0];
        assert_eq!(
            (caps.open_axes, caps.closed_periodic, caps.row_stop),
            (1, 1, 1)
        );
        assert_eq!(caps.threads, i32::from(cfg!(feature = "parallel")));
        assert_eq!(
            caps.request_fields,
            if cfg!(feature = "request") { 16 } else { 0 }
        );
        assert_eq!(unsafe { (ops.capabilities)(std::ptr::null_mut()) }, NULL);
    }

    /// A build that fails says why in a code a host can act on, beside
    /// the message: positive for a geometry, negative for a call that
    /// breaks the contract.
    #[test]
    fn a_failed_build_returns_its_status_code() {
        let ops = ops();
        let near = [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]];
        let cube = raw(ortho(10.0, 10.0, 10.0));
        let fails = |args: &LcRowBuild| {
            let code = Grid::build(&ops, args).err().expect("the build fails");
            (code, last_error())
        };
        assert!(Grid::build(&ops, &args(&near, &cube, PPP, 3.0)).is_ok());
        // A periodic cell a billion times longer than it is wide.
        let needle = raw(ortho(1.0e10, 10.0, 10.0));
        assert_eq!(
            fails(&args(&near, &needle, PPP, 3.0)),
            (TOO_MANY_CELLS, "linked-cell mesh is too fine".to_owned())
        );
        // Two points too far apart for a bin index.
        let far = [[0.0, 0.0, 0.0], [1.0e13, 0.0, 0.0]];
        assert_eq!(
            fails(&args(&far, &cube, [false; 3], 1.0)),
            (OVERFLOW, "n * k overflows".to_owned())
        );
        // A cutoff that needs more images than the cap.
        let speck = raw(ortho(1.0e-3, 1.0e-3, 1.0e-3));
        assert_eq!(fails(&args(&near, &speck, PPP, 10.0)).0, TOO_MANY_IMAGES);
        let bad = [[1.0, f64::NAN, 1.0], [2.0, 1.0, 1.0]];
        assert_eq!(fails(&args(&bad, &cube, PPP, 3.0)).0, NON_FINITE);
        // A negative edge of a diagonal cell is its length, not a bad cell.
        let turned = raw([[-10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
        assert!(Grid::build(&ops, &args(&near, &turned, PPP, 3.0)).is_ok());
        let flat = raw([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]]);
        assert_eq!(
            fails(&args(&near, &flat, PPP, 3.0)),
            (BAD_CELL, "singular or non-positive cell".to_owned())
        );
        assert_eq!(
            fails(&args(&near[..0], &cube, PPP, 3.0)),
            (EMPTY, "no points".to_owned())
        );
        assert_eq!(fails(&args(&near, &cube, PPP, -1.0)).0, BAD_CUTOFF);
        assert_eq!(fails(&args(&near, &cube, PPP, f64::INFINITY)).0, BAD_CUTOFF);
        let mut skinned = args(&near, &cube, PPP, 3.0);
        skinned.skin = -0.1;
        assert_eq!(fails(&skinned).0, BAD_CUTOFF);

        // Misuse.
        let mut odd = args(&near, &cube, PPP, 3.0);
        odd.boundary = 2;
        assert_eq!(fails(&odd).0, BAD_ARGUMENT);
        let mut short = args(&near, &cube, PPP, 3.0);
        short.size -= 1;
        assert_eq!(fails(&short).0, BAD_SIZE);
        let mut huge = args(&near, &cube, PPP, 3.0);
        huge.n = i32::MAX as u64 + 1;
        assert_eq!(fails(&huge).0, TOO_LARGE);
        huge.n = u64::MAX;
        assert_eq!(fails(&huge).0, TOO_LARGE);
        let mut no_points = args(&near, &cube, PPP, 3.0);
        no_points.xyz = std::ptr::null();
        assert_eq!(fails(&no_points).0, NULL);
        let mut no_cell = args(&near, &cube, PPP, 3.0);
        no_cell.cell = std::ptr::null();
        assert_eq!(fails(&no_cell).0, NULL);
        // The cell is not read when every axis is open.
        no_cell.periodic = [0; 3];
        assert!(Grid::build(&ops, &no_cell).is_ok());
        let mut ptr = std::ptr::null_mut();
        assert_eq!(unsafe { (ops.build)(std::ptr::null(), &mut ptr) }, NULL);
        let good = args(&near, &cube, PPP, 3.0);
        assert_eq!(unsafe { (ops.build)(&good, std::ptr::null_mut()) }, NULL);
        // A null grid is an error from every operation that can say so.
        let mut info = LcRowInfo {
            size: std::mem::size_of::<LcRowInfo>() as u32,
            ..LcRowInfo::default()
        };
        assert_eq!(unsafe { (ops.info)(std::ptr::null(), &mut info) }, NULL);
        let mut bound = 0u64;
        assert_eq!(unsafe { (ops.bound)(std::ptr::null(), &mut bound) }, NULL);
        assert_eq!(unsafe { (ops.update)(std::ptr::null_mut(), &good) }, NULL);
        let mut cursor = LcRowCursor::default();
        assert_eq!(
            unsafe { (ops.cursor)(std::ptr::null(), 0, 0, &mut cursor) },
            NULL
        );
        unsafe { (ops.free)(std::ptr::null_mut()) };
    }

    /// One member decides the boundary, and the skin only widens the
    /// radius.
    #[test]
    fn the_boundary_and_the_skin() {
        let ops = ops();
        let cube = raw(ortho(10.0, 12.0, 14.0));
        // 0 and 1 are exactly 2 apart; 0 and 2 are exactly 2 apart
        // through the image.
        let at = [[1.0, 1.0, 1.0], [3.0, 1.0, 1.0], [9.0, 1.0, 1.0]];
        let count = |args: &LcRowBuild| {
            let grid = Grid::build(&ops, args).unwrap();
            let mut seen = Seen::default();
            assert_eq!(grid.rows(0, 3, true, &mut seen), OK);
            (seen.rows.len(), grid.info())
        };
        let strict = args(&at, &cube, PPP, 2.0);
        assert_eq!(count(&strict).0, 0);
        let mut closed = strict;
        closed.boundary = CLOSED;
        let (rows, info) = count(&closed);
        assert_eq!((rows, info.boundary, info.radius), (2, CLOSED, 2.0));
        // The same radius from a cutoff and a skin: the boundary is
        // still the one the boundary member names.
        let mut skinned = strict;
        skinned.cutoff = 1.5;
        skinned.skin = 0.5;
        let (rows, info) = count(&skinned);
        assert_eq!((rows, info.boundary, info.radius), (0, STRICT, 2.0));
        skinned.boundary = CLOSED;
        assert_eq!(count(&skinned).0, 2);
        skinned.boundary = STRICT;
        skinned.skin = 0.75;
        assert_eq!(count(&skinned).0, 2);
        // On an open cell only the direct pair is there.
        let mut open = closed;
        open.periodic = [0; 3];
        assert_eq!(count(&open).0, 1);
        // A masked point has no row and is in none.
        let mask = [1i32, 0, 1];
        let mut masked = closed;
        masked.mask = mask.as_ptr();
        assert_eq!(count(&masked).0, 1);
        // An image of a point itself is a row unless it is excluded.
        let thin = raw(ortho(3.0, 12.0, 14.0));
        let alone = [[1.0, 1.0, 1.0]];
        let mut images = args(&alone, &thin, PPP, 3.5);
        let grid = Grid::build(&ops, &images).unwrap();
        let mut seen = Seen::default();
        assert_eq!(grid.rows(0, 1, false, &mut seen), OK);
        assert_eq!(seen.rows.len(), 2);
        assert!(seen.rows.iter().all(|row| row.0 == 0 && row.1 == 0));
        images.exclude_self_images = 1;
        let grid = Grid::build(&ops, &images).unwrap();
        assert_eq!(grid.info().exclude_self_images, 1);
        let mut seen = Seen::default();
        assert_eq!(grid.rows(0, 1, false, &mut seen), OK);
        assert!(seen.rows.is_empty());
    }

    /// What `reenter` needs to call `update` from inside a walk.
    struct Reenter {
        update: unsafe extern "C" fn(*mut LcRowGrid, *const LcRowBuild) -> i32,
        grid: *mut LcRowGrid,
        args: *const LcRowBuild,
        status: i32,
    }

    unsafe extern "C" fn reenter(user: *mut c_void, _row: *const LcRow) -> i32 {
        let state = unsafe { &mut *(user as *mut Reenter) };
        state.status = unsafe { (state.update)(state.grid, state.args) };
        1
    }

    #[test]
    fn an_update_gives_a_new_epoch_or_changes_nothing() {
        let ops = ops();
        let h = ortho(15.0, 16.0, 14.0);
        let cube = raw(h);
        let xyz = points(h, 200, 0.0, 1.0, 5);
        let n = xyz.len() as u64;
        let good = args(&xyz, &cube, PPP, 3.5);
        let grid = Grid::build(&ops, &good).unwrap();
        let first = grid.info();
        let mut want = Seen::default();
        assert_eq!(grid.rows(0, n, false, &mut want), OK);
        let mut held = grid.cursor(0, false);
        let mut block = [LcRow::default(); 4];
        let mut count = 0u64;
        let mut fill = |cursor: &mut LcRowCursor, end: u64, cap: u64, count: &mut u64| unsafe {
            (ops.fill)(grid.ptr, cursor, end, block.as_mut_ptr(), cap, count)
        };
        assert_eq!(fill(&mut held, n, 4, &mut count), OK);
        assert_eq!(count, 4);

        // A recoverable failure, and a misuse: the grid, its epoch, and
        // its cursors are as they were.
        let mut bad = good;
        bad.cutoff = -1.0;
        assert_eq!(unsafe { (ops.update)(grid.ptr, &bad) }, BAD_CUTOFF);
        let needle = raw(ortho(1.0e10, 16.0, 14.0));
        let mut fine = good;
        fine.cell = &needle;
        assert_eq!(unsafe { (ops.update)(grid.ptr, &fine) }, TOO_MANY_CELLS);
        assert_eq!(last_error(), "linked-cell mesh is too fine");
        assert_eq!(unsafe { (ops.update)(grid.ptr, std::ptr::null()) }, NULL);
        assert_eq!(grid.info(), first);
        let mut again = Seen::default();
        assert_eq!(grid.rows(0, n, false, &mut again), OK);
        assert_eq!(again.rows, want.rows);
        assert_eq!(fill(&mut held, n, 4, &mut count), OK);
        assert_eq!(count, 4);

        // An update from inside a walk is refused.
        let mut state = Reenter {
            update: ops.update,
            grid: grid.ptr,
            args: &good,
            status: 0,
        };
        let user = (&mut state as *mut Reenter).cast();
        assert_eq!(
            unsafe { (ops.rows)(grid.ptr, 0, n, 0, Some(reenter), user) },
            STOPPED
        );
        assert_eq!(state.status, BUSY);
        assert_eq!(grid.info(), first);

        // A cursor is checked before it is used: its range, then a
        // probe that moves nothing.
        let at = held;
        assert_eq!(fill(&mut held, n + 1, 4, &mut count), RANGE);
        assert_eq!((held, count), (at, 0));
        assert_eq!(
            fill(&mut held, at.point.saturating_sub(1), 4, &mut count),
            {
                if at.point == 0 {
                    OK
                } else {
                    RANGE
                }
            }
        );
        let probe =
            unsafe { (ops.fill)(grid.ptr, &mut held, n, std::ptr::null_mut(), 0, &mut count) };
        assert_eq!((probe, held, count), (OK, at, 0));
        assert_eq!(
            unsafe { (ops.fill)(grid.ptr, &mut held, n, std::ptr::null_mut(), 4, &mut count) },
            NULL
        );

        // A range that begins past its end is an error; an empty one is
        // not.
        let mut none = Seen::default();
        assert_eq!(grid.rows(9, 7, false, &mut none), RANGE);
        assert_eq!(grid.rows(7, 7, false, &mut none), OK);
        assert_eq!(grid.rows(0, n + 1, false, &mut none), RANGE);
        assert_eq!(last_error(), "point index is out of range");
        assert!(none.rows.is_empty());
        let mut cursor = LcRowCursor::default();
        assert_eq!(
            unsafe { (ops.cursor)(grid.ptr, n + 1, 0, &mut cursor) },
            RANGE
        );

        // An update that succeeds: a new epoch, new rows, and the old
        // cursor refused, by a read and by a probe.
        let fewer = args(&xyz[..150], &cube, PPP, 3.0);
        assert_eq!(unsafe { (ops.update)(grid.ptr, &fewer) }, OK);
        assert!(no_error());
        let second = grid.info();
        assert_ne!(second.epoch, first.epoch);
        assert_eq!((second.points, second.radius), (150, 3.0));
        assert_eq!(fill(&mut held, 150, 4, &mut count), STALE);
        assert_eq!((held, count), (at, 0));
        assert_eq!(fill(&mut held, 150, 0, &mut count), STALE);
        // A cursor of another grid is stale here.
        let other = Grid::build(&ops, &fewer).unwrap();
        assert_ne!(other.info().epoch, second.epoch);
        let mut foreign = other.cursor(0, false);
        assert_eq!(fill(&mut foreign, 150, 4, &mut count), STALE);
        // The rows are those of a grid built from the same arguments,
        // update after update.
        let mut built = Seen::default();
        assert_eq!(other.rows(0, 150, true, &mut built), OK);
        for round in 0..3 {
            let mut updated = Seen::default();
            assert_eq!(grid.rows(0, 150, true, &mut updated), OK);
            assert_eq!(updated.rows, built.rows, "round {round}");
            assert_eq!(unsafe { (ops.update)(grid.ptr, &fewer) }, OK);
        }
    }

    /// A point with no neighbour is passed over, so a read ends.
    #[test]
    fn a_fill_passes_points_with_no_entry() {
        let ops = ops();
        let cube = raw(ortho(100.0, 100.0, 100.0));
        let xyz: Vec<[f64; 3]> = (0..40)
            .map(|k| [2.0 + 20.0 * (k % 4) as f64, 5.0 + 9.0 * (k / 4) as f64, 3.0])
            .chain([[90.0, 90.0, 90.0], [90.5, 90.0, 90.0]])
            .collect();
        let n = xyz.len() as u64;
        let grid = Grid::build(&ops, &args(&xyz, &cube, PPP, 1.0)).unwrap();
        for half in [false, true] {
            let mut cursor = grid.cursor(0, half);
            let rows = grid.drain(&mut cursor, n, 8);
            assert_eq!(rows.len(), if half { 1 } else { 2 });
            assert_eq!((cursor.point, cursor.entry), (n, 0));
            // Up to the last pair there is nothing: one call ends the read.
            let mut cursor = grid.cursor(0, half);
            let mut block = [LcRow::default(); 8];
            let mut count = 9u64;
            let code =
                unsafe { (ops.fill)(grid.ptr, &mut cursor, 40, block.as_mut_ptr(), 8, &mut count) };
            assert_eq!((code, count, cursor.point), (OK, 0, 40));
        }
    }

    /// Reads of one grid from several threads, on overlapping ranges,
    /// each fill with its own cursor.
    #[test]
    fn several_threads_read_one_grid() {
        let ops = ops();
        let h = ortho(15.0, 16.0, 14.0);
        let cube = raw(h);
        let xyz = points(h, 300, 0.0, 1.0, 9);
        let n = xyz.len() as u64;
        let grid = Grid::build(&ops, &args(&xyz, &cube, PPP, 3.5)).unwrap();
        let mut want = Seen::default();
        assert_eq!(grid.rows(0, n, false, &mut want), OK);
        struct Shared<'a>(&'a Grid<'a>);
        // Safety: the operations called below only read the grid.
        unsafe impl Sync for Shared<'_> {}
        let shared = Shared(&grid);
        std::thread::scope(|scope| {
            for worker in 0..6usize {
                let (shared, want) = (&shared, &want);
                scope.spawn(move || {
                    let grid = shared.0;
                    if worker % 2 == 0 {
                        let mut seen = Seen::default();
                        assert_eq!(grid.rows(0, n, false, &mut seen), OK);
                        assert_eq!(seen.rows, want.rows);
                    } else {
                        let mut cursor = grid.cursor(0, false);
                        assert_eq!(grid.drain(&mut cursor, n, 5 + worker), want.rows);
                    }
                });
            }
        });
    }

    /// The C build takes `diag(-15, -15, 15)` as the cube of edge 15:
    /// the rows, their shifts, distances, and vectors are those of the
    /// lengths, on the periodic cell and with an open axis.
    #[test]
    fn a_negative_diagonal_edge_gives_the_rows_of_its_length() {
        let ops = ops();
        let turned = raw([[-15.0, 0.0, 0.0], [0.0, -15.0, 0.0], [0.0, 0.0, 15.0]]);
        let lengths = raw(ortho(15.0, 15.0, 15.0));
        let xyz = points(ortho(15.0, 15.0, 15.0), 300, -1.0, 1.0, 0x77);
        let n = xyz.len() as u64;
        for periodic in [PPP, [true, true, false]] {
            for half in [true, false] {
                let read = |cell: &LcCell| {
                    let grid = Grid::build(&ops, &args(&xyz, cell, periodic, 3.0)).unwrap();
                    let mut seen = Seen::default();
                    assert_eq!(grid.rows(0, n, half, &mut seen), OK);
                    let mut cursor = grid.cursor(0, half);
                    assert_eq!(grid.drain(&mut cursor, n, 17), seen.rows);
                    seen
                };
                let want = read(&lengths);
                let got = read(&turned);
                assert!(!want.rows.is_empty());
                assert_eq!(got.rows, want.rows, "{periodic:?} half {half}");
                assert_eq!(got.vectors, want.vectors, "{periodic:?} half {half}");
            }
        }
    }

    /// One `NeighborRequest` in the stream framing, written word by word
    /// from the layout of the schema, as a host without Cap'n Proto
    /// writes it.
    #[cfg(feature = "request")]
    #[allow(clippy::too_many_arguments)]
    fn request_words(
        cutoff: f64,
        skin: f64,
        cut: u8,
        full: bool,
        exclude_self: bool,
        periodic: [bool; 3],
        lattice: [f64; 9],
        n: u32,
    ) -> Vec<u8> {
        let list = |offset: u64, size_code: u64, count: u64| {
            (offset << 2) | 1 | (((count << 3) | size_code) << 32)
        };
        let mut w = [0u64; 24];
        w[0] = 23 << 32;
        let m = &mut w[1..];
        m[0] = (6 << 32) | (3 << 48);
        m[1] = cutoff.to_bits();
        m[2] = skin.to_bits();
        m[3] = (u64::from(cut) << 8) | (u64::from(exclude_self) << 19);
        m[5] = u64::from(full);
        m[7] = list(2, 1, 3);
        m[8] = list(2, 7, 2);
        m[10] = u64::from(periodic[0]) | u64::from(periodic[1]) << 1 | u64::from(periodic[2]) << 2;
        m[11] = (1 << 2) | (1 << 32) | (1 << 48);
        m[12] = u64::from(n);
        m[13] = list(0, 5, 9);
        for (k, v) in lattice.iter().enumerate() {
            m[14 + k] = v.to_bits();
        }
        w.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[cfg(feature = "request")]
    #[test]
    fn a_request_builds_the_grid_it_declares() {
        let ops = ops();
        let build_request = ops.raw.build_request.unwrap();
        let h = tilted(16.0, [0.25, -0.15, 0.2]);
        let c_cell = raw(h);
        let xyz = points(h, 300, -0.4, 1.4, 41);
        let n = xyz.len() as u64;
        let from = |bytes: &[u8], half: &mut i32| {
            let args = LcRowRequest {
                size: std::mem::size_of::<LcRowRequest>() as u32,
                reserved: 0,
                xyz: xyz.as_ptr().cast(),
                n,
                mask: std::ptr::null(),
                request: bytes.as_ptr(),
                request_len: bytes.len() as u64,
            };
            let mut ptr = std::ptr::NonNull::<LcRowGrid>::dangling().as_ptr();
            let code = unsafe { build_request(&args, half, &mut ptr) };
            assert_eq!(code == OK, !ptr.is_null());
            (code, Grid { ops: &ops, ptr })
        };
        // (cutoff, skin, cut) and the build it must equal.
        for (cutoff, skin, cut, radius, boundary) in [
            (3.5, 0.0, 0u8, 3.5, STRICT),
            (3.0, 0.5, 1, 3.5, STRICT),
            (3.5, 0.0, 1, 3.5, CLOSED),
        ] {
            for (full, periodic, exclude) in [
                (true, PPP, false),
                (false, [true, false, true], true),
                (true, [false; 3], false),
            ] {
                let bytes = request_words(
                    cutoff, skin, cut, full, exclude, periodic, c_cell.h, n as u32,
                );
                let mut half = -1;
                let (code, grid) = from(&bytes, &mut half);
                assert_eq!(code, OK, "{}", last_error());
                assert_eq!(half, i32::from(!full));
                let info = grid.info();
                assert_eq!((info.radius, info.boundary), (radius, boundary));
                assert_eq!(info.exclude_self_images, i32::from(exclude));
                let mut direct = args(&xyz, &c_cell, periodic, radius);
                direct.boundary = boundary;
                direct.exclude_self_images = i32::from(exclude);
                let built = Grid::build(&ops, &direct).unwrap();
                let (mut got, mut want) = (Seen::default(), Seen::default());
                assert_eq!(grid.rows(0, n, !full, &mut got), OK);
                assert_eq!(built.rows(0, n, !full, &mut want), OK);
                assert!(!want.rows.is_empty());
                assert_eq!(got.rows, want.rows);
            }
        }
        // A strict cut takes no skin, the count must be the points, and
        // bytes that are no message do not decode.
        let mut half = -1;
        let skinned = request_words(3.0, 0.5, 0, true, false, PPP, c_cell.h, n as u32);
        assert_eq!(from(&skinned, &mut half).0, BAD_ARGUMENT);
        assert_eq!(last_error(), "NeighborRequest.skin needs cut = 1 (loose)");
        let miscounted = request_words(3.0, 0.0, 0, true, false, PPP, c_cell.h, 7);
        assert_eq!(from(&miscounted, &mut half).0, BAD_ARGUMENT);
        assert_eq!(from(&[0xff; 24], &mut half).0, BAD_ARGUMENT);
        assert!(last_error().starts_with("NeighborRequest does not decode"));
        assert_eq!(half, -1, "a failed build writes no shell");
        // A geometry code comes through the request entry unchanged.
        let needle = raw(ortho(1.0e10, 10.0, 10.0));
        let fine = request_words(3.0, 0.0, 0, true, false, PPP, needle.h, n as u32);
        assert_eq!(from(&fine, &mut half).0, TOO_MANY_CELLS);
        let mut ptr = std::ptr::null_mut();
        assert_eq!(
            unsafe { build_request(std::ptr::null(), &mut half, &mut ptr) },
            NULL
        );
    }

    static EXIT_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Calls the library when it is dropped, as a host object kept in
    /// thread-local storage does when its thread ends.
    struct CallsAtExit;

    impl Drop for CallsAtExit {
        fn drop(&mut self) {
            // A failing call and a succeeding one: both touch the error slot.
            assert_eq!(unsafe { lc_row_ops_get(std::ptr::null_mut()) }, NULL);
            let mut table = LcRowOps {
                size: std::mem::size_of::<LcRowOps>() as u32,
                ..LcRowOps::default()
            };
            assert_eq!(unsafe { lc_row_ops_get(&mut table) }, OK);
            let _ = unsafe { lc_last_error() };
            EXIT_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    thread_local! {
        static AT_EXIT: CallsAtExit = const { CallsAtExit };
    }

    /// A call made from a thread-local destructor, after the thread's
    /// error slot may already be destroyed, returns its status and does
    /// not abort the process.
    #[test]
    fn a_call_during_thread_teardown_returns_its_status() {
        std::thread::spawn(|| {
            // This destructor is registered before the library's error
            // slot, and destructors run in reverse order of registration.
            AT_EXIT.with(|_| ());
            assert_eq!(unsafe { lc_row_ops_get(std::ptr::null_mut()) }, NULL);
            assert_eq!(last_error(), "null pointer");
        })
        .join()
        .unwrap();
        assert_eq!(EXIT_CALLS.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// Rebuild a host-owned row grid from the thread-local destructor.
    struct RowBuildAtExit {
        xyz: Vec<[f64; 3]>,
        cell: LcCell,
        builds: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Drop for RowBuildAtExit {
        fn drop(&mut self) {
            let ops = ops();
            let live = Grid::build(&ops, &args(&self.xyz, &self.cell, PPP, 2.0))
                .expect("destructor row build");
            assert_eq!(live.info().points, self.xyz.len() as u64);
            self.builds
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    fn row_build_during_teardown(threads: c_int) {
        let builds = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        unsafe { lc_set_threads(threads) };
        let h = ortho(20.0, 20.0, 20.0);
        let xyz = points(h, 4096, 0.0, 1.0, 19);
        let cell = raw(h);
        let builds_worker = builds.clone();
        std::thread::spawn(move || {
            thread_local! {
                static AT_EXIT: std::cell::RefCell<Option<RowBuildAtExit>> =
                    const { std::cell::RefCell::new(None) };
            }
            AT_EXIT.with(|slot| {
                *slot.borrow_mut() = Some(RowBuildAtExit {
                    xyz: xyz.clone(),
                    cell,
                    builds: builds_worker.clone(),
                });
            });
            let ops = ops();
            let live = Grid::build(&ops, &args(&xyz, &cell, PPP, 2.0)).expect("live build");
            assert_eq!(live.info().points, xyz.len() as u64);
        })
        .join()
        .expect("destructor row build must not panic the worker");
        assert_eq!(builds.load(std::sync::atomic::Ordering::SeqCst), 1);
        unsafe { lc_set_threads(0) };
    }

    #[test]
    fn a_row_build_during_thread_teardown_uses_the_selected_pool() {
        for threads in [0, 2] {
            row_build_during_teardown(threads);
        }
    }
}

#[test]
fn row_grid_reads_a_smaller_cutoff_without_rebinning() {
    for h in [ortho(5.0, 6.0, 7.0), tilted(5.0, [0.35, -0.28, 0.19])] {
        let cell = cell_of(h);
        let xyz = points(h, 37, -2.0, 2.5, 198721);
        for closed in [false, true] {
            let query = query_of([true; 3], 9.0, None, Some(1.25), closed, false);
            let grid = RowGrid::build(&xyz, &cell, &query).unwrap();
            let mut selected = Vec::new();
            for (i, radius) in [(0, 1.3), (7, 5.7), (12, 7.2), (36, 9.0)] {
                selected.clear();
                grid.for_point_within(i, radius, false, |row| selected.push(entry_key(row)))
                    .unwrap();
                let mut expected = Vec::new();
                grid.for_point(i, false, |row| {
                    if row.dist2 < radius * radius || (closed && row.dist2 == radius * radius) {
                        expected.push(entry_key(row));
                    }
                })
                .unwrap();
                assert_eq!(selected, expected, "row {i} at {radius}, lattice {h:?}");
                if radius >= 7.2 {
                    assert!(selected.iter().any(|row| row.0 == row.1 && row.2 != [0; 3]));
                }
            }
            for radius in [0.0, f64::NAN, 10.0] {
                assert!(matches!(
                    grid.for_point_within(0, radius, false, |_| ()),
                    Err(Error::BadCutoff)
                ));
            }
        }
    }
}

#[test]
fn row_grid_shell_excludes_the_inner_boundary() {
    let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let xyz = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [8.0, 0.0, 0.0]];
    let query = query_of([true; 3], 3.0, None, None, true, false);
    let grid = RowGrid::build(&xyz, &cell, &query).unwrap();
    let hit = grid
        .try_for_point_shell(0, 1.0, 2.0, false, |row| {
            ControlFlow::Break((row.j, row.shift, row.dist2))
        })
        .unwrap();
    assert_eq!(hit, ControlFlow::Break((2, [-1, 0, 0], 4.0)));
}
