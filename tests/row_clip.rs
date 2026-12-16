//! The row clip is an argument of one walk. A later cutoff CSR, and a
//! later unclipped row, match a walk that never saw the clip.
use linkcell::{pairs_within_csr, Cell, PairCsr, PbcQuery, RowClip, RowGrid};

fn points() -> Vec<[f64; 3]> {
    vec![
        [10.0, 15.0, 15.0],
        [10.4, 15.2, 15.1],
        [10.2, 28.5, 15.0],
        [22.0, 15.0, 15.0],
        [10.0, 15.0, 4.0],
        [2.0, 2.0, 2.0],
    ]
}

fn query(cutoff: f64) -> PbcQuery<'static> {
    PbcQuery::periodic(cutoff).cell_hint(Some(3.0))
}

fn clip() -> RowClip {
    RowClip {
        lower: [-10.0, -1.0, -1.0],
        upper: [10.0, 1.0, 1.0],
    }
}

fn cell() -> Cell {
    Cell::ortho(30.0, 30.0, 30.0).unwrap()
}

type Hit = (usize, [i32; 3], u64);

fn within(grid: &RowGrid, radius: f64) -> Vec<Hit> {
    let mut rows = Vec::new();
    grid.for_point_within(0, radius, false, |row| {
        rows.push((row.j, row.shift, row.dist2.to_bits()));
    })
    .unwrap();
    rows
}

fn within_clip(grid: &RowGrid, radius: f64) -> Vec<Hit> {
    let mut rows = Vec::new();
    grid.for_point_within_clip(0, radius, false, clip(), |row| {
        rows.push((row.j, row.shift, row.dist2.to_bits()));
    })
    .unwrap();
    rows
}

fn csr_of(xyz: &[[f64; 3]], cutoff: f64) -> PairCsr {
    let mut out = PairCsr::default();
    pairs_within_csr(xyz, &cell(), &query(cutoff), true, &mut out).unwrap();
    out
}

/// Clip call, then the cutoff CSR `linkcellCutoffCsr` runs, on one thread.
/// Both that CSR and the next unclipped row match a thread that never
/// received the clip. The packagefile kept the box in a thread-local and
/// the following row did not match.
#[test]
fn clipped_row_then_cutoff_csr_matches_a_fresh_thread() {
    const CUTOFF: f64 = 20.0;
    let xyz = points();
    let grid = RowGrid::build(&xyz, &cell(), &query(CUTOFF)).unwrap();
    let clipped = within_clip(&grid, CUTOFF);
    let plain = within(&grid, CUTOFF);
    assert!(clipped.len() < plain.len());
    let here = csr_of(&xyz, CUTOFF);
    let again = within(&grid, CUTOFF);
    let (clean_csr, clean_row) = std::thread::spawn(|| {
        let xyz = points();
        let grid = RowGrid::build(&xyz, &cell(), &query(CUTOFF)).unwrap();
        (csr_of(&xyz, CUTOFF), within(&grid, CUTOFF))
    })
    .join()
    .unwrap();
    assert_eq!(here.offsets, clean_csr.offsets);
    assert_eq!(here.cols, clean_csr.cols);
    assert_eq!(here.dist2, clean_csr.dist2);
    assert_eq!(again, clean_row);
    assert_eq!(again, plain);
}

/// Rows the packagefile clip emitted for this box, in its visit order,
/// with its distance bits.
#[test]
fn clipped_rows_match_the_packagefile_clip() {
    const CUTOFF: f64 = 20.0;
    let xyz = points();
    let grid = RowGrid::build(&xyz, &cell(), &query(CUTOFF)).unwrap();
    let full = [
        (3, [-1, 0, 0], 4644407484470001664),
        (1, [0, 0, 0], 4596734067664517829),
        (3, [0, 0, 0], 4639270566145032192),
    ];
    assert_eq!(within_clip(&grid, CUTOFF), full);
    let radius_16 = [
        (1, [0, 0, 0], 4596734067664517829),
        (3, [0, 0, 0], 4639270566145032192),
    ];
    assert_eq!(within_clip(&grid, 16.0), radius_16);
    let mut shell = Vec::new();
    let walked = grid
        .try_for_point_shell_clip(0, 4.0, CUTOFF, false, clip(), |row| {
            shell.push((row.j, row.shift, row.dist2.to_bits()));
            std::ops::ControlFlow::<()>::Continue(())
        })
        .unwrap();
    assert!(walked.is_continue());
    let shell_kept = [
        (3, [-1, 0, 0], 4644407484470001664),
        (3, [0, 0, 0], 4639270566145032192),
    ];
    assert_eq!(shell, shell_kept);
    // Kept hits are the unclipped hits, same bits, in the same order.
    let plain = within(&grid, CUTOFF);
    let mut kept = plain.clone();
    kept.retain(|hit| full.contains(hit));
    assert_eq!(kept, full);
}

/// A NaN fails every corner test, so a bound holding one is the
/// unclipped walk rather than a walk that drops bins able to cut.
#[test]
fn a_nan_bound_walks_every_bin() {
    const CUTOFF: f64 = 20.0;
    let xyz = points();
    let grid = RowGrid::build(&xyz, &cell(), &query(CUTOFF)).unwrap();
    let plain = within(&grid, CUTOFF);
    for axis in 0..3 {
        for side in 0..2 {
            let mut bounds = clip();
            if side == 0 {
                bounds.lower[axis] = f64::NAN;
            } else {
                bounds.upper[axis] = f64::NAN;
            }
            let mut rows = Vec::new();
            grid.for_point_within_clip(0, CUTOFF, false, bounds, |row| {
                rows.push((row.j, row.shift, row.dist2.to_bits()));
            })
            .unwrap();
            assert_eq!(rows, plain);
        }
    }
}

/// The bounds travel with the call. A worker that never ran on this
/// thread still keeps the packagefile rows.
#[test]
fn a_worker_honours_the_clip_argument() {
    const CUTOFF: f64 = 20.0;
    let bounds = clip();
    let on_worker = std::thread::spawn(move || {
        let xyz = points();
        let grid = RowGrid::build(&xyz, &cell(), &query(CUTOFF)).unwrap();
        let mut rows = Vec::new();
        grid.for_point_within_clip(0, CUTOFF, false, bounds, |row| {
            rows.push((row.j, row.shift, row.dist2.to_bits()));
        })
        .unwrap();
        rows
    })
    .join()
    .unwrap();
    let full = [
        (3, [-1, 0, 0], 4644407484470001664),
        (1, [0, 0, 0], 4596734067664517829),
        (3, [0, 0, 0], 4639270566145032192),
    ];
    assert_eq!(on_worker, full);
}

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

type Seen = (usize, [i32; 3], u64, [f64; 3]);

/// A row cuts the box when some corner `v` has `|d + v|^2 < |v|^2`
/// for its vector `d`, with a margin for the rounding of `d`.
fn cuts(row: &Seen, bounds: &RowClip) -> bool {
    let dist2 = f64::from_bits(row.2);
    let d = row.3;
    (0..8).any(|mask: u32| {
        let v: [f64; 3] = std::array::from_fn(|a| {
            if mask & (1 << a) != 0 {
                bounds.upper[a]
            } else {
                bounds.lower[a]
            }
        });
        dist2 + 2.0 * (d[0] * v[0] + d[1] * v[1] + d[2] * v[2]) <= -1e-9 * (1.0 + dist2)
    })
}

/// On orthorhombic, triclinic, and skewed cells, with cutoffs past half
/// a cell so rows reach several images, and with points outside the
/// cell, the clipped row keeps every row that cuts the box, in the
/// unclipped order with the same bits, for full and half rows and a
/// narrower radius.
#[test]
fn a_clipped_row_keeps_every_row_that_cuts_the_box() {
    let cells = [
        [[10.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 12.0]],
        [[9.0, 0.0, 0.0], [3.1, 8.2, 0.0], [-2.4, 1.7, 7.5]],
        [[6.0, 0.0, 0.0], [5.2, 4.0, 0.0], [4.8, 3.3, 3.0]],
        [[3.0, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 4.0]],
    ];
    let mut dropped = 0usize;
    for (k, h) in cells.into_iter().enumerate() {
        for (cutoff, lo, hi) in [(2.5, 0.0, 1.0), (4.0, -0.5, 1.5)] {
            let mut next = rng(7 + k as u64);
            let xyz: Vec<[f64; 3]> = (0..40)
                .map(|_| {
                    let s = [
                        lo + (hi - lo) * next(),
                        lo + (hi - lo) * next(),
                        lo + (hi - lo) * next(),
                    ];
                    std::array::from_fn(|a| s[0] * h[0][a] + s[1] * h[1][a] + s[2] * h[2][a])
                })
                .collect();
            let lattice = Cell::from_vectors(h[0], h[1], h[2], [0.0; 3]).unwrap();
            let grid = RowGrid::build(&xyz, &lattice, &PbcQuery::periodic(cutoff)).unwrap();
            for i in 0..xyz.len() {
                let s = 0.6 * cutoff;
                let bounds = RowClip {
                    lower: [-s * next(), -s * next(), -s * next()],
                    upper: [s * next(), s * next(), s * next()],
                };
                for half in [false, true] {
                    for radius in [cutoff, 0.7 * cutoff] {
                        let mut plain: Vec<Seen> = Vec::new();
                        grid.for_point_within(i, radius, half, |row| {
                            plain.push((row.j, row.shift, row.dist2.to_bits(), row.vector));
                        })
                        .unwrap();
                        let mut clipped: Vec<Seen> = Vec::new();
                        grid.for_point_within_clip(i, radius, half, bounds, |row| {
                            clipped.push((row.j, row.shift, row.dist2.to_bits(), row.vector));
                        })
                        .unwrap();
                        for row in plain.iter().filter(|row| cuts(row, &bounds)) {
                            assert!(clipped.contains(row), "cell {k} point {i} lost {row:?}");
                        }
                        let mut kept = plain.clone();
                        kept.retain(|row| clipped.contains(row));
                        assert_eq!(kept, clipped);
                        dropped += plain.len() - clipped.len();
                    }
                }
            }
        }
    }
    assert!(dropped > 0);
}
