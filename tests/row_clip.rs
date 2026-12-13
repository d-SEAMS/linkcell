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
