//! Rows of a cell a thousand times as long as it is wide, at a cutoff of
//! hundreds of widths: every image of brute force and no other, on either
//! end of the bin order. The reach box holds about 7.5e7 bin offsets, and
//! at most four of the 999 bins hold a point.

use linkcell::{pairs_within_csr, Cell, PairCsr, PbcQuery, RowGrid};

const LONG: f64 = 1000.0;
const CUTOFF: f64 = 210.0;

/// Four points spread over a cell of edges `edges`.
fn points(edges: [f64; 3]) -> Vec<[f64; 3]> {
    [
        [0.127, 0.313, 0.741],
        [0.206, 0.892, 0.068],
        [0.481, 0.557, 0.436],
        [0.934, 0.129, 0.875],
    ]
    .iter()
    .map(|s| std::array::from_fn(|a| s[a] * edges[a]))
    .collect()
}

/// Every image within the cutoff but a point itself, as target, shift,
/// and squared distance, in that order.
fn brute(xyz: &[[f64; 3]], edges: [f64; 3], i: usize) -> Vec<(usize, [i32; 3], f64)> {
    let reach = edges.map(|edge| (CUTOFF / edge).ceil() as i32);
    let cut2 = CUTOFF * CUTOFF;
    let mut rows = Vec::new();
    for (j, q) in xyz.iter().enumerate() {
        for x in -reach[0]..=reach[0] {
            for y in -reach[1]..=reach[1] {
                for z in -reach[2]..=reach[2] {
                    let shift = [x, y, z];
                    if i == j && shift == [0; 3] {
                        continue;
                    }
                    let d: [f64; 3] =
                        std::array::from_fn(|a| q[a] - xyz[i][a] + f64::from(shift[a]) * edges[a]);
                    let dist2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if dist2 < cut2 {
                        rows.push((j, shift, dist2));
                    }
                }
            }
        }
    }
    rows
}

/// A component is a difference of two folded coordinates and a shift, none
/// above `LONG + CUTOFF`: four roundings of at most `2^-53` of it each. Its
/// square is off by twice the component, below the cutoff, times that; the
/// two calls and the three components make twelve such terms.
fn tolerance() -> f64 {
    12.0 * 2.0 * CUTOFF * 4.0 * (LONG + CUTOFF) * 0.5 * f64::EPSILON
}

#[test]
fn a_long_thin_cell_gives_every_image_within_a_wide_cutoff() {
    for edges in [[LONG, 1.0, 1.0], [1.0, 1.0, LONG]] {
        let cell = Cell::ortho(edges[0], edges[1], edges[2]).unwrap();
        let xyz = points(edges);
        let query = PbcQuery::periodic(CUTOFF);
        let grid = RowGrid::build(&xyz, &cell, &query).unwrap();
        let mut csr = PairCsr::default();
        pairs_within_csr(&xyz, &cell, &query, true, &mut csr).unwrap();
        for i in 0..xyz.len() {
            let want = brute(&xyz, edges, i);
            assert!(want.len() > 100_000, "{edges:?} row {i}: {}", want.len());

            let mut got = Vec::new();
            grid.for_rows(i..i + 1, false, |row| {
                got.push((row.j, row.shift, row.dist2))
            })
            .unwrap();
            got.sort_unstable_by_key(|&(j, shift, _)| (j, shift));
            assert_eq!(got.len(), want.len(), "{edges:?} row {i}");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!((g.0, g.1), (w.0, w.1), "{edges:?} row {i}");
                assert!((g.2 - w.2).abs() <= tolerance(), "{edges:?}: {g:?} {w:?}");
            }

            // A CSR row keeps the nearest image of every other point.
            let row = csr.offsets[i] as usize..csr.offsets[i + 1] as usize;
            let mut nearest: Vec<(i32, f64)> = Vec::new();
            for &(j, _, dist2) in want.iter().filter(|w| w.0 != i) {
                match nearest.last_mut() {
                    Some(last) if last.0 == j as i32 => last.1 = last.1.min(dist2),
                    _ => nearest.push((j as i32, dist2)),
                }
            }
            let columns: Vec<i32> = nearest.iter().map(|n| n.0).collect();
            assert_eq!(csr.cols[row.clone()], columns, "{edges:?} row {i}");
            for (got, want) in csr.dist2[row].iter().zip(&nearest) {
                assert!(
                    (got - want.1).abs() <= tolerance(),
                    "{edges:?}: {got} {want:?}"
                );
            }
        }
    }
}
