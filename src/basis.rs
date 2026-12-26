//! The lattice vectors a periodic search works in.
//!
//! One lattice has many cells. A search looks across `cutoff / width`
//! images on each axis, and the more slanted the vectors are, the smaller
//! the widths: `b + 17 a` in place of `b` divides one of them by 17. The
//! stencil then holds images that are far away, in time and memory that
//! grow with the slant. A search of such a cell takes the short vectors of
//! the same lattice and reports its shifts in the vectors it was given.
//!
//! A box with a negative edge has the same need. Its [`Cell`] stores that
//! vector turned round, so a caller that holds the vectors it built the cell
//! from counts its shifts the other way along it ([`Turned`]).

use crate::cell::Cell;
use crate::pairs::{keep_half, PairColumns};
use crate::Error;

/// Cell volume over the product of the face widths, from which a cell is
/// searched in its short vectors. The ratio is 1 for a box and about 2 at
/// most for short vectors. Below 8 the caller's vectors are kept, so a cell
/// of ordinary tilt has the rows, the order and the bits it always had.
const SLANTED: f64 = 8.0;

/// Most images of a search in the short vectors. A lattice that needs more
/// is dense in itself and not through its slant: the search keeps the
/// vectors given, and the caps they are held to.
const IMAGES: f64 = (1u64 << 20) as f64;

/// The axes on which a cell stores the vector given turned round: those of
/// a negative edge, when the cell is a box to within rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Turned([bool; 3]);

impl Turned {
    /// `given` holds the vectors `cell` was built from. They are compared
    /// with the stored ones, so what counts as a box is left to minimage.
    pub(crate) fn of(given: [[f64; 3]; 3], cell: &Cell) -> Self {
        let stored = cell.h();
        Turned(std::array::from_fn(|a| {
            stored[a] == given[a].map(|x: f64| -x)
        }))
    }

    pub(crate) fn any(self) -> bool {
        self.0 != [false; 3]
    }

    /// A shift counted along the stored vectors, along the ones given.
    ///
    /// `one_side` says that the row is an atom with its own image in a half
    /// list. Such a list holds the image [`keep_half`] keeps, and that is
    /// the opposite one when the first nonzero count changes its sign. The
    /// second value is true then, and the vector of the row turns with it.
    pub(crate) fn given(self, shift: [i32; 3], one_side: bool) -> Result<([i32; 3], bool), Error> {
        if !self.any() {
            return Ok((shift, false));
        }
        let back = |s: [i32; 3], turned: [bool; 3]| -> Result<[i32; 3], Error> {
            let mut out = s;
            for a in 0..3 {
                if turned[a] {
                    out[a] = s[a].checked_neg().ok_or(Error::Overflow)?;
                }
            }
            Ok(out)
        };
        let given = back(shift, self.0)?;
        if one_side && !keep_half(0, 0, given) {
            Ok((back(given, [true; 3])?, true))
        } else {
            Ok((given, false))
        }
    }
}

/// The shifts of `rows` in the vectors `given` that `cell` was built from,
/// where the search counted them along the stored ones. For the Python
/// module, whose caller never sees the cell.
#[doc(hidden)]
pub fn shifts_as_given(
    given: [[f64; 3]; 3],
    cell: &Cell,
    half: bool,
    rows: &mut PairColumns,
) -> Result<(), Error> {
    let turned = Turned::of(given, cell);
    if turned.any() {
        for ((shift, i), j) in rows.shift.iter_mut().zip(&rows.i).zip(&rows.j) {
            *shift = turned.given(*shift, half && i == j)?.0;
        }
    }
    Ok(())
}

/// The vectors a search works in, where they are not the ones given.
#[derive(Clone, Debug)]
pub(crate) struct Basis {
    /// The same lattice and origin in the vectors of the search.
    pub(crate) cell: Cell,
    /// Each vector of the search as whole numbers of the vectors given.
    turn: [[i64; 3]; 3],
}

impl Basis {
    /// The vectors to search `cell` in within `cutoff`, for shifts counted
    /// along `given`, or `None` when those of `cell` serve both.
    pub(crate) fn of(given: [[f64; 3]; 3], cell: &Cell, cutoff: f64) -> Option<Self> {
        let turned = Turned::of(given, cell);
        if turned.any() {
            // A turned cell is a box, which has no shorter vectors.
            return Some(Basis {
                cell: *cell,
                turn: std::array::from_fn(|a| {
                    let mut row = [0; 3];
                    row[a] = if turned.0[a] { -1 } else { 1 };
                    row
                }),
            });
        }
        Self::of_slanted(cell, cutoff)
    }

    /// The short vectors of `cell` for a search within `cutoff`, or `None`
    /// when it can use `cell` as it is.
    pub(crate) fn of_slanted(cell: &Cell, cutoff: f64) -> Option<Self> {
        if cell.is_ortho() {
            return None;
        }
        let h = cell.h();
        let [wa, wb, wc] = cell.widths();
        if det(h).abs() < SLANTED * (wa * wb * wc) {
            return None;
        }
        let basis = Self::shortened(cell)?;
        let images: f64 = basis
            .cell
            .widths()
            .iter()
            .map(|w| 2.0 * (cutoff / w).ceil() + 1.0)
            .product();
        (images <= IMAGES).then_some(basis)
    }

    fn shortened(cell: &Cell) -> Option<Self> {
        let mut rows = std::array::from_fn(|r| Vector {
            v: cell.h()[r],
            turn: std::array::from_fn(|a| i64::from(a == r)),
        });
        shorten(&mut rows)?;
        // The order with the largest diagonal, and positive diagonal
        // entries: the short vectors of a slanted box are then a box, which
        // minimage takes without turning a vector round.
        const ORDERS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let diagonal = |o: &[usize; 3]| (rows[o[0]].v[0] * rows[o[1]].v[1] * rows[o[2]].v[2]).abs();
        let mut order = ORDERS[0];
        for o in ORDERS {
            if diagonal(&o) > diagonal(&order) {
                order = o;
            }
        }
        let [a, b, c] = std::array::from_fn(|r| {
            let row = rows[order[r]];
            if row.v[r] < 0.0 {
                Vector {
                    v: row.v.map(|x| -x),
                    turn: row.turn.map(|k| -k),
                }
            } else {
                row
            }
        });
        Some(Basis {
            cell: Cell::from_vectors(a.v, b.v, c.v, cell.origin()).ok()?,
            turn: [a.turn, b.turn, c.turn],
        })
    }

    /// A shift counted in the vectors of the search, in the vectors given.
    #[inline]
    pub(crate) fn given(&self, s: [i64; 3]) -> [i64; 3] {
        std::array::from_fn(|b| {
            (0..3)
                .map(|a| s[a].saturating_mul(self.turn[a][b]))
                .fold(0, i64::saturating_add)
        })
    }

    /// The largest shift, on each of the vectors given, of an image at most
    /// `repeats` vectors of the search away.
    pub(crate) fn given_repeats(&self, repeats: [i32; 3]) -> [i64; 3] {
        std::array::from_fn(|b| {
            (0..3)
                .map(|a| i64::from(repeats[a]).saturating_mul(self.turn[a][b].abs()))
                .fold(0, i64::saturating_add)
        })
    }
}

/// A lattice vector, and the whole numbers of the given ones it is.
#[derive(Clone, Copy)]
struct Vector {
    v: [f64; 3],
    turn: [i64; 3],
}

impl Vector {
    /// `self - k other`, or `None` when a whole number passes `i32`.
    fn less(&self, k: f64, other: &Vector) -> Option<Vector> {
        let most = i64::from(i32::MAX);
        if k.is_nan() || k.abs() > most as f64 {
            return None;
        }
        let mut out = *self;
        for a in 0..3 {
            out.v[a] -= k * other.v[a];
            out.turn[a] -= k as i64 * other.turn[a];
            if out.turn[a].abs() > most {
                return None;
            }
        }
        Some(out)
    }
}

/// Replace the basis by a Minkowski-reduced one: the longest vector less
/// the combination of the other two nearest to it, until none gets
/// shorter (Nguyen and Stehlé, ACM Trans. Algorithms 5, 46, 2009). minimage
/// has this reduction, without the whole numbers that turn a shift back.
fn shorten(rows: &mut [Vector; 3]) -> Option<()> {
    // A gain below this is rounding, and could be taken back for ever.
    const GAIN: f64 = 1.0 - 1.0e-10;
    loop {
        rows.sort_by(|p, q| dot(p.v, p.v).total_cmp(&dot(q.v, q.v)));
        let [u, v, w] = *rows;
        let (uu, uv, vv) = (dot(u.v, u.v), dot(u.v, v.v), dot(v.v, v.v));
        let middle = v.less((uv / uu).round(), &u)?;
        if dot(middle.v, middle.v) < vv * GAIN {
            rows[1] = middle;
            continue;
        }
        let (wu, wv) = (dot(w.v, u.v), dot(w.v, v.v));
        let plane = uu * vv - uv * uv;
        let x = ((wu * vv - wv * uv) / plane).round();
        let y = ((wv * uu - wu * uv) / plane).round();
        let mut best = w;
        for dx in [0.0, -1.0, 1.0] {
            for dy in [0.0, -1.0, 1.0] {
                let trial = w.less(x + dx, &u)?.less(y + dy, &v)?;
                if dot(trial.v, trial.v) < dot(best.v, best.v) {
                    best = trial;
                }
            }
        }
        if dot(best.v, best.v) >= dot(w.v, w.v) * GAIN {
            return Some(());
        }
        rows[2] = best;
    }
}

fn dot(p: [f64; 3], q: [f64; 3]) -> f64 {
    p[0] * q[0] + p[1] * q[1] + p[2] * q[2]
}

fn det(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pairs::{keep_half, pairs_within_columns};
    use crate::{
        pairs_within, pairs_within_count, pairs_within_csr, PairColumns, PairCsr, PbcQuery, RowGrid,
    };

    fn random(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// `rows` with a multiple of up to `most` of one row added to another,
    /// `times` over. With it, each row of `rows` counted in the new rows.
    fn slant(
        rows: [[f64; 3]; 3],
        most: f64,
        times: usize,
        next: &mut impl FnMut() -> f64,
    ) -> ([[f64; 3]; 3], [[i64; 3]; 3]) {
        const UNIT: [[i64; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        let (mut turn, mut back) = (UNIT, UNIT);
        for _ in 0..times {
            let to = (next() * 3.0) as usize;
            let from = (to + 1 + (next() * 2.0) as usize) % 3;
            let k = ((2.0 * next() - 1.0) * most).round() as i64;
            let source = turn[from];
            for a in 0..3 {
                turn[to][a] += k * source[a];
                back[a][from] -= k * back[a][to];
            }
        }
        (turn.map(|t| combine(t, rows)), back)
    }

    fn lattice(edge: f64, tilt: f64, next: &mut impl FnMut() -> f64) -> [[f64; 3]; 3] {
        std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let lean = tilt * edge * (next() - 0.5);
                lean + if r == c {
                    edge * (0.8 + 0.4 * next())
                } else {
                    0.0
                }
            })
        })
    }

    #[test]
    fn a_slanted_cell_gets_short_vectors() {
        let mut next = random(0x9e37_79b9_7f4a_7c15);
        let mut slanted = 0;
        for case in 0..2000 {
            let (most, times) = [(3.0, 5), (20.0, 3), (300.0, 2)][case % 3];
            let tilt = if case % 2 == 0 { 0.0 } else { 0.6 };
            // Edges in whole eighths, so that a slanted box is one exactly.
            let short = lattice(5.0, tilt, &mut next);
            let short = short.map(|row| row.map(|x| (x * 8.0).round() / 8.0));
            let (rows, _) = slant(short, most, times, &mut next);
            let cell = Cell::from_vectors(rows[0], rows[1], rows[2], [1.0, -2.0, 0.5]).unwrap();
            let volume = det(rows).abs();
            let excess = |cell: &Cell| volume / cell.widths().iter().product::<f64>();
            let Some(basis) = Basis::of_slanted(&cell, 6.0) else {
                assert!(cell.is_ortho() || excess(&cell) < SLANTED * (1.0 + 1e-9));
                continue;
            };
            slanted += 1;
            assert_eq!(basis.cell.origin(), cell.origin());
            assert!(excess(&basis.cell) < 3.0, "{rows:?}");
            assert_eq!(det_whole(basis.turn).abs(), 1);
            // `Cell` may keep other vectors than it is given: the shifts are
            // right only when these are the ones it searches.
            let scale = rows
                .as_flattened()
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()));
            for (k, v) in basis.turn.into_iter().zip(basis.cell.h()) {
                let want = combine(k, cell.h());
                for c in 0..3 {
                    assert!((want[c] - v[c]).abs() <= 1e-12 * scale, "{rows:?}");
                }
            }
            if tilt == 0.0 {
                assert!(basis.cell.is_ortho(), "{rows:?}");
            }
        }
        assert!(slanted > 1000, "{slanted}");
    }

    #[test]
    fn a_cell_of_ordinary_tilt_is_kept() {
        for tilt in [0.0, 0.5, 1.0, -2.0, 5.0] {
            let cell = Cell::from_vectors(
                [4.0, 0.0, 0.0],
                [4.0 * tilt, 4.0, 0.0],
                [0.0, 0.0, 4.0],
                [0.0; 3],
            )
            .unwrap();
            assert!(Basis::of_slanted(&cell, 6.0).is_none(), "{tilt}");
        }
    }

    /// A flat lattice needs the images whatever its vectors are.
    #[test]
    fn a_flat_lattice_is_kept() {
        let flat = [[13.0, 0.0, 0.0], [4.4, 12.2, 0.0], [22.3, 6.7, 1.0e-7]];
        let cell = Cell::from_vectors(flat[0], flat[1], flat[2], [0.0; 3]).unwrap();
        assert!(Basis::of_slanted(&cell, 2.6).is_none());
        assert!(Basis::of_slanted(&cell, 0.1).is_some());
    }

    fn combine(k: [i64; 3], h: [[f64; 3]; 3]) -> [f64; 3] {
        std::array::from_fn(|c| {
            k[0] as f64 * h[0][c] + k[1] as f64 * h[1][c] + k[2] as f64 * h[2][c]
        })
    }

    fn det_whole(m: [[i64; 3]; 3]) -> i128 {
        let m = m.map(|row| row.map(i128::from));
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    type Entry = (usize, usize, [i32; 3]);

    /// Every pair of `xyz` below `cutoff` in the lattice `short`, with its
    /// shift in the vectors that `back` counts `short` in. `None` when a
    /// distance is too near the cutoff for rounding.
    fn brute(
        xyz: &[[f64; 3]],
        short: [[f64; 3]; 3],
        back: [[i64; 3]; 3],
        cutoff: f64,
    ) -> Option<Vec<(Entry, f64)>> {
        let cell = Cell::from_vectors(short[0], short[1], short[2], [0.0; 3]).unwrap();
        // Two atoms are up to three cells apart.
        let far = cell.widths().map(|w| (cutoff / w).ceil() as i64 + 3);
        let mut rows = Vec::new();
        for (i, p) in xyz.iter().enumerate() {
            for (j, q) in xyz.iter().enumerate() {
                for a in -far[0]..=far[0] {
                    for b in -far[1]..=far[1] {
                        for c in -far[2]..=far[2] {
                            if i == j && [a, b, c] == [0; 3] {
                                continue;
                            }
                            let t = combine([a, b, c], short);
                            let d2: f64 = (0..3).map(|k| (q[k] + t[k] - p[k]).powi(2)).sum();
                            if (d2 - cutoff * cutoff).abs() < 1e-6 {
                                return None;
                            }
                            if d2 < cutoff * cutoff {
                                let shift = std::array::from_fn(|k| {
                                    (a * back[0][k] + b * back[1][k] + c * back[2][k]) as i32
                                });
                                rows.push(((i, j, shift), d2));
                            }
                        }
                    }
                }
            }
        }
        rows.sort_by_key(|row| row.0);
        Some(rows)
    }

    fn assert_rows(mut got: Vec<(Entry, f64)>, want: &[(Entry, f64)], what: &str) {
        got.sort_by_key(|row| row.0);
        assert_eq!(got.len(), want.len(), "{what}");
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.0, w.0, "{what}");
            assert!((g.1 - w.1).abs() < 1e-6, "{what}: {g:?} {w:?}");
        }
    }

    /// Every search of a slanted cell returns the pairs of a brute-force
    /// search of the lattice, with shifts in the vectors given.
    #[test]
    fn a_slanted_cell_has_the_pairs_of_its_lattice() {
        let mut next = random(0x2545_f491_4f6c_dd1d);
        let mut compared = 0;
        for case in 0..90 {
            let tilt = if case % 3 == 0 { 0.0 } else { 0.6 };
            let edge = [3.0, 4.0, 9.0][case % 3];
            let n = [1, 5, 24][case % 3];
            let cutoff = 3.0 + 3.0 * next();
            let short = lattice(edge, tilt, &mut next);
            let (rows, back) = slant(short, [20.0, 60.0][case % 2], 2 + case % 2, &mut next);
            let cell = Cell::from_vectors(rows[0], rows[1], rows[2], [0.0; 3]).unwrap();
            if Basis::of_slanted(&cell, 6.0).is_none() {
                continue;
            }
            // Some frames keep every atom in the short cell, some do not.
            let spread = if case % 4 == 0 { 1.0 } else { 3.0 };
            let xyz: Vec<[f64; 3]> = (0..n)
                .map(|_| {
                    let s: [f64; 3] =
                        std::array::from_fn(|_| spread * next() - 0.5 * (spread - 1.0));
                    std::array::from_fn(|c| (0..3).map(|r| s[r] * short[r][c]).sum())
                })
                .collect();
            let Some(full) = brute(&xyz, short, back, cutoff) else {
                continue;
            };
            compared += 1;
            let half: Vec<_> = full
                .iter()
                .copied()
                .filter(|&((i, j, s), _)| keep_half(i, j, s))
                .collect();
            for (one_side, want) in [(false, &full), (true, &half)] {
                let got = pairs_within(&xyz, &cell, cutoff, None, None, one_side).unwrap();
                let got = got.iter().map(|p| ((p.i, p.j, p.shift), p.dist2));
                assert_rows(got.collect(), want, "pairs");
                let count = pairs_within_count(&xyz, &cell, cutoff, None, None, one_side).unwrap();
                assert_eq!(count, want.len());

                let mut cols = PairColumns::default();
                pairs_within_columns(&xyz, &cell, cutoff, None, None, one_side, &mut cols).unwrap();
                let got = (0..cols.i.len()).map(|t| {
                    let entry = (cols.i[t] as usize, cols.j[t] as usize, cols.shift[t]);
                    (entry, cols.dist2[t])
                });
                assert_rows(got.collect(), want, "columns");

                let grid = RowGrid::build(&xyz, &cell, &PbcQuery::periodic(cutoff)).unwrap();
                let mut got = Vec::new();
                grid.for_rows(0..n, one_side, |row| {
                    let t = combine(row.shift.map(i64::from), rows);
                    for k in 0..3 {
                        let d = xyz[row.j][k] + t[k] - xyz[row.i][k];
                        assert!((d - row.vector[k]).abs() < 1e-6, "vector");
                    }
                    got.push(((row.i, row.j, row.shift), row.dist2));
                })
                .unwrap();
                assert_rows(got, want, "rows");

                let query = PbcQuery::periodic(cutoff).half(one_side);
                let mut csr = PairCsr::default();
                pairs_within_csr(&xyz, &cell, &query, true, &mut csr).unwrap();
                let mut near = std::collections::BTreeMap::new();
                for &((i, j, _), d2) in want.iter().filter(|row| row.0 .0 != row.0 .1) {
                    let least = near.entry((i, j)).or_insert(d2);
                    *least = d2.min(*least);
                }
                let got = (0..n).flat_map(|i| {
                    let row = csr.offsets[i] as usize..csr.offsets[i + 1] as usize;
                    let csr = &csr;
                    row.map(move |t| ((i, csr.cols[t] as usize, [0; 3]), csr.dist2[t]))
                });
                let want: Vec<_> = near
                    .into_iter()
                    .map(|((i, j), d2)| ((i, j, [0; 3]), d2))
                    .collect();
                assert_rows(got.collect(), &want, "csr");
            }
        }
        assert!(compared > 60, "{compared}");
    }

    /// 4,000 atoms: the pair list of this cell took more than 9 GB.
    #[test]
    fn a_slanted_crystal_has_the_pairs_of_the_short_cell() {
        let (a0, m) = (5.26, 10);
        let edge = a0 * m as f64;
        let mut xyz = Vec::new();
        for i in 0..m {
            for j in 0..m {
                for k in 0..m {
                    for q in [[0.0; 3], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]] {
                        let at = [i as f64, j as f64, k as f64];
                        xyz.push(std::array::from_fn(|c| (at[c] + q[c]) * a0));
                    }
                }
            }
        }
        let short = Cell::ortho(edge, edge, edge).unwrap();
        let slanted = Cell::from_vectors(
            [edge, 0.0, 0.0],
            [17.0 * edge, edge, 0.0],
            [5.0 * edge, -11.0 * edge, edge],
            [0.0; 3],
        )
        .unwrap();
        let count = |cell: &Cell| pairs_within_count(&xyz, cell, 9.0, None, None, false).unwrap();
        assert_eq!(count(&slanted), count(&short));
    }
}
