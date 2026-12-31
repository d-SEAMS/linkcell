#![cfg(feature = "capi")]
#![allow(clippy::disallowed_methods)]
//! A C API call on several threads enters the pool only when its search is
//! long enough. The rows, their order, and their bits are the same on both
//! sides of that length, and so are those of a call that takes the search
//! an earlier call left behind.

use std::os::raw::c_int;

use linkcell::{lc_cell, lc_pair};

/// Every row of one kind of call, as bits.
type Rows = Vec<[u64; 6]>;

fn bits(i: c_int, j: c_int, shift: [c_int; 3], dist2: f64) -> [u64; 6] {
    let word = |v: c_int| v as u32 as u64;
    [
        word(i),
        word(j),
        word(shift[0]),
        word(shift[1]),
        word(shift[2]),
        dist2.to_bits(),
    ]
}

struct Frame {
    xyz: Vec<f64>,
    cell: lc_cell,
    pbc: [c_int; 3],
    cutoff: f64,
    half: c_int,
}

/// How a caller gets its rows.
#[derive(Clone, Copy, Debug)]
enum Way {
    /// A buffer that is long enough, so one search fills it.
    Direct,
    /// A count, then a fill from the search the count left behind.
    Count,
    /// A buffer one row short, then a fill from what that call left behind.
    Short,
}

const WAYS: [Way; 3] = [Way::Direct, Way::Count, Way::Short];

/// Fill `rows` slots the given way: `call(cap, null)` is the C call.
fn deliver(way: Way, rows: usize, mut call: impl FnMut(usize, bool) -> (c_int, usize)) {
    match way {
        Way::Direct => {}
        Way::Count => assert_eq!(call(0, true), (0, rows), "count"),
        Way::Short if rows == 0 => {}
        Way::Short => {
            let (rc, count) = call(rows - 1, false);
            assert_ne!(rc, 0, "a buffer one row short was taken");
            assert_eq!(count, rows, "count of a short buffer");
        }
    }
    assert_eq!(call(rows, false), (0, rows), "fill");
}

impl Frame {
    fn n(&self) -> usize {
        self.xyz.len() / 3
    }

    fn periodic(&self) -> bool {
        self.pbc == [1; 3]
    }

    /// Drop what the last call left behind.
    fn forget(&self) {
        let mut count = 0;
        let one = [0.0f64; 3];
        let rc = unsafe {
            linkcell::lc_pairs_within_rows(
                one.as_ptr(),
                1,
                &self.cell,
                0.5,
                std::ptr::null(),
                0.0,
                1,
                std::ptr::null_mut(),
                0,
                &mut count,
            )
        };
        assert_eq!(rc, 0);
    }

    /// `lc_pairs_within`.
    fn columns(&self, way: Way, rows: usize) -> Rows {
        let mut i = vec![-1 as c_int; rows + 1];
        let mut j = i.clone();
        let mut shift = vec![-1 as c_int; 3 * (rows + 1)];
        let mut d2 = vec![-1.0f64; rows + 1];
        deliver(way, rows, |cap, null| {
            let mut count = 0;
            let none = std::ptr::null_mut::<c_int>();
            let rc = unsafe {
                linkcell::lc_pairs_within(
                    self.xyz.as_ptr(),
                    self.n(),
                    &self.cell,
                    self.cutoff,
                    std::ptr::null(),
                    0.0,
                    self.half,
                    if null { none } else { i.as_mut_ptr() },
                    if null { none } else { j.as_mut_ptr() },
                    if null { none } else { shift.as_mut_ptr() },
                    if null {
                        std::ptr::null_mut()
                    } else {
                        d2.as_mut_ptr()
                    },
                    cap,
                    &mut count,
                )
            };
            (rc, count)
        });
        assert_eq!((i[rows], j[rows], d2[rows]), (-1, -1, -1.0), "past the end");
        (0..rows)
            .map(|k| {
                let s = [shift[3 * k], shift[3 * k + 1], shift[3 * k + 2]];
                bits(i[k], j[k], s, d2[k])
            })
            .collect()
    }

    /// `lc_pairs_within_rows`, or `lc_pairs_within_pbc` with `pbc`.
    fn pairs(&self, pbc: bool, way: Way, rows: usize) -> Rows {
        let empty = lc_pair {
            i: -1,
            j: -1,
            shift: [-1; 3],
            dist2: -1.0,
        };
        let mut out = vec![empty; rows + 1];
        deliver(way, rows, |cap, null| {
            let mut count = 0;
            let to = if null {
                std::ptr::null_mut()
            } else {
                out.as_mut_ptr()
            };
            let (xyz, n) = (self.xyz.as_ptr(), self.n());
            let rc = unsafe {
                if pbc {
                    linkcell::lc_pairs_within_pbc(
                        xyz,
                        n,
                        &self.cell,
                        self.pbc.as_ptr(),
                        self.cutoff,
                        std::ptr::null(),
                        0.0,
                        self.half,
                        0,
                        0,
                        to,
                        cap,
                        &mut count,
                    )
                } else {
                    linkcell::lc_pairs_within_rows(
                        xyz,
                        n,
                        &self.cell,
                        self.cutoff,
                        std::ptr::null(),
                        0.0,
                        self.half,
                        to,
                        cap,
                        &mut count,
                    )
                }
            };
            (rc, count)
        });
        assert_eq!(out[rows].i, -1, "past the end");
        out[..rows]
            .iter()
            .map(|p| bits(p.i, p.j, p.shift, p.dist2))
            .collect()
    }

    /// `lc_pairs_within_csr`, one row of bits for each column.
    fn csr(&self, way: Way, rows: usize) -> Rows {
        let n = self.n();
        let mut offsets = vec![-1 as c_int; n + 1];
        let mut cols = vec![-1 as c_int; rows + 1];
        let mut d2 = vec![-1.0f64; rows + 1];
        deliver(way, rows, |cap, null| {
            let (mut starts, mut count) = (0, 0);
            let none = std::ptr::null_mut::<c_int>();
            let rc = unsafe {
                linkcell::lc_pairs_within_csr(
                    self.xyz.as_ptr(),
                    n,
                    &self.cell,
                    self.pbc.as_ptr(),
                    self.cutoff,
                    std::ptr::null(),
                    0.0,
                    self.half,
                    if null { none } else { offsets.as_mut_ptr() },
                    if null { 0 } else { n + 1 },
                    if null { none } else { cols.as_mut_ptr() },
                    if null {
                        std::ptr::null_mut()
                    } else {
                        d2.as_mut_ptr()
                    },
                    cap,
                    &mut starts,
                    &mut count,
                )
            };
            (rc, count)
        });
        assert_eq!(cols[rows], -1, "past the end");
        (0..n)
            .flat_map(|i| (offsets[i]..offsets[i + 1]).map(move |k| (i, k as usize)))
            .map(|(i, k)| bits(i as c_int, cols[k], [0; 3], d2[k]))
            .collect()
    }

    /// The row count of each call.
    fn counts(&self) -> [usize; 3] {
        let null = std::ptr::null::<c_int>();
        let (mut whole, mut pbc, mut starts, mut cols) = (0, 0, 0, 0);
        let (xyz, n) = (self.xyz.as_ptr(), self.n());
        unsafe {
            if self.periodic() {
                let out = std::ptr::null_mut();
                let rc = linkcell::lc_pairs_within_rows(
                    xyz,
                    n,
                    &self.cell,
                    self.cutoff,
                    null,
                    0.0,
                    self.half,
                    out,
                    0,
                    &mut whole,
                );
                assert_eq!(rc, 0, "count");
            }
            let rc = linkcell::lc_pairs_within_pbc(
                xyz,
                n,
                &self.cell,
                self.pbc.as_ptr(),
                self.cutoff,
                null,
                0.0,
                self.half,
                0,
                0,
                std::ptr::null_mut(),
                0,
                &mut pbc,
            );
            assert_eq!(rc, 0, "count with open axes");
            let rc = linkcell::lc_pairs_within_csr(
                xyz,
                n,
                &self.cell,
                self.pbc.as_ptr(),
                self.cutoff,
                null,
                0.0,
                self.half,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                &mut starts,
                &mut cols,
            );
            assert_eq!(rc, 0, "CSR count");
        }
        assert_eq!(starts, n + 1);
        [whole, pbc, cols]
    }

    /// Every call, each way, at the width now set.
    fn all(&self) -> Vec<(&'static str, Rows)> {
        let [whole, pbc, cols] = self.counts();
        let mut out = Vec::new();
        for way in WAYS {
            self.forget();
            if self.periodic() {
                out.push(("columns", self.columns(way, whole)));
                self.forget();
                out.push(("rows", self.pairs(false, way, whole)));
                self.forget();
            }
            out.push(("open rows", self.pairs(true, way, pbc)));
            self.forget();
            out.push(("CSR", self.csr(way, cols)));
        }
        out
    }
}

/// `n` random points at the density of a liquid, in a slightly slanted cell.
fn frame(n: usize, cutoff: f64, pbc: [c_int; 3], half: c_int) -> Frame {
    let edge = (n as f64 / 0.1).cbrt();
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((n as u64) << 20) ^ cutoff.to_bits();
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let tilt = 0.2 * edge;
    let xyz = (0..n)
        .flat_map(|_| {
            let s = [unit(), unit(), unit()];
            [s[0] * edge + s[1] * tilt, s[1] * edge, s[2] * edge]
        })
        .collect();
    let cell = lc_cell {
        ax: edge,
        ay: 0.0,
        az: 0.0,
        bx: tilt,
        by: edge,
        bz: 0.0,
        cx: 0.0,
        cy: 0.0,
        cz: edge,
        ox: 0.0,
        oy: 0.0,
        oz: 0.0,
    };
    Frame {
        xyz,
        cell,
        pbc,
        cutoff,
        half,
    }
}

/// The lengths from which a search enters the pool lie between the smallest
/// and the largest of these, for every kind of cell and call.
#[test]
fn short_and_long_calls_give_the_rows_of_one_thread() {
    for n in [1, 7, 30, 128, 260, 420] {
        for cutoff in [2.5, 4.5] {
            for pbc in [[1, 1, 1], [1, 1, 0], [0, 0, 1], [0, 0, 0]] {
                for half in [0, 1] {
                    let frame = frame(n, cutoff, pbc, half);
                    linkcell::lc_set_threads(1);
                    let one = frame.all();
                    for width in [2, 8] {
                        linkcell::lc_set_threads(width);
                        for ((name, got), (_, want)) in frame.all().iter().zip(&one) {
                            assert!(
                                got == want,
                                "{name}: n={n} cutoff={cutoff} pbc={pbc:?} half={half} \
                                 width={width}: {} rows, one thread {}",
                                got.len(),
                                want.len()
                            );
                        }
                    }
                }
            }
        }
    }
    linkcell::lc_set_threads(0);
}
