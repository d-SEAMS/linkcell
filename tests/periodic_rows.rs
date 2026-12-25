//! `lc_pairs_within_pbc` on a cell without an open axis: the rows of
//! `pairs_within_pbc` in the same order, for each option, thread count and
//! way of asking.
#![cfg(feature = "capi")]

use linkcell::{lc_cell, lc_pair, pairs_within_pbc, Cell, Pair, PbcQuery};
use std::sync::Mutex;

static LOCK: Mutex<()> = Mutex::new(());

/// The options of one search.
#[derive(Clone, Copy, Debug)]
struct Ask {
    cutoff: f64,
    half: bool,
    closed: bool,
    apart: bool,
    masked: bool,
}

/// `side`³ atoms one apart on a grid, so that many pairs lie exactly at a
/// whole cutoff.
fn grid(side: usize) -> (Vec<[f64; 3]>, Vec<i32>) {
    let mut xyz = Vec::new();
    for a in 0..side {
        for b in 0..side {
            for c in 0..side {
                xyz.push([a as f64, b as f64, c as f64]);
            }
        }
    }
    let mask = (0..xyz.len()).map(|i| i32::from(i % 3 != 1)).collect();
    (xyz, mask)
}

struct Host<'a> {
    xyz: &'a [[f64; 3]],
    mask: &'a [i32],
    side: f64,
}

impl Host<'_> {
    fn wanted(&self, ask: Ask) -> Vec<lc_pair> {
        let cell = Cell::ortho(self.side, self.side, self.side).unwrap();
        let mask: Vec<bool> = self.mask.iter().map(|&m| m != 0).collect();
        let query = PbcQuery::periodic(ask.cutoff)
            .half(ask.half)
            .closed(ask.closed)
            .exclude_self_images(ask.apart)
            .mask(ask.masked.then_some(&mask[..]));
        let row = |p: &Pair| lc_pair {
            i: p.i as i32,
            j: p.j as i32,
            shift: p.shift,
            dist2: p.dist2,
        };
        let rows = pairs_within_pbc(self.xyz, &cell, &query).unwrap();
        rows.iter().map(row).collect()
    }

    /// The status and the row count. A null `pbc` when `null`.
    fn call(&self, ask: Ask, null: bool, out: Option<&mut [lc_pair]>) -> (i32, usize) {
        let cell = lc_cell {
            ax: self.side,
            ay: 0.0,
            az: 0.0,
            bx: 0.0,
            by: self.side,
            bz: 0.0,
            cx: 0.0,
            cy: 0.0,
            cz: self.side,
            ox: 0.0,
            oy: 0.0,
            oz: 0.0,
        };
        let pbc = [1, 1, 1];
        let mut count = usize::MAX;
        let (to, cap) = out.map_or((std::ptr::null_mut(), 0), |o| (o.as_mut_ptr(), o.len()));
        let status = unsafe {
            linkcell::lc_pairs_within_pbc(
                self.xyz.as_ptr().cast(),
                self.xyz.len(),
                &cell,
                if null { std::ptr::null() } else { pbc.as_ptr() },
                ask.cutoff,
                if ask.masked {
                    self.mask.as_ptr()
                } else {
                    std::ptr::null()
                },
                0.0,
                i32::from(ask.half),
                i32::from(ask.closed),
                i32::from(ask.apart),
                to,
                cap,
                &mut count,
            )
        };
        (status, count)
    }
}

/// A row no search writes.
const UNSET: lc_pair = lc_pair {
    i: -7,
    j: -7,
    shift: [-7; 3],
    dist2: -7.0,
};

#[test]
fn the_rows_are_those_of_the_rust_call() {
    let _guard = LOCK.lock().unwrap_or_else(|err| err.into_inner());
    // Images of an atom itself, one bin, and enough atoms for a split.
    for (side, cutoff) in [(2, 3.0), (3, 4.0), (14, 3.0)] {
        let (xyz, mask) = grid(side);
        let host = Host {
            xyz: &xyz,
            mask: &mask,
            side: side as f64,
        };
        for bits in 0..16 {
            let ask = Ask {
                cutoff,
                half: bits & 1 != 0,
                closed: bits & 2 != 0,
                apart: bits & 4 != 0,
                masked: bits & 8 != 0,
            };
            let want = host.wanted(ask);
            // A closed cutoff has more rows, and a cell no longer than the
            // cutoff has rows of an atom with its own image.
            let other = |ask| host.wanted(ask).len();
            let strict = other(Ask {
                closed: false,
                ..ask
            });
            assert_eq!(ask.closed, want.len() > strict, "{side} {ask:?}");
            let all = other(Ask {
                apart: false,
                ..ask
            });
            assert_eq!(ask.apart && side < 14, want.len() < all, "{side} {ask:?}");
            for threads in [1, 4] {
                linkcell::lc_set_threads(threads);
                let at = format!("{side} {ask:?} {threads}");

                // One call with more room than the rows take.
                let mut out = vec![UNSET; want.len() + 3];
                assert_eq!(host.call(ask, true, Some(&mut out)), (0, want.len()));
                assert!(out[..want.len()] == want[..], "at once: {at}");
                assert!(out[want.len()..].iter().all(|r| *r == UNSET), "{at}");

                // A count, a buffer one short, then one that fits.
                let mut out = vec![UNSET; want.len()];
                assert_eq!(host.call(ask, false, None), (0, want.len()));
                let (status, count) = host.call(ask, false, Some(&mut out[1..]));
                assert_eq!((status != 0, count), (true, want.len()), "{at}");
                assert!(out.iter().all(|r| *r == UNSET), "{at}");
                assert_eq!(host.call(ask, false, Some(&mut out)), (0, want.len()));
                assert!(out == want, "kept: {at}");
            }
        }
        linkcell::lc_set_threads(1);
    }
}

/// A count belongs to its options: another call takes no rows from it.
#[test]
fn a_kept_count_serves_only_the_same_options() {
    let _guard = LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let (xyz, mask) = grid(3);
    let host = Host {
        xyz: &xyz,
        mask: &mask,
        side: 3.0,
    };
    let strict = Ask {
        cutoff: 3.0,
        half: false,
        closed: false,
        apart: false,
        masked: false,
    };
    for next in [
        Ask {
            closed: true,
            ..strict
        },
        Ask {
            cutoff: 2.0,
            closed: true,
            apart: true,
            ..strict
        },
        Ask {
            masked: true,
            ..strict
        },
    ] {
        assert_eq!(host.call(strict, false, None).0, 0);
        let want = host.wanted(next);
        let mut out = vec![UNSET; want.len()];
        assert_eq!(host.call(next, false, Some(&mut out)), (0, want.len()));
        assert!(out == want, "{next:?}");
    }
}
