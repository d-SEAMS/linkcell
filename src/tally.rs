//! How many hits a search keeps when it was asked for their number.
//!
//! A C count query keeps its search for the fill that follows, so that a
//! count and a fill cost one search. The pairs of a few points in a cell much
//! thinner than the cutoff would then take all memory, so past a bound the
//! search only counts them.

use std::sync::atomic::{AtomicUsize, Ordering};

/// The bound of one search, and the hits its threads hold.
pub(crate) struct Tally {
    most: usize,
    held: AtomicUsize,
}

impl Tally {
    /// Hits a thread finds between two looks at the tally.
    pub(crate) const STEP: usize = 1 << 14;

    /// Hits for each point that a query keeps, whatever their number: more
    /// than the half list of water has at a cutoff of 13 Å.
    #[cfg(feature = "capi")]
    const PER_POINT: usize = 512;

    /// Bytes of hits and rows that a query of a few points keeps.
    #[cfg(feature = "capi")]
    const KEEP: usize = 32 << 20;

    /// Keep no hit.
    pub(crate) fn none() -> Self {
        Self::up_to(0)
    }

    pub(crate) fn up_to(most: usize) -> Self {
        Self {
            most,
            held: AtomicUsize::new(0),
        }
    }

    /// The bound of a query over `n` points that keeps `bytes` for each hit.
    #[cfg(feature = "capi")]
    pub(crate) fn query(n: usize, bytes: usize) -> Self {
        Self::up_to((Self::KEEP / bytes).max(n.saturating_mul(Self::PER_POINT)))
    }

    /// Whether a search of `hits` keeps none of them. Also true when a thread
    /// has dropped some, however few of those are left to count.
    pub(crate) fn past(&self, hits: usize) -> bool {
        hits.max(self.held.load(Ordering::Relaxed)) > self.most
    }

    /// Add `more` hits to those held. True when the search holds too many,
    /// and from then on.
    pub(crate) fn hold(&self, more: usize) -> bool {
        let held = self.held.fetch_add(more, Ordering::Relaxed);
        held.saturating_add(more) > self.most
    }
}

#[cfg(all(test, feature = "capi"))]
mod tests {
    use super::Tally;
    use crate::open_cell::{open_hits, periodic_hits, Dest, OpenRows};
    use crate::{pairs_within, pairs_within_count, pairs_within_pbc, Cell, PbcQuery};

    fn on_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        #[cfg(feature = "parallel")]
        {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            pool.build().unwrap().install(f)
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = threads;
            f()
        }
    }

    /// The rows a count query reports, and whether it kept its hits.
    fn count(xyz: &[[f64; 3]], cell: &Cell, query: &PbcQuery<'_>, most: usize) -> (usize, bool) {
        // A count does not store partner bins that no search has left behind.
        let other = Cell::ortho(9.0, 9.0, 9.0).unwrap();
        assert_eq!(
            pairs_within(&[[0.5; 3]], &other, 3.0, None, None, true),
            Ok(vec![])
        );
        let tally = Tally::up_to(most);
        if query.periodic == [true; 3] {
            let found = periodic_hits(xyz, cell.h(), cell, query, Some(tally), |_| ()).unwrap();
            return (found.rows(), found.whole());
        }
        let none = Dest(std::ptr::null_mut());
        let amount = 1 << 20;
        let rows = open_hits(xyz, cell.h(), cell, query, amount, Some(&tally), |hits| {
            // Safety: there is no buffer.
            unsafe { hits.into_rows(query.half, &none, 0, |i, j, s, d2| (i, j, s, d2)) }
        });
        match rows.unwrap().unwrap() {
            OpenRows::Counted(rows) => (rows, false),
            OpenRows::Owned(rows) => (rows.len(), true),
            OpenRows::Written(_) => unreachable!("there is no buffer"),
        }
    }

    /// A count is the number of rows whatever it may keep, on every path and
    /// thread count, also of a few atoms in a cell far thinner than the
    /// cutoff, whose partner bins are not stored.
    #[test]
    fn a_count_is_the_number_of_rows() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Edges, slant, points, cutoff.
        let cases = [
            ([0.1, 0.1, 0.1], 0.0, 2, 1.7),
            ([0.4, 1.5, 1.8], 0.0, 1, 5.0),
            ([4.0, 4.0, 4.0], 60.0, 5, 9.0),
            ([14.0, 15.0, 16.0], 0.3, 300, 4.0),
            ([6.0, 6.0, 6.0], 0.0, 200, 6.0),
        ];
        let (mut dropped, mut kept) = (0, 0);
        for (edge, tilt, n, cutoff) in cases {
            let h = [
                [edge[0], 0.0, 0.0],
                [tilt * edge[0], edge[1], 0.0],
                [0.0, 0.0, edge[2]],
            ];
            let xyz: Vec<[f64; 3]> = (0..n)
                .map(|_| {
                    let f: [f64; 3] = std::array::from_fn(|_| 1.5 * unit() - 0.2);
                    std::array::from_fn(|a| (0..3).map(|k| f[k] * h[k][a]).sum())
                })
                .collect();
            let mask: Vec<bool> = (0..n).map(|i| n < 9 || i % 5 != 2).collect();
            for periodic in [[true; 3], [true, true, false], [false, true, false]] {
                let cell = crate::cell_for_pbc(h, [0.1; 3], periodic).unwrap();
                for flags in 0..4 {
                    let (half, apart) = (flags & 1 != 0, flags & 2 != 0);
                    let query = PbcQuery::new(periodic, cutoff)
                        .half(half)
                        .closed(apart)
                        .exclude_self_images(apart)
                        .mask(apart.then_some(&mask[..]));
                    let want = pairs_within_pbc(&xyz, &cell, &query).unwrap().len();
                    let name = format!("{edge:?} {tilt} {periodic:?} {flags}");
                    for path in crate::simd::paths_to_compare() {
                        for threads in [1, 3] {
                            on_threads(threads, || {
                                let _on = crate::simd::force(path);
                                let at = format!("{name} on {} and {threads}", path.name());
                                for most in [0, want / 5, usize::MAX] {
                                    let (rows, whole) = count(&xyz, &cell, &query, most);
                                    assert_eq!(rows, want, "{at}, {most} kept");
                                    assert!(whole || most < usize::MAX, "{at}");
                                    *(if whole { &mut kept } else { &mut dropped }) += 1;
                                }
                                if periodic == [true; 3] && !apart {
                                    let rows =
                                        pairs_within_count(&xyz, &cell, cutoff, None, None, half);
                                    assert_eq!(rows, Ok(want), "{at}, no rows");
                                }
                            });
                        }
                    }
                }
            }
        }
        assert!(
            kept > 100 && dropped > 100,
            "{kept} kept, {dropped} dropped"
        );
    }

    /// A count that dropped hits says so, also when few of them count.
    #[test]
    fn a_tally_that_was_passed_stays_passed() {
        let tally = Tally::up_to(10);
        assert!(!tally.hold(10));
        assert!(!tally.past(10));
        assert!(tally.hold(1));
        assert!(tally.past(0));
    }
}
