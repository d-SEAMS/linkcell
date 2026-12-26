//! A skewed basis with many atoms still lists its pairs.
//!
//! The caller basis is slanted by about 1e7. The search uses the short
//! vectors of the same lattice and writes every shift in the caller's
//! basis. Two thousand atoms stay on that search.

use linkcell::{pairs_within, pairs_within_count, Cell};

fn keep_half(i: usize, j: usize, shift: [i32; 3]) -> bool {
    if i != j {
        return i < j;
    }
    for s in shift {
        if s != 0 {
            return s < 0;
        }
    }
    true
}

fn rnd(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*state >> 11) as f64 / ((1u64 << 53) as f64)
}

#[test]
fn a_skewed_basis_of_two_thousand_atoms_uses_the_short_vector_search() {
    let a = [4.1, 0.3, 0.0];
    let b = [4.1e7, 3.0e6 + 6.0, 0.0];
    let c = [0.0, 0.0, 7.0];
    let skewed = Cell::from_vectors(a, b, c, [0.0; 3]).unwrap();
    let plain = Cell::from_vectors(a, [0.0, 6.0, 0.0], c, [0.0; 3]).unwrap();
    let mut state = 7_u64;
    let xyz: Vec<[f64; 3]> = (0..2000)
        .map(|_| {
            let s = [rnd(&mut state), rnd(&mut state), rnd(&mut state)];
            [s[0] * a[0], s[0] * a[1] + s[1] * 6.0, s[2] * c[2]]
        })
        .collect();
    let cutoff = 5.0;
    // b = 1e7 a + [0, 6, 0], so a plain shift (x, y, z) is the skewed
    // shift (x - 1e7 y, y, z).
    let to_skewed = |s: [i32; 3]| [s[0] - 10_000_000 * s[1], s[1], s[2]];
    let want = pairs_within(&xyz, &plain, cutoff, None, None, false).unwrap();
    assert!(!want.is_empty());
    for half in [false, true] {
        let got = pairs_within(&xyz, &skewed, cutoff, None, None, half).unwrap();
        let mut expect: Vec<_> = want
            .iter()
            .map(|p| (p.i, p.j, to_skewed(p.shift), p.dist2))
            .filter(|&(i, j, s, _)| !half || keep_half(i, j, s))
            .collect();
        let mut have: Vec<_> = got.iter().map(|p| (p.i, p.j, p.shift, p.dist2)).collect();
        expect.sort_by(|x, y| (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)));
        have.sort_by(|x, y| (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)));
        assert_eq!(have.len(), expect.len(), "half {half}");
        assert!(have.iter().any(|row| row.2[0].abs() > 1_000), "half {half}");
        let mut worst = 0.0_f64;
        for (row, plain_row) in have.iter().zip(expect.iter()) {
            assert_eq!(
                (row.0, row.1, row.2),
                (plain_row.0, plain_row.1, plain_row.2),
                "half {half}"
            );
            // The short vector rounds the cancelled 1e7 component.
            worst = worst.max((row.3 - plain_row.3).abs());
        }
        assert!(worst < 1.0e-6, "half {half} worst {worst}");
        assert_eq!(
            pairs_within_count(&xyz, &skewed, cutoff, None, None, half).unwrap(),
            have.len()
        );
    }
}
