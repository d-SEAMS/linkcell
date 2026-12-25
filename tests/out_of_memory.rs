//! Rows that do not fit in memory are refused with their own error.

use linkcell::{
    pairs_within, pairs_within_columns, pairs_within_csr, pairs_within_into, pairs_within_pbc,
    Cell, Error, PairColumns, PairCsr, PbcQuery,
};

/// Half a million points in a unit cell at a cutoff of 127.
///
/// Each axis repeats 127 times to either side. The 255^3 images are below
/// the cap of 2^24, so the geometry is valid. The full list would hold
/// about `n^2 * 4/3 * pi * 127^3 = 2e18` rows, and in a half list the
/// 12-byte shifts alone exceed `isize::MAX` bytes. Every call here is
/// refused before it bins a point.
#[test]
fn rows_past_the_address_space_are_out_of_memory() {
    let cell = Cell::ortho(1.0, 1.0, 1.0).unwrap();
    let xyz = vec![[0.5; 3]; 500_000];
    let cutoff = 127.0;
    for half in [false, true] {
        assert_eq!(
            pairs_within(&xyz, &cell, cutoff, None, None, half).err(),
            Some(Error::OutOfMemory)
        );
        let mut rows = Vec::new();
        assert_eq!(
            pairs_within_into(&xyz, &cell, cutoff, None, None, half, &mut rows),
            Err(Error::OutOfMemory)
        );
        let mut columns = PairColumns::default();
        assert_eq!(
            pairs_within_columns(&xyz, &cell, cutoff, None, None, half, &mut columns),
            Err(Error::OutOfMemory)
        );
        let query = PbcQuery::periodic(cutoff).half(half);
        assert_eq!(
            pairs_within_pbc(&xyz, &cell, &query).err(),
            Some(Error::OutOfMemory)
        );
        let mut csr = PairCsr::default();
        assert_eq!(
            pairs_within_csr(&xyz, &cell, &query, true, &mut csr),
            Err(Error::OutOfMemory)
        );
    }
    // The next image shell passes the cap. That is the geometry's error.
    assert_eq!(
        pairs_within(&xyz, &cell, 128.0, None, None, false).err(),
        Some(Error::TooManyImages)
    );
}

#[test]
fn the_message_names_the_memory() {
    assert_eq!(
        Error::OutOfMemory.to_string(),
        "a buffer of the search does not fit in memory"
    );
}
