use linkcell::{knearest_brute, Cell, Error, ReplicaList};

/// `b` is 10^7 `a` plus a vector of length 6, so the rounding of `b`
/// leaves half of that vector uncertain by about 1e-9.
fn slanted() -> Cell {
    Cell::from_vectors(
        [4.1, 0.3, 0.0],
        [4.1e7, 3.0e6 + 6.0, 0.0],
        [0.0, 0.0, 7.0],
        [0.0; 3],
    )
    .unwrap()
}

const HALF: [f64; 3] = [0.0, 3.0, 0.0];
const NEAR: [f64; 3] = [4.2, 0.4, 0.0];

#[test]
fn brute_search_names_an_undecided_image() {
    let cell = slanted();
    let refused = knearest_brute(&[[0.0; 3], HALF], &cell, 1, None);
    assert_eq!(refused, Err(Error::UndecidedImage));
    assert_eq!(
        Error::UndecidedImage.to_string(),
        "the rounding of the cell and the positions leaves the nearest image undecided"
    );
}

#[test]
fn brute_search_answers_where_the_same_cell_decides() {
    let found = knearest_brute(&[[0.0; 3], NEAR], &slanted(), 1, None).unwrap();
    assert_eq!([found[0].indices[0], found[1].indices[0]], [1, 0]);
}

#[test]
fn replica_list_names_an_undecided_bead_image() {
    let build = |bead| ReplicaList::build(&[[0.0; 3], bead], 2, slanted(), 1.0, 0.5, false).err();
    assert_eq!(build(HALF), Some(Error::UndecidedImage));
    assert_ne!(build(NEAR), Some(Error::UndecidedImage));
}
