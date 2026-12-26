//! A row grid keeps the finite candidate of an undecided nearest image.
//!
//! minimage cannot decide this pair.
//! The grid searches the short vectors of the same lattice and writes every shift in the
//! caller's basis.
#![cfg(feature = "capi")]

use linkcell::{
    lc_cell, lc_last_error, lc_row, lc_row_build, lc_row_grid, lc_row_ops, lc_row_ops_get, Cell,
    LC_STATUS_OK,
};
use std::ffi::CStr;
use std::os::raw::c_void;

fn slanted() -> lc_cell {
    lc_cell {
        ax: 4.1,
        ay: 0.3,
        az: 0.0,
        bx: 4.1e7,
        by: 3.0e6 + 6.0,
        bz: 0.0,
        cx: 0.0,
        cy: 0.0,
        cz: 7.0,
        ox: 0.0,
        oy: 0.0,
        oz: 0.0,
    }
}

extern "C" fn keep(user: *mut c_void, row: *const lc_row) -> i32 {
    let rows = unsafe { &mut *(user as *mut Vec<lc_row>) };
    rows.push(unsafe { *row });
    0
}

#[test]
fn a_row_grid_keeps_the_candidate_of_an_undecided_image() {
    let cell = Cell::from_vectors(
        [4.1, 0.3, 0.0],
        [4.1e7, 3.0e6 + 6.0, 0.0],
        [0.0, 0.0, 7.0],
        [0.0; 3],
    )
    .unwrap();
    let image = cell.try_displacement_euclidean([0.0; 3], [0.0, 3.0, 0.0]);
    let candidate = cell.dist2_euclidean([0.0; 3], [0.0, 3.0, 0.0]);
    assert!(image.is_err(), "the nearest image is decided: {image:?}");
    assert!(candidate.is_finite(), "{candidate}");
    assert!((candidate - 9.0).abs() < 1e-6, "{candidate}");

    let xyz = [0.0_f64, 0.0, 0.0, 0.0, 3.0, 0.0];
    let lattice = slanted();
    let args = lc_row_build {
        size: std::mem::size_of::<lc_row_build>() as u32,
        boundary: 0,
        xyz: xyz.as_ptr(),
        n: 2,
        cell: &lattice,
        mask: std::ptr::null(),
        cutoff: 5.0,
        skin: 0.0,
        bin_edge: 0.0,
        periodic: [1, 1, 1],
        exclude_self_images: 0,
    };
    let mut ops = lc_row_ops {
        size: std::mem::size_of::<lc_row_ops>() as u32,
        ..lc_row_ops::default()
    };
    assert_eq!(unsafe { lc_row_ops_get(&mut ops) }, LC_STATUS_OK);
    let build = ops.build.expect("row build");
    let mut grid: *mut lc_row_grid = std::ptr::null_mut();
    let status = unsafe { build(&args, &mut grid) };
    let message = lc_last_error();
    let message = if message.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(message).to_string_lossy().into_owned() }
    };
    assert_eq!(status, LC_STATUS_OK, "{message}");
    assert!(!grid.is_null(), "status {status} dropped the grid");
    let mut rows: Vec<lc_row> = Vec::new();
    let visit = ops.rows.expect("row walk");
    let walked = unsafe {
        visit(
            grid,
            0,
            2,
            0,
            Some(keep),
            (&mut rows as *mut Vec<lc_row>).cast(),
        )
    };
    assert_eq!(walked, LC_STATUS_OK, "{rows:?}");
    assert!(!rows.is_empty(), "the candidate pair is missing");
    assert!(
        rows.iter().any(|row| row.shift[0].abs() > 1_000),
        "{rows:?}"
    );
    assert!(
        rows.iter().any(|row| (row.dist2 - 9.0).abs() < 1e-6),
        "{rows:?}"
    );
    for row in &rows {
        assert!(row.dist2.is_finite(), "{row:?}");
        assert!(row.vector.iter().all(|x| x.is_finite()), "{row:?}");
    }
    unsafe { (ops.free.expect("free"))(grid) };
}
