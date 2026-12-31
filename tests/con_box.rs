//! `Cell::from_con_box` and `Cell::from_con_box_exact` refuse a `gamma`
//! that puts the edges `a` and `b` on one line.

use minimage::{Cell, Error};

const BOXL: [f64; 3] = [10.0, 11.0, 12.0];
const ALPHA_BETA: [[f64; 2]; 3] = [[90.0, 90.0], [80.0, 100.0], [80.0, 80.0]];

fn both(boxl: [f64; 3], angles: [f64; 3]) -> [Result<Cell, Error>; 2] {
    [
        Cell::from_con_box(boxl, angles),
        Cell::from_con_box_exact(boxl, angles),
    ]
}

fn assert_refused(gamma: f64) {
    for [alpha, beta] in ALPHA_BETA {
        let angles = [alpha, beta, gamma];
        assert_eq!(
            both(BOXL, angles),
            [Err(Error::BadBox); 2],
            "{angles:?} was accepted"
        );
    }
}

#[test]
fn multiples_of_180_degrees_are_refused() {
    for gamma in [0.0, -0.0, 180.0, -180.0, 360.0, -360.0, 540.0, 1.8e7] {
        assert_refused(gamma);
    }
}

#[test]
fn angles_next_to_a_multiple_are_refused() {
    for gamma in [5e-11, -5e-11, 180.0 - 5e-11, 180.0 + 5e-11, 360.0 - 5e-11] {
        assert_refused(gamma);
    }
}

#[test]
fn ordinary_angles_are_accepted() {
    for gamma in [30.0, 60.0, 90.0, 120.0, 150.0, -60.0, 240.0] {
        for [alpha, beta] in ALPHA_BETA {
            let angles = [alpha, beta, gamma];
            for cell in both(BOXL, angles) {
                assert!(cell.is_ok(), "{angles:?} was refused");
            }
        }
    }
}

#[test]
fn zero_lengths_with_right_angles_are_refused() {
    assert_eq!(both([0.0; 3], [90.0; 3]), [Err(Error::BadBox); 2]);
}
