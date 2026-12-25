//! Minkowski reduction of a 3D lattice basis.
//!
//! Nguyen and Stehlé, ACM Trans. Algorithms 5, 46 (2009)
//! <https://doi.org/10.1145/1597036.1597050>: after the basis is
//! Minkowski-reduced, the shortest vector from a point to the lattice
//! sits among the 27 combinations of `{-1,0,1}` in that basis.
//! GROMACS `correct_box` / LAMMPS tilt limits do not give that
//! guarantee. The extra work matters for cutoff-free k-NN, where the
//! k-th neighbour can sit near the covering radius (a hex-prism body
//! diagonal is the witness). MD pair forces never see that regime.

use crate::cell::Cell;
use crate::kernel::{add, n2, scale};
use crate::slant::{shorten, Row, STEP};
use crate::Error;

/// Two lengths within this fraction of the longer one are equal, in any
/// length unit.
const TOL: f64 = 1e-12;

/// True when the three columns of `H` satisfy the 3D Minkowski
/// inequalities (Jaber; Nguyen and Stehlé,
/// <https://doi.org/10.1145/1597036.1597050>).
///
/// ```
/// use minimage::{is_minkowski_reduced, Cell};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let ortho = Cell::ortho(10.0, 11.0, 12.0)?;
/// assert!(is_minkowski_reduced(&ortho));
///
/// let skewed = Cell::from_vectors(
///     [1.0, 0.0, 0.0],
///     [0.99, 0.01, 0.0],
///     [0.0, 0.0, 1.0],
///     [0.0; 3],
/// )?;
/// assert!(!is_minkowski_reduced(&skewed));
/// # Ok(())
/// # }
/// ```
pub fn is_minkowski_reduced(cell: &Cell) -> bool {
    let a = cell.a();
    let b = cell.b();
    let c = cell.c();
    let norms = [n2(a).sqrt(), n2(b).sqrt(), n2(c).sqrt()];
    let at_most = |x: f64, y: f64| x * (1.0 - TOL) <= y;
    if !(at_most(norms[0], norms[1]) && at_most(norms[1], norms[2])) {
        return false;
    }
    // ASE / Jaber inequalities. rhs indexes |a|,|b|,|c|.
    let rhs_idx = [0, 1, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2];
    for (i, row) in [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, -1.0, 0.0],
        [1.0, 0.0, -1.0],
        [0.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
    ]
    .iter()
    .enumerate()
    {
        let v = lin(*row, a, b, c);
        if !at_most(norms[rhs_idx[i]], n2(v).sqrt()) {
            return false;
        }
    }
    true
}

/// Unimodular Minkowski reduction. Same Cartesian lattice, new basis
/// with `|a| <= |b| <= |c|` and the origin preserved.
///
/// # Errors
///
/// Returns [`Error::BadBox`] if the reduced basis is singular or
/// non-finite, or needs `2^53` or more copies of an edge, which no double
/// counts exactly.
///
/// ```
/// use minimage::{is_minkowski_reduced, minkowski_reduce, Cell};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let skewed = Cell::from_vectors(
///     [1.0, 0.0, 0.0],
///     [0.99, 0.01, 0.0],
///     [0.0, 0.0, 1.0],
///     [0.0; 3],
/// )?;
/// let reduced = minkowski_reduce(&skewed)?;
/// assert!(is_minkowski_reduced(&reduced));
/// # Ok(())
/// # }
/// ```
pub fn minkowski_reduce(cell: &Cell) -> Result<Cell, Error> {
    if is_minkowski_reduced(cell) {
        return Ok(*cell);
    }
    let h = [cell.a(), cell.b(), cell.c()];
    let row = reduce(&h).ok_or(Error::BadBox)?;
    let reduced = Cell::from_vectors(row[0].v, row[1].v, row[2].v, cell.origin())?;
    if is_minkowski_reduced(&reduced) {
        Ok(reduced)
    } else {
        Err(Error::BadBox)
    }
}

/// Pairwise reduction, then the closest-vector step of Nguyen and Stehlé
/// in the plane of the two short vectors, until neither shortens a
/// vector. Every vector is a combination of the caller's with exact
/// integers, so no step inherits the rounding of the step before it.
fn reduce(h: &[[f64; 3]; 3]) -> Option<[Row; 3]> {
    let mut row = Row::basis(h);
    // Each round but the last shortens the longest vector.
    for _ in 0..4096 {
        shorten(h, &mut row)?;
        let mut best = row[2];
        for (i, j) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let near = add(row[2].v, add(scale(i, row[0].v), scale(j, row[1].v)));
            if n2(near) >= STEP * n2(row[2].v) {
                continue;
            }
            let t = row[2].plus_two([i, j], [row[0], row[1]], h)?;
            if n2(t.v) < n2(best.v) {
                best = t;
            }
        }
        if best == row[2] {
            return Some(row);
        }
        row[2] = best;
    }
    None
}

fn lin(c: [f64; 3], a: [f64; 3], b: [f64; 3], d: [f64; 3]) -> [f64; 3] {
    add(add(scale(c[0], a), scale(c[1], b)), scale(c[2], d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortho_is_minkowski() {
        let c = Cell::ortho(10.0, 11.0, 12.0).unwrap();
        assert!(is_minkowski_reduced(&c));
    }

    #[test]
    fn hex_prism_is_minkowski() {
        let c = Cell::from_vectors(
            [10.0, 0.0, 0.0],
            [5.0, 8.660254037844386, 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(is_minkowski_reduced(&c));
    }

    #[test]
    fn extreme_skew_is_not_minkowski_until_reduced() {
        let c = Cell::from_vectors(
            [1.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(!is_minkowski_reduced(&c));
        let r = minkowski_reduce(&c).unwrap();
        assert!(is_minkowski_reduced(&r));
    }
}
