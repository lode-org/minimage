//! Shifted-pair filter and the ring-polymer centroid.
//!
//! A Verlet skin and a ring-polymer bead share one candidate list built
//! at `cutoff + skin`. Each later call keeps the rows whose shifted
//! distance is still inside the real cutoff. The arithmetic is
//! [`Cell::dist2_shifted`]: `|q + H S - p|^2`, the same image the
//! linked-cell stencil stored.

use crate::cell::Cell;
use crate::primary::Primary;
use crate::Error;

/// Rows that survived [`filter_shifted`].
///
/// Capacities are kept across calls. `vector` is empty unless the call
/// asked for vectors, and then it is one Cartesian `q + H S - p` per row.
/// Start from [`FilterOut::default`]; a later release may add a field.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct FilterOut {
    /// Source index.
    pub i: Vec<u32>,
    /// Target index.
    pub j: Vec<u32>,
    /// Integer cell shift of the target.
    pub shift: Vec<[i32; 3]>,
    /// Squared distance after the shift.
    pub dist2: Vec<f64>,
    /// Shifted Cartesian vector. Empty when the call did not ask for it.
    pub vector: Vec<[f64; 3]>,
}

/// Drop candidates whose shifted distance is not strictly below `cut2`.
///
/// `xyz` holds positions in arbitrary consistent length units, `cut2` is
/// the squared cutoff in those units squared, and `want_vector` controls
/// whether `out.vector` is populated with `q + H S - p` (defaults to
/// empty when `false`). `S` counts along [`Cell::a`], [`Cell::b`], and
/// [`Cell::c`], which a box built from a negative edge stores positive.
/// `ii`, `jj`, and `shift` must share the same
/// length. `out` is cleared and filled while preserving its allocated
/// capacity.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `ii.len() != jj.len()`,
/// `ii.len() != shift.len()`, or any index in `ii` or `jj` is greater
/// than or equal to `xyz.len()`.
///
/// ```
/// use minimage::{filter_shifted, Cell, FilterOut};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
/// let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0], [5.0, 0.0, 0.0]];
/// let mut out = FilterOut::default();
/// filter_shifted(
///     &cell,
///     &xyz,
///     &[0, 0],
///     &[1, 2],
///     &[[-1, 0, 0], [0, 0, 0]],
///     1.0,
///     true,
///     &mut out,
/// )?;
/// assert_eq!(out.i, vec![0]);
/// assert_eq!(out.j, vec![1]);
/// assert!((out.dist2[0] - 0.64).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)]
pub fn filter_shifted(
    cell: &Cell,
    xyz: &[[f64; 3]],
    ii: &[u32],
    jj: &[u32],
    shift: &[[i32; 3]],
    cut2: f64,
    want_vector: bool,
    out: &mut FilterOut,
) -> Result<(), Error> {
    if ii.len() != jj.len() || ii.len() != shift.len() {
        return Err(Error::BufferSize);
    }
    out.i.clear();
    out.j.clear();
    out.shift.clear();
    out.dist2.clear();
    out.vector.clear();
    let n = ii.len();
    out.i.reserve(n / 4 + 1);
    out.j.reserve(n / 4 + 1);
    out.shift.reserve(n / 4 + 1);
    out.dist2.reserve(n / 4 + 1);
    if want_vector {
        out.vector.reserve(n / 4 + 1);
    }
    if n == 0 {
        return Ok(());
    }
    if cell.is_ortho() {
        let widths = cell.widths();
        filter_runs(xyz, ii, jj, shift, cut2, want_vector, out, |s| {
            [
                f64::from(s[0]) * widths[0],
                f64::from(s[1]) * widths[1],
                f64::from(s[2]) * widths[2],
            ]
        })
    } else {
        let table = shift_table(cell);
        filter_runs(xyz, ii, jj, shift, cut2, want_vector, out, |s| {
            if s.iter().all(|c| (-SHIFT_MAX..=SHIFT_MAX).contains(c)) {
                table[shift_slot(s)]
            } else {
                cell.lattice_shift(s[0], s[1], s[2])
            }
        })
    }
}

const SHIFT_MAX: i32 = 3;

/// `H S` of every shift whose components lie in `[-SHIFT_MAX, SHIFT_MAX]`,
/// in the order of [`shift_slot`].
fn shift_table(cell: &Cell) -> Vec<[f64; 3]> {
    let n = (2 * SHIFT_MAX + 1) as usize;
    let mut table = vec![[0.0; 3]; n * n * n];
    for sx in -SHIFT_MAX..=SHIFT_MAX {
        for sy in -SHIFT_MAX..=SHIFT_MAX {
            for sz in -SHIFT_MAX..=SHIFT_MAX {
                table[shift_slot([sx, sy, sz])] = cell.lattice_shift(sx, sy, sz);
            }
        }
    }
    table
}

/// Slot of `s` in [`shift_table`]. Every component lies in
/// `[-SHIFT_MAX, SHIFT_MAX]`.
fn shift_slot(s: [i32; 3]) -> usize {
    let n = (2 * SHIFT_MAX + 1) as usize;
    let x = (s[0] + SHIFT_MAX) as usize;
    let y = (s[1] + SHIFT_MAX) as usize;
    let z = (s[2] + SHIFT_MAX) as usize;
    (z * n + y) * n + x
}

/// One source stays in registers for its run. `offset` gives the Cartesian
/// vector of a shift: an orthorhombic box scales `S` by the three widths,
/// any other box loads `H S` from the 7³ table when every component lies in
/// `[-3, 3]`.
#[allow(clippy::too_many_arguments)]
fn filter_runs(
    xyz: &[[f64; 3]],
    ii: &[u32],
    jj: &[u32],
    shift: &[[i32; 3]],
    cut2: f64,
    want_vector: bool,
    out: &mut FilterOut,
    offset: impl Fn([i32; 3]) -> [f64; 3],
) -> Result<(), Error> {
    let n = ii.len();
    let natoms = xyz.len();
    let mut k = 0;
    while k < n {
        let i = ii[k] as usize;
        if i >= natoms {
            return Err(Error::BufferSize);
        }
        let p = xyz[i];
        while k < n && ii[k] as usize == i {
            let j = jj[k] as usize;
            if j >= natoms {
                return Err(Error::BufferSize);
            }
            // The index was checked. The load is the whole cost of a candidate.
            let q = unsafe { *xyz.get_unchecked(j) };
            let s = unsafe { *shift.get_unchecked(k) };
            let t = offset(s);
            let dx = q[0] + t[0] - p[0];
            let dy = q[1] + t[1] - p[1];
            let dz = q[2] + t[2] - p[2];
            let d2 = (dx * dx + dy * dy) + dz * dz;
            if d2 < cut2 {
                out.i.push(ii[k]);
                out.j.push(jj[k]);
                out.shift.push(s);
                out.dist2.push(d2);
                if want_vector {
                    out.vector.push([dx, dy, dz]);
                }
            }
            k += 1;
        }
    }
    Ok(())
}

/// Mean position of each atom across the beads of a ring polymer.
///
/// `xyz` is bead-major in the same length units as `cell`: bead `b`,
/// atom `a` is `xyz[b * atoms + a]`, with `atoms = xyz.len() / beads`.
/// Each bead counts at its image nearest to bead 0
/// ([`Cell::displacement_euclidean`]), for any cell shape. The mean
/// then moves by whole lattice vectors into the primary cell. Where a face
/// is perpendicular to its axis, as every face of a box is, the range holds
/// exactly: `(x - origin) / edge` in double precision is in `[0, 1)`, and a
/// mean within rounding of the face goes to the lower one. A slanted face it
/// can miss by rounding. A bead that is as near to bead 0 as to an image
/// of bead 0 has no single image; the mean then follows the one the search
/// picked.
///
/// # Errors
///
/// - [`Error::Empty`] if `beads == 0`, `xyz` is empty, or `xyz.len()` is
///   not a multiple of `beads`.
/// - [`Error::UndecidedImage`] if bead 0 and the bead are finite and the
///   nearest image has no finite candidate.
///
/// ```
/// use minimage::{ring_centroid, Cell};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
/// let xyz = [[0.2, 1.0, 2.0], [9.8, 1.0, 2.0]];
/// let centroids = ring_centroid(&cell, 2, &xyz)?;
/// assert!((centroids[0][1] - 1.0).abs() < 1e-12);
/// assert!((centroids[0][2] - 2.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn ring_centroid(cell: &Cell, beads: usize, xyz: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, Error> {
    if beads == 0 || xyz.is_empty() || !xyz.len().is_multiple_of(beads) {
        return Err(Error::Empty);
    }
    let atoms = xyz.len() / beads;
    let mut out = Vec::with_capacity(atoms);
    let inv = 1.0 / beads as f64;
    let primary = Primary::of(cell);
    for (a, first) in xyz[..atoms].iter().enumerate() {
        let mut sum = [0.0; 3];
        for b in 1..beads {
            let bead = xyz[b * atoms + a];
            let d = cell.displacement_euclidean(*first, bead);
            if d.iter().any(|e| !e.is_finite()) && first.iter().chain(&bead).all(|e| e.is_finite())
            {
                return Err(Error::UndecidedImage);
            }
            for k in 0..3 {
                sum[k] += d[k];
            }
        }
        let mean = [0, 1, 2].map(|k| first[k] + sum[k] * inv);
        out.push(primary.image(mean));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_keeps_the_near_image() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let ii = [0, 0];
        let jj = [1, 2];
        let shift = [[-1, 0, 0], [0, 0, 0]];
        let mut out = FilterOut::default();
        filter_shifted(&cell, &xyz, &ii, &jj, &shift, 1.0, true, &mut out).unwrap();
        assert_eq!(out.i, vec![0]);
        assert_eq!(out.j, vec![1]);
        assert!((out.dist2[0] - 0.64).abs() < 1e-12);
        assert!((out.vector[0][0] + 0.8).abs() < 1e-12);
    }

    #[test]
    fn filter_takes_every_shift_of_a_sheared_box() {
        let cell = Cell::from_vectors(
            [10.0, 0.0, 0.0],
            [3.0, 9.0, 0.0],
            [1.0, -2.0, 8.0],
            [0.0; 3],
        )
        .unwrap();
        let xyz = [[0.5, 0.25, 0.75], [1.0, 2.0, 3.0]];
        let shift = [
            [0, 0, 0],
            [3, -3, 3],
            [4, 0, 0],
            [0, -5, 2],
            [i32::MIN, 0, 0],
            [0, i32::MAX, i32::MIN],
        ];
        let ii = [0; 6];
        let jj = [1; 6];
        let mut out = FilterOut::default();
        filter_shifted(
            &cell,
            &xyz,
            &ii,
            &jj,
            &shift,
            f64::INFINITY,
            false,
            &mut out,
        )
        .unwrap();
        let want: Vec<f64> = shift
            .iter()
            .map(|s| cell.dist2_shifted(xyz[0], xyz[1], cell.lattice_shift(s[0], s[1], s[2])))
            .collect();
        assert_eq!(out.shift, shift);
        assert_eq!(out.dist2, want);
        filter_shifted(&cell, &xyz, &ii, &jj, &shift, 100.0, false, &mut out).unwrap();
        assert_eq!(out.shift, [[0, 0, 0]]);
    }

    #[test]
    fn filter_rejects_atom_index_out_of_bounds() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
        let shift = [[0, 0, 0]];
        let mut out = FilterOut::default();
        let err_i = filter_shifted(&cell, &xyz, &[2], &[0], &shift, 1.0, false, &mut out)
            .expect_err("source index >= n_atoms must fail");
        assert_eq!(err_i, Error::BufferSize);
        assert!(err_i.to_string().contains("atom index >= n_atoms"));
        let err_j = filter_shifted(&cell, &xyz, &[0], &[2], &shift, 1.0, false, &mut out)
            .expect_err("target index >= n_atoms must fail");
        assert_eq!(err_j, Error::BufferSize);
        assert!(err_j.to_string().contains("atom index >= n_atoms"));
    }

    #[test]
    fn centroid_of_a_wrapped_pair_sits_on_the_boundary() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let xyz = [[0.2, 1.0, 2.0], [9.8, 1.0, 2.0]];
        let c = ring_centroid(&cell, 2, &xyz).unwrap();
        assert!((c[0][0] - 0.0).abs() < 1e-12 || (c[0][0] - 10.0).abs() < 1e-9);
        assert!((c[0][1] - 1.0).abs() < 1e-12);
        assert!((c[0][2] - 2.0).abs() < 1e-12);
    }
}
