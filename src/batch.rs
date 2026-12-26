//! Batched minimum-image squared distances.
//!
//! [`dist2_many`], [`dist2_pairs`], and [`wrap_many`] are one fused pass
//! over the packed rows on the path [`crate::simd_path`] selects, for every cell shape,
//! and a squared distance equals the per-pair call bit for bit; a
//! wrapped vector equals it up to the sign of a zero.
//! [`dist2_ortho_diffs`] keeps the Highway `BatchPeriodicDistSq` shape:
//! precomputed differences, one reciprocal per axis, then `abs` and
//! `round`. [`dist2_shifted_many`](crate::Cell::dist2_shifted_many) is
//! Rapaport's linked-cell pair, one lattice shift for a whole bin.

use crate::{slant, Cell, Error};

/// Minimum-image wrap of packed difference vectors.
///
/// `diffs` and `out` are row-major `n` triples in the cell's length
/// units. Each row is `q - p` (the cell origin does not enter).
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `out.len() != diffs.len()`.
///
/// ```
/// use minimage::{wrap_many, Cell};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
/// let diffs = [[9.2, 0.0, 0.0], [0.2, 0.0, 0.0]];
/// let mut out = [[0.0; 3]; 2];
/// wrap_many(&cell, &diffs, &mut out)?;
/// assert!((out[0][0] + 0.8).abs() < 1e-12);
/// assert!((out[1][0] - 0.2).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn wrap_many(cell: &Cell, diffs: &[[f64; 3]], out: &mut [[f64; 3]]) -> Result<(), Error> {
    if out.len() != diffs.len() {
        return Err(Error::BufferSize);
    }
    crate::fused::wrap_many_in(cell, diffs, out);
    Ok(())
}

/// [`wrap_many`] for one batch in the cell with rows `rows`.
///
/// The result has the bits of [`Cell::from_ase`] followed by
/// [`wrap_many`]. It is faster on a short batch, because it builds no
/// [`Cell`] where the wrap does not need one. Keep a [`Cell`] to wrap
/// several batches in the same box.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `out.len() != diffs.len()`, and
/// [`Error::BadBox`] where [`Cell::from_ase`] does.
///
/// ```
/// use minimage::wrap_many_from_ase;
///
/// # fn main() -> Result<(), minimage::Error> {
/// let rows = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
/// let mut out = [[0.0; 3]; 1];
/// wrap_many_from_ase(&rows, &[[9.2, 0.0, 0.0]], &mut out)?;
/// assert!((out[0][0] + 0.8).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn wrap_many_from_ase(
    rows: &[[f64; 3]; 3],
    diffs: &[[f64; 3]],
    out: &mut [[f64; 3]],
) -> Result<(), Error> {
    if out.len() != diffs.len() {
        return Err(Error::BufferSize);
    }
    if let Some(frame) = Cell::frame_from_ase(rows) {
        crate::fused::wrap_many_by(&frame, diffs, out);
        return Ok(());
    }
    wrap_many(&Cell::from_ase(*rows)?, diffs, out)
}

/// Squared MIC distances from `p` to each packed candidate in `qs`.
///
/// `p` and `qs` use the cell's length units; `out` receives squared
/// lengths in the same units squared.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `out.len() != qs.len()`.
///
/// ```
/// use minimage::{dist2_many, Cell};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
/// let mut out = [0.0; 2];
/// dist2_many(&cell, [0.2, 0.0, 0.0], &[[9.4, 0.0, 0.0], [1.0, 0.0, 0.0]], &mut out)?;
/// assert!((out[0] - 0.64).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn dist2_many(cell: &Cell, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) -> Result<(), Error> {
    if out.len() != qs.len() {
        return Err(Error::BufferSize);
    }
    crate::fused::dist2_many_in(cell, p, qs, out);
    Ok(())
}

/// Squared MIC distances for packed pair lists `ps` and `qs`.
///
/// Each slice is row-major `n` triples in the cell's length units; `out`
/// has length `n` in squared length units.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `ps.len() != qs.len()` or
/// `out.len() != ps.len()`.
///
/// ```
/// use minimage::{dist2_pairs, Cell};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
/// let ps = [[0.2, 0.0, 0.0], [1.0, 0.0, 0.0]];
/// let qs = [[9.4, 0.0, 0.0], [2.5, 0.0, 0.0]];
/// let mut out = [0.0; 2];
/// dist2_pairs(&cell, &ps, &qs, &mut out)?;
/// assert!((out[0] - 0.64).abs() < 1e-12);
/// assert!((out[1] - 2.25).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn dist2_pairs(
    cell: &Cell,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if ps.len() != qs.len() || out.len() != ps.len() {
        return Err(Error::BufferSize);
    }
    crate::fused::dist2_pairs_in(cell, ps, qs, out);
    Ok(())
}

/// [`Cell::dist2_euclidean`] from `p` to each row of `qs`, bit for bit.
///
/// The superbasis is looked up once per call rather than once per pair.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `out.len() != qs.len()`.
/// Returns [`Error::UndecidedImage`] if [`Cell::try_displacement_euclidean`]
/// does for some pair. Every row of `out` is written, and the rows
/// of those pairs keep their candidates.
///
/// ```
/// use minimage::{dist2_euclidean_many, Cell};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let hex = Cell::from_vectors(
///     [10.0, 0.0, 0.0],
///     [5.0, 8.660254037844386, 0.0],
///     [0.0, 0.0, 10.0],
///     [0.0; 3],
/// )?;
/// let q = hex.cartesian([0.49, 0.49, 0.49]);
/// let mut out = [0.0; 1];
/// dist2_euclidean_many(&hex, [0.0; 3], &[q], &mut out)?;
/// assert!((out[0] - hex.dist2_euclidean([0.0; 3], q)).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn dist2_euclidean_many(
    cell: &Cell,
    p: [f64; 3],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if out.len() != qs.len() {
        return Err(Error::BufferSize);
    }
    euclidean_many(cell, p, qs, out)
}

/// [`dist2_euclidean_many`] once the lengths are known to agree.
pub(crate) fn euclidean_many(
    cell: &Cell,
    p: [f64; 3],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if cell.is_ortho() {
        crate::fused::dist2_many_in(cell, p, qs, out);
        return Ok(());
    }
    decided(if cell.is_slanted() {
        slanted_rows(cell, qs.iter().map(|q| (p, *q)), out)
    } else {
        crate::selling::with_basis(cell.h(), |basis| {
            crate::fused::dist2_euclidean_many(&euclid(cell, basis), p, qs, out)
        })
    })
}

/// What the ordinary Euclidean batches read of `cell`.
fn euclid<'a>(cell: &Cell, basis: &'a crate::selling::CachedBasis) -> crate::fused::Euclid<'a> {
    crate::fused::Euclid {
        h: cell.h(),
        frame: cell.coset_frame(),
        reach: cell.reach(),
        basis,
    }
}

/// The result of a batch in which some pair was refused, or none was.
fn decided(refused: bool) -> Result<(), Error> {
    if refused {
        Err(Error::UndecidedImage)
    } else {
        Ok(())
    }
}

/// [`Cell::dist2_euclidean`] per pair on a slanted cell, with one lookup
/// of its superbasis. `true` when a pair was refused.
#[cold]
#[inline(never)]
fn slanted_rows(
    cell: &Cell,
    pairs: impl Iterator<Item = ([f64; 3], [f64; 3])>,
    out: &mut [f64],
) -> bool {
    let slant = slant::of(cell.h(), 3);
    let mut refused = false;
    for ((p, q), o) in pairs.zip(out) {
        let image = slant
            .as_ref()
            .map_or(slant::Image::NONE, |s| s.nearest(p, q));
        *o = crate::kernel::n2(image.x);
        refused |= slant::undecided(p, q, &image) || slant::refused(p, q, *o);
    }
    refused
}

/// [`Cell::dist2_euclidean`] for paired rows, bit for bit, with one
/// superbasis lookup per call.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `ps.len() != qs.len()` or
/// `out.len() != ps.len()`.
/// Returns [`Error::UndecidedImage`] if [`Cell::try_displacement_euclidean`]
/// does for some pair. Every row of `out` is written, and the rows
/// of those pairs keep their candidates.
pub fn dist2_euclidean_pairs(
    cell: &Cell,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if ps.len() != qs.len() || out.len() != ps.len() {
        return Err(Error::BufferSize);
    }
    euclidean_pairs(cell, ps, qs, out)
}

/// [`dist2_euclidean_pairs`] once the lengths are known to agree.
pub(crate) fn euclidean_pairs(
    cell: &Cell,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if cell.is_ortho() {
        crate::fused::dist2_pairs_in(cell, ps, qs, out);
        return Ok(());
    }
    decided(if cell.is_slanted() {
        slanted_rows(cell, ps.iter().copied().zip(qs.iter().copied()), out)
    } else {
        crate::selling::with_basis(cell.h(), |basis| {
            crate::fused::dist2_euclidean_pairs(&euclid(cell, basis), ps, qs, out)
        })
    })
}

/// Euclidean nearest-image squared distances for pairs that persist
/// across frames.
///
/// `images[k]` is the cell-basis lattice shift `n` of pair `k`'s image,
/// `x = (q - p) - H n`, from the previous call; pass zeros (`[0, 0, 0]`)
/// on the first call. A pair whose stored image still lies in the
/// Voronoi cell costs a subtraction and seven dot products. The others
/// run the full search, bit for bit [`Cell::dist2_euclidean`], and get
/// their new shift. The image is the one `dist2_euclidean` finds; for a
/// stored image the distance equals it to rounding, since `H n` is
/// subtracted directly rather than through the engine wrap. An
/// orthorhombic cell takes the plain batch and leaves `images` alone.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `ps`, `qs`, `images`, and `out` do
/// not all have the same length.
/// Returns [`Error::UndecidedImage`] if [`Cell::try_displacement_euclidean`]
/// does for some pair. Every row of `out` is written, and the rows
/// of those pairs keep their candidates.
/// Returns [`Error::ImageShiftOverflow`] if a shift does not fit `i32`,
/// which a far difference in a slanted cell can give; every row of `out`
/// is written.
/// A pair without a shift to store keeps its entry of `images`.
///
/// ```
/// use minimage::{dist2_euclidean_pairs_warm, Cell};
///
/// # fn main() -> Result<(), minimage::Error> {
/// let cell = Cell::from_vectors(
///     [1.0, 0.0, 0.0],
///     [0.99, 0.01, 0.0],
///     [0.0, 0.0, 1.0],
///     [0.0; 3],
/// )?;
/// let ps = [[0.0, 0.0, 0.0]];
/// let qs = [[0.02, -0.02, 0.0]];
/// let mut images = [[0; 3]];
/// let mut out = [0.0];
/// dist2_euclidean_pairs_warm(&cell, &ps, &qs, &mut images, &mut out)?;
/// assert!(out[0] < 1e-24);
/// # Ok(())
/// # }
/// ```
pub fn dist2_euclidean_pairs_warm(
    cell: &Cell,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    images: &mut [[i32; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if ps.len() != qs.len() || out.len() != ps.len() || images.len() != ps.len() {
        return Err(Error::BufferSize);
    }
    euclidean_pairs_warm(cell, ps, qs, images, out)
}

/// [`dist2_euclidean_pairs_warm`] once the lengths are known to agree.
pub(crate) fn euclidean_pairs_warm(
    cell: &Cell,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    images: &mut [[i32; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if cell.is_ortho() {
        crate::fused::dist2_pairs_in(cell, ps, qs, out);
        return Ok(());
    }
    let refused = if cell.is_slanted() {
        let slant = slant::of(cell.h(), 3);
        let mut refused = crate::fused::Refused::default();
        for (((p, q), img), o) in ps.iter().zip(qs).zip(images).zip(out) {
            let image = slant
                .as_ref()
                .map_or(slant::Image::NONE, |s| s.nearest(*p, *q));
            *o = crate::fused::exact_row(image, *p, *q, img, &mut refused);
        }
        refused
    } else {
        crate::selling::with_basis(cell.h(), |basis| {
            let w = crate::fused::Warm {
                euclid: euclid(cell, basis),
                hinv: cell.hinv(),
            };
            crate::fused::dist2_euclidean_pairs_warm(&w, ps, qs, images, out)
        })
    };
    if refused.shift && !refused.undecided {
        return Err(Error::ImageShiftOverflow);
    }
    decided(refused.undecided)
}

/// [`Cell::fixed`] for packed positions: one AVX2 pass folds, floors, and
/// takes the mantissa of `t + 1` for four rows at once.
///
/// `rs` uses the cell's length units; `out` receives dimensionless 64-bit
/// fixed-point coordinates.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `out.len() != rs.len()`.
pub fn fixed_many(cell: &Cell, rs: &[[f64; 3]], out: &mut [[u64; 3]]) -> Result<(), Error> {
    if out.len() != rs.len() {
        return Err(Error::BufferSize);
    }
    crate::fixed::fixed_many(&cell.fold(), rs, out);
    Ok(())
}

/// [`Cell::fixed32`] for packed positions.
///
/// `rs` uses the cell's length units; `out` receives dimensionless 32-bit
/// fixed-point coordinates.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `out.len() != rs.len()`.
pub fn fixed32_many(cell: &Cell, rs: &[[f64; 3]], out: &mut [[u32; 3]]) -> Result<(), Error> {
    if out.len() != rs.len() {
        return Err(Error::BufferSize);
    }
    crate::fixed32::fixed32_many(&cell.fold(), rs, out);
    Ok(())
}

/// [`Cell::dist2_fixed32`] from `p` to each row of `qs`, bit for bit:
/// sixteen rows per AVX-512 pass, eight per AVX2 pass.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `out.len() != qs.len()`.
pub fn dist2_many_fixed32(
    cell: &Cell,
    p: [u32; 3],
    qs: &[[u32; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if out.len() != qs.len() {
        return Err(Error::BufferSize);
    }
    crate::fixed32::dist2_many(cell.fixed32_lattice(), p, qs, out);
    Ok(())
}

/// [`Cell::dist2_fixed32`] for paired rows, bit for bit.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `ps.len() != qs.len()` or
/// `out.len() != ps.len()`.
pub fn dist2_pairs_fixed32(
    cell: &Cell,
    ps: &[[u32; 3]],
    qs: &[[u32; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if ps.len() != qs.len() || out.len() != ps.len() {
        return Err(Error::BufferSize);
    }
    crate::fixed32::dist2_pairs(cell.fixed32_lattice(), ps, qs, out);
    Ok(())
}

/// Squared engine-wrap distances from fixed-point `p` to each fixed-point
/// `qs` ([`Cell::fixed`]). Integer wrap, one product with `H`.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `out.len() != qs.len()`.
pub fn dist2_many_fixed(
    cell: &Cell,
    p: [u64; 3],
    qs: &[[u64; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if out.len() != qs.len() {
        return Err(Error::BufferSize);
    }
    crate::fixed::dist2_many(cell.fixed_lattice(), p, qs, out);
    Ok(())
}

/// Squared engine-wrap distances for fixed-point pair lists.
///
/// # Errors
///
/// Returns [`Error::BufferSize`] if `ps.len() != qs.len()` or
/// `out.len() != ps.len()`.
pub fn dist2_pairs_fixed(
    cell: &Cell,
    ps: &[[u64; 3]],
    qs: &[[u64; 3]],
    out: &mut [f64],
) -> Result<(), Error> {
    if ps.len() != qs.len() || out.len() != ps.len() {
        return Err(Error::BufferSize);
    }
    crate::fixed::dist2_pairs(cell.fixed_lattice(), ps, qs, out);
    Ok(())
}

/// Orthorhombic wrap of precomputed differences, one reciprocal per axis.
///
/// Processes `n = min(dx.len(), dy.len(), dz.len(), out.len())` rows.
/// Differences and box lengths `(bx, by, bz)` share one length unit,
/// and `out` receives squared lengths in that unit squared. If `n == 0`,
/// returns `Ok(())` without checking box lengths. This is the Highway
/// kernel: `dr -= box * round(dr * (1 / box))` after taking `abs`.
///
/// # Errors
///
/// Returns [`Error::BadBox`] if `n > 0` and any of `bx`, `by`, or `bz`
/// is not strictly positive (or is `NaN`).
///
/// ```
/// use minimage::dist2_ortho_diffs;
///
/// # fn main() -> Result<(), minimage::Error> {
/// let mut out = [0.0; 2];
/// dist2_ortho_diffs(&[9.2, 0.8], &[0.0, 0.0], &[0.0, 0.0], 10.0, 10.0, 10.0, &mut out)?;
/// assert!((out[0] - 0.64).abs() < 1e-12);
/// assert!((out[1] - 0.64).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn dist2_ortho_diffs(
    dx: &[f64],
    dy: &[f64],
    dz: &[f64],
    bx: f64,
    by: f64,
    bz: f64,
    out: &mut [f64],
) -> Result<(), Error> {
    let n = dx.len().min(dy.len()).min(dz.len()).min(out.len());
    if n == 0 {
        return Ok(());
    }
    if !(bx > 0.0 && by > 0.0 && bz > 0.0) {
        return Err(Error::BadBox);
    }
    crate::simd::dist2_ortho_diffs(&dx[..n], &dy[..n], &dz[..n], bx, by, bz, &mut out[..n]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_matches_scalar_ortho() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let p = [0.2, 0.0, 0.0];
        let qs = [[9.4, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let mut out = [0.0; 3];
        dist2_many(&cell, p, &qs, &mut out).unwrap();
        for i in 0..3 {
            assert!((out[i] - cell.dist2(p, qs[i])).abs() < 1e-12);
        }
        assert!((out[0] - 0.64).abs() < 1e-12);
        let wide: Vec<[f64; 3]> = (0..70).map(|i| [f64::from(i) - 20.0, 0.0, 0.0]).collect();
        let mut wide_out = vec![0.0; wide.len()];
        dist2_many(&cell, p, &wide, &mut wide_out).unwrap();
        for (q, got) in wide.iter().zip(wide_out.iter()) {
            assert!((got - cell.dist2(p, *q)).abs() < 1e-12);
        }
    }

    #[test]
    fn diffs_kernel_matches_highway_shape() {
        let dx = [9.2_f64, 0.8, 5.0, 11.0, -3.0];
        let dy = [0.0; 5];
        let dz = [0.0; 5];
        let mut out = [0.0; 5];
        dist2_ortho_diffs(&dx, &dy, &dz, 10.0, 10.0, 10.0, &mut out).unwrap();
        assert!((out[0] - 0.64).abs() < 1e-12);
        assert!((out[1] - 0.64).abs() < 1e-12);
        assert!((out[2] - 25.0).abs() < 1e-12);
        assert!((out[3] - 1.0).abs() < 1e-12);
        assert!((out[4] - 9.0).abs() < 1e-12);
    }

    #[test]
    fn sheared_batch_quarter() {
        let cell =
            Cell::from_lammps_bounds(15.0, 8.660254037844386, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .unwrap();
        let p = [0.2, 0.1, 1.0];
        let qs = [[9.7, 0.1, 1.0]];
        let mut out = [0.0];
        dist2_many(&cell, p, &qs, &mut out).unwrap();
        assert!((out[0] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn wrap_many_ortho_face() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let diffs = [[9.2, 0.0, 0.0], [0.2, 0.0, 0.0]];
        let mut out = [[0.0; 3]; 2];
        wrap_many(&cell, &diffs, &mut out).unwrap();
        assert!((out[0][0] + 0.8).abs() < 1e-12);
        assert!((out[1][0] - 0.2).abs() < 1e-12);
    }

    #[test]
    fn pairs_match_scalar_including_later_images() {
        let cell = Cell::ortho(10.0, 11.0, 12.0).unwrap();
        let mut ps = vec![[0.0; 3]; 70];
        let mut qs = vec![[0.0; 3]; 70];
        for i in 0..70 {
            let t = f64::from(i as i32) - 20.0;
            ps[i] = [0.2, 0.0, 0.0];
            qs[i] = [t, -18.0, 3.0];
        }
        let mut out = vec![0.0; 70];
        dist2_pairs(&cell, &ps, &qs, &mut out).unwrap();
        for i in 0..70 {
            assert!((out[i] - cell.dist2(ps[i], qs[i])).abs() < 1e-9);
        }
    }

    #[test]
    fn wrap_many_keeps_negative_half() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let diffs = [[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let mut out = [[0.0; 3]; 2];
        wrap_many(&cell, &diffs, &mut out).unwrap();
        assert!((out[0][0] + 5.0).abs() < 1e-12);
        assert!((out[1][0] + 5.0).abs() < 1e-12);
        for (d, o) in diffs.iter().zip(out.iter()) {
            let s = cell.displacement([0.0, 0.0, 0.0], *d);
            assert!((o[0] - s[0]).abs() < 1e-12);
        }
    }

    fn cloud(n: usize, span: f64) -> Vec<[f64; 3]> {
        let mut s = 0x9e37_79b9_7f4a_7c15_u64 ^ n as u64;
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * span
        };
        (0..n).map(|_| [next(), next(), next()]).collect()
    }

    /// Orthorhombic, orthorhombic within the tolerance, general, restricted.
    const ROWS: [[[f64; 3]; 3]; 4] = [
        [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
        [[10.0, 1e-12, 0.0], [0.0, 11.1, 1e-12], [3e-12, 0.0, 12.3]],
        [[8.0, 0.4, 0.1], [0.2, 7.0, 0.3], [0.1, 0.2, 9.0]],
        [[9.0, 0.0, 0.0], [3.0, 8.0, 0.0], [1.0, -2.0, 7.0]],
    ];

    #[test]
    fn every_path_stores_the_bits_of_the_single_pair_calls() {
        for path in crate::simd::paths_to_compare() {
            let _guard = crate::simd::force(path);
            for rows in ROWS {
                let cell = Cell::from_ase(rows).unwrap();
                for n in (0usize..=17).chain([33, 100]) {
                    // Inside the box, past two boxes, past every fast range.
                    for span in [1.0, 20.0, 1.0e3, 1.0e8, 1.0e18] {
                        let (ps, qs) = (cloud(n, 1.0), cloud(n, span));
                        let p = [0.3, -0.2, 0.1];
                        let at = format!("{} {rows:?} n={n} span={span}", path.name());
                        let mut got = vec![f64::NAN; n];
                        dist2_many(&cell, p, &qs, &mut got).unwrap();
                        for (q, o) in qs.iter().zip(&got) {
                            assert_eq!(o.to_bits(), cell.dist2(p, *q).to_bits(), "many {at}");
                        }
                        dist2_pairs(&cell, &ps, &qs, &mut got).unwrap();
                        for ((p, q), o) in ps.iter().zip(&qs).zip(&got) {
                            assert_eq!(o.to_bits(), cell.dist2(*p, *q).to_bits(), "pairs {at}");
                        }
                        let mut got = vec![[f64::NAN; 3]; n];
                        wrap_many(&cell, &qs, &mut got).unwrap();
                        for (q, o) in qs.iter().zip(&got) {
                            assert_eq!(*o, cell.wrap_diff(*q), "wrap {at}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn one_batch_wrap_matches_the_built_cell() {
        let mut cells = ROWS.to_vec();
        cells.extend([
            [[-10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
            [[0.0, 0.0, 10.0], [11.0, 0.0, 0.0], [0.0, 12.0, 0.0]],
            [[8.0, 1e-9, 0.0], [0.2, 7.0, 0.0], [0.1, 0.2, 9.0]],
            [[8.0, 1e-7, 0.0], [0.2, 7.0, 0.0], [0.1, 0.2, 9.0]],
            [[1e-7, 0.0, 0.0], [0.0, 1e-7, 0.0], [0.0, 0.0, 1e-7]],
            [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 0.0]],
            [[1e80, 1e79, 0.0], [0.0, 1e80, 0.0], [0.0, 0.0, 1e80]],
            [[1e160, 0.0, 0.0], [0.0, 1e160, 0.0], [0.0, 0.0, 1.0]],
            [[0.0; 3]; 3],
            [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, f64::NAN, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [f64::NAN, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, f64::INFINITY]],
            [[1.0, 0.5, 0.0], [0.0, f64::INFINITY, 0.0], [0.0, 0.0, 1.0]],
        ]);
        cells.extend(
            cloud(3 * 400, 20.0)
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| [c[0], c[1], c[2]]),
        );
        let mut direct = 0;
        for rows in cells {
            for n in [0usize, 1, 4, 9] {
                let diffs = cloud(n, 40.0);
                let mut got = vec![[0.0; 3]; n];
                let done = wrap_many_from_ase(&rows, &diffs, &mut got);
                match Cell::from_ase(rows) {
                    Ok(cell) => {
                        let mut want = vec![[0.0; 3]; n];
                        wrap_many(&cell, &diffs, &mut want).unwrap();
                        done.unwrap();
                        let bits = |v: &[[f64; 3]]| -> Vec<u64> {
                            v.iter().flatten().map(|x| x.to_bits()).collect()
                        };
                        assert_eq!(bits(&got), bits(&want), "{rows:?}");
                    }
                    Err(e) => assert_eq!(done.unwrap_err(), e, "{rows:?}"),
                }
            }
            direct += usize::from(Cell::frame_from_ase(&rows).is_some());
        }
        assert!(direct > 390, "only {direct} cells skipped the constructor");
        let mut short = [[0.0; 3]; 1];
        assert_eq!(
            wrap_many_from_ase(&ROWS[0], &[[0.0; 3]; 2], &mut short),
            Err(Error::BufferSize)
        );
    }
}
