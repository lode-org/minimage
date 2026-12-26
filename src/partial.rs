//! Minimum image with periodicity on some axes only: slabs and wires.
//!
//! [`PartialCell`] keeps the lattice vectors of the periodic axes and
//! takes no images along the open ones. The nearest image is searched
//! over the lattice those vectors span: one vector is a rounding along
//! it, two are a closest-vector problem in their plane, solved on a
//! Lagrange-reduced basis by rounding and the nine neighbouring
//! candidates. The component of a displacement normal to the periodic
//! vectors is never changed. With all three axes periodic the cell is a
//! [`Cell`] and [`PartialCell::displacement_euclidean`] is
//! [`Cell::displacement_euclidean`], bit for bit.
//!
//! As in [`Cell::displacement_euclidean`], the start is the engine wrap
//! `s - floor(s + 1/2)` along each periodic vector, and a shorter
//! candidate replaces it only when it is shorter by more than
//! `1e-12 |start|^2`; a half-box tie keeps the engine vector. A strongly
//! slanted slab and a far difference take the certified search of
//! [`crate::slant`], which can refuse.

use crate::cell::shorter;
use crate::kernel;
use crate::{slant, Cell, Error};

/// Periodic along the axes of a mask, open along the others.
///
/// ```
/// # use minimage::PartialCell;
/// # fn main() -> Result<(), minimage::Error> {
/// // A slab periodic in x and y with 10 A vectors, open in z.
/// let slab = PartialCell::from_ase(
///     [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
///     [true, true, false],
/// )?;
/// let d = slab.displacement_euclidean([0.5, 0.5, 0.0], [9.5, 0.5, 30.0]);
/// assert!((d[0] + 1.0).abs() < 1e-12 && (d[2] - 30.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartialCell {
    kind: Kind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// No periodic axis: the Cartesian difference.
    Open,
    /// One periodic vector `a`, with `a / |a|^2`.
    Wire { a: [f64; 3], dual: [f64; 3] },
    /// Two periodic vectors and their in-plane duals, with the
    /// Lagrange-reduced basis of the same lattice and its duals.
    Slab {
        basis: [[f64; 3]; 2],
        dual: [[f64; 3]; 2],
        reduced: [[f64; 3]; 2],
        reduced_dual: [[f64; 3]; 2],
        /// The slant, squared.
        slant2: f64,
    },
    /// Two periodic vectors whose longer one is more than
    /// [`slant::SLANT`] in-plane widths long.
    SlantedSlab { basis: [[f64; 3]; 2] },
    /// Three periodic vectors.
    Full(Cell),
}

#[inline(always)]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn axpy(y: [f64; 3], alpha: f64, x: [f64; 3]) -> [f64; 3] {
    [
        y[0] + alpha * x[0],
        y[1] + alpha * x[1],
        y[2] + alpha * x[2],
    ]
}

/// Products of two vectors: their squares, the mixed one, and the
/// squared area.
struct Gram {
    uu: f64,
    vv: f64,
    uv: f64,
    det: f64,
}

impl Gram {
    fn new(u: [f64; 3], v: [f64; 3]) -> Self {
        let (uu, vv, uv) = (dot(u, u), dot(v, v), dot(u, v));
        Self {
            uu,
            vv,
            uv,
            det: uu * vv - uv * uv,
        }
    }

    /// The longer vector over the smaller in-plane width, squared.
    fn slant2(&self) -> f64 {
        let longest = self.uu.max(self.vv);
        longest * longest / self.det
    }

    /// Whether the longer vector is more than [`slant::SLANT`] times the
    /// smaller in-plane width: `|v| > SLANT sqrt(det) / |v|`.
    ///
    /// The computed area is good to about `2^-50 |u|^2 |v|^2`, far below
    /// the `2^-20` that a slab within the limit has.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    fn is_slanted(&self) -> bool {
        let longest = self.uu.max(self.vv);
        !(longest * longest <= slant::SLANT * slant::SLANT * self.det)
    }

    /// In-plane duals of `u` and `v`: `dual[i] . basis[j]` is the
    /// Kronecker delta and each dual lies in the plane of the basis.
    fn duals(&self, u: [f64; 3], v: [f64; 3]) -> [[f64; 3]; 2] {
        let Self { uu, vv, uv, det } = *self;
        let inv = 1.0 / det;
        let du = axpy(
            [vv * inv * u[0], vv * inv * u[1], vv * inv * u[2]],
            -uv * inv,
            v,
        );
        let dv = axpy(
            [uu * inv * v[0], uu * inv * v[1], uu * inv * v[2]],
            -uv * inv,
            u,
        );
        [du, dv]
    }
}

/// Lagrange (Gauss) reduction of a two-dimensional lattice basis.
fn lagrange_reduce(mut u: [f64; 3], mut v: [f64; 3]) -> [[f64; 3]; 2] {
    if dot(u, u) > dot(v, v) {
        std::mem::swap(&mut u, &mut v);
    }
    // At most a few dozen steps for any representable basis; the bound
    // only guards against a non-terminating loop on pathological input.
    for _ in 0..128 {
        let mu = kernel::round_away(dot(u, v) / dot(u, u));
        if mu != 0.0 {
            v = axpy(v, -mu, u);
        }
        if dot(v, v) >= dot(u, u) {
            break;
        }
        std::mem::swap(&mut u, &mut v);
    }
    [u, v]
}

fn finite3(v: [f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

impl PartialCell {
    /// Cell from ASE-style rows `(a, b, c)` and a periodicity mask.
    ///
    /// Rows use the same Cartesian length unit as positions; open-axis
    /// rows (`periodic[i] == false`) are ignored and may be zero. The
    /// periodic rows must be finite and linearly independent. All three
    /// periodic delegates to [`Cell::from_ase`]. Origin is always zero
    /// (it cancels in displacements).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if any periodic row contains a
    /// non-finite entry, if a single periodic row has non-positive
    /// squared norm, if two periodic rows are collinear to within their
    /// rounding, or if three periodic rows fail [`Cell::from_ase`].
    ///
    /// ```
    /// use minimage::{Error, PartialCell};
    ///
    /// # fn main() -> Result<(), Error> {
    /// let wire = PartialCell::from_ase(
    ///     [[0.0; 3], [0.0; 3], [0.0, 0.0, 6.0]],
    ///     [false, false, true],
    /// )?;
    /// assert_eq!(wire.periodic_count(), 1);
    /// assert!(wire.full().is_none());
    /// assert_eq!(
    ///     PartialCell::from_ase([[0.0; 3]; 3], [true, false, false]),
    ///     Err(Error::BadBox)
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_ase(rows: [[f64; 3]; 3], periodic: [bool; 3]) -> Result<Self, Error> {
        let mut vectors = [[0.0; 3]; 3];
        let mut rank = 0;
        for (row, _) in rows.iter().zip(periodic).filter(|(_, is)| *is) {
            if !finite3(*row) {
                return Err(Error::BadBox);
            }
            vectors[rank] = *row;
            rank += 1;
        }
        let kind = match rank {
            0 => Kind::Open,
            1 => {
                let a = vectors[0];
                let aa = dot(a, a);
                if !aa.is_finite() || aa <= 0.0 {
                    return Err(Error::BadBox);
                }
                Kind::Wire {
                    a,
                    dual: [a[0] / aa, a[1] / aa, a[2] / aa],
                }
            }
            2 => {
                let basis = [vectors[0], vectors[1]];
                let gram = Gram::new(basis[0], basis[1]);
                if gram.is_slanted() {
                    return Self::slanted_slab(basis, &gram);
                }
                let [u, v] = lagrange_reduce(basis[0], basis[1]);
                Kind::Slab {
                    basis,
                    dual: gram.duals(basis[0], basis[1]),
                    reduced: [u, v],
                    reduced_dual: Gram::new(u, v).duals(u, v),
                    slant2: gram.slant2(),
                }
            }
            _ => Kind::Full(Cell::from_ase(rows)?),
        };
        Ok(Self { kind })
    }

    /// A slab past the ordinary limit, or `BadBox` when its area is not
    /// finite, or is zero to within the rounding of the two vectors.
    #[cold]
    #[inline(never)]
    fn slanted_slab(basis: [[f64; 3]; 2], gram: &Gram) -> Result<Self, Error> {
        if !gram.det.is_finite() || slant::of(plane(basis), 2).is_none() {
            return Err(Error::BadBox);
        }
        Ok(Self {
            kind: Kind::SlantedSlab { basis },
        })
    }

    /// Number of periodic axes (`0`, `1`, `2`, or `3`).
    pub fn periodic_count(&self) -> usize {
        match self.kind {
            Kind::Open => 0,
            Kind::Wire { .. } => 1,
            Kind::Slab { .. } | Kind::SlantedSlab { .. } => 2,
            Kind::Full(_) => 3,
        }
    }

    /// The underlying [`Cell`], or `None` when fewer than three axes are
    /// periodic.
    pub fn full(&self) -> Option<&Cell> {
        match &self.kind {
            Kind::Full(cell) => Some(cell),
            _ => None,
        }
    }

    /// Displacement from `p` to `q` to the nearest image over the
    /// periodic lattice; open axes take no image.
    ///
    /// Returned in the same length units as `rows`, `p`, and `q`. On a
    /// half-box tie along a periodic axis, keeps the engine wrap
    /// `s - floor(s + 1/2)`.
    ///
    /// The candidate the search kept is returned when the rounding of the
    /// cell and of the positions leaves the nearest image undecided, as in
    /// [`Cell::displacement_euclidean`]. That takes a slant (the longest
    /// periodic vector over the smallest width) above 1024, or one whose
    /// product with the number of images crossed is above 1024.
    #[inline]
    pub fn displacement_euclidean(&self, p: [f64; 3], q: [f64; 3]) -> [f64; 3] {
        match &self.kind {
            Kind::Full(cell) => cell.displacement_euclidean(p, q),
            Kind::Open => [q[0] - p[0], q[1] - p[1], q[2] - p[2]],
            Kind::Wire { a, dual } => {
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let s = dot(d, *dual);
                if !is_near(s * s) {
                    return slant::nearest(&[*a, [0.0; 3], [0.0; 3]], 1, p, q).x;
                }
                // SAFETY: `s` is near.
                axpy(d, -unsafe { near_image(s) }, *a)
            }
            Kind::Slab {
                basis,
                dual,
                reduced,
                reduced_dual,
                slant2,
            } => {
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let (sa, sb) = (dot(d, dual[0]), dot(d, dual[1]));
                if !is_near((sa * sa + sb * sb) * slant2) {
                    return slant::nearest(&plane(*basis), 2, p, q).x;
                }
                // SAFETY: both are near, as the slant is at least one.
                let (na, nb) = unsafe { (near_image(sa), near_image(sb)) };
                let start = axpy(axpy(d, -na, basis[0]), -nb, basis[1]);
                slab_closest(start, reduced, reduced_dual)
            }
            Kind::SlantedSlab { basis } => slant::nearest(&plane(*basis), 2, p, q).x,
        }
    }

    /// [`Self::displacement_euclidean`], with an error when the nearest
    /// image is undecided.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UndecidedImage`] when the rounding of the cell
    /// and of the positions leaves more than one candidate, or when `p`
    /// and `q` are finite and their difference is not. A NaN or infinite
    /// input is not an error and gives NaN.
    #[inline]
    pub fn try_displacement_euclidean(&self, p: [f64; 3], q: [f64; 3]) -> Result<[f64; 3], Error> {
        let (x, undecided) = self.euclidean_marked(p, q);
        if undecided || slant::refused(p, q, x[0] + x[1] + x[2]) {
            return Err(Error::UndecidedImage);
        }
        Ok(x)
    }

    /// [`Self::displacement_euclidean`], and whether the nearest image is
    /// undecided.
    #[inline]
    pub(crate) fn euclidean_marked(&self, p: [f64; 3], q: [f64; 3]) -> ([f64; 3], bool) {
        let marked = |h: &[[f64; 3]; 3], rank: usize| {
            let image = slant::nearest(h, rank, p, q);
            (image.x, slant::undecided(p, q, &image))
        };
        match &self.kind {
            Kind::Full(cell) => cell.euclidean_marked(p, q),
            Kind::Open => ([q[0] - p[0], q[1] - p[1], q[2] - p[2]], false),
            Kind::Wire { a, dual } => {
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let s = dot(d, *dual);
                if !is_near(s * s) {
                    return marked(&[*a, [0.0; 3], [0.0; 3]], 1);
                }
                (self.displacement_euclidean(p, q), false)
            }
            Kind::Slab {
                basis,
                dual,
                slant2,
                ..
            } => {
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let (sa, sb) = (dot(d, dual[0]), dot(d, dual[1]));
                if !is_near((sa * sa + sb * sb) * slant2) {
                    return marked(&plane(*basis), 2);
                }
                (self.displacement_euclidean(p, q), false)
            }
            Kind::SlantedSlab { basis } => marked(&plane(*basis), 2),
        }
    }

    /// Squared length of [`Self::displacement_euclidean`], in the cell's
    /// squared length units.
    #[inline]
    pub fn dist2_euclidean(&self, p: [f64; 3], q: [f64; 3]) -> f64 {
        kernel::n2(self.displacement_euclidean(p, q))
    }
}

/// Two periodic vectors in the form [`slant`] takes.
fn plane(basis: [[f64; 3]; 2]) -> [[f64; 3]; 3] {
    [basis[0], basis[1], [0.0; 3]]
}

/// Whether fractional coordinates keep their digits on the ordinary path:
/// `s2` is their squared length times the squared slant. False for a NaN.
#[inline(always)]
fn is_near(s2: f64) -> bool {
    const LIMIT: f64 = 0.5 * slant::FAR;
    s2 < LIMIT * LIMIT
}

/// The engine's image of a fractional difference, `floor(s + 1/2)`.
///
/// # Safety
///
/// `|s|` is below `2^51`, as every one that [`is_near`] is.
#[inline(always)]
unsafe fn near_image(s: f64) -> f64 {
    // SAFETY: the sum is below 2^52.
    unsafe { kernel::floor_in_range(s + 0.5) }
}

/// Closest image of `start` over the plane lattice of `reduced`: round
/// the reduced coordinates, then try the nine neighbouring candidates.
/// For a Lagrange-reduced basis the nearest lattice vector to any point
/// lies among them.
#[inline(never)]
fn slab_closest(start: [f64; 3], reduced: &[[f64; 3]; 2], dual: &[[f64; 3]; 2]) -> [f64; 3] {
    let s2 = kernel::n2(start);
    let ru = kernel::round_away(dot(start, dual[0]));
    let rv = kernel::round_away(dot(start, dual[1]));
    let mut best = start;
    let mut b2 = s2;
    for i in -1..=1 {
        for j in -1..=1 {
            let cand = axpy(
                axpy(start, -(ru + f64::from(i)), reduced[0]),
                -(rv + f64::from(j)),
                reduced[1],
            );
            let c2 = kernel::n2(cand);
            if c2 < b2 {
                best = cand;
                b2 = c2;
            }
        }
    }
    if shorter(b2, s2) {
        best
    } else {
        start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute force over a window of images of the periodic vectors.
    fn brute(rows: [[f64; 3]; 3], periodic: [bool; 3], p: [f64; 3], q: [f64; 3]) -> f64 {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let span = |k: usize| if periodic[k] { -60..=60 } else { 0..=0 };
        let mut best = f64::INFINITY;
        for i in span(0) {
            for j in span(1) {
                for k in span(2) {
                    let mut v = d;
                    for (n, row) in [(i, rows[0]), (j, rows[1]), (k, rows[2])] {
                        v = axpy(v, f64::from(n), row);
                    }
                    best = best.min(kernel::n2(v));
                }
            }
        }
        best
    }

    /// Deterministic points spread over a few cells.
    fn points(n: usize, scale: f64) -> Vec<[f64; 3]> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                [
                    scale * (2.0 * next() - 1.0),
                    scale * (2.0 * next() - 1.0),
                    scale * (2.0 * next() - 1.0),
                ]
            })
            .collect()
    }

    fn check(rows: [[f64; 3]; 3], periodic: [bool; 3]) {
        let cell = PartialCell::from_ase(rows, periodic).unwrap();
        let pts = points(400, 12.0);
        for w in pts.chunks(2) {
            let (p, q) = (w[0], w[1]);
            let d = cell.displacement_euclidean(p, q);
            let d2 = kernel::n2(d);
            let want = brute(rows, periodic, p, q);
            assert!(
                (d2 - want).abs() <= 1e-9 * (1.0 + want),
                "rows {rows:?} pbc {periodic:?}: {d2} vs {want}"
            );
            // Open axes keep the component normal to the periodic span.
            for k in 0..3 {
                if !periodic[k] && periodic.iter().filter(|&&x| x).count() == 2 {
                    let normal = {
                        let (u, v) = match k {
                            0 => (rows[1], rows[2]),
                            1 => (rows[0], rows[2]),
                            _ => (rows[0], rows[1]),
                        };
                        [
                            u[1] * v[2] - u[2] * v[1],
                            u[2] * v[0] - u[0] * v[2],
                            u[0] * v[1] - u[1] * v[0],
                        ]
                    };
                    let raw = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                    let nn = dot(normal, normal).sqrt();
                    assert!((dot(d, normal) - dot(raw, normal)).abs() <= 1e-9 * nn * 100.0);
                }
            }
        }
    }

    #[test]
    fn orthorhombic_slab_matches_brute_force() {
        check(
            [[7.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 0.0]],
            [true, true, false],
        );
        check(
            [[7.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 9.0]],
            [true, false, true],
        );
    }

    #[test]
    fn skewed_slabs_match_brute_force() {
        // Hexagonal, a strongly sheared pair, and a plane tilted off xy.
        check(
            [
                [8.0, 0.0, 0.0],
                [-4.0, 6.928_203_230_275_51, 0.0],
                [0.0, 0.0, 30.0],
            ],
            [true, true, false],
        );
        check(
            [[6.0, 0.0, 0.0], [17.5, 2.0, 0.0], [0.0, 0.0, 0.0]],
            [true, true, false],
        );
        check(
            [[5.0, 1.0, 2.0], [-1.0, 6.0, 1.5], [0.0, 0.0, 0.0]],
            [true, true, false],
        );
    }

    #[test]
    fn wires_match_brute_force() {
        check(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 6.5]],
            [false, false, true],
        );
        check(
            [[3.0, 4.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [true, false, false],
        );
    }

    #[test]
    fn half_box_ties_keep_the_engine_vector() {
        let slab = PartialCell::from_ase(
            [[10.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 0.0]],
            [true, true, false],
        )
        .unwrap();
        // +L/2 wraps to -L/2 and -L/2 stays, as in the orthorhombic wrap.
        let d = slab.displacement_euclidean([0.0; 3], [5.0, 4.0, 2.0]);
        assert_eq!(d, [-5.0, -4.0, 2.0]);
        let d = slab.displacement_euclidean([0.0; 3], [-5.0, -4.0, 2.0]);
        assert_eq!(d, [-5.0, -4.0, 2.0]);
        let wire =
            PartialCell::from_ase([[0.0; 3], [0.0; 3], [0.0, 0.0, 6.0]], [false, false, true])
                .unwrap();
        assert_eq!(
            wire.displacement_euclidean([0.0; 3], [1.0, 2.0, 3.0]),
            [1.0, 2.0, -3.0]
        );
        let ortho = Cell::ortho(10.0, 8.0, 6.0).unwrap();
        assert_eq!(
            ortho.displacement_euclidean([0.0; 3], [5.0, 4.0, 3.0]),
            [-5.0, -4.0, -3.0]
        );
    }

    #[test]
    fn all_periodic_is_the_cell_bit_for_bit() {
        for rows in [
            [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
            [[8.0, 0.0, 0.0], [3.0, 7.0, 0.0], [1.0, -2.0, 9.0]],
            [[6.0, 1.0, 0.5], [17.5, 2.0, 0.3], [0.2, 0.1, 5.0]],
        ] {
            let cell = Cell::from_ase(rows).unwrap();
            let all = PartialCell::from_ase(rows, [true; 3]).unwrap();
            assert_eq!(all.periodic_count(), 3);
            assert_eq!(all.full(), Some(&cell));
            for w in points(600, 40.0).chunks(2) {
                let a = all.displacement_euclidean(w[0], w[1]);
                let b = cell.displacement_euclidean(w[0], w[1]);
                assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
            }
        }
    }

    #[test]
    fn open_is_the_cartesian_difference() {
        let open = PartialCell::from_ase([[0.0; 3]; 3], [false; 3]).unwrap();
        assert_eq!(open.periodic_count(), 0);
        assert!(open.full().is_none());
        assert_eq!(
            open.displacement_euclidean([1.0, 2.0, 3.0], [-4.0, 9.0, 0.5]),
            [-5.0, 7.0, -2.5]
        );
        assert_eq!(open.dist2_euclidean([0.0; 3], [3.0, 4.0, 0.0]), 25.0);
    }

    #[test]
    fn bad_periodic_vectors_are_refused() {
        let zero = [[0.0; 3], [0.0, 8.0, 0.0], [0.0; 3]];
        assert_eq!(
            PartialCell::from_ase(zero, [true, true, false]),
            Err(Error::BadBox)
        );
        let parallel = [[4.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0; 3]];
        assert_eq!(
            PartialCell::from_ase(parallel, [true, true, false]),
            Err(Error::BadBox)
        );
        let nan = [[f64::NAN, 0.0, 0.0], [0.0; 3], [0.0; 3]];
        assert_eq!(
            PartialCell::from_ase(nan, [true, false, false]),
            Err(Error::BadBox)
        );
        assert_eq!(
            PartialCell::from_ase(zero, [true, false, false]),
            Err(Error::BadBox)
        );
    }
}
