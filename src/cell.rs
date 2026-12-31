//! Periodic cell: three lattice vectors and a minimum-image convention.
//!
//! Orthorhombic boxes are the diagonal case ([`Cell::ortho`]). Triclinic
//! (and any parallelepiped) use the same fractional wrap. Lattice
//! vectors are stored as the columns of H, so `r = H s`. The C ABI,
//! ASE, vesin, and CON pass rows `(a, b, c)`; constructors accept either.
//!
//! [`Cell::dist2`] is the per-pair minimum image. After a fold into the
//! primary cell, pair distances in a linked-cell walk are
//! [`Cell::dist2_shifted`] plus [`Cell::lattice_shift`], not a per-pair
//! wrap. [`Cell::is_ortho`] is the cheap path: three independent wraps
//! and a scaled-diagonal shift, skipping the two 3x3 matvecs.

use crate::eft;
use crate::kernel;
use crate::selling;
use crate::slant;
use crate::Error;

pub(crate) use crate::kernel::mul;

/// Periodic parallelepiped: columns of H, origin, and an ortho flag.
///
/// A lattice vector and its negative span one lattice. An orthorhombic
/// cell (diagonal within the [`Cell::is_ortho`] tolerance) stores each
/// vector with a positive diagonal entry, so `Cell::ortho(-15.0, 10.0,
/// 10.0)` is `Cell::ortho(15.0, 10.0, 10.0)`: [`Cell::a`], [`Cell::h`],
/// [`Cell::hinv`], [`Cell::widths`], [`Cell::fractional`], and
/// [`Cell::lattice_shift`] all name that one basis, and an integer
/// shift counts its vectors. A sheared cell keeps the vectors it was
/// given, whatever their signs or handedness.
///
/// ```
/// # use minimage::Cell;
/// # fn main() -> Result<(), minimage::Error> {
/// let cell = Cell::ortho(10.0, 11.0, 12.0)?;
/// assert!(cell.is_ortho());
/// let sheared = Cell::from_vectors(
///     [10.0, 0.0, 0.0],
///     [5.0, 8.66, 0.0],
///     [0.0, 0.0, 10.0],
///     [0.0, 0.0, 0.0],
/// )?;
/// assert!(!sheared.is_ortho());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// Columns of H: `h[0]` is lattice vector a.
    h: [[f64; 3]; 3],
    /// Inverse of H. Fractional coordinates are `s = Hinv (r - origin)`.
    hinv: [[f64; 3]; 3],
    origin: [f64; 3],
    /// Perpendicular widths |a · n_a| etc.
    widths: [f64; 3],
    /// Axis-aligned diagonal box: MIC is three independent wraps.
    ortho: bool,
    /// `a` along x and `b` in the xy plane (LAMMPS / HOOMD / GROMACS).
    restricted: bool,
    /// Limits of the ordinary nearest-image path.
    reach: Reach,
    /// Reciprocal diagonal for the lamda wrap. Read only when
    /// [`Self::is_restricted`] is set; the rest of the wrap is in `h`.
    tri_inv: [f64; 3],
}

impl Cell {
    /// Diagonal box with origin at `[0.0, 0.0, 0.0]`.
    ///
    /// Edge lengths `(lx, ly, lz)` use any consistent length unit. Sets
    /// [`Self::is_ortho`] so [`Self::dist2`] and [`Self::lattice_shift`]
    /// skip the two 3x3 matvecs. A negative edge is stored as its
    /// magnitude, since both name the same lattice.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if `lx * ly * lz` is non-finite or
    /// `|lx * ly * lz| < 1e-18`, which covers a zero, infinite, or NaN
    /// edge.
    ///
    /// ```
    /// use minimage::{Cell, Error};
    ///
    /// # fn main() -> Result<(), Error> {
    /// let cell = Cell::ortho(10.0, 11.0, 12.0)?;
    /// assert!(cell.is_ortho());
    /// assert_eq!(Cell::ortho(0.0, 10.0, 10.0), Err(Error::BadBox));
    /// assert_eq!(Cell::ortho(-10.0, 11.0, -12.0)?, cell);
    /// # Ok(())
    /// # }
    /// ```
    pub fn ortho(lx: f64, ly: f64, lz: f64) -> Result<Self, Error> {
        Self::from_rows(
            [lx, 0.0, 0.0],
            [0.0, ly, 0.0],
            [0.0, 0.0, lz],
            [0.0, 0.0, 0.0],
        )
    }

    /// Diagonal box with an explicit dump-cell origin in the same length
    /// units as `(lx, ly, lz)`. A negative edge is stored as its
    /// magnitude.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if `lx * ly * lz` is non-finite or
    /// `|lx * ly * lz| < 1e-18`.
    pub fn ortho_origin(lx: f64, ly: f64, lz: f64, origin: [f64; 3]) -> Result<Self, Error> {
        Self::from_rows([lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz], origin)
    }

    /// Parallelepiped from lattice vectors `a`, `b`, `c` and an origin,
    /// all in consistent length units.
    ///
    /// Vectors are the columns of `H`, so `r = H s + origin`. A
    /// non-diagonal `H` clears [`Self::is_ortho`]. When `H` is diagonal
    /// within that tolerance, a vector whose diagonal entry is negative
    /// is stored negated, which is the same lattice; read the stored
    /// vectors back with [`Self::a`], [`Self::b`], and [`Self::c`]
    /// before counting integer shifts along them.
    ///
    /// Inlined so the caller writes the cell once. An outlined return
    /// stores it and then copies it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if `det(H)` is non-finite,
    /// `|det(H)| < 1e-18`, or any perpendicular face width is not
    /// strictly positive.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let hex = Cell::from_vectors(
    ///     [10.0, 0.0, 0.0],
    ///     [5.0, 8.660254037844386, 0.0],
    ///     [0.0, 0.0, 10.0],
    ///     [0.0, 0.0, 0.0],
    /// )?;
    /// assert!(hex.is_restricted());
    /// assert!(!hex.is_ortho());
    /// # Ok(())
    /// # }
    /// ```
    #[inline(always)]
    pub fn from_vectors(
        a: [f64; 3],
        b: [f64; 3],
        c: [f64; 3],
        origin: [f64; 3],
    ) -> Result<Self, Error> {
        // Read each element on its own. A 16-byte load of two neighbours
        // straddles a row the caller has just stored as 8 + 16 or 16 + 8
        // bytes, cannot forward from the store buffer, and stalls the
        // construction. For the origin, which is only copied, the middle
        // element is enough: it keeps the outer two apart.
        let [ox, oy, oz] = origin;
        Self::from_rows(opaque3(a), opaque3(b), opaque3(c), [ox, opaque(oy), oz])
    }

    /// [`Self::from_vectors`] for rows the caller assembled from scalars:
    /// no barrier, so literal zeros fold the dispatch away.
    #[inline(always)]
    fn from_rows(a: [f64; 3], b: [f64; 3], c: [f64; 3], origin: [f64; 3]) -> Result<Self, Error> {
        let [ax, ay, az] = a;
        let [bx, by, bz] = b;
        let [cx, cy, cz] = c;
        if ay == 0.0 && az == 0.0 && bz == 0.0 {
            if bx == 0.0 && cx == 0.0 && cy == 0.0 {
                return Self::diagonal(ax, by, cz, origin);
            }
            if ax.abs() >= 1e-18 && by.abs() >= 1e-18 && cz.abs() >= 1e-18 {
                return Self::lamda(a, b, c, origin);
            }
        }
        // b × c, c × a, a × b. The determinant is a · (b × c).
        let normal = [
            [by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx],
            [cy * az - cz * ay, cz * ax - cx * az, cx * ay - cy * ax],
            [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx],
        ];
        let det = ax * normal[0][0] + ay * normal[0][1] + az * normal[0][2];
        Self::general::<false>([a, b, c], normal, det, origin)
    }

    /// [`Self::from_rows`] for edges so slanted that the products in the
    /// face normals and the determinant cancel.
    #[cold]
    #[inline(never)]
    fn cancelling(a: [f64; 3], b: [f64; 3], c: [f64; 3], origin: [f64; 3]) -> Result<Self, Error> {
        let normal = [eft::cross(b, c), eft::cross(c, a), eft::cross(a, b)];
        let det = eft::triple(a, b, c);
        Self::general::<true>([a, b, c], normal, det, origin)
    }

    /// The cell from its edges, the face normals `b × c`, `c × a`, and
    /// `a × b`, and the determinant. Unless `WIDE` says that the last two
    /// were rounded only once, a slanted or singular result is computed
    /// again that way.
    #[inline(always)]
    fn general<const WIDE: bool>(
        [a, b, c]: [[f64; 3]; 3],
        [[bcx, bcy, bcz], [cax, cay, caz], [abx, aby, abz]]: [[f64; 3]; 3],
        det: f64,
        origin: [f64; 3],
    ) -> Result<Self, Error> {
        let [ax, ay, az] = a;
        let [bx, by, bz] = b;
        let [cx, cy, cz] = c;
        let [ox, oy, oz] = origin;
        let singular = || {
            if WIDE {
                Err(Error::BadBox)
            } else {
                Self::cancelling(a, b, c, origin)
            }
        };
        if !det.is_finite() || det.abs() < 1e-18 {
            return singular();
        }
        let invdet = 1.0 / det;
        let ad = det.abs();
        let wa = ad / (bcx * bcx + bcy * bcy + bcz * bcz).sqrt();
        let wb = ad / (cax * cax + cay * cay + caz * caz).sqrt();
        let wc = ad / (abx * abx + aby * aby + abz * abz).sqrt();
        if !(wa > 0.0 && wb > 0.0 && wc > 0.0) {
            return singular();
        }
        // Each face width is at most that edge length, so this scale is
        // at most the length sum. The frame tests stay the stricter ones
        // and do not take another three square roots.
        // A NaN or infinite entry failed the determinant or a width above,
        // so a maximum of magnitudes is the same test as one compare each,
        // and it is ready before the square roots are.
        let lower = larger(larger(ay.abs(), az.abs()), bz.abs());
        let off = larger(larger(lower, bx.abs()), larger(cx.abs(), cy.abs()));
        let scale = wa + wb + wc;
        let ortho = off <= 1e-12 * scale;
        if ortho && (ax < 0.0 || by < 0.0 || cz < 0.0) {
            return Self::positive_diagonal(a, b, c, origin);
        }
        let restricted =
            lower <= 1e-10 * scale && ax.abs() >= 1e-18 && by.abs() >= 1e-18 && cz.abs() >= 1e-18;
        let mut reach = Reach::new([ax, by, cz], off, [wa, wb, wc], ad);
        if !WIDE && reach.slanted() {
            return Self::cancelling(a, b, c, origin);
        }
        reach.lamda = false;
        let tri_inv = if restricted {
            reach.without(lower, 0.5 * smaller(smaller(wa, wb), wc));
            recip3(ax, by, cz)
        } else {
            [0.0; 3]
        };
        Ok(Self {
            h: [[ax, ay, az], [bx, by, bz], [cx, cy, cz]],
            hinv: [
                [bcx * invdet, cax * invdet, abx * invdet],
                [bcy * invdet, cay * invdet, aby * invdet],
                [bcz * invdet, caz * invdet, abz * invdet],
            ],
            origin: [ox, oy, oz],
            widths: [wa, wb, wc],
            ortho,
            restricted,
            reach,
            tri_inv,
        })
    }

    /// Exactly diagonal H: three reciprocals, no cross products and no
    /// square roots. The widths are the edge lengths themselves, and a
    /// negative edge is stored as its magnitude.
    #[inline(always)]
    fn diagonal(lx: f64, ly: f64, lz: f64, origin: [f64; 3]) -> Result<Self, Error> {
        let det = lx * ly * lz;
        if !det.is_finite() || det.abs() < 1e-18 {
            return Err(Error::BadBox);
        }
        // The edge -L spans the lattice the edge +L spans, and the
        // orthorhombic wrap, fold, and shift count in widths. Storing
        // the positive edge keeps H, its inverse, and the widths on one
        // basis.
        let lx = lx.abs();
        let ly = ly.abs();
        let lz = lz.abs();
        let inv_lx = 1.0 / lx;
        let inv_ly = 1.0 / ly;
        let inv_lz = 1.0 / lz;
        Ok(Self {
            h: [[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz]],
            hinv: [[inv_lx, 0.0, 0.0], [0.0, inv_ly, 0.0], [0.0, 0.0, inv_lz]],
            origin,
            widths: [lx, ly, lz],
            ortho: true,
            restricted: true,
            reach: Reach::ORTHO,
            tri_inv: [inv_lx, inv_ly, inv_lz],
        })
    }

    /// Restricted triclinic H, exactly: `a` along x, `b` in the xy
    /// plane. The inverse is the three lamda reciprocals and their
    /// products, the c-face width is `|c_z|`, and the other two widths
    /// share one paired square root and division.
    #[inline(always)]
    fn lamda(a: [f64; 3], b: [f64; 3], c: [f64; 3], origin: [f64; 3]) -> Result<Self, Error> {
        let lx = a[0];
        let [xy, ly, _] = b;
        let [xz, yz, lz] = c;
        let det = lx * (ly * lz);
        if !det.is_finite() || det.abs() < 1e-18 {
            return Err(Error::BadBox);
        }
        let ad = det.abs();
        // b × c is (ly lz, -xy lz, xy yz - ly xz); c × a is (0, lz lx, -yz lx).
        let bcx = ly * lz;
        let bcy = -(xy * lz);
        let bcz = xy * yz - ly * xz;
        let cay = lz * lx;
        let caz = -(yz * lx);
        let wa = ad / (bcx * bcx + bcy * bcy + bcz * bcz).sqrt();
        let wb = ad / (cay * cay + caz * caz).sqrt();
        let wc = lz.abs();
        if !(wa > 0.0 && wb > 0.0 && wc > 0.0) {
            return Err(Error::BadBox);
        }
        let inv_lx = 1.0 / lx;
        let inv_ly = 1.0 / ly;
        let inv_lz = 1.0 / lz;
        let inv_xy = inv_lx * inv_ly;
        let inv_yz = inv_ly * inv_lz;
        let tol = 1e-12 * (wa + wb + wc);
        let off = larger(larger(xy.abs(), xz.abs()), yz.abs());
        let ortho = off <= tol;
        if ortho && (lx < 0.0 || ly < 0.0 || lz < 0.0) {
            return Self::positive_diagonal(a, b, c, origin);
        }
        Ok(Self {
            h: [[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]],
            hinv: [
                [inv_lx, 0.0, 0.0],
                [-(xy * inv_xy), inv_ly, 0.0],
                [bcz * (inv_xy * inv_lz), -(yz * inv_yz), inv_lz],
            ],
            origin,
            widths: [wa, wb, wc],
            ortho,
            restricted: true,
            reach: Reach::new([lx, ly, lz], off, [wa, wb, wc], ad),
            tri_inv: [inv_lx, inv_ly, inv_lz],
        })
    }

    /// A cell that is diagonal within tolerance and has a negative
    /// diagonal entry, rebuilt on the vectors whose diagonal entries are
    /// positive. Negating a lattice vector keeps the lattice. The
    /// orthorhombic wrap, fold, and shift count in widths, so they
    /// agree with H only on this basis.
    #[cold]
    #[inline(never)]
    fn positive_diagonal(
        a: [f64; 3],
        b: [f64; 3],
        c: [f64; 3],
        origin: [f64; 3],
    ) -> Result<Self, Error> {
        let facing = |v: [f64; 3], axis: usize| {
            if v[axis] < 0.0 {
                [-v[0], -v[1], -v[2]]
            } else {
                v
            }
        };
        Self::from_rows(facing(a, 0), facing(b, 1), facing(c, 2), origin)
    }

    /// ASE-style 3x3 cell: rows are lattice vectors `a`, `b`, `c`.
    ///
    /// Origin defaults to `[0.0, 0.0, 0.0]`. Matches `atoms.cell` in ASE.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] under the same conditions as
    /// [`Self::from_vectors`].
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let cell = Cell::from_ase([[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]])?;
    /// assert!(cell.is_ortho());
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_ase(rows: [[f64; 3]; 3]) -> Result<Self, Error> {
        Self::from_vectors(rows[0], rows[1], rows[2], [0.0, 0.0, 0.0])
    }

    /// CON lattice: rows are lattice vectors `a`, `b`, `c`, origin zero.
    ///
    /// Same storage as `readcon-core` `lattice_vectors` and an eOn CON
    /// header that already holds the 3x3 basis.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] under the same conditions as
    /// [`Self::from_vectors`].
    pub fn from_con(rows: [[f64; 3]; 3]) -> Result<Self, Error> {
        Self::from_ase(rows)
    }

    /// CON / crystallographic lengths and angles (degrees).
    ///
    /// `boxl` holds `[|a|, |b|, |c|]` in consistent length units, and
    /// `angles_deg` holds `[alpha, beta, gamma]` in degrees (`alpha`
    /// between `b` and `c`, `beta` between `a` and `c`, `gamma` between
    /// `a` and `b`). Origin defaults to `[0.0, 0.0, 0.0]`. The basis is
    /// the standard reduced triclinic frame used by ASE and eOn.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if any length is not strictly positive,
    /// `gamma` is less than `1e-10` degrees from a multiple of 180
    /// degrees, `c_z^2 <= 0`, or the resulting `H` is singular.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let hex = Cell::from_con_box([10.0, 10.0, 10.0], [90.0, 90.0, 60.0])?;
    /// assert!(hex.is_restricted());
    /// assert!((hex.b()[0] - 5.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_con_box(boxl: [f64; 3], angles_deg: [f64; 3]) -> Result<Self, Error> {
        let [lx, ly, lz] = boxl;
        if !(lx > 0.0 && ly > 0.0 && lz > 0.0) {
            return Err(Error::BadBox);
        }
        let alpha = angles_deg[0].to_radians();
        let beta = angles_deg[1].to_radians();
        let gamma = angles_deg[2].to_radians();
        let cos_a = con_box_cos_rad(alpha);
        let cos_b = con_box_cos_rad(beta);
        let (sin_g, cos_g) = con_box_sincos_rad(gamma);
        if con_box_gamma_is_degenerate(angles_deg[2]) {
            return Err(Error::BadBox);
        }
        let a = [lx, 0.0, 0.0];
        let b = [ly * cos_g, ly * sin_g, 0.0];
        let cx = lz * cos_b;
        let cy = lz * (cos_a - cos_b * cos_g) / sin_g;
        let cz2 = lz * lz - cx * cx - cy * cy;
        if cz2 <= 0.0 {
            return Err(Error::BadBox);
        }
        Self::from_rows(a, b, [cx, cy, cz2.sqrt()], [0.0, 0.0, 0.0])
    }

    /// [`Self::from_con_box`] with an exact right angle.
    ///
    /// An angle that compares equal to 90 degrees contributes `+0.0`
    /// for its cosine and `+1.0` for its sine, so an orthogonal box is
    /// the diagonal of its lengths. Any other angle uses `cos` and
    /// `sin` of the degree value, as [`Self::from_con_box`] does.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] under the same conditions as
    /// [`Self::from_con_box`]. A zero length is refused with right
    /// angles too.
    pub fn from_con_box_exact(boxl: [f64; 3], angles_deg: [f64; 3]) -> Result<Self, Error> {
        let [lx, ly, lz] = boxl;
        if angles_deg == [90.0, 90.0, 90.0] {
            if lx < 0.0 || ly < 0.0 || lz < 0.0 {
                return Err(Error::BadBox);
            }
            return Self::from_rows(
                [lx, 0.0, 0.0],
                [0.0, ly, 0.0],
                [0.0, 0.0, lz],
                [0.0, 0.0, 0.0],
            );
        }
        if !(lx > 0.0 && ly > 0.0 && lz > 0.0) {
            return Err(Error::BadBox);
        }
        let trig = |deg: f64| -> (f64, f64) {
            if deg == 90.0 {
                (0.0, 1.0)
            } else {
                let (s, c) = con_box_sincos_rad(deg.to_radians());
                (c, s)
            }
        };
        let (cos_a, _) = trig(angles_deg[0]);
        let (cos_b, _) = trig(angles_deg[1]);
        let (cos_g, sin_g) = trig(angles_deg[2]);
        if con_box_gamma_is_degenerate(angles_deg[2]) {
            return Err(Error::BadBox);
        }
        let a = [lx, 0.0, 0.0];
        let b = [ly * cos_g, ly * sin_g, 0.0];
        let cx = lz * cos_b;
        let cy = lz * (cos_a - cos_b * cos_g) / sin_g;
        let cz2 = lz * lz - cx * cx - cy * cy;
        if cz2 <= 0.0 {
            return Err(Error::BadBox);
        }
        Self::from_rows(a, b, [cx, cy, cz2.sqrt()], [0.0, 0.0, 0.0])
    }

    /// vesin box: rows are lattice vectors `a`, `b`, `c`, origin zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] under the same conditions as
    /// [`Self::from_vectors`].
    pub fn from_vesin(rows: [[f64; 3]; 3]) -> Result<Self, Error> {
        Self::from_ase(rows)
    }

    /// LAMMPS restricted-triclinic box from dump-bound coordinates
    /// `xlo xhi ylo yhi zlo zhi` and tilt factors `xy, xz, yz`.
    ///
    /// Expects tilt-padded dump bounds (`xlo_bound, xhi_bound, ...`),
    /// recovering the same `H` and origin as [`Self::from_lammps_bounds`]
    /// with spans `xhi - xlo`, `yhi - ylo`, `zhi - zlo`. All arguments
    /// share the same length unit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if the recovered cell is singular or
    /// non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn from_lammps(
        xlo: f64,
        xhi: f64,
        ylo: f64,
        yhi: f64,
        zlo: f64,
        zhi: f64,
        xy: f64,
        xz: f64,
        yz: f64,
    ) -> Result<Self, Error> {
        Self::from_lammps_bounds(xhi - xlo, yhi - ylo, zhi - zlo, xy, xz, yz, xlo, ylo, zlo)
    }

    /// LAMMPS dump bound spans plus tilts and bound lo, all in consistent
    /// length units.
    ///
    /// `xspan, yspan, zspan` are `xhi_bound - xlo_bound` etc.
    /// `xy, xz, yz` are the tilt factors. `xlo_b, ylo_b, zlo_b` are
    /// the bound lo. Inverse of
    /// `xlo_bound = xlo + min(0, xy, xz, xy+xz)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if the recovered cell is singular or
    /// non-finite.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let sheared = Cell::from_lammps_bounds(
    ///     15.0, 8.660254037844386, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    /// )?;
    /// assert!((sheared.dist2([0.2, 0.1, 1.0], [9.7, 0.1, 1.0]) - 0.25).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn from_lammps_bounds(
        xspan: f64,
        yspan: f64,
        zspan: f64,
        xy: f64,
        xz: f64,
        yz: f64,
        xlo_b: f64,
        ylo_b: f64,
        zlo_b: f64,
    ) -> Result<Self, Error> {
        let (h, origin) = dump_bounds_to_h(xspan, yspan, zspan, xy, xz, yz, xlo_b, ylo_b, zlo_b);
        Self::from_rows(h[0], h[1], h[2], origin)
    }

    /// True when `H` is diagonal within `1e-12 * max(wa + wb + wc, 1)`.
    ///
    /// Distances and lattice shifts then skip the two 3x3 matvecs and
    /// use three independent wraps.
    pub fn is_ortho(&self) -> bool {
        self.ortho
    }

    /// Lattice vector `a` (first column of `H`), in cell length units.
    ///
    /// The stored vector: on an orthorhombic cell its diagonal entry is
    /// positive, whatever sign the constructor was given.
    pub fn a(&self) -> [f64; 3] {
        self.h[0]
    }

    /// Lattice vector `b` (second column of `H`), in cell length units.
    pub fn b(&self) -> [f64; 3] {
        self.h[1]
    }

    /// Lattice vector `c` (third column of `H`), in cell length units.
    pub fn c(&self) -> [f64; 3] {
        self.h[2]
    }

    /// Dump-cell origin in cell length units (defaults to `[0.0; 3]`).
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Radius inside which a pair displacement has one nearest image.
    ///
    /// `rows` are lattice vectors a, b, c. A zero row is an open axis
    /// and does not enter the minimum. The value is half the shortest
    /// altitude of the periodic rows: the cell volume over the area of
    /// the other two rows for a bulk cell, the in-plane spacing for a
    /// slab, or the row length for a wire. Zero when no row is periodic.
    pub fn unique_image_radius(rows: [[f64; 3]; 3]) -> f64 {
        let periodic = [
            rows[0].iter().any(|v| *v != 0.0),
            rows[1].iter().any(|v| *v != 0.0),
            rows[2].iter().any(|v| *v != 0.0),
        ];
        if !periodic.contains(&true) {
            return 0.0;
        }
        let mut radius = f64::INFINITY;
        for row in 0..3 {
            if !periodic[row] {
                continue;
            }
            let mut v = rows[row];
            let mut basis = [[0.0; 3]; 2];
            let mut n_basis = 0usize;
            for other in 0..3 {
                if other == row || !periodic[other] {
                    continue;
                }
                let mut u = rows[other];
                for b in &basis[..n_basis] {
                    let dot = u[0] * b[0] + u[1] * b[1] + u[2] * b[2];
                    u[0] -= dot * b[0];
                    u[1] -= dot * b[1];
                    u[2] -= dot * b[2];
                }
                let norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                if norm > 0.0 {
                    basis[n_basis] = [u[0] / norm, u[1] / norm, u[2] / norm];
                    n_basis += 1;
                }
            }
            for b in &basis[..n_basis] {
                let dot = v[0] * b[0] + v[1] * b[1] + v[2] * b[2];
                v[0] -= dot * b[0];
                v[1] -= dot * b[1];
                v[2] -= dot * b[2];
            }
            let height = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            radius = radius.min(0.5 * height);
        }
        if radius.is_finite() {
            radius
        } else {
            0.0
        }
    }

    /// Perpendicular widths `|a . n_a|`, `|b . n_b|`, `|c . n_c|` of the
    /// three faces, in cell length units.
    pub fn widths(&self) -> [f64; 3] {
        self.widths
    }

    /// Columns of `H` (`[a, b, c]`), in cell length units.
    pub fn h(&self) -> [[f64; 3]; 3] {
        self.h
    }

    /// Inverse of `H`, stored by columns, in inverse cell length units.
    pub fn hinv(&self) -> [[f64; 3]; 3] {
        self.hinv
    }

    /// Dimensionless fractional coordinates in `[0, 1)`.
    ///
    /// Orthorhombic boxes divide by the three widths. The general path
    /// is `s = Hinv (r - origin)`, then wrap. `r` uses the cell's length
    /// units.
    #[inline]
    pub fn fractional(&self, r: [f64; 3]) -> [f64; 3] {
        if self.ortho {
            return [
                wrap01((r[0] - self.origin[0]) / self.widths[0]),
                wrap01((r[1] - self.origin[1]) / self.widths[1]),
                wrap01((r[2] - self.origin[2]) / self.widths[2]),
            ];
        }
        let d = [
            r[0] - self.origin[0],
            r[1] - self.origin[1],
            r[2] - self.origin[2],
        ];
        let mut s = mul(self.hinv, d);
        for e in &mut s {
            *e = wrap01(*e);
        }
        s
    }

    /// Fixed-point fractional coordinates: the fraction of `r` along each
    /// lattice vector as `round(s * 2^52) * 2^12` on 64 bits.
    ///
    /// Convert positions once; [`Self::dist2_fixed`] and the fixed-point
    /// batches then wrap with integer subtraction, for any cell shape.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
    /// let fa = cell.fixed([0.2, 0.0, 0.0]);
    /// let fb = cell.fixed([9.4, 0.0, 0.0]);
    /// assert!((cell.dist2_fixed(fa, fb) - 0.64).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn fixed(&self, r: [f64; 3]) -> [u64; 3] {
        self.fold().fixed(r)
    }

    /// [`Self::fixed`] of every position of `rs`, in a new vector.
    ///
    /// The kernel is that of [`fixed_many`](crate::fixed_many), which writes
    /// into a slice of the caller.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
    /// let rows = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
    /// let fixed = cell.fixed_rows(&rows);
    /// assert_eq!(fixed, [cell.fixed(rows[0]), cell.fixed(rows[1])]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn fixed_rows(&self, rs: &[[f64; 3]]) -> Vec<[u64; 3]> {
        let mut out = vec![[0; 3]; rs.len()];
        crate::fixed::fixed_many(&self.fold(), rs, &mut out);
        out
    }

    /// Lamda coefficients: the edges and tilts from `h`, the reciprocals
    /// stored.
    #[inline(always)]
    fn tri(&self) -> kernel::Tri {
        let h = &self.h;
        kernel::Tri {
            lx: h[0][0],
            ly: h[1][1],
            lz: h[2][2],
            xy: h[1][0],
            xz: h[2][0],
            yz: h[2][1],
            inv_lx: self.tri_inv[0],
            inv_ly: self.tri_inv[1],
            inv_lz: self.tri_inv[2],
        }
    }

    /// Cartesian to fractional for [`Self::fixed`]: the stored inverse,
    /// or for an orthorhombic cell the reciprocal widths.
    #[inline(always)]
    pub(crate) fn fold(&self) -> crate::fixed::Fold {
        let inverse = if self.ortho {
            let m = self.hinv;
            crate::fixed::Lattice::Diagonal([m[0][0].abs(), m[1][1].abs(), m[2][2].abs()])
        } else {
            crate::fixed::Lattice::Full(self.hinv)
        };
        crate::fixed::Fold {
            inverse,
            origin: self.origin,
        }
    }

    /// `H` in the units of a wrapped fixed-point difference.
    #[inline(always)]
    pub(crate) fn fixed_lattice(&self) -> crate::fixed::Lattice {
        if self.ortho {
            crate::fixed::Lattice::diagonal(self.widths)
        } else {
            crate::fixed::Lattice::full(self.h)
        }
    }

    /// Engine-wrap displacement between two [`Self::fixed`] positions.
    ///
    /// The difference modulo `2^64` is the wrap, exactly; a fraction one
    /// half apart wraps to `-1/2`. Agrees with [`Self::displacement`] to
    /// a few units in the last place.
    #[inline(always)]
    pub fn displacement_fixed(&self, a: [u64; 3], b: [u64; 3]) -> [f64; 3] {
        use crate::fixed::{wrapped, UNIT};
        let d = [
            wrapped(a[0], b[0]),
            wrapped(a[1], b[1]),
            wrapped(a[2], b[2]),
        ];
        // The batches scale H by the same power of two before the loop;
        // the products and sums come out identical.
        if self.ortho {
            let w = self.widths;
            return [w[0] * UNIT * d[0], w[1] * UNIT * d[1], w[2] * UNIT * d[2]];
        }
        let h = self.h;
        let m = |c: usize, r: usize| h[c][r] * UNIT;
        [
            m(0, 0) * d[0] + m(1, 0) * d[1] + m(2, 0) * d[2],
            m(0, 1) * d[0] + m(1, 1) * d[1] + m(2, 1) * d[2],
            m(0, 2) * d[0] + m(1, 2) * d[1] + m(2, 2) * d[2],
        ]
    }

    /// Squared engine-wrap distance between two [`Self::fixed`] positions.
    #[inline(always)]
    pub fn dist2_fixed(&self, a: [u64; 3], b: [u64; 3]) -> f64 {
        kernel::n2(self.displacement_fixed(a, b))
    }

    /// [`Self::fixed`] rounded to 32 bits per fraction: half the bytes,
    /// fractions within `2^-33` of the cell's.
    #[inline]
    pub fn fixed32(&self, r: [f64; 3]) -> [u32; 3] {
        use crate::fixed::to_fixed32;
        let f = self.fixed(r);
        [to_fixed32(f[0]), to_fixed32(f[1]), to_fixed32(f[2])]
    }

    /// `H`, or the widths of an orthorhombic cell, in units of `2^-32`.
    #[inline(always)]
    pub(crate) fn fixed32_lattice(&self) -> crate::fixed::Lattice {
        use crate::fixed::{Lattice, UNIT32};
        if self.ortho {
            Lattice::diagonal_in(self.widths, UNIT32)
        } else {
            Lattice::full_in(self.h, UNIT32)
        }
    }

    /// Engine-wrap displacement between two [`Self::fixed32`] positions:
    /// the difference modulo `2^32`, exact, then one product with `H`. A
    /// fraction one half apart wraps to `-1/2`. Within
    /// `2^-32 (|a| + |b| + |c|)` of [`Self::displacement`].
    #[inline(always)]
    pub fn displacement_fixed32(&self, a: [u32; 3], b: [u32; 3]) -> [f64; 3] {
        use crate::fixed::wrapped32;
        self.fixed32_lattice().map([
            wrapped32(a[0], b[0]),
            wrapped32(a[1], b[1]),
            wrapped32(a[2], b[2]),
        ])
    }

    /// Squared distance between two [`Self::fixed32`] positions.
    #[inline(always)]
    pub fn dist2_fixed32(&self, a: [u32; 3], b: [u32; 3]) -> f64 {
        kernel::n2(self.displacement_fixed32(a, b))
    }

    /// Cartesian from fractional: `r = H s + origin`.
    #[inline]
    pub fn cartesian(&self, s: [f64; 3]) -> [f64; 3] {
        let r = mul(self.h, s);
        [
            r[0] + self.origin[0],
            r[1] + self.origin[1],
            r[2] + self.origin[2],
        ]
    }

    /// Cartesian translation by integer lattice counts `(na, nb, nc)`.
    #[inline]
    pub fn lattice_shift(&self, na: i32, nb: i32, nc: i32) -> [f64; 3] {
        if self.ortho {
            [
                f64::from(na) * self.widths[0],
                f64::from(nb) * self.widths[1],
                f64::from(nc) * self.widths[2],
            ]
        } else {
            let a = self.h[0];
            let b = self.h[1];
            let c = self.h[2];
            let fa = f64::from(na);
            let fb = f64::from(nb);
            let fc = f64::from(nc);
            [
                fa * a[0] + fb * b[0] + fc * c[0],
                fa * a[1] + fb * b[1] + fc * c[1],
                fa * a[2] + fb * b[2] + fc * c[2],
            ]
        }
    }

    /// Squared Cartesian distance after applying a lattice shift to `q`.
    ///
    /// This is not a minimum-image wrap. The caller supplies the image
    /// via [`Self::lattice_shift`].
    #[inline]
    pub fn dist2_shifted(&self, p: [f64; 3], q: [f64; 3], shift: [f64; 3]) -> f64 {
        let dx = q[0] + shift[0] - p[0];
        let dy = q[1] + shift[1] - p[1];
        let dz = q[2] + shift[2] - p[2];
        dx * dx + dy * dy + dz * dz
    }

    /// Minimum-image displacement from `p` to `q`: `wrap(q - p)`, in
    /// cell length units.
    ///
    /// Orthorhombic boxes wrap each axis into `[-L/2, L/2)` (keeping
    /// `-L/2` and mapping `+L/2` to `-L/2`). Restricted triclinic boxes
    /// use the triangular `lamda` wrap (`sz`, then `sy`, then `sx` via
    /// half-away-from-zero rounding). The general path is
    /// `ds = wrap(Hinv (q - p))`, then `dr = H ds`. The cell origin does
    /// not enter.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
    /// let dr = cell.displacement([0.2, 0.0, 0.0], [9.4, 0.0, 0.0]);
    /// assert!((dr[0] + 0.8).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline(always)]
    pub fn displacement(&self, p: [f64; 3], q: [f64; 3]) -> [f64; 3] {
        let dp = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        self.wrap_diff(dp)
    }

    /// `Self::from_ase(rows).frame()` when the entries alone settle which
    /// wrap the cell takes, without the face widths: `None` leaves it to the
    /// constructor. One batch in a fresh cell spends most of its time on
    /// three square roots and the divisions after them, which this skips.
    #[inline(always)]
    pub(crate) fn frame_from_ase(rows: &[[f64; 3]; 3]) -> Option<crate::fused::Frame> {
        let [ax, ay, az] = opaque3(rows[0]);
        let [bx, by, bz] = opaque3(rows[1]);
        let [cx, cy, cz] = opaque3(rows[2]);
        let lower = larger(larger(ay.abs(), az.abs()), bz.abs());
        if lower == 0.0 {
            let det = ax * by * cz;
            let diagonal = bx == 0.0 && cx == 0.0 && cy == 0.0;
            // A NaN edge fails the range as an infinite one does.
            let edges = ax > 0.0 && by > 0.0 && cz > 0.0 && (1e-18..f64::INFINITY).contains(&det);
            return (diagonal && edges && !(ay + az + bz).is_nan())
                .then_some(crate::fused::Frame::Ortho([ax, by, cz]));
        }
        // The widths sum to at most the edge lengths, so to at most `size`:
        // past this neither frame test can hold. Below `LARGEST` no width
        // overflows to zero.
        const LARGEST: f64 = 1e70;
        let size = (ax.abs() + ay.abs() + az.abs())
            + (bx.abs() + by.abs() + bz.abs())
            + (cx.abs() + cy.abs() + cz.abs())
            + 1.0;
        if !(size < LARGEST && lower > 1e-9 * size) {
            return None;
        }
        let bcx = by * cz - bz * cy;
        let bcy = bz * cx - bx * cz;
        let bcz = bx * cy - by * cx;
        let cax = cy * az - cz * ay;
        let cay = cz * ax - cx * az;
        let caz = cx * ay - cy * ax;
        let abx = ay * bz - az * by;
        let aby = az * bx - ax * bz;
        let abz = ax * by - ay * bx;
        let det = ax * bcx + ay * bcy + az * bcz;
        if det.abs() < 1e-18 {
            return None;
        }
        // The constructor takes the normals and the determinant of a
        // slanted cell from error-free products.
        let off = larger(larger(lower, bx.abs()), larger(cx.abs(), cy.abs()));
        let longest = larger(larger(ax.abs(), by.abs()), larger(cz.abs(), off));
        let normal = [[bcx, bcy, bcz], [cax, cay, caz], [abx, aby, abz]];
        if !slant::is_upright(longest, normal, det.abs()) {
            return None;
        }
        let invdet = 1.0 / det;
        Some(crate::fused::Frame::General(
            [[ax, ay, az], [bx, by, bz], [cx, cy, cz]],
            [
                [bcx * invdet, cax * invdet, abx * invdet],
                [bcy * invdet, cay * invdet, aby * invdet],
                [bcz * invdet, caz * invdet, abz * invdet],
            ],
        ))
    }

    /// The wrap this cell uses, for the fused batch kernels.
    #[inline(always)]
    pub(crate) fn frame(&self) -> crate::fused::Frame {
        if self.ortho {
            crate::fused::Frame::Ortho(self.widths)
        } else if self.restricted {
            crate::fused::Frame::Tri(self.tri())
        } else {
            crate::fused::Frame::General(self.h, self.hinv)
        }
    }

    /// The wrap of [`Self::wrap_coset`], for the Euclidean batches.
    #[inline(always)]
    pub(crate) fn coset_frame(&self) -> crate::fused::Frame {
        if self.reach.lamda {
            crate::fused::Frame::Tri(self.tri())
        } else {
            crate::fused::Frame::General(self.h, self.hinv)
        }
    }

    /// [`Self::frame`] for the rgsafemath-core kernels, if they take it.
    #[cfg(all(target_arch = "x86_64", minimage_avx512, feature = "rgsafemath"))]
    #[inline(always)]
    pub(crate) fn wide_view(&self) -> Option<crate::fused::wide::View<'_>> {
        use crate::fused::wide::View;
        if crate::simd::select() != crate::simd::Path::Avx512 {
            None
        } else if self.ortho {
            Some(View::Ortho(&self.widths))
        } else if self.restricted {
            None
        } else {
            Some(View::General(&self.h, &self.hinv))
        }
    }

    /// Engine wrap of a Cartesian difference. The origin does not enter.
    #[inline(always)]
    pub(crate) fn wrap_diff(&self, dp: [f64; 3]) -> [f64; 3] {
        if self.ortho {
            return kernel::ortho_wrap(self.widths, dp);
        }
        if self.restricted {
            return self.tri().wrap(dp);
        }
        self.wrap_general(dp)
    }

    /// [`Self::wrap_diff`] as the nearest image starts from it: the lamda
    /// wrap only where the entries it leaves out of `H` do not count.
    #[inline(always)]
    fn wrap_coset(&self, dp: [f64; 3]) -> [f64; 3] {
        if self.reach.lamda {
            return self.tri().wrap(dp);
        }
        self.wrap_general(dp)
    }

    #[inline(always)]
    fn wrap_general(&self, dp: [f64; 3]) -> [f64; 3] {
        // Through a pointer the compiler cannot follow, so the lamda
        // branch's scalar reads of `h` do not merge with these paired
        // reads and cost the general wrap its packed products.
        let c = opaque_ref(self);
        kernel::general_wrap(c.h, c.hinv, dp)
    }

    /// Squared minimum-image distance in the cell's squared length units.
    ///
    /// Equals `|self.displacement(p, q)|^2`.
    #[inline(always)]
    pub fn dist2(&self, p: [f64; 3], q: [f64; 3]) -> f64 {
        let dp = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        if self.ortho {
            return kernel::ortho_dist2(self.widths, dp);
        }
        kernel::n2(self.wrap_diff(dp))
    }

    /// Euclidean MIC by checking the 27 nearest lattice images.
    ///
    /// [`Self::displacement`] wraps in fractional coordinates. That is
    /// the LAMMPS / eOn / ASE convention and is the Cartesian nearest
    /// image on a reduced (restricted-triclinic) cell. A highly skewed
    /// H can make a neighbouring image shorter in Cartesian space.
    /// This walk is the check those codes omit.
    pub fn displacement_cartesian(&self, p: [f64; 3], q: [f64; 3]) -> [f64; 3] {
        let dp = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let mut best = dp;
        let mut best2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        for na in -1_i32..=1 {
            for nb in -1_i32..=1 {
                for nc in -1_i32..=1 {
                    if na == 0 && nb == 0 && nc == 0 {
                        continue;
                    }
                    let s = self.lattice_shift(na, nb, nc);
                    let t = [dp[0] + s[0], dp[1] + s[1], dp[2] + s[2]];
                    let t2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
                    if t2 < best2 {
                        best2 = t2;
                        best = t;
                    }
                }
            }
        }
        best
    }

    /// True when a is along x and b lies in the xy plane.
    ///
    /// This is the GROMACS / LAMMPS / HOOMD restricted-triclinic frame.
    /// Those engines refuse or rotate any other orientation before wrap.
    pub fn is_restricted(&self) -> bool {
        self.restricted
    }

    /// True when the cell is restricted and the tilts sit inside the
    /// GROMACS `correct_box` / LAMMPS half-box limits
    /// `|xy| <= lx/2`, `|xz| <= lx/2`, `|yz| <= ly/2`.
    ///
    /// On that domain LAMMPS `Domain::minimum_image` and HOOMD
    /// `BoxDim::minImage` wrap without searching extra images, which is
    /// the Euclidean MIC below half the smallest face altitude
    /// (Smith, *CCP5 Newsletter* 1989). Longer displacements such as a
    /// hex-prism body diagonal can still have a shorter image
    /// ([`Self::displacement_euclidean`]).
    pub fn tilts_reduced(&self) -> bool {
        if !self.is_restricted() {
            return false;
        }
        let lx = self.h[0][0].abs();
        let ly = self.h[1][1].abs();
        let xy = self.h[1][0];
        let xz = self.h[2][0];
        let yz = self.h[2][1];
        let tol = 1e-12 * (lx + ly);
        xy.abs() <= 0.5 * lx + tol && xz.abs() <= 0.5 * lx + tol && yz.abs() <= 0.5 * ly + tol
    }

    /// Unimodular tilt reduction: GROMACS `correct_box`.
    ///
    /// Subtracts integer lattice vectors so `|xy|`, `|xz|`, `|yz|` sit
    /// inside half the corresponding edge, however many that takes. Same
    /// Cartesian lattice, new basis. Each new edge is evaluated from the
    /// caller's edges and rounded once. No-op when
    /// [`Self::tilts_reduced`] is already true. A general orientation is
    /// rotated into the restricted frame (LAMMPS
    /// `define_general_triclinic`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if rotating a general cell into the
    /// restricted frame fails (`|a| < 1e-18` or `|b_perp| < 1e-18`), the
    /// reduced cell is singular, or a reduced edge needs `2^53` or more
    /// copies of an edge, which no double counts exactly.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let skewed = Cell::from_vectors(
    ///     [1.0, 0.0, 0.0],
    ///     [0.99, 0.01, 0.0],
    ///     [0.0, 0.0, 1.0],
    ///     [0.0; 3],
    /// )?;
    /// assert!(!skewed.tilts_reduced());
    /// let red = skewed.reduce_tilts()?;
    /// assert!(red.tilts_reduced());
    /// # Ok(())
    /// # }
    /// ```
    pub fn reduce_tilts(&self) -> Result<Self, Error> {
        if self.tilts_reduced() {
            return Ok(*self);
        }
        let mut row = slant::Row::basis(&self.h);
        // One pass is enough unless a quotient is so large that its own
        // rounding is off by a shift.
        for _ in 0..TILT_PASSES {
            let shifted = slant::shift_tilts(&self.h, &mut row).ok_or(Error::BadBox)?;
            let cell = if shifted {
                Self::from_vectors(row[0].v, row[1].v, row[2].v, self.origin)?
            } else {
                *self
            };
            let (cell, _rot) = cell.restricted_frame()?;
            if cell.tilts_reduced() {
                return Ok(cell);
            }
        }
        Err(Error::BadBox)
    }

    /// Rotate a general parallelepiped onto the restricted-triclinic
    /// frame (LAMMPS general-to-restricted). Identity when already
    /// restricted.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadBox`] if `|a| < 1e-18`, `|b_perp| < 1e-18`, or
    /// the rotated cell is singular.
    pub fn to_restricted(&self) -> Result<Self, Error> {
        Ok(self.restricted_frame()?.0)
    }

    /// Euclidean nearest image from `p` to `q` in cell length units,
    /// including displacements longer than the cell.
    ///
    /// An orthorhombic box is the per-axis wrap. Otherwise Smith,
    /// *CCP5 Newsletter* 1989: the engine wrap is nearest when its
    /// length is strictly below half the smallest face altitude.
    /// That is the cutoff regime of GROMACS, LAMMPS, and HOOMD.
    /// Linkcell k-NN has no cutoff. A hex-prism body diagonal is an
    /// engine wrap that is longer than another image.
    ///
    /// Past that test the closest point is Babai's rounding in the
    /// Selling superbasis of `H`, then the iterative slicer of Sommer,
    /// Feder, and Shalvi (*SIAM J. Discrete Math.* **23**, 715, 2009) over
    /// the seven Voronoi-relevant vector classes of that superbasis. The
    /// superbasis is cached on the calling thread, keyed by `H`, and is
    /// not stored in the cell. A tie keeps the engine vector.
    /// [`Self::displacement`] stays that engine vector on the caller's
    /// `H`.
    ///
    /// Past a slant of 1024 (the longest entry of `H` over the smallest
    /// of [`Self::widths`]), and once the slant times the length of the
    /// difference passes 1024 of those widths, double precision loses the
    /// digits that decide between two images. Those queries run the same
    /// search on a basis reduced with error-free products, and return the
    /// image evaluated that way. An image whose squared length is within
    /// about `1e-12` of the least one counts as a tie.
    ///
    /// # Undecided images
    ///
    /// `H`, `p`, and `q` are rounded numbers, and a strong slant
    /// multiplies their rounding. When the nearest image is not the same
    /// for every cell and pair that round to these, the result is the
    /// finite candidate the search kept, or NaN when no candidate is
    /// finite. [`Self::try_displacement_euclidean`] returns an error
    /// instead. The queries short of both limits are always decided.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let hex = Cell::from_vectors(
    ///     [10.0, 0.0, 0.0],
    ///     [5.0, 8.660254037844386, 0.0],
    ///     [0.0, 0.0, 10.0],
    ///     [0.0; 3],
    /// )?;
    /// let q = hex.cartesian([0.49, 0.49, 0.49]);
    /// let frac = hex.displacement([0.0; 3], q);
    /// let euc = hex.displacement_euclidean([0.0; 3], q);
    /// let f2 = frac[0] * frac[0] + frac[1] * frac[1] + frac[2] * frac[2];
    /// let e2 = euc[0] * euc[0] + euc[1] * euc[1] + euc[2] * euc[2];
    /// assert!(e2 < f2);
    /// # Ok(())
    /// # }
    /// ```
    #[inline(always)]
    pub fn displacement_euclidean(&self, p: [f64; 3], q: [f64; 3]) -> [f64; 3] {
        let dp = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        if self.ortho {
            return kernel::ortho_wrap(self.widths, dp);
        }
        let frac = self.wrap_coset(dp);
        let f2 = kernel::n2(frac);
        let far = self.reach.is_far(dp);
        if (f2 < self.reach.smith2) & !far {
            return frac;
        }
        if far {
            return slant::nearest(&self.h, 3, p, q).x;
        }
        self.euclidean_far(dp, frac[0], frac[1], frac[2], f2)
    }

    /// [`Self::displacement_euclidean`], and whether the nearest image is
    /// undecided. An undecided image is the finite candidate the search
    /// kept, or NaN when there is none.
    #[inline]
    pub(crate) fn euclidean_marked(&self, p: [f64; 3], q: [f64; 3]) -> ([f64; 3], bool) {
        let dp = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        if self.ortho {
            return (kernel::ortho_wrap(self.widths, dp), false);
        }
        let frac = self.wrap_coset(dp);
        let f2 = kernel::n2(frac);
        let far = self.reach.is_far(dp);
        if (f2 < self.reach.smith2) & !far {
            return (frac, false);
        }
        if far {
            let image = slant::nearest(&self.h, 3, p, q);
            return (image.x, slant::undecided(p, q, &image));
        }
        self.euclidean_far_marked(p, q, dp, frac, f2)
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
    ///
    /// ```
    /// use minimage::{Cell, Error};
    ///
    /// # fn main() -> Result<(), Error> {
    /// // b is 10^7 a plus a vector of length 6.
    /// let cell = Cell::from_vectors(
    ///     [4.1, 0.3, 0.0],
    ///     [4.1e7, 3.0e6 + 6.0, 0.0],
    ///     [0.0, 0.0, 7.0],
    ///     [0.0; 3],
    /// )?;
    /// let near = cell.try_displacement_euclidean([0.0; 3], [4.2, 0.4, 0.0])?;
    /// assert!((near[0] - 0.1).abs() < 1e-6 && (near[1] - 0.1).abs() < 1e-6);
    /// // Half of that vector, which the rounding of b leaves uncertain by
    /// // about 1e-9: either end may be the nearer one.
    /// let half = [0.0, 3.0, 0.0];
    /// assert_eq!(
    ///     cell.try_displacement_euclidean([0.0; 3], half),
    ///     Err(Error::UndecidedImage)
    /// );
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn try_displacement_euclidean(&self, p: [f64; 3], q: [f64; 3]) -> Result<[f64; 3], Error> {
        let (x, undecided) = self.euclidean_marked(p, q);
        if undecided || slant::refused(p, q, x[0] + x[1] + x[2]) {
            return Err(Error::UndecidedImage);
        }
        Ok(x)
    }

    /// Whether every nearest image on this cell takes [`crate::slant`].
    #[inline(always)]
    pub(crate) fn is_slanted(&self) -> bool {
        self.reach.slanted()
    }

    /// The limits of the ordinary nearest-image path.
    #[inline(always)]
    pub(crate) fn reach(&self) -> Reach {
        self.reach
    }

    /// Smith missed: the closest point on the cached superbasis. Babai's
    /// start reads the raw difference, so a predicted miss begins before
    /// the engine wrap finishes; a short engine basis starts from the wrap.
    #[inline(never)]
    fn euclidean_far(&self, dp: [f64; 3], fx: f64, fy: f64, fz: f64, f2: f64) -> [f64; 3] {
        let frac = [fx, fy, fz];
        let euc = selling::closest_for(self.h, dp, frac);
        if shorter(kernel::n2(euc), f2) {
            euc
        } else {
            frac
        }
    }

    /// [`Self::euclidean_far`], and whether the nearest image is undecided.
    fn euclidean_far_marked(
        &self,
        p: [f64; 3],
        q: [f64; 3],
        dp: [f64; 3],
        frac: [f64; 3],
        f2: f64,
    ) -> ([f64; 3], bool) {
        let (euc, undecided) = selling::closest_for_marked(self.h, dp, frac);
        let undecided = undecided && p.iter().chain(&q).all(|e| e.is_finite());
        if shorter(kernel::n2(euc), f2) {
            (euc, undecided)
        } else {
            (frac, undecided)
        }
    }

    /// Squared distances from `p` to each `q`, with one lattice shift
    /// already applied to every `q`.
    ///
    /// Rapaport's linked-cell pair: `|q + shift - p|^2` in squared cell
    /// length units. No wrap and no `Hinv`. `out` has one entry per `q`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BufferSize`] if `out.len() != qs.len()`.
    ///
    /// ```
    /// use minimage::Cell;
    ///
    /// # fn main() -> Result<(), minimage::Error> {
    /// let cell = Cell::ortho(10.0, 10.0, 10.0)?;
    /// let shift = cell.lattice_shift(-1, 0, 0);
    /// let mut out = [0.0; 1];
    /// cell.dist2_shifted_many([0.2, 0.0, 0.0], &[[9.4, 0.0, 0.0]], shift, &mut out)?;
    /// assert!((out[0] - 0.64).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn dist2_shifted_many(
        &self,
        p: [f64; 3],
        qs: &[[f64; 3]],
        shift: [f64; 3],
        out: &mut [f64],
    ) -> Result<(), Error> {
        if out.len() != qs.len() {
            return Err(Error::BufferSize);
        }
        let _ = self.ortho;
        crate::simd::dist2_shifted_many(p, qs, shift, out);
        Ok(())
    }

    /// Squared distances from `p` to positions named by `indices`, with
    /// one lattice shift already applied.
    ///
    /// A linked-cell bin is an index list into the neighbour array, not
    /// a contiguous slice. This gathers a chunk of those positions and
    /// runs the same kernel as [`Self::dist2_shifted_many`]. The
    /// gather copies every point before the kernel runs, and on a long
    /// index list that copy was slower than the inlined subtract, so
    /// the production walk keeps the subtract.
    ///
    /// `out` has one entry per index, in squared cell length units.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BufferSize`] if `out.len() != indices.len()`.
    ///
    /// # Panics
    ///
    /// Panics if any index in `indices` is greater than or equal to
    /// `positions.len()`.
    pub fn dist2_shifted_indexed(
        &self,
        p: [f64; 3],
        positions: &[[f64; 3]],
        indices: &[usize],
        shift: [f64; 3],
        out: &mut [f64],
    ) -> Result<(), Error> {
        if out.len() != indices.len() {
            return Err(Error::BufferSize);
        }
        const CHUNK: usize = 64;
        let mut gathered = [[0.0; 3]; CHUNK];
        let mut start = 0;
        while start < indices.len() {
            let n = (indices.len() - start).min(CHUNK);
            for k in 0..n {
                gathered[k] = positions[indices[start + k]];
            }
            crate::simd::dist2_shifted_many(p, &gathered[..n], shift, &mut out[start..start + n]);
            start += n;
        }
        let _ = self.ortho;
        Ok(())
    }

    /// Squared Euclidean MIC distance: the square of
    /// [`Self::displacement_euclidean`], and NaN when that is NaN.
    #[inline(always)]
    pub fn dist2_euclidean(&self, p: [f64; 3], q: [f64; 3]) -> f64 {
        if self.ortho {
            return self.dist2(p, q);
        }
        let dr = self.displacement_euclidean(p, q);
        dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]
    }

    fn restricted_frame(&self) -> Result<(Self, [[f64; 3]; 3]), Error> {
        if self.is_restricted() {
            return Ok((*self, IDENTITY));
        }
        let a = self.h[0];
        let b = self.h[1];
        let c = self.h[2];
        let al = kernel::norm(a);
        if al < 1e-18 {
            return Err(Error::BadBox);
        }
        let a_hat = [a[0] / al, a[1] / al, a[2] / al];
        let b_par = kernel::dot(b, a_hat);
        let b_perp = [
            b[0] - b_par * a_hat[0],
            b[1] - b_par * a_hat[1],
            b[2] - b_par * a_hat[2],
        ];
        let bl = kernel::norm(b_perp);
        if bl < 1e-18 {
            return Err(Error::BadBox);
        }
        let n = [b_perp[0] / bl, b_perp[1] / bl, b_perp[2] / bl];
        let k = kernel::cross(a_hat, n);
        let rot = [a_hat, n, k];
        let a_new = [al, 0.0, 0.0];
        let b_new = [b_par, bl, 0.0];
        let c_new = [kernel::dot(c, a_hat), kernel::dot(c, n), kernel::dot(c, k)];
        let cell = Self::from_vectors(a_new, b_new, c_new, mul_rows(rot, self.origin))?;
        Ok((cell, rot))
    }

    /// True when fractional wrap matches the 27-image check on a grid
    /// of short Cartesian probes (the cutoff-scale displacements MD
    /// engines actually wrap).
    ///
    /// A hex prism at the tilt limit can still make a body-diagonal
    /// fractional wrap longer than a neighbouring image. Production
    /// codes ignore that because the cutoff is well below half the
    /// long diagonal.
    pub fn fractional_matches_cartesian(&self) -> bool {
        let samples = [
            [0.2, 0.0, 0.0],
            [0.49, 0.49, 0.49],
            [0.9, 0.1, 0.1],
            [0.1, 0.9, 0.1],
            [0.1, 0.1, 0.9],
            [0.8, 0.8, 0.2],
        ];
        for p in samples {
            let q = [0.0, 0.0, 0.0];
            let a = self.displacement(p, q);
            let b = self.displacement_cartesian(p, q);
            let d2 = (a[0] - b[0]) * (a[0] - b[0])
                + (a[1] - b[1]) * (a[1] - b[1])
                + (a[2] - b[2]) * (a[2] - b[2]);
            if d2 > 1e-20 {
                return false;
            }
        }
        true
    }
}

/// Limits of the ordinary nearest-image path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reach {
    /// Half the smallest face width less `1e-12`, squared: an engine wrap
    /// shorter than this is the Euclidean nearest image (Smith, 1989).
    /// Negative when that test does not apply.
    pub(crate) smith2: f64,
    /// [`slant::FAR`] of those half widths over the slant. A difference
    /// with a component this long takes [`crate::slant`]. Negative on a
    /// slanted cell, where every difference does.
    pub(crate) far: f64,
    /// The wrap is the lamda one, and what it leaves out of `H` does not
    /// count up to `far`.
    pub(crate) lamda: bool,
}

impl Reach {
    /// An orthorhombic cell never reads its limits.
    const ORTHO: Self = Self {
        smith2: 0.0,
        far: 0.0,
        lamda: true,
    };

    /// The limits from the diagonal of `H`, its largest entry off the
    /// diagonal, the widths, and the volume, for the lamda wrap.
    #[inline(always)]
    fn new(diagonal: [f64; 3], off: f64, w: [f64; 3], volume: f64) -> Self {
        let [x, y, z] = diagonal;
        let longest = larger(larger(x.abs(), y.abs()), larger(z.abs(), off));
        let half = 0.5 * smaller(smaller(w[0], w[1]), w[2]);
        let room = larger(half - 1e-12, 0.0);
        let slanted = slant::is_slanted(longest, half, volume);
        Self {
            smith2: if slanted { -1.0 } else { room * room },
            far: if slanted {
                -1.0
            } else {
                2.0 * slant::FAR * half * (half / longest)
            },
            lamda: true,
        }
    }

    /// The limits when the lamda wrap leaves entries of `H` up to
    /// `dropped` out. Each image adds that much to the error, which has
    /// to stay below the tie tolerance: noise in the last places leaves
    /// room for a hundred images and more, and any other entry takes the
    /// general wrap.
    #[inline(always)]
    fn without(&mut self, dropped: f64, half: f64) {
        self.lamda = dropped <= 2e-15 * half;
        if self.lamda && dropped > 0.0 && self.far > 0.0 {
            self.far = self.far.min(2e-13 * half * (half / dropped));
        }
    }

    /// Whether every difference takes [`crate::slant`].
    #[inline(always)]
    fn slanted(&self) -> bool {
        self.far < 0.0
    }

    /// Whether the difference `d` is far. A NaN component is not.
    #[inline(always)]
    pub(crate) fn is_far(&self, d: [f64; 3]) -> bool {
        larger(larger(d[0].abs(), d[1].abs()), d[2].abs()) >= self.far
    }
}

/// One less the tie tolerance of [`shorter`].
pub(crate) const SHORTER: f64 = 1.0 - 1e-12;

/// Whether a candidate of squared length `e2` replaces an engine wrap of
/// squared length `f2`. Less than `1e-12` of `f2` is a tie, in any length
/// unit. A refused candidate is NaN and replaces the wrap, which is then
/// not known to be nearest.
#[inline(always)]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub(crate) fn shorter(e2: f64, f2: f64) -> bool {
    !(e2 >= SHORTER * f2)
}

/// Distance in degrees from a multiple of 180 below which `gamma` puts
/// `a` and `b` on one line. It is about `1.7e-12` radians, four orders
/// of magnitude above the `1.2e-16` that `sin(pi)` leaves in `f64`.
const CON_BOX_GAMMA_TOL_DEG: f64 = 1e-10;

/// Whether `gamma_deg` is degenerate. The remainder modulo 180 is exact,
/// so every multiple of 180 degrees is refused however large it is.
fn con_box_gamma_is_degenerate(gamma_deg: f64) -> bool {
    let past = (gamma_deg % 180.0).abs();
    smaller(past, 180.0 - past) < CON_BOX_GAMMA_TOL_DEG
}

/// Cross-platform cosine for crystallographic cell angles.
#[inline]
fn con_box_cos_rad(rad: f64) -> f64 {
    #[cfg(feature = "rgsafemath")]
    {
        rgsafemath_core::cos_certified(rad)
    }
    #[cfg(not(feature = "rgsafemath"))]
    {
        #[allow(clippy::disallowed_methods)]
        {
            rad.cos()
        }
    }
}

/// Cross-platform `(sin, cos)` pair for crystallographic cell angles.
#[inline]
fn con_box_sincos_rad(rad: f64) -> (f64, f64) {
    #[cfg(feature = "rgsafemath")]
    {
        rgsafemath_core::sincos_certified(rad)
    }
    #[cfg(not(feature = "rgsafemath"))]
    {
        #[allow(clippy::disallowed_methods)]
        {
            rad.sin_cos()
        }
    }
}

#[cfg(test)]
mod cartesian_tests {
    use super::Cell;

    #[test]
    fn ortho_fractional_is_cartesian() {
        let c = Cell::ortho(10.0, 11.0, 12.0).unwrap();
        assert!(c.fractional_matches_cartesian());
    }

    #[test]
    fn right_angle_box_is_the_diagonal() {
        let c = Cell::from_con_box_exact([25.0, 25.0, 25.0], [90.0, 90.0, 90.0]).unwrap();
        assert_eq!(c.a(), [25.0, 0.0, 0.0]);
        assert_eq!(c.b(), [0.0, 25.0, 0.0]);
        assert_eq!(c.c(), [0.0, 0.0, 25.0]);
    }

    #[test]
    fn unique_image_radius_is_half_the_row_spacing() {
        assert!(
            (Cell::unique_image_radius([
                [10.862, 0.0, 0.0],
                [0.0, 10.862, 0.0],
                [0.0, 0.0, 10.862],
            ]) - 5.431)
                .abs()
                < 1e-12
        );
        let s = 3.0_f64.sqrt();
        assert!(
            (Cell::unique_image_radius([[4.0, 0.0, 0.0], [-2.0, 2.0 * s, 0.0], [0.0, 0.0, 10.0],])
                - s)
                .abs()
                < 1e-12
        );
        assert!(
            (Cell::unique_image_radius([[4.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 0.0]]) - 2.0)
                .abs()
                < 1e-12
        );
        assert_eq!(
            Cell::unique_image_radius([[0.0; 3], [0.0; 3], [0.0; 3]]),
            0.0
        );
    }

    #[test]
    fn restricted_shear_fractional_is_cartesian() {
        let c = Cell::from_vectors(
            [10.0, 0.0, 0.0],
            [5.0, 8.660254037844386, 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(c.fractional_matches_cartesian());
    }

    #[test]
    fn extreme_skew_cartesian_can_be_shorter() {
        let c = Cell::from_vectors(
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        let p = [0.0, 0.0, 0.0];
        let q = [0.95, 0.05, 0.0];
        let frac = c.displacement(p, q);
        let cart = c.displacement_cartesian(p, q);
        let f2 = frac[0] * frac[0] + frac[1] * frac[1] + frac[2] * frac[2];
        let c2 = cart[0] * cart[0] + cart[1] * cart[1] + cart[2] * cart[2];
        assert!(c2 <= f2 + 1e-15);
        assert!(c2 < 0.01);
    }

    #[test]
    fn extreme_skew_lattice_point_needs_tilt_reduce() {
        let c = Cell::from_vectors(
            [1.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(c.is_restricted());
        assert!(!c.tilts_reduced());
        let p = [0.0, 0.0, 0.0];
        let q = [0.02, -0.02, 0.0];
        let cart = c.displacement_cartesian(p, q);
        let euc = c.displacement_euclidean(p, q);
        let c2 = cart[0] * cart[0] + cart[1] * cart[1] + cart[2] * cart[2];
        let e2 = euc[0] * euc[0] + euc[1] * euc[1] + euc[2] * euc[2];
        assert!(c2 > 1e-8, "27-image from the unreduced basis is not 0");
        assert!(e2 < 1e-24, "tilt-reduced wrap sends the lattice point to 0");
        let red = c.reduce_tilts().unwrap();
        assert!(red.tilts_reduced());
        assert!(red.h()[1][0].abs() <= 0.5 * red.h()[0][0].abs() + 1e-12);
    }

    #[test]
    fn hex_body_diagonal_fractional_is_not_nearest() {
        let c = Cell::from_vectors(
            [10.0, 0.0, 0.0],
            [5.0, 8.660254037844386, 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(c.tilts_reduced());
        let p = c.cartesian([0.49, 0.49, 0.49]);
        let q = c.cartesian([0.0, 0.0, 0.0]);
        let frac = c.displacement(p, q);
        let euc = c.displacement_euclidean(p, q);
        let f2 = frac[0] * frac[0] + frac[1] * frac[1] + frac[2] * frac[2];
        let e2 = euc[0] * euc[0] + euc[1] * euc[1] + euc[2] * euc[2];
        assert!(
            e2 + 1e-8 < f2,
            "Nguyen-Stehle 27-image in the Minkowski basis is shorter than the fractional wrap"
        );
    }

    #[test]
    fn restricted_hex_is_already_reduced() {
        let c = Cell::from_vectors(
            [10.0, 0.0, 0.0],
            [5.0, 8.660254037844386, 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(c.is_restricted());
        assert!(c.tilts_reduced());
        let p = [0.2, 0.1, 1.0];
        let q = [9.7, 0.1, 1.0];
        let a = c.displacement(p, q);
        let b = c.displacement_euclidean(p, q);
        assert!((a[0] - b[0]).abs() < 1e-15);
        assert!((a[1] - b[1]).abs() < 1e-15);
        assert!((a[2] - b[2]).abs() < 1e-15);
    }

    #[test]
    fn reduced_tilt_euclidean_matches_an_image_search() {
        let mut state = 0xbb67_ae85_84ca_a73bu64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..60 {
            let lx = 4.0 + 8.0 * unit();
            let ly = 4.0 + 8.0 * unit();
            let lz = 4.0 + 8.0 * unit();
            let c = Cell::from_vectors(
                [lx, 0.0, 0.0],
                [(unit() - 0.5) * lx, ly, 0.0],
                [(unit() - 0.5) * lx, (unit() - 0.5) * ly, lz],
                [0.0; 3],
            )
            .unwrap();
            assert!(c.tilts_reduced());
            for _ in 0..40 {
                let p = [unit() * 30.0, unit() * 30.0, unit() * 30.0];
                let q = [unit() * 12.0, unit() * 12.0, unit() * 12.0];
                let euc = c.displacement_euclidean(p, q);
                let e2 = euc[0] * euc[0] + euc[1] * euc[1] + euc[2] * euc[2];
                let frac = c.displacement(p, q);
                let mut best = f64::INFINITY;
                for na in -3..=3 {
                    for nb in -3..=3 {
                        for nc in -3..=3 {
                            let s = c.lattice_shift(na, nb, nc);
                            let t = [frac[0] + s[0], frac[1] + s[1], frac[2] + s[2]];
                            best = best.min(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
                        }
                    }
                }
                assert!(e2 <= best + 1e-9 * (1.0 + best), "{e2} > {best}");
            }
        }
    }

    #[test]
    fn euclidean_cache_alternates_two_lattices() {
        let hex = Cell::from_vectors(
            [10.0, 0.0, 0.0],
            [5.0, 8.660254037844386, 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        let skew = Cell::from_vectors(
            [1.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        let p = [0.0, 0.0, 0.0];
        let q_hex = hex.cartesian([0.49, 0.49, 0.49]);
        let q_skew = [0.02, -0.02, 0.0];
        for _ in 0..6 {
            let frac = hex.displacement(q_hex, p);
            let euc = hex.displacement_euclidean(q_hex, p);
            let f2 = frac[0] * frac[0] + frac[1] * frac[1] + frac[2] * frac[2];
            let e2 = euc[0] * euc[0] + euc[1] * euc[1] + euc[2] * euc[2];
            assert!(e2 + 1e-8 < f2);
            let skew_e = skew.displacement_euclidean(p, q_skew);
            let se2 = skew_e[0] * skew_e[0] + skew_e[1] * skew_e[1] + skew_e[2] * skew_e[2];
            assert!(se2 < 1e-24);
        }
    }
}

/// Recover restricted-triclinic `H` (columns `[a, b, c]`) and origin
/// from a LAMMPS dump bound box.
///
/// `xspan, yspan, zspan` are `xhi_bound - xlo_bound` etc.; `xy, xz, yz`
/// are the tilt factors; `xlo_b, ylo_b, zlo_b` are the bound origins,
/// all in consistent length units. Returns `(h, origin)` without
/// checking whether the resulting cell is non-singular.
#[allow(clippy::too_many_arguments)]
pub fn dump_bounds_to_h(
    xspan: f64,
    yspan: f64,
    zspan: f64,
    xy: f64,
    xz: f64,
    yz: f64,
    xlo_b: f64,
    ylo_b: f64,
    zlo_b: f64,
) -> ([[f64; 3]; 3], [f64; 3]) {
    let xmin = 0.0_f64.min(xy).min(xz).min(xy + xz);
    let xmax = 0.0_f64.max(xy).max(xz).max(xy + xz);
    let ymin = 0.0_f64.min(yz);
    let ymax = 0.0_f64.max(yz);
    let lx = xspan - xmax + xmin;
    let ly = yspan - ymax + ymin;
    let lz = zspan;
    let a = [lx, 0.0, 0.0];
    let b = [xy, ly, 0.0];
    let c = [xz, yz, lz];
    let origin = [xlo_b - xmin, ylo_b - ymin, zlo_b];
    ([a, b, c], origin)
}

/// `x`, through an empty asm block that keeps it in a register.
#[inline(always)]
fn opaque(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        let mut y = x;
        // SAFETY: the block is empty; it only names the register.
        unsafe {
            core::arch::asm!("/* {0} */", inout(xmm_reg) y, options(pure, nomem, nostack, preserves_flags))
        };
        y
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x
    }
}

/// `r`, through an empty asm block: the same address, which the
/// compiler cannot prove.
#[inline(always)]
fn opaque_ref<T>(r: &T) -> &T {
    #[cfg(target_arch = "x86_64")]
    {
        let mut p: *const T = r;
        // SAFETY: the block is empty, so `p` still points at `r`.
        #[allow(clippy::pointers_in_nomem_asm_block)]
        unsafe {
            core::arch::asm!("/* {0} */", inout(reg) p, options(pure, nomem, nostack, preserves_flags));
            &*p
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        r
    }
}

/// The three values, through one empty asm block that keeps each in its
/// own register.
#[inline(always)]
pub(crate) fn opaque3(v: [f64; 3]) -> [f64; 3] {
    #[cfg(target_arch = "x86_64")]
    {
        let [mut x, mut y, mut z] = v;
        // SAFETY: the block is empty; it only names the registers.
        unsafe {
            core::arch::asm!(
                "/* {0} {1} {2} */",
                inout(xmm_reg) x,
                inout(xmm_reg) y,
                inout(xmm_reg) z,
                options(pure, nomem, nostack, preserves_flags)
            )
        };
        [x, y, z]
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        v
    }
}

/// The larger of two numbers that are not NaN: one `maxsd`, where
/// `f64::max` adds a NaN fix-up.
#[inline(always)]
fn larger(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// The smaller of two numbers that are not NaN.
#[inline(always)]
fn smaller(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// The three reciprocals of a nearly restricted general cell. Out of
/// line and cold, so the divisions are not speculated on every general
/// construction.
#[cold]
#[inline(never)]
fn recip3(x: f64, y: f64, z: f64) -> [f64; 3] {
    [1.0 / x, 1.0 / y, 1.0 / z]
}

#[inline]
fn wrap01(mut s: f64) -> f64 {
    s -= kernel::floor_fast(s);
    if s >= 1.0 {
        0.0
    } else {
        s
    }
}

/// Tilt passes before [`Cell::reduce_tilts`] gives up.
const TILT_PASSES: usize = 8;

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
fn mul_rows(r: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        kernel::dot(r[0], v),
        kernel::dot(r[1], v),
        kernel::dot(r[2], v),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `-0` folded into the unit cell. x86_64 truncation leaves the
    /// fraction `-0`. Every other architecture uses `f64::floor`, and the
    /// fraction is `+0`. `wrap_many` of a difference that is already `-0`
    /// is the near-image add, which is `+0` on every architecture, and
    /// every SIMD path stores those same bits.
    #[test]
    fn negative_zero_fraction_and_wrap_follow_the_architecture() {
        let cell = Cell::ortho(1.0, 1.0, 1.0).unwrap();
        let frac = cell.fractional([-0.0, 0.0, -0.0]);
        let expect = if cfg!(target_arch = "x86_64") {
            (-0.0f64).to_bits()
        } else {
            0.0f64.to_bits()
        };
        assert_eq!(frac[0].to_bits(), expect);
        assert_eq!(frac[1].to_bits(), 0.0f64.to_bits());
        assert_eq!(frac[2].to_bits(), expect);

        let diffs = [[-0.0, 0.0, -0.0], [1.0, -0.0, -1.0]];
        let mut scalar = [[0.0; 3]; 2];
        {
            let _guard = crate::simd::force(crate::simd::Path::Scalar);
            crate::wrap_many(&cell, &diffs, &mut scalar).unwrap();
        }
        for path in crate::simd::paths_to_compare() {
            let mut got = [[0.0; 3]; 2];
            let _guard = crate::simd::force(path);
            crate::wrap_many(&cell, &diffs, &mut got).unwrap();
            for row in 0..2 {
                for axis in 0..3 {
                    assert_eq!(
                        got[row][axis].to_bits(),
                        scalar[row][axis].to_bits(),
                        "{path:?} row {row} axis {axis}"
                    );
                }
            }
        }
        assert_eq!(scalar[0][0].to_bits(), 0.0f64.to_bits());
        assert_eq!(scalar[0][1].to_bits(), 0.0f64.to_bits());
        assert_eq!(scalar[0][2].to_bits(), 0.0f64.to_bits());
        assert_eq!(scalar[1][1].to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn ortho_flag_and_dist2_match_general() {
        let b = Cell::ortho(10.0, 11.0, 12.0).unwrap();
        assert!(b.is_ortho());
        let p = [0.2, 1.0, 11.5];
        let q = [9.7, 10.8, 0.4];
        let fast = b.dist2(p, q);
        let slow = {
            let dr = kernel::general_wrap(b.h, b.hinv, [q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
            dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]
        };
        assert!((fast - slow).abs() <= 1e-12 * (1.0 + fast.abs()));
        let left = [0.2, 0.0, 0.0];
        let right = [9.4, 0.0, 0.0];
        let mic = b.dist2(left, right);
        let via = b.dist2_shifted(left, right, b.lattice_shift(-1, 0, 0));
        assert!((via - mic).abs() <= 1e-12 * (1.0 + mic.abs()));
        assert!((mic - 0.64).abs() <= 1e-12);
    }

    #[test]
    fn ortho_wrap_covers_later_images_and_keeps_negative_half() {
        let c = Cell::ortho(10.0, 11.0, 12.0).unwrap();
        let d = c.displacement([0.0, 0.0, 0.0], [25.0, -18.0, 12.0]);
        assert!((d[0] + 5.0).abs() < 1e-12);
        assert!((d[1] - 4.0).abs() < 1e-12);
        assert!(d[2].abs() < 1e-12);
        let half = c.displacement([0.0, 0.0, 0.0], [5.0, -5.5, 6.0]);
        assert!((half[0] + 5.0).abs() < 1e-12);
        assert!((half[1] + 5.5).abs() < 1e-12);
        assert!((half[2] + 6.0).abs() < 1e-12);
        let euc = c.displacement_euclidean([0.0, 0.0, 0.0], [25.0, -18.0, 12.0]);
        assert!((euc[0] - d[0]).abs() < 1e-12);
        assert!((euc[1] - d[1]).abs() < 1e-12);
        assert!((euc[2] - d[2]).abs() < 1e-12);
    }

    #[test]
    fn indexed_shift_matches_the_contiguous_bin() {
        let cell = Cell::ortho(10.0, 11.0, 12.0).unwrap();
        let positions = [
            [0.2, 0.0, 0.0],
            [9.4, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [8.0, 0.5, 0.5],
        ];
        let indices = [2usize, 0, 3, 1, 2];
        let p = [1.0, 1.0, 1.0];
        let shift = cell.lattice_shift(1, 0, -1);
        let mut indexed = [0.0; 5];
        cell.dist2_shifted_indexed(p, &positions, &indices, shift, &mut indexed)
            .unwrap();
        for (slot, idx) in indexed.iter().zip(indices) {
            let one = cell.dist2_shifted(p, positions[idx], shift);
            assert!((slot - one).abs() < 1e-12);
        }
        let mut wrong = [0.0; 4];
        assert_eq!(
            cell.dist2_shifted_indexed(p, &positions, &indices, shift, &mut wrong),
            Err(Error::BufferSize)
        );
    }

    #[test]
    fn lammps_sheared_a_image_is_quarter() {
        let cell =
            Cell::from_lammps_bounds(15.0, 8.660254037844386, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .unwrap();
        assert!(!cell.is_ortho());
        assert!((cell.a()[0] - 10.0).abs() < 1e-12);
        assert!((cell.b()[0] - 5.0).abs() < 1e-12);
        let p = [0.2, 0.1, 1.0];
        let q = [9.7, 0.1, 1.0];
        assert!((cell.dist2(p, q) - 0.25).abs() <= 1e-12);
    }

    #[test]
    fn ase_rows_match_from_vectors() {
        let rows = [[10.0, 0.0, 0.0], [5.0, 8.66, 0.0], [0.0, 0.0, 10.0]];
        let a = Cell::from_ase(rows).unwrap();
        let b = Cell::from_vectors(rows[0], rows[1], rows[2], [0.0, 0.0, 0.0]).unwrap();
        assert_eq!(a, b);
        assert_eq!(Cell::from_vesin(rows).unwrap(), a);
        assert_eq!(Cell::from_con(rows).unwrap(), a);
    }

    #[test]
    fn diagonal_and_restricted_match_the_cofactor_cell() {
        let mut state = 0x3c6e_f372_fe94_f82bu64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for k in 0..400 {
            let lx = 2.0 + 20.0 * unit();
            let ly = 2.0 + 20.0 * unit();
            let lz = 2.0 + 20.0 * unit();
            let (xy, xz, yz) = if k % 4 == 0 {
                (0.0, 0.0, 0.0)
            } else {
                (
                    (unit() - 0.5) * 3.0 * lx,
                    (unit() - 0.5) * 3.0 * lx,
                    (unit() - 0.5) * 3.0 * ly,
                )
            };
            let sign = if k % 3 == 0 { -1.0 } else { 1.0 };
            let h = [[sign * lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, sign * lz]];
            let cell = Cell::from_vectors(h[0], h[1], h[2], [0.5, -0.25, 1.0]).unwrap();
            assert!(cell.is_restricted());
            // A diagonal cell stores the positive edges; a sheared one
            // keeps the vectors it was given.
            let h = if k % 4 == 0 {
                [[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz]]
            } else {
                h
            };
            assert_eq!(cell.h(), h);
            let (inv, det) = kernel::invert_columns(h).unwrap();
            for (want_col, got_col) in inv.iter().zip(cell.hinv()) {
                for (want, got) in want_col.iter().zip(got_col) {
                    assert!((got - want).abs() <= 1e-13 * (1.0 + want.abs()), "{h:?}");
                }
            }
            let widths = [
                det.abs() / kernel::norm(kernel::cross(h[1], h[2])),
                det.abs() / kernel::norm(kernel::cross(h[2], h[0])),
                det.abs() / kernel::norm(kernel::cross(h[0], h[1])),
            ];
            for (got, want) in cell.widths().iter().zip(widths) {
                assert!((got - want).abs() <= 1e-13 * want, "{h:?}");
            }
            assert_eq!(cell.is_ortho(), k % 4 == 0);
        }
    }

    /// A cell restricted only within tolerance takes the general path;
    /// its lamda wrap reads the edges from `h` and divides by the edges.
    #[test]
    fn nearly_restricted_general_cell_wraps_with_its_edges() {
        let h = [[9.0, 2e-12, -1e-12], [2.5, 8.0, 3e-12], [-1.5, 2.0, 7.5]];
        let cell = Cell::from_vectors(h[0], h[1], h[2], [0.0; 3]).unwrap();
        assert!(cell.is_restricted() && !cell.is_ortho());
        let tri = kernel::Tri {
            lx: 9.0,
            ly: 8.0,
            lz: 7.5,
            xy: 2.5,
            xz: -1.5,
            yz: 2.0,
            inv_lx: 1.0 / 9.0,
            inv_ly: 1.0 / 8.0,
            inv_lz: 1.0 / 7.5,
        };
        for d in [[13.0, -4.1, 9.0], [-30.2, 17.5, -0.3], [4.4, 4.4, 4.4]] {
            assert_eq!(cell.displacement([0.0; 3], d), tri.wrap(d));
        }
    }

    #[test]
    fn con_box_ortho_is_diagonal() {
        let cell = Cell::from_con_box([10.0, 11.0, 12.0], [90.0, 90.0, 90.0]).unwrap();
        assert!(cell.is_ortho());
        assert!((cell.widths()[0] - 10.0).abs() < 1e-12);
        assert!((cell.widths()[1] - 11.0).abs() < 1e-12);
        assert!((cell.widths()[2] - 12.0).abs() < 1e-12);
    }

    #[test]
    fn rel_from_j_matches_seams_mixed_image() {
        let cell =
            Cell::from_lammps_bounds(15.0, 8.660254037844386, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .unwrap();
        let i = [0.5, 0.5, 1.0];
        let j = [1.0, 8.0, 1.0];
        let dr = cell.displacement(j, i);
        assert!((dr[0] - 4.5).abs() < 1e-10);
        assert!((dr[1] - 1.160254037844386).abs() < 1e-10);
        assert!(dr[2].abs() < 1e-12);
    }
}
