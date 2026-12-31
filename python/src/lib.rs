//! Thin Python bindings for [`minimage::Cell`].

mod dlpack;
mod linkcell;

use minimage::{
    cutoff_exceeds_half_width as rust_cutoff_exceeds_half_width, dist2_euclidean_many,
    dist2_euclidean_pairs, dist2_euclidean_pairs_warm, dist2_many, dist2_many_fixed,
    dist2_many_fixed32, dist2_ortho_diffs as rust_dist2_ortho_diffs, dist2_pairs,
    dist2_pairs_fixed, dist2_pairs_fixed32, dump_bounds_to_h,
    filter_shifted as rust_filter_shifted, fixed32_many, fixed_many,
    image_extents as rust_image_extents, pairs_within_images as rust_pairs_within_images,
    reduce_pairs, ring_centroid as rust_ring_centroid, simd_path as rust_simd_path, wrap_many,
    Cell as RustCell, FilterOut, ImagePair, PartialCell as RustPartialCell,
    PeriodicSpace as RustPeriodicSpace,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::IntoPyObjectExt;

fn as_nested<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if obj.extract::<Vec<f64>>().is_ok() || obj.extract::<Vec<Vec<f64>>>().is_ok() {
        return Ok(obj.clone());
    }
    obj.call_method0("tolist")
}

fn triple(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<[f64; 3]> {
    let src = as_nested(obj)?;
    let v: Vec<f64> = src
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must have length 3")))?;
    if v.len() != 3 {
        return Err(PyValueError::new_err(format!("{what} must have length 3")));
    }
    Ok([v[0], v[1], v[2]])
}

fn rows3(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<[[f64; 3]; 3]> {
    let src = as_nested(obj)?;
    let v: Vec<Vec<f64>> = src
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be 3x3")))?;
    if v.len() != 3 || v.iter().any(|r| r.len() != 3) {
        return Err(PyValueError::new_err(format!("{what} must be 3x3")));
    }
    Ok([
        [v[0][0], v[0][1], v[0][2]],
        [v[1][0], v[1][1], v[1][2]],
        [v[2][0], v[2][1], v[2][2]],
    ])
}

fn triples(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    let src = as_nested(obj)?;
    let v: Vec<Vec<f64>> = src
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be (N, 3)")))?;
    let mut out = Vec::with_capacity(v.len());
    for (i, row) in v.iter().enumerate() {
        if row.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "{what}[{i}] must have length 3"
            )));
        }
        out.push([row[0], row[1], row[2]]);
    }
    Ok(out)
}

fn vector(obj: &Bound<'_, PyAny>, dimensions: usize, what: &str) -> PyResult<Vec<f64>> {
    let values: Vec<f64> = as_nested(obj)?
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must have length {dimensions}")))?;
    if values.len() != dimensions {
        return Err(PyValueError::new_err(format!(
            "{what} must have length {dimensions}"
        )));
    }
    Ok(values)
}

fn rows(obj: &Bound<'_, PyAny>, dimensions: usize, what: &str) -> PyResult<(Vec<f64>, usize)> {
    let values: Vec<Vec<f64>> = as_nested(obj)?
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be (N, {dimensions})")))?;
    if let Some((row, _)) = values
        .iter()
        .enumerate()
        .find(|(_, row)| row.len() != dimensions)
    {
        return Err(PyValueError::new_err(format!(
            "{what}[{row}] must have length {dimensions}"
        )));
    }
    let count = values.len();
    Ok((values.into_iter().flatten().collect(), count))
}

fn map_err(err: minimage::Error) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn assert_batch_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<dlpack::Rows<'static, f64>>();
    assert_send_sync::<dlpack::Rows<'static, u32>>();
    assert_send_sync::<dlpack::Rows<'static, u64>>();
    assert_send_sync::<dlpack::FlatRows<'static>>();
    assert_send_sync::<minimage::Cell>();
    assert_send_sync::<minimage::PartialCell>();
    assert_send_sync::<minimage::PeriodicSpace>();
    assert_send_sync::<minimage::Error>();
}

// `Borrowed` holds the producer pointer. Its `Drop` calls the DLPack
// deleter, which may run Python, so the guard must stay `!Send` and must
// not cross `Python::detach`. Inference of `_` fails when `Borrowed: Send`.
const _: fn() = || {
    trait AmbiguousIfImpl<A> {
        fn some_item() {}
    }
    impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
    #[allow(dead_code)]
    struct Invalid;
    impl<T: ?Sized + Send> AmbiguousIfImpl<Invalid> for T {}
    let _ = <dlpack::Borrowed as AmbiguousIfImpl<_>>::some_item;
};

/// Run `kernel` without the GIL.
///
/// `Python::detach` takes a closure and a result that are `Ungil`, which is
/// every `Send` type as long as PyO3 is built without its `nightly` feature.
///
/// A `dlpack::Rows::View` or `FlatRows::View` is a shared slice of `f64`,
/// `u32`, or `u64` (`Send + Sync`). The `dlpack::Borrowed` behind that
/// slice is `!Send`. Leave the borrow in the caller so it outlives
/// `kernel`, and drop it only after this function returns.
/// `detach` reacquires the GIL before returning, including when `kernel`
/// panics, so that deleter runs with the GIL held.
/// An undecided nearest image whose rows were written is not a failure
/// for the Python batches.
fn kept_undecided(result: Result<(), minimage::Error>) -> Result<(), minimage::Error> {
    match result {
        Err(minimage::Error::UndecidedImage) => Ok(()),
        other => other,
    }
}

fn without_gil<T, F>(py: Python<'_>, kernel: F) -> PyResult<T>
where
    F: Send + FnOnce() -> Result<T, minimage::Error>,
    T: Send,
{
    assert_batch_send_sync();
    py.detach(kernel).map_err(map_err)
}

fn fixed_triple(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<[u64; 3]> {
    if let Some(b) = dlpack::borrow(obj)? {
        let rows = b.rows_u64(what)?;
        if rows.len() == 1 {
            return Ok(rows[0]);
        }
        return Err(PyValueError::new_err(format!("{what} must have length 3")));
    }
    let v: Vec<u64> = as_nested(obj)?
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be three uint64")))?;
    if v.len() != 3 {
        return Err(PyValueError::new_err(format!("{what} must have length 3")));
    }
    Ok([v[0], v[1], v[2]])
}

fn fixed_triples(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<[u64; 3]>> {
    let v: Vec<Vec<u64>> = as_nested(obj)?
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be (N, 3) uint64")))?;
    v.iter()
        .enumerate()
        .map(|(i, row)| {
            if row.len() == 3 {
                Ok([row[0], row[1], row[2]])
            } else {
                Err(PyValueError::new_err(format!(
                    "{what}[{i}] must have length 3"
                )))
            }
        })
        .collect()
}

fn fixed32_triple(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<[u32; 3]> {
    if let Some(b) = dlpack::borrow(obj)? {
        let rows = b.rows_u32(what)?;
        if rows.len() == 1 {
            return Ok(rows[0]);
        }
        return Err(PyValueError::new_err(format!("{what} must have length 3")));
    }
    let v: Vec<u32> = as_nested(obj)?
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be three uint32")))?;
    if v.len() != 3 {
        return Err(PyValueError::new_err(format!("{what} must have length 3")));
    }
    Ok([v[0], v[1], v[2]])
}

fn fixed32_triples(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<[u32; 3]>> {
    let v: Vec<Vec<u32>> = as_nested(obj)?
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be (N, 3) uint32")))?;
    v.iter()
        .enumerate()
        .map(|(i, row)| {
            if row.len() == 3 {
                Ok([row[0], row[1], row[2]])
            } else {
                Err(PyValueError::new_err(format!(
                    "{what}[{i}] must have length 3"
                )))
            }
        })
        .collect()
}

fn out_rows_u32(py: Python<'_>, rows: Vec<[u32; 3]>) -> PyResult<Py<PyAny>> {
    if dlpack::have_numpy(py) {
        dlpack::array_rows_u32(py, rows)
    } else {
        rows.into_py_any(py)
    }
}

/// A numpy array when numpy is present, else a list.
fn out_f64(py: Python<'_>, values: Vec<f64>) -> PyResult<Py<PyAny>> {
    if dlpack::have_numpy(py) {
        dlpack::array_f64(py, values)
    } else {
        values.into_py_any(py)
    }
}

fn out_rows_f64(py: Python<'_>, rows: Vec<[f64; 3]>) -> PyResult<Py<PyAny>> {
    if dlpack::have_numpy(py) {
        dlpack::array_rows_f64(py, rows)
    } else {
        rows.into_py_any(py)
    }
}

fn out_rows_u64(py: Python<'_>, rows: Vec<[u64; 3]>) -> PyResult<Py<PyAny>> {
    if dlpack::have_numpy(py) {
        dlpack::array_rows_u64(py, rows)
    } else {
        rows.into_py_any(py)
    }
}

/// Partial periodicity along the axes of a 3-element boolean mask:
/// slabs (2 periodic axes), wires (1 periodic axis), open (0), or full (3).
#[pyclass(name = "PartialCell", module = "minimage")]
struct PyPartialCell {
    inner: RustPartialCell,
    rows: [[f64; 3]; 3],
}

fn bool3(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<[bool; 3]> {
    let src = if obj.extract::<Vec<bool>>().is_ok() {
        obj.clone()
    } else {
        obj.call_method0("tolist")?
    };
    let v: Vec<bool> = src
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be 3 booleans")))?;
    if v.len() != 3 {
        return Err(PyValueError::new_err(format!("{what} must have length 3")));
    }
    Ok([v[0], v[1], v[2]])
}

fn i32_triples(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<[i32; 3]>> {
    let src = if obj.extract::<Vec<Vec<i32>>>().is_ok() {
        obj.clone()
    } else {
        obj.call_method0("tolist")?
    };
    let v: Vec<Vec<i32>> = src
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be (N, 3) int32")))?;
    v.iter()
        .enumerate()
        .map(|(i, row)| {
            if row.len() == 3 {
                Ok([row[0], row[1], row[2]])
            } else {
                Err(PyValueError::new_err(format!(
                    "{what}[{i}] must have length 3"
                )))
            }
        })
        .collect()
}

fn vec_f64(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f64>> {
    as_nested(obj)?
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be a 1D sequence of floats")))
}

fn vec_u32(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<u32>> {
    let src = if obj.extract::<Vec<u32>>().is_ok() {
        obj.clone()
    } else {
        obj.call_method0("tolist")?
    };
    src.extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be a 1D sequence of uint32")))
}

#[pymethods]
impl PyPartialCell {
    /// Construct from ASE-style `(3, 3)` row-major lattice vectors and a
    /// length-3 boolean periodicity mask.
    #[staticmethod]
    fn from_ase(cell: &Bound<'_, PyAny>, periodic: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rows = rows3(cell, "cell")?;
        Ok(Self {
            inner: RustPartialCell::from_ase(rows, bool3(periodic, "periodic")?)
                .map_err(map_err)?,
            rows,
        })
    }

    /// Number of periodic axes (`0`, `1`, `2`, or `3`).
    #[getter]
    fn periodic_count(&self) -> usize {
        self.inner.periodic_count()
    }

    /// Underlying full 3D `Cell` when all three axes are periodic, else
    /// `None`. It keeps the vectors that `from_ase` was given.
    fn full(&self) -> Option<PyCell> {
        let [a, b, c] = self.rows;
        let inner = self.inner.full().copied()?;
        Some(PyCell::along([a[0], b[1], c[2]], inner))
    }

    /// Nearest-image displacement from `p` to `q` over the periodic axes only.
    /// Raises `ValueError` as `Cell.displacement_euclidean` does.
    fn displacement_euclidean(
        &self,
        p: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<[f64; 3]> {
        Ok(self
            .inner
            .displacement_euclidean(triple(p, "p")?, triple(q, "q")?))
    }

    /// Squared nearest-image distance between `p` and `q` over the periodic axes.
    fn dist2_euclidean(&self, p: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<f64> {
        let [x, y, z] = self.displacement_euclidean(p, q)?;
        Ok(x * x + y * y + z * z)
    }
}

/// Axes whose edge `minimage::Cell` stores as the opposite of the one that
/// the caller gave. Only a box has such axes: an edge along an axis and its
/// negative span one lattice, and the box is kept with positive edges.
#[derive(Clone, Copy)]
struct Turned([bool; 3]);

impl Turned {
    fn any(self) -> bool {
        self.0 != [false; 3]
    }

    /// `v` seen in a mirror across each turned axis. A positive edge there
    /// is the caller's negative edge here. A zero stays `+0.0`.
    fn mirror(self, mut v: [f64; 3]) -> [f64; 3] {
        for (x, turned) in v.iter_mut().zip(self.0) {
            if turned {
                *x = 0.0 - *x;
            }
        }
        v
    }

    /// `rows` in that mirror, or `None` where it changes nothing.
    fn mirrored(self, rows: &[[f64; 3]]) -> Option<Vec<[f64; 3]>> {
        self.any()
            .then(|| rows.iter().map(|r| self.mirror(*r)).collect())
    }

    /// Fractions along the stored edges, in place along the caller's.
    fn fractions(self, rows: &mut [[u64; 3]]) {
        if self.any() {
            for row in rows {
                for (x, turned) in row.iter_mut().zip(self.0) {
                    if turned {
                        *x = x.wrapping_neg();
                    }
                }
            }
        }
    }

    /// `pair` with its shift counted along the caller's edges. In a half
    /// list a self-image outside the positive half-space of those shifts
    /// is replaced by its opposite.
    fn image_pair(self, pair: &mut ImagePair, half: bool) -> Result<(), minimage::Error> {
        let negate = |s: &mut i32| -> Result<(), minimage::Error> {
            *s = s.checked_neg().ok_or(minimage::Error::ImageShiftOverflow)?;
            Ok(())
        };
        for (s, turned) in pair.shift.iter_mut().zip(self.0) {
            if turned {
                negate(s)?;
            }
        }
        if half && pair.i == pair.j && pair.shift < [0; 3] {
            pair.shift.iter_mut().try_for_each(negate)?;
            pair.d = pair.d.map(|x| 0.0 - x);
        }
        Ok(())
    }
}

/// Periodic parallelepiped: lattice vectors `a`, `b`, `c` and origin.
///
/// The cell keeps the vectors it was given, whatever their signs. `a`, `b`,
/// `c`, `h`, and `hinv` return them, every integer shift and every fraction
/// counts along them, and the primary cell runs from the origin along them.
///
/// Coordinates, lattice vectors, origins, and displacements share one
/// caller-chosen Cartesian length unit; squared distances use that unit
/// squared. Constructors validate the box and raise `ValueError` on a
/// singular or non-finite cell.
#[pyclass(name = "Cell", module = "minimage")]
struct PyCell {
    inner: RustCell,
    turned: Turned,
}

impl PyCell {
    /// `inner` for a caller whose vectors have the diagonal entries `given`.
    fn along(given: [f64; 3], inner: RustCell) -> Self {
        let turned = given.map(|x| inner.is_ortho() && x < 0.0);
        Self {
            inner,
            turned: Turned(turned),
        }
    }

    fn from_rows(rows: [[f64; 3]; 3], inner: Result<RustCell, minimage::Error>) -> PyResult<Self> {
        let given = [rows[0][0], rows[1][1], rows[2][2]];
        Ok(Self::along(given, inner.map_err(map_err)?))
    }

    /// The caller's vectors.
    fn rows(&self) -> [[f64; 3]; 3] {
        let mut rows = self.inner.h();
        for (row, turned) in rows.iter_mut().zip(self.turned.0) {
            if turned {
                *row = row.map(|x| 0.0 - x);
            }
        }
        rows
    }

    fn fractions(&self, rs: &[[f64; 3]]) -> Result<Vec<[u64; 3]>, minimage::Error> {
        let mut out = vec![[0; 3]; rs.len()];
        fixed_many(&self.inner, rs, &mut out)?;
        self.turned.fractions(&mut out);
        Ok(out)
    }

    fn fractions32(&self, rs: &[[f64; 3]]) -> Result<Vec<[u32; 3]>, minimage::Error> {
        if !self.turned.any() {
            let mut out = vec![[0; 3]; rs.len()];
            fixed32_many(&self.inner, rs, &mut out)?;
            return Ok(out);
        }
        // Rounding a tie up does not commute with turning the fraction, so
        // the 64-bit one is turned first. The rounding is that of
        // `minimage::Cell::fixed32`.
        let round = |x: u64| (x.wrapping_add(1 << 31) >> 32) as u32;
        Ok(self
            .fractions(rs)?
            .into_iter()
            .map(|row| row.map(round))
            .collect())
    }

    /// `inner`, this cell after a tilt reduction or a rotation into the
    /// restricted frame, along this cell's vectors. The reduction adds
    /// multiples of `a` and `b` to later vectors and changes no diagonal
    /// entry. The rotation makes the first two entries positive and gives
    /// the third the sign of the volume.
    fn restricted(&self, inner: RustCell) -> Self {
        let [a, b, c] = self.rows();
        let given = if self.inner.is_restricted() {
            [a[0], b[1], c[2]]
        } else {
            let volume = a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
            [1.0, 1.0, volume]
        };
        Self::along(given, inner)
    }
}

/// N-dimensional Euclidean product metric with optional per-axis periods.
///
/// Each period is a positive finite float for a periodic axis or `None` for
/// an open axis. Wrapped points are in `[0, period)` and wrapped
/// differences in `[-period / 2, period / 2)`. A displacement is the exact
/// minimum image of `q - p`, which lies in `[-period / 2, period / 2)`,
/// rounded once to nearest, so it is in `[-period / 2, period / 2]`: an
/// exact image less than half an ulp below `period / 2` rounds onto it.
/// Distances square these displacements.
#[pyclass(name = "PeriodicSpace", module = "minimage")]
struct PyPeriodicSpace {
    inner: RustPeriodicSpace,
}

#[pymethods]
impl PyPeriodicSpace {
    /// Construct from one positive period or `None` per dimension.
    #[new]
    fn new(periods: Vec<Option<f64>>) -> PyResult<Self> {
        if periods
            .iter()
            .flatten()
            .any(|period| !period.is_finite() || *period <= 0.0)
        {
            return Err(PyValueError::new_err(
                "periods must be finite and strictly positive",
            ));
        }
        Ok(Self {
            inner: RustPeriodicSpace::new(&periods).map_err(map_err)?,
        })
    }

    /// Number of dimensions.
    #[getter]
    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    /// Validated periods (`None` marks an open axis).
    #[getter]
    fn periods(&self) -> Vec<Option<f64>> {
        self.inner.periods().to_vec()
    }

    /// Wrap one point into `[0, period)` on periodic axes.
    fn wrap_point(&self, point: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let mut out = vector(point, self.inner.dimensions(), "point")?;
        self.inner.wrap_point(&mut out).map_err(map_err)?;
        Ok(out)
    }

    /// Wrap one difference into `[-period / 2, period / 2)`.
    fn wrap_difference(&self, difference: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let mut out = vector(difference, self.inner.dimensions(), "difference")?;
        self.inner.wrap_difference(&mut out).map_err(map_err)?;
        Ok(out)
    }

    /// Exact minimum-image displacement from `p` to `q`, rounded once.
    ///
    /// Periodic components are in `[-period / 2, period / 2]`; open
    /// components are `q - p`.
    fn displacement(&self, p: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let p = vector(p, self.inner.dimensions(), "p")?;
        let q = vector(q, self.inner.dimensions(), "q")?;
        let mut out = vec![0.0; self.inner.dimensions()];
        self.inner.displacement(&p, &q, &mut out).map_err(map_err)?;
        Ok(out)
    }

    /// Squared minimum-image distance between `p` and `q`.
    fn dist2(&self, p: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<f64> {
        Ok(self.inner.dist2(
            &vector(p, self.inner.dimensions(), "p")?,
            &vector(q, self.inner.dimensions(), "q")?,
        ))
    }

    /// Minimum-image distance between `p` and `q`.
    fn distance(&self, p: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<f64> {
        Ok(self.inner.distance(
            &vector(p, self.inner.dimensions(), "p")?,
            &vector(q, self.inner.dimensions(), "q")?,
        ))
    }

    /// Wrap contiguous logical rows of points.
    fn wrap_points(&self, py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
        let dims = self.inner.dimensions();
        let (mut flat, count) = rows(points, dims, "points")?;
        let space = self.inner.clone();
        without_gil(py, || space.wrap_points(&mut flat))?;
        Ok(flat
            .chunks_exact(dims)
            .take(count)
            .map(<[f64]>::to_vec)
            .collect())
    }

    /// Wrap contiguous logical rows of difference vectors.
    fn wrap_differences(
        &self,
        py: Python<'_>,
        differences: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let dims = self.inner.dimensions();
        let (mut flat, count) = rows(differences, dims, "differences")?;
        let space = self.inner.clone();
        without_gil(py, || space.wrap_differences(&mut flat))?;
        Ok(flat
            .chunks_exact(dims)
            .take(count)
            .map(<[f64]>::to_vec)
            .collect())
    }

    /// Squared distances from `point` to each row of `points`.
    fn dist2_many(
        &self,
        py: Python<'_>,
        point: &Bound<'_, PyAny>,
        points: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let point = vector(point, self.inner.dimensions(), "point")?;
        let (points, count) = rows(points, self.inner.dimensions(), "points")?;
        let mut out = vec![0.0; count];
        let space = self.inner.clone();
        without_gil(py, || space.dist2_many(&point, &points, &mut out))?;
        Ok(out)
    }

    /// Squared distances between corresponding rows of `left` and `right`.
    fn dist2_pairs(
        &self,
        py: Python<'_>,
        left: &Bound<'_, PyAny>,
        right: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let borrowed_left = dlpack::borrow(left)?;
        let borrowed_right = dlpack::borrow(right)?;
        let (left, count) = match &borrowed_left {
            Some(values) => values.flat_rows_f64(self.inner.dimensions(), "left")?,
            None => {
                let (values, count) = rows(left, self.inner.dimensions(), "left")?;
                (dlpack::FlatRows::Owned(values), count)
            }
        };
        let (right, right_count) = match &borrowed_right {
            Some(values) => values.flat_rows_f64(self.inner.dimensions(), "right")?,
            None => {
                let (values, count) = rows(right, self.inner.dimensions(), "right")?;
                (dlpack::FlatRows::Owned(values), count)
            }
        };
        if count != right_count {
            return Err(map_err(minimage::Error::BufferSize));
        }
        let mut out = vec![0.0; count];
        let space = self.inner.clone();
        without_gil(py, || space.dist2_pairs(&left, &right, &mut out))?;
        drop(left);
        drop(right);
        drop(borrowed_left);
        drop(borrowed_right);
        out_f64(py, out)
    }

    /// Squared lower-bound distance from `x` to `[lo, hi]` on one axis.
    fn axis_min_dist2(&self, axis: usize, x: f64, lo: f64, hi: f64) -> PyResult<f64> {
        if axis >= self.inner.dimensions() {
            return Err(PyValueError::new_err("axis is outside the space"));
        }
        let value = self.inner.axis_min_dist2(axis, x, lo, hi);
        if value.is_nan() {
            Err(PyValueError::new_err("invalid interval bounds"))
        } else {
            Ok(value)
        }
    }

    /// Squared lower-bound distance from `point` to `[lower, upper]`.
    fn aabb_min_dist2(
        &self,
        point: &Bound<'_, PyAny>,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        let value = self.inner.aabb_min_dist2(
            &vector(point, self.inner.dimensions(), "point")?,
            &vector(lower, self.inner.dimensions(), "lower")?,
            &vector(upper, self.inner.dimensions(), "upper")?,
        );
        if value.is_nan() {
            Err(PyValueError::new_err("invalid AABB bounds"))
        } else {
            Ok(value)
        }
    }
}

#[pymethods]
impl PyCell {
    /// Construct an orthorhombic cell with side lengths `(lx, ly, lz)` and
    /// zero origin. A negative length is an edge that points down its axis.
    ///
    /// Raises `ValueError` if `lx * ly * lz` is non-finite or smaller than
    /// `1e-18` in magnitude.
    #[staticmethod]
    fn ortho(lx: f64, ly: f64, lz: f64) -> PyResult<Self> {
        Ok(Self::along(
            [lx, ly, lz],
            RustCell::ortho(lx, ly, lz).map_err(map_err)?,
        ))
    }

    /// Construct a cell from lattice vectors `a`, `b`, `c` (columns of `H`)
    /// and optional `origin` (defaults to `[0.0, 0.0, 0.0]`).
    ///
    /// Raises `ValueError` if any vector has length != 3 or `H` is singular
    /// or non-finite.
    #[staticmethod]
    #[pyo3(signature = (a, b, c, origin=None))]
    fn from_vectors(
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        c: &Bound<'_, PyAny>,
        origin: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let origin = match origin {
            Some(o) => triple(o, "origin")?,
            None => [0.0, 0.0, 0.0],
        };
        let rows = [triple(a, "a")?, triple(b, "b")?, triple(c, "c")?];
        let inner = RustCell::from_vectors(rows[0], rows[1], rows[2], origin);
        Self::from_rows(rows, inner)
    }

    /// Construct a restricted-triclinic cell from LAMMPS dump-bound
    /// coordinates `xlo, xhi, ylo, yhi, zlo, zhi` and tilts `xy, xz, yz`.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn from_lammps(
        xlo: f64,
        xhi: f64,
        ylo: f64,
        yhi: f64,
        zlo: f64,
        zhi: f64,
        xy: f64,
        xz: f64,
        yz: f64,
    ) -> PyResult<Self> {
        Self::from_lammps_bounds(xhi - xlo, yhi - ylo, zhi - zlo, xy, xz, yz, xlo, ylo, zlo)
    }

    /// Construct a cell from CON / crystallographic edge lengths `[a, b, c]`
    /// and angles `[alpha, beta, gamma]` in degrees.
    #[staticmethod]
    fn from_con_box(boxl: &Bound<'_, PyAny>, angles_deg: &Bound<'_, PyAny>) -> PyResult<Self> {
        let inner =
            RustCell::from_con_box(triple(boxl, "boxl")?, triple(angles_deg, "angles_deg")?);
        Ok(Self::along([1.0; 3], inner.map_err(map_err)?))
    }

    /// Construct from CON lengths and angles with exact right-angle handling
    /// for 90-degree entries.
    #[staticmethod]
    fn from_con_box_exact(
        boxl: &Bound<'_, PyAny>,
        angles_deg: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let inner =
            RustCell::from_con_box_exact(triple(boxl, "boxl")?, triple(angles_deg, "angles_deg")?);
        Ok(Self::along([1.0; 3], inner.map_err(map_err)?))
    }

    /// Lattice matrix `H` stored as three columns `[a, b, c]`, with the
    /// signs that the cell was given.
    #[getter]
    fn h(&self) -> [[f64; 3]; 3] {
        self.rows()
    }

    /// Inverse lattice matrix `H^{-1}` stored by columns, for `H` as `h`
    /// returns it.
    #[getter]
    fn hinv(&self) -> [[f64; 3]; 3] {
        self.inner.hinv().map(|column| self.turned.mirror(column))
    }

    /// Lattice vector `a` (first column of `H`).
    #[getter]
    fn a(&self) -> [f64; 3] {
        self.rows()[0]
    }

    /// Lattice vector `b` (second column of `H`).
    #[getter]
    fn b(&self) -> [f64; 3] {
        self.rows()[1]
    }

    /// Lattice vector `c` (third column of `H`).
    #[getter]
    fn c(&self) -> [f64; 3] {
        self.rows()[2]
    }

    /// Dump-cell origin `[ox, oy, oz]`.
    #[getter]
    fn origin(&self) -> [f64; 3] {
        self.inner.origin()
    }

    /// Perpendicular face altitudes `[wa, wb, wc]`.
    #[getter]
    fn widths(&self) -> [f64; 3] {
        self.inner.widths()
    }

    /// Squared Cartesian distances `|q + shift - p|^2` for a batch of
    /// candidates `qs` with one precomputed Cartesian lattice shift.
    fn dist2_shifted_many(
        &self,
        py: Python<'_>,
        p: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
        shift: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let p = triple(p, "p")?;
        let shift = triple(shift, "shift")?;
        let cell = self.inner;
        if let Some(b) = dlpack::borrow(qs)? {
            let rows = b.rows_f64("qs")?;
            let mut out = vec![0.0; rows.len()];
            without_gil(py, || cell.dist2_shifted_many(p, &rows, shift, &mut out))?;
            drop(rows);
            drop(b);
            return out_f64(py, out);
        }
        let packed = triples(qs, "qs")?;
        let mut out = vec![0.0; packed.len()];
        without_gil(py, || cell.dist2_shifted_many(p, &packed, shift, &mut out))?;
        out.into_py_any(py)
    }

    /// Construct a restricted-triclinic cell from LAMMPS dump bound spans
    /// `(xspan, yspan, zspan)`, tilts `(xy, xz, yz)`, and bound origins
    /// `(xlo_b, ylo_b, zlo_b)`.
    ///
    /// Raises `ValueError` if the recovered cell is singular or non-finite.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn from_lammps_bounds(
        xspan: f64,
        yspan: f64,
        zspan: f64,
        xy: f64,
        xz: f64,
        yz: f64,
        xlo_b: f64,
        ylo_b: f64,
        zlo_b: f64,
    ) -> PyResult<Self> {
        let (rows, _) = dump_bounds_to_h(xspan, yspan, zspan, xy, xz, yz, xlo_b, ylo_b, zlo_b);
        let inner =
            RustCell::from_lammps_bounds(xspan, yspan, zspan, xy, xz, yz, xlo_b, ylo_b, zlo_b);
        Self::from_rows(rows, inner)
    }

    /// Construct from an ASE-style `(3, 3)` row-major cell (`[a, b, c]`),
    /// with origin `[0.0, 0.0, 0.0]`.
    ///
    /// Raises `ValueError` if `cell` is not 3x3 or is singular / non-finite.
    #[staticmethod]
    fn from_ase(cell: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rows = rows3(cell, "cell")?;
        Self::from_rows(rows, RustCell::from_ase(rows))
    }

    /// Construct from a CON `(3, 3)` row-major lattice, zero origin.
    ///
    /// Raises `ValueError` if `cell` is not 3x3 or is singular / non-finite.
    #[staticmethod]
    fn from_con(cell: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rows = rows3(cell, "cell")?;
        Self::from_rows(rows, RustCell::from_con(rows))
    }

    /// Construct from a vesin `(3, 3)` row-major box, zero origin.
    ///
    /// Raises `ValueError` if `cell` is not 3x3 or is singular / non-finite.
    #[staticmethod]
    fn from_vesin(cell: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rows = rows3(cell, "cell")?;
        Self::from_rows(rows, RustCell::from_vesin(rows))
    }

    /// Squared engine minimum-image distance between length-3 vectors `p`
    /// and `q`, in squared cell length units. Raises `ValueError` if `p`
    /// or `q` does not have length 3.
    fn dist2(&self, p: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<f64> {
        Ok(self.inner.dist2(triple(p, "p")?, triple(q, "q")?))
    }

    /// Engine minimum-image displacement from `p` to `q` (`wrap(q - p)`) as
    /// `[dx, dy, dz]` in cell length units. Raises `ValueError` if `p` or
    /// `q` does not have length 3.
    fn displacement(&self, p: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
        Ok(self.inner.displacement(triple(p, "p")?, triple(q, "q")?))
    }

    /// Squared engine MIC distances from `p` (length 3) to each row of
    /// `qs` (`(N, 3)`).
    ///
    /// Accepts any host CPU DLPack producer (`float64` or `float32`) or
    /// nested Python sequences. Returns a `float64` NumPy array of shape
    /// `(N,)` for array inputs (when NumPy is importable), or a Python list
    /// for list inputs. Raises `ValueError` on shape mismatch, `TypeError`
    /// on unsupported dtype or non-CPU device, and `BufferError` on
    /// unsupported DLPack capsule versions.
    fn dist2_many(
        &self,
        py: Python<'_>,
        p: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let p = triple(p, "p")?;
        let cell = self.inner;
        if let Some(b) = dlpack::borrow(qs)? {
            let rows = b.rows_f64("qs")?;
            let mut out = vec![0.0; rows.len()];
            without_gil(py, || dist2_many(&cell, p, &rows, &mut out))?;
            drop(rows);
            drop(b);
            return out_f64(py, out);
        }
        let packed = triples(qs, "qs")?;
        let mut out = vec![0.0; packed.len()];
        without_gil(py, || dist2_many(&cell, p, &packed, &mut out))?;
        out.into_py_any(py)
    }

    /// Squared distances for paired rows of `ps` and `qs`.
    fn dist2_pairs(
        &self,
        py: Python<'_>,
        ps: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let bp = dlpack::borrow(ps)?;
        let bq = dlpack::borrow(qs)?;
        let array = bp.is_some() || bq.is_some();
        let rp = match &bp {
            Some(b) => b.rows_f64("ps")?,
            None => dlpack::Rows::Owned(triples(ps, "ps")?),
        };
        let rq = match &bq {
            Some(b) => b.rows_f64("qs")?,
            None => dlpack::Rows::Owned(triples(qs, "qs")?),
        };
        let mut out = vec![0.0; rp.len()];
        let cell = self.inner;
        without_gil(py, || dist2_pairs(&cell, &rp, &rq, &mut out))?;
        drop(rp);
        drop(rq);
        drop(bp);
        drop(bq);
        if array {
            out_f64(py, out)
        } else {
            out.into_py_any(py)
        }
    }

    /// Euclidean nearest-image squared distances from `p` to each row of
    /// `qs`, one superbasis lookup per call. An undecided pair keeps the
    /// candidate the search kept, as `displacement_euclidean` does.
    fn dist2_euclidean_many(
        &self,
        py: Python<'_>,
        p: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let p = triple(p, "p")?;
        let cell = self.inner;
        if let Some(b) = dlpack::borrow(qs)? {
            let rows = b.rows_f64("qs")?;
            let mut out = vec![0.0; rows.len()];
            without_gil(py, || {
                kept_undecided(dist2_euclidean_many(&cell, p, &rows, &mut out))
            })?;
            drop(rows);
            drop(b);
            return out_f64(py, out);
        }
        let packed = triples(qs, "qs")?;
        let mut out = vec![0.0; packed.len()];
        without_gil(py, || {
            kept_undecided(dist2_euclidean_many(&cell, p, &packed, &mut out))
        })?;
        out.into_py_any(py)
    }

    /// Euclidean nearest-image squared distances for paired rows. Raises
    /// `ValueError` as `dist2_euclidean_many` does.
    fn dist2_euclidean_pairs(
        &self,
        py: Python<'_>,
        ps: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let bp = dlpack::borrow(ps)?;
        let bq = dlpack::borrow(qs)?;
        let array = bp.is_some() || bq.is_some();
        let rp = match &bp {
            Some(b) => b.rows_f64("ps")?,
            None => dlpack::Rows::Owned(triples(ps, "ps")?),
        };
        let rq = match &bq {
            Some(b) => b.rows_f64("qs")?,
            None => dlpack::Rows::Owned(triples(qs, "qs")?),
        };
        let mut out = vec![0.0; rp.len()];
        let cell = self.inner;
        without_gil(py, || {
            kept_undecided(dist2_euclidean_pairs(&cell, &rp, &rq, &mut out))
        })?;
        drop(rp);
        drop(rq);
        drop(bp);
        drop(bq);
        if array {
            out_f64(py, out)
        } else {
            out.into_py_any(py)
        }
    }

    /// Euclidean nearest-image squared distances for pairs that persist
    /// across frames. `images` holds each pair's lattice shift from the
    /// previous call (zeros, or `None`, to start); returns the distances
    /// and the updated shifts. In a box the images are not read and come
    /// back as they were. Raises `ValueError` as `dist2_euclidean_many`
    /// does, and if a shift does not fit `int32`.
    #[pyo3(signature = (ps, qs, images=None))]
    fn dist2_euclidean_pairs_warm(
        &self,
        py: Python<'_>,
        ps: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
        images: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let bp = dlpack::borrow(ps)?;
        let bq = dlpack::borrow(qs)?;
        let rp = match &bp {
            Some(b) => b.rows_f64("ps")?,
            None => dlpack::Rows::Owned(triples(ps, "ps")?),
        };
        let rq = match &bq {
            Some(b) => b.rows_f64("qs")?,
            None => dlpack::Rows::Owned(triples(qs, "qs")?),
        };
        let mut shifts: Vec<[i32; 3]> = match images {
            None => vec![[0; 3]; rp.len()],
            Some(obj) => match dlpack::borrow(obj)? {
                Some(b) => b
                    .rows_u32("images")?
                    .iter()
                    .map(|r| r.map(|v| v as i32))
                    .collect(),
                None => {
                    let v: Vec<Vec<i32>> = as_nested(obj)?
                        .extract()
                        .map_err(|_| PyValueError::new_err("images must be (N, 3) int32"))?;
                    v.iter()
                        .map(|r| {
                            if r.len() == 3 {
                                Ok([r[0], r[1], r[2]])
                            } else {
                                Err(PyValueError::new_err("images rows must have length 3"))
                            }
                        })
                        .collect::<PyResult<_>>()?
                }
            },
        };
        let mut out = vec![0.0; rp.len()];
        let cell = self.inner;
        without_gil(py, || {
            kept_undecided(dist2_euclidean_pairs_warm(
                &cell,
                &rp,
                &rq,
                &mut shifts,
                &mut out,
            ))
        })?;
        drop(rp);
        drop(rq);
        drop(bp);
        drop(bq);
        if dlpack::have_numpy(py) {
            Ok((
                dlpack::array_f64(py, out)?,
                dlpack::array_rows_i32(py, shifts)?,
            ))
        } else {
            Ok((out.into_py_any(py)?, shifts.into_py_any(py)?))
        }
    }

    /// 32-bit fixed-point fractions of one position: half the bytes of
    /// `fixed`, within `2^-33` of the cell's fractions.
    fn fixed32(&self, r: &Bound<'_, PyAny>) -> PyResult<[u32; 3]> {
        let out = self.fractions32(&[triple(r, "r")?]).map_err(map_err)?;
        Ok(out[0])
    }

    /// 32-bit fixed-point fractions of each row, as uint32.
    fn fixed32_many(&self, py: Python<'_>, rs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(b) = dlpack::borrow(rs)? {
            let rows = b.rows_f64("rs")?;
            let out = without_gil(py, || self.fractions32(&rows))?;
            drop(rows);
            drop(b);
            return out_rows_u32(py, out);
        }
        let packed = triples(rs, "rs")?;
        let out = without_gil(py, || self.fractions32(&packed))?;
        out.into_py_any(py)
    }

    /// Squared distance between two 32-bit fixed-point positions.
    fn dist2_fixed32(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
        Ok(self
            .inner
            .dist2_fixed32(fixed32_triple(a, "a")?, fixed32_triple(b, "b")?))
    }

    /// Squared distances from 32-bit fixed-point `p` to each row.
    fn dist2_many_fixed32(
        &self,
        py: Python<'_>,
        p: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let p = fixed32_triple(p, "p")?;
        let cell = self.inner;
        if let Some(b) = dlpack::borrow(qs)? {
            let rows = b.rows_u32("qs")?;
            let mut out = vec![0.0; rows.len()];
            without_gil(py, || dist2_many_fixed32(&cell, p, &rows, &mut out))?;
            drop(rows);
            drop(b);
            return out_f64(py, out);
        }
        let packed = fixed32_triples(qs, "qs")?;
        let mut out = vec![0.0; packed.len()];
        without_gil(py, || dist2_many_fixed32(&cell, p, &packed, &mut out))?;
        out.into_py_any(py)
    }

    /// Squared distances for paired 32-bit fixed-point rows.
    fn dist2_pairs_fixed32(
        &self,
        py: Python<'_>,
        ps: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let bp = dlpack::borrow(ps)?;
        let bq = dlpack::borrow(qs)?;
        let array = bp.is_some() || bq.is_some();
        let rp = match &bp {
            Some(b) => b.rows_u32("ps")?,
            None => dlpack::Rows::Owned(fixed32_triples(ps, "ps")?),
        };
        let rq = match &bq {
            Some(b) => b.rows_u32("qs")?,
            None => dlpack::Rows::Owned(fixed32_triples(qs, "qs")?),
        };
        let mut out = vec![0.0; rp.len()];
        let cell = self.inner;
        without_gil(py, || dist2_pairs_fixed32(&cell, &rp, &rq, &mut out))?;
        drop(rp);
        drop(rq);
        drop(bp);
        drop(bq);
        if array {
            out_f64(py, out)
        } else {
            out.into_py_any(py)
        }
    }

    /// Fixed-point fractional coordinates of one position, along `a`, `b`,
    /// and `c` from the origin.
    fn fixed(&self, r: &Bound<'_, PyAny>) -> PyResult<[u64; 3]> {
        let mut out = [self.inner.fixed(triple(r, "r")?)];
        self.turned.fractions(&mut out);
        Ok(out[0])
    }

    /// Fixed-point fractional coordinates of each row, as uint64.
    fn fixed_many(&self, py: Python<'_>, rs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(b) = dlpack::borrow(rs)? {
            let rows = b.rows_f64("rs")?;
            let out = without_gil(py, || self.fractions(&rows))?;
            drop(rows);
            drop(b);
            return out_rows_u64(py, out);
        }
        let packed = triples(rs, "rs")?;
        let out = without_gil(py, || self.fractions(&packed))?;
        out.into_py_any(py)
    }

    /// Squared distance between two fixed-point positions.
    fn dist2_fixed(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
        Ok(self
            .inner
            .dist2_fixed(fixed_triple(a, "a")?, fixed_triple(b, "b")?))
    }

    /// Squared distances from fixed-point `p` to each fixed-point row.
    fn dist2_many_fixed(
        &self,
        py: Python<'_>,
        p: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let p = fixed_triple(p, "p")?;
        let cell = self.inner;
        if let Some(b) = dlpack::borrow(qs)? {
            let rows = b.rows_u64("qs")?;
            let mut out = vec![0.0; rows.len()];
            without_gil(py, || dist2_many_fixed(&cell, p, &rows, &mut out))?;
            drop(rows);
            drop(b);
            return out_f64(py, out);
        }
        let packed = fixed_triples(qs, "qs")?;
        let mut out = vec![0.0; packed.len()];
        without_gil(py, || dist2_many_fixed(&cell, p, &packed, &mut out))?;
        out.into_py_any(py)
    }

    /// Squared distances for paired fixed-point rows.
    fn dist2_pairs_fixed(
        &self,
        py: Python<'_>,
        ps: &Bound<'_, PyAny>,
        qs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let bp = dlpack::borrow(ps)?;
        let bq = dlpack::borrow(qs)?;
        let array = bp.is_some() || bq.is_some();
        let rp = match &bp {
            Some(b) => b.rows_u64("ps")?,
            None => dlpack::Rows::Owned(fixed_triples(ps, "ps")?),
        };
        let rq = match &bq {
            Some(b) => b.rows_u64("qs")?,
            None => dlpack::Rows::Owned(fixed_triples(qs, "qs")?),
        };
        let mut out = vec![0.0; rp.len()];
        let cell = self.inner;
        without_gil(py, || dist2_pairs_fixed(&cell, &rp, &rq, &mut out))?;
        drop(rp);
        drop(rq);
        drop(bp);
        drop(bq);
        if array {
            out_f64(py, out)
        } else {
            out.into_py_any(py)
        }
    }

    /// Engine wrap of a single difference vector `diff` (`q - p`) in cell
    /// length units. Equivalent to `displacement([0, 0, 0], diff)`.
    /// Raises `ValueError` if `diff` does not have length 3.
    fn wrap(&self, diff: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
        Ok(self
            .inner
            .displacement([0.0, 0.0, 0.0], triple(diff, "diff")?))
    }

    /// True when `a` lies along +x/-x and `b` lies in the xy plane
    /// (LAMMPS / HOOMD / GROMACS restricted-triclinic frame).
    fn is_restricted(&self) -> bool {
        self.inner.is_restricted()
    }

    /// True when the cell is restricted and `|xy| <= |lx|/2`,
    /// `|xz| <= |lx|/2`, and `|yz| <= |ly|/2`.
    fn tilts_reduced(&self) -> bool {
        self.inner.tilts_reduced()
    }

    /// True when the columns of `H` satisfy the 3D Minkowski inequalities.
    fn is_minkowski_reduced(&self) -> bool {
        minimage::is_minkowski_reduced(&self.inner)
    }

    /// Return a new `Cell` with unimodular tilt reduction (GROMACS
    /// `correct_box`), rotating into the restricted frame first if needed.
    /// Raises `ValueError` if reduction fails.
    fn reduce_tilts(&self) -> PyResult<Self> {
        let inner = self.inner.reduce_tilts().map_err(map_err)?;
        Ok(self.restricted(inner))
    }

    /// Rotate a general parallelepiped onto the restricted-triclinic frame.
    /// Identity when already restricted. Raises `ValueError` on failure.
    fn to_restricted(&self) -> PyResult<Self> {
        let inner = self.inner.to_restricted().map_err(map_err)?;
        Ok(self.restricted(inner))
    }

    /// Euclidean nearest-image displacement from `p` to `q` in cell length
    /// units (Smith test, else the Selling superbasis slicer; ties keep the
    /// engine vector). Raises `ValueError` if `p` or `q` lacks length 3.
    /// When the rounding of the cell and of the positions leaves the nearest
    /// image undecided, the result is the candidate the search kept.
    fn displacement_euclidean(
        &self,
        p: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<[f64; 3]> {
        Ok(self
            .inner
            .displacement_euclidean(triple(p, "p")?, triple(q, "q")?))
    }

    /// Squared Euclidean nearest-image distance between `p` and `q`, in
    /// squared cell length units. Raises `ValueError` as
    /// `displacement_euclidean` does.
    fn dist2_euclidean(&self, p: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<f64> {
        let [x, y, z] = self.displacement_euclidean(p, q)?;
        Ok(x * x + y * y + z * z)
    }

    /// Cartesian nearest-image displacement from `p` to `q` by checking
    /// the 27 nearest lattice shifts on the caller's `H`. Raises
    /// `ValueError` if `p` or `q` lacks length 3.
    fn displacement_cartesian(
        &self,
        p: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<[f64; 3]> {
        Ok(self
            .inner
            .displacement_cartesian(triple(p, "p")?, triple(q, "q")?))
    }

    /// True when fractional wrap matches the 27-image Cartesian check on a
    /// grid of short cutoff-scale probes.
    fn fractional_matches_cartesian(&self) -> bool {
        self.inner.fractional_matches_cartesian()
    }

    /// Engine wrap of each difference row in `diffs` (`(N, 3)`).
    ///
    /// Accepts any host CPU DLPack producer (`float64` or `float32`) or
    /// nested Python sequences. Returns an `(N, 3)` `float64` NumPy array
    /// for array inputs, or a Python list otherwise.
    fn wrap_many(&self, py: Python<'_>, diffs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let cell = self.inner;
        if let Some(b) = dlpack::borrow(diffs)? {
            let rows = b.rows_f64("diffs")?;
            let mut out = vec![[0.0, 0.0, 0.0]; rows.len()];
            without_gil(py, || wrap_many(&cell, &rows, &mut out))?;
            drop(rows);
            drop(b);
            return out_rows_f64(py, out);
        }
        let packed = triples(diffs, "diffs")?;
        let mut out = vec![[0.0, 0.0, 0.0]; packed.len()];
        without_gil(py, || wrap_many(&cell, &packed, &mut out))?;
        out.into_py_any(py)
    }

    /// True when `H` is diagonal within numerical tolerance.
    fn is_ortho(&self) -> bool {
        self.inner.is_ortho()
    }
}

/// Name of the active runtime SIMD path (`"scalar"`, `"avx"`, `"avx2"`,
/// `"avx512"`, or `"neon"`).
#[pyfunction]
fn simd_path() -> &'static str {
    rust_simd_path()
}

/// Orthorhombic squared distances from precomputed component differences
/// `(dx, dy, dz)` and box lengths `(bx, by, bz)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dist2_ortho_diffs(
    py: Python<'_>,
    dx: &Bound<'_, PyAny>,
    dy: &Bound<'_, PyAny>,
    dz: &Bound<'_, PyAny>,
    bx: f64,
    by: f64,
    bz: f64,
) -> PyResult<Py<PyAny>> {
    let array =
        dx.hasattr("__dlpack__")? || dy.hasattr("__dlpack__")? || dz.hasattr("__dlpack__")?;
    let dx = vec_f64(dx, "dx")?;
    let dy = vec_f64(dy, "dy")?;
    let dz = vec_f64(dz, "dz")?;
    let n = dx.len().min(dy.len()).min(dz.len());
    let mut out = vec![0.0; n];
    without_gil(py, || {
        rust_dist2_ortho_diffs(&dx, &dy, &dz, bx, by, bz, &mut out)
    })?;
    if array {
        out_f64(py, out)
    } else {
        out.into_py_any(py)
    }
}

/// Drop shifted candidates `(ii, jj, shift)` whose squared distance
/// `|xyz[j] + H shift - xyz[i]|^2` is not strictly below `cut2`.
///
/// `shift` counts along `cell.a`, `cell.b`, and `cell.c`, also along a
/// negative edge. linkcell before 0.10.0 counts along the positive of such
/// an edge of a box, and before 0.7.0 it also misses pairs there. Beside such
/// a linkcell, `ValueError` is raised where pairs would be lost.
///
/// Returns a dictionary with keys `"i"`, `"j"`, `"shift"`, `"dist2"`, and
/// `"vector"` (empty when `want_vector=False`).
#[pyfunction]
#[pyo3(signature = (cell, xyz, ii, jj, shift, cut2, want_vector=false))]
#[allow(clippy::too_many_arguments)]
fn filter_shifted(
    py: Python<'_>,
    cell: &PyCell,
    xyz: &Bound<'_, PyAny>,
    ii: &Bound<'_, PyAny>,
    jj: &Bound<'_, PyAny>,
    shift: &Bound<'_, PyAny>,
    cut2: f64,
    want_vector: bool,
) -> PyResult<Py<PyAny>> {
    let ii = vec_u32(ii, "ii")?;
    let jj = vec_u32(jj, "jj")?;
    let shift = i32_triples(shift, "shift")?;
    let (inner, turned) = (cell.inner, cell.turned);
    let unfit = match turned.any() {
        true => linkcell::unfit(py)?,
        false => None,
    };
    let [a, b, c] = cell.rows();
    let edges = [a[0], b[1], c[2]];
    let mut out = FilterOut::default();
    // Mirrored atoms leave the shifts as they are, so none of them has to
    // be negated: `-i32::MIN` does not exist.
    let mut filter = |rows: &[[f64; 3]]| {
        let mirrored = turned.mirrored(rows);
        let rows = mirrored.as_deref().unwrap_or(rows);
        rust_filter_shifted(&inner, rows, &ii, &jj, &shift, cut2, want_vector, &mut out)?;
        if turned.any() {
            for v in &mut out.vector {
                *v = turned.mirror(*v);
            }
        }
        Ok(())
    };
    if let Some(b) = dlpack::borrow(xyz)? {
        let rows = b.rows_f64("xyz")?;
        without_gil(py, || filter(&rows))?;
        if let Some(linkcell) = &unfit {
            linkcell.check(edges, &rows, &ii, &jj, &shift, cut2)?;
        }
        drop(rows);
        drop(b);
    } else {
        let packed = triples(xyz, "xyz")?;
        without_gil(py, || filter(&packed))?;
        if let Some(linkcell) = &unfit {
            linkcell.check(edges, &packed, &ii, &jj, &shift, cut2)?;
        }
    }
    let dict = PyDict::new(py);
    if dlpack::have_numpy(py) {
        dict.set_item("i", dlpack::array_u32(py, out.i)?)?;
        dict.set_item("j", dlpack::array_u32(py, out.j)?)?;
        dict.set_item("shift", dlpack::array_rows_i32(py, out.shift)?)?;
        dict.set_item("dist2", dlpack::array_f64(py, out.dist2)?)?;
        dict.set_item("vector", dlpack::array_rows_f64(py, out.vector)?)?;
    } else {
        dict.set_item("i", out.i)?;
        dict.set_item("j", out.j)?;
        dict.set_item("shift", out.shift)?;
        dict.set_item("dist2", out.dist2)?;
        dict.set_item("vector", out.vector)?;
    }
    Ok(dict.into_any().unbind())
}

/// Mean position of each atom across the `beads` of a bead-major ring
/// polymer, inside the primary cell, which runs from the origin along
/// `cell.a`, `cell.b`, and `cell.c`, also along a negative edge.
///
/// Each bead counts at its image nearest to bead 0, for any cell shape.
/// An undecided image keeps the candidate the search kept.
#[pyfunction]
fn ring_centroid(
    py: Python<'_>,
    cell: &PyCell,
    beads: usize,
    xyz: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let turned = cell.turned;
    let centroid = |rows: &[[f64; 3]]| match turned.mirrored(rows) {
        None => rust_ring_centroid(&cell.inner, beads, rows),
        Some(rows) => {
            // Every edge points along its axis in the mirror.
            let [a, b, c] = cell.rows().map(|v| turned.mirror(v));
            let inner = RustCell::from_vectors(a, b, c, turned.mirror(cell.inner.origin()))?;
            let mut out = rust_ring_centroid(&inner, beads, &rows)?;
            for r in &mut out {
                *r = turned.mirror(*r);
            }
            Ok(out)
        }
    };
    if let Some(b) = dlpack::borrow(xyz)? {
        let rows = b.rows_f64("xyz")?;
        let out = without_gil(py, || centroid(&rows))?;
        drop(rows);
        drop(b);
        return out_rows_f64(py, out);
    }
    let packed = triples(xyz, "xyz")?;
    let out = without_gil(py, || centroid(&packed))?;
    out.into_py_any(py)
}

/// Enumerate every periodic image pair strictly inside `cutoff`.
///
/// `shift` counts along `cell.a`, `cell.b`, and `cell.c`, also along a
/// negative edge, and is zero along an open axis.
///
/// Returns a dictionary with keys `"i"`, `"j"`, `"shift"`, `"d"`, and `"dist2"`.
#[pyfunction]
#[pyo3(signature = (cell, periodic, xyz, cutoff, half=true))]
fn pairs_within_images(
    py: Python<'_>,
    cell: &PyCell,
    periodic: &Bound<'_, PyAny>,
    xyz: &Bound<'_, PyAny>,
    cutoff: f64,
    half: bool,
) -> PyResult<Py<PyAny>> {
    let periodic = bool3(periodic, "periodic")?;
    let (inner, turned) = (cell.inner, cell.turned);
    let images = |rows: &[[f64; 3]]| {
        let mut pairs = Vec::new();
        rust_pairs_within_images(&inner, periodic, rows, cutoff, half, &mut pairs)?;
        if turned.any() {
            for pair in &mut pairs {
                turned.image_pair(pair, half)?;
            }
        }
        Ok(pairs)
    };
    let pairs = if let Some(b) = dlpack::borrow(xyz)? {
        let rows = b.rows_f64("xyz")?;
        let pairs = without_gil(py, || images(&rows))?;
        drop(rows);
        drop(b);
        pairs
    } else {
        let packed = triples(xyz, "xyz")?;
        without_gil(py, || images(&packed))?
    };
    let n = pairs.len();
    let mut ii = Vec::with_capacity(n);
    let mut jj = Vec::with_capacity(n);
    let mut shifts = Vec::with_capacity(n);
    let mut ds = Vec::with_capacity(n);
    let mut dist2s = Vec::with_capacity(n);
    for p in pairs {
        ii.push(p.i);
        jj.push(p.j);
        shifts.push(p.shift);
        ds.push(p.d);
        dist2s.push(p.dist2);
    }
    let dict = PyDict::new(py);
    if dlpack::have_numpy(py) {
        dict.set_item("i", dlpack::array_i32(py, ii)?)?;
        dict.set_item("j", dlpack::array_i32(py, jj)?)?;
        dict.set_item("shift", dlpack::array_rows_i32(py, shifts)?)?;
        dict.set_item("d", dlpack::array_rows_f64(py, ds)?)?;
        dict.set_item("dist2", dlpack::array_f64(py, dist2s)?)?;
    } else {
        dict.set_item("i", ii)?;
        dict.set_item("j", jj)?;
        dict.set_item("shift", shifts)?;
        dict.set_item("d", ds)?;
        dict.set_item("dist2", dist2s)?;
    }
    Ok(dict.into_any().unbind())
}

/// True when `2 * cutoff >= width` on any periodic axis of `cell`.
#[pyfunction]
fn cutoff_exceeds_half_width(
    cell: &PyCell,
    periodic: &Bound<'_, PyAny>,
    cutoff: f64,
) -> PyResult<bool> {
    Ok(rust_cutoff_exceeds_half_width(
        &cell.inner,
        bool3(periodic, "periodic")?,
        cutoff,
    ))
}

/// Per-axis shell extents `ceil(cutoff / width)` for `periodic` axes.
#[pyfunction]
fn image_extents(cell: &PyCell, periodic: &Bound<'_, PyAny>, cutoff: f64) -> PyResult<[i32; 3]> {
    rust_image_extents(&cell.inner, bool3(periodic, "periodic")?, cutoff).map_err(map_err)
}

/// Drop self images (`i == j`) and collapse duplicate `(i, j)` pairs.
///
/// Takes a sequence of `(i, j)` integer pairs and returns sorted unique
/// pairs with `i != j`. Ordered pairs `(i, j)` and `(j, i)` are distinct.
#[pyfunction]
fn reduce_image_pairs(py: Python<'_>, pairs: Vec<(i32, i32)>) -> PyResult<Vec<(i32, i32)>> {
    let rows: Vec<[i32; 2]> = pairs.into_iter().map(|(i, j)| [i, j]).collect();
    let mut out = Vec::new();
    without_gil(py, || reduce_pairs(&rows, &mut out).map(|_| ()))?;
    Ok(out.into_iter().map(|p| (p[0], p[1])).collect())
}

#[pymodule]
fn _lib(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyCell>()?;
    m.add_class::<PyPartialCell>()?;
    m.add_class::<PyPeriodicSpace>()?;
    m.add_function(wrap_pyfunction!(cutoff_exceeds_half_width, m)?)?;
    m.add_function(wrap_pyfunction!(dist2_ortho_diffs, m)?)?;
    m.add_function(wrap_pyfunction!(filter_shifted, m)?)?;
    m.add_function(wrap_pyfunction!(image_extents, m)?)?;
    m.add_function(wrap_pyfunction!(pairs_within_images, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_image_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(ring_centroid, m)?)?;
    m.add_function(wrap_pyfunction!(simd_path, m)?)?;
    Ok(())
}
