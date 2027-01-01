//! Shifts from a linkcell that does not count along a negative box edge.
//!
//! linkcell 0.7 to 0.9 counts image shifts along the positive of such an
//! edge, and this module along the edge itself. Before 0.7 it also misses
//! pairs across the edge. The imported linkcell is asked for one pair, so
//! what counts is how it is built and not the version it reports.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::dlpack;

/// The first release that counts along the edge that the caller gave.
const FIRST: (u32, u32) = (0, 10);

/// How a linkcell lists a pair across a negative box edge.
#[derive(Clone, Copy, PartialEq)]
enum Across {
    /// With the shift along the edge itself.
    Edge,
    /// With the shift along the positive of the edge.
    Positive,
    /// Not at all, or with neither of the two shifts.
    Missing,
}

/// An imported linkcell whose shifts do not fit a box with a negative edge.
pub struct Unfit {
    across: Across,
    version: String,
}

/// The leading `major.minor` of a version such as `0.10.0rc1`.
fn major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// The pair of two atoms one length apart across an edge of -10.
fn probe(py: Python<'_>, pairs_within: &Bound<'_, PyAny>) -> PyResult<Across> {
    let atoms = dlpack::producer_rows_f64(py, vec![[-0.5, 5.0, 5.0], [-9.5, 5.0, 5.0]])?;
    let cell = [[-10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    let cell = dlpack::producer_rows_f64(py, cell.to_vec())?;
    let found = pairs_within.call1((atoms, cell, 2.0))?;
    let column = |k: usize| -> PyResult<dlpack::Borrowed> {
        dlpack::borrow(&found.get_item(k)?)?
            .ok_or_else(|| PyValueError::new_err("pairs_within did not return DLPack arrays"))
    };
    let (first, shift) = (column(0)?, column(2)?);
    let (first, shift) = (first.integers("i")?, shift.rows_u32("S")?);
    let row = first.iter().zip(shift.iter()).find(|(i, _)| **i == 0);
    Ok(match row.map(|(_, s)| s.map(|x| x as i32)) {
        Some([-1, 0, 0]) => Across::Edge,
        Some([1, 0, 0]) => Across::Positive,
        _ => Across::Missing,
    })
}

/// The linkcell that is already imported, where its shifts do not fit a box
/// with a negative edge. This never imports it.
pub fn unfit(py: Python<'_>) -> PyResult<Option<Unfit>> {
    let modules = py
        .import("sys")?
        .getattr("modules")?
        .cast_into::<PyDict>()?;
    let Some(linkcell) = modules.get_item("linkcell")? else {
        return Ok(None);
    };
    // Before its first pair list, linkcell gave no shifts.
    let Ok(pairs_within) = linkcell.getattr("pairs_within") else {
        return Ok(None);
    };
    let version = linkcell
        .getattr("__version__")
        .and_then(|v| v.extract::<String>())
        .unwrap_or_default();
    // A linkcell that takes the question in another form goes by its version.
    let across = probe(py, &pairs_within).unwrap_or_else(|_| match major_minor(&version) {
        Some(v) if v < FIRST => Across::Positive,
        _ => Across::Edge,
    });
    Ok((across != Across::Edge).then_some(Unfit { across, version }))
}

impl Unfit {
    /// `ValueError` where the pairs below `cut2` would be wrong.
    ///
    /// `edges` are those of the box, negative ones included. The candidates
    /// can also come from another search, so shifts that fit are let through.
    pub fn check(
        &self,
        edges: [f64; 3],
        xyz: &[[f64; 3]],
        ii: &[u32],
        jj: &[u32],
        shift: &[[i32; 3]],
        cut2: f64,
    ) -> PyResult<()> {
        let wrong = match self.across {
            Across::Edge => return Ok(()),
            Across::Positive if !along_positives(edges, xyz, ii, jj, shift, cut2) => return Ok(()),
            Across::Positive => "counts shifts along the positive of a negative cell edge",
            // Nothing in the candidates shows that some are not there.
            Across::Missing => "misses pairs across a negative cell edge",
        };
        Err(PyValueError::new_err(format!(
            "filter_shifted needs linkcell {}.{}.0 or later for this cell. The imported linkcell \
             {} {wrong}, so valid pairs would be lost. Update linkcell.",
            FIRST.0, FIRST.1, self.version
        )))
    }
}

/// Whether the shifts count along the positive of each negative edge, and a
/// pair below `cut2` depends on it.
///
/// A search returns every image below its cutoff. If the shifts are read the
/// right way, none lies beyond that cutoff. Read the other way, either some do,
/// or the same images come back in another order and no pair is lost. So the
/// reading whose farthest candidate is nearer is the right one.
fn along_positives(
    edges: [f64; 3],
    xyz: &[[f64; 3]],
    ii: &[u32],
    jj: &[u32],
    shift: &[[i32; 3]],
    cut2: f64,
) -> bool {
    let (mut given, mut turned, mut matters) = (0.0_f64, 0.0_f64, false);
    for ((&i, &j), s) in ii.iter().zip(jj).zip(shift) {
        let (p, q) = (xyz[i as usize], xyz[j as usize]);
        let (mut a2, mut b2, mut across) = (0.0, 0.0, false);
        for k in 0..3 {
            let (d, step) = (q[k] - p[k], f64::from(s[k]) * edges[k]);
            let negative = edges[k] < 0.0;
            let (a, b) = (d + step, if negative { d - step } else { d + step });
            a2 += a * a;
            b2 += b * b;
            across |= negative && s[k] != 0;
        }
        given = given.max(a2);
        turned = turned.max(b2);
        matters |= across && (a2 < cut2 || b2 < cut2);
    }
    // The two are equal up to rounding where the images are the same.
    matters && given > turned * (1.0 + 1e-9)
}
