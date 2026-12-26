//! linkcell before 0.10.0 counts image shifts along the positive of a
//! negative box edge, and this module along the edge itself.

use std::ffi::CString;
use std::sync::atomic::{AtomicBool, Ordering};

use pyo3::exceptions::PyRuntimeWarning;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The first release that counts along the edge that the caller gave.
const FIRST: (u32, u32) = (0, 10);

static WARNED: AtomicBool = AtomicBool::new(false);

/// The leading `major.minor` of a version such as `0.10.0rc1`.
fn major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// Warn once when an older linkcell is already imported. This never
/// imports it, and a version that cannot be read does not warn.
pub fn warn_if_older(py: Python<'_>) -> PyResult<()> {
    if WARNED.load(Ordering::Relaxed) {
        return Ok(());
    }
    let modules = py
        .import("sys")?
        .getattr("modules")?
        .cast_into::<PyDict>()?;
    let Some(linkcell) = modules.get_item("linkcell")? else {
        return Ok(());
    };
    let Ok(version) = linkcell
        .getattr("__version__")
        .and_then(|v| v.extract::<String>())
    else {
        return Ok(());
    };
    if major_minor(&version).is_none_or(|v| v >= FIRST) || WARNED.swap(true, Ordering::Relaxed) {
        return Ok(());
    }
    let text = CString::new(format!(
        "linkcell {version} counts shifts along the positive of a negative cell edge, and minimage {} \
         along the edge itself. With shifts from this linkcell, filter_shifted drops valid pairs. \
         Update linkcell to 0.10.0 or later.",
        env!("CARGO_PKG_VERSION")
    ))?;
    // Under an "error" filter the warning is an exception, and the next
    // call has to raise it again.
    PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &text, 1)
        .inspect_err(|_| WARNED.store(false, Ordering::Relaxed))
}
