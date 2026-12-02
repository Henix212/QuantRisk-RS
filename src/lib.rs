pub mod backtest;
pub mod constant;
pub mod execution;
pub mod monte_carlo;
pub mod portfolio;
pub mod python;
pub mod risk;
pub mod stats;
pub mod types;
pub mod utils;

use pyo3::prelude::*;
pub use types::{MatF, QuantRiskError, Result, VecF};

/// Python extension entrypoint (`import quantrisk_rs`).
#[pymodule]
fn quantrisk_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register_module(m)
}

/// Test hook so integration tests can exercise the `#[pymodule]` entrypoint.
#[doc(hidden)]
pub fn load_pymodule_for_test(py: Python<'_>) -> Py<PyModule> {
    pyo3::wrap_pymodule!(crate::quantrisk_rs)(py)
}
