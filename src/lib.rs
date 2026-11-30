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
    m.add_function(wrap_pyfunction!(python::ping, m)?)?;
    m.add_function(wrap_pyfunction!(python::fail_demo, m)?)?;
    m.add_function(wrap_pyfunction!(python::portfolio_vol, m)?)?;
    m.add_function(wrap_pyfunction!(python::historical_var_cvar, m)?)?;
    m.add_function(wrap_pyfunction!(python::parametric_var_cvar, m)?)?;
    m.add_function(wrap_pyfunction!(python::marginal_contribution_risk, m)?)?;
    m.add_function(wrap_pyfunction!(python::component_contribution_risk, m)?)?;
    m.add_function(wrap_pyfunction!(python::max_drawdown, m)?)?;
    m.add_function(wrap_pyfunction!(python::downside_deviation, m)?)?;
    m.add_function(wrap_pyfunction!(python::sharpe_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(python::sortino_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(python::calmar_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(python::echo_vector, m)?)?;
    m.add_function(wrap_pyfunction!(python::echo_matrix, m)?)?;
    Ok(())
}
