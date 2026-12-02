//! PyO3 / NumPy boundary: conversions and Python-facing functions.
//!
//! Keep pure numerics in other modules; this file only bridges to Python.

use crate::backtest;
use crate::execution;
use crate::monte_carlo;
use crate::portfolio::black_litterman;
use crate::portfolio::markowitz;
use crate::portfolio::min_cvar as min_cvar_mod;
use crate::portfolio::risk_parity;
use crate::risk;
use crate::types::{MatF, QuantRiskError, VecF};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Copy a 1-D NumPy array into an owned [`VecF`].
pub fn to_vecf(arr: &PyReadonlyArray1<'_, f64>) -> VecF {
    let view = arr.as_array();
    VecF::from_iterator(view.len(), view.iter().copied())
}

/// Copy a 2-D NumPy array into an owned [`MatF`] (row `i`, col `j`).
pub fn to_matf(arr: &PyReadonlyArray2<'_, f64>) -> MatF {
    let view = arr.as_array();
    let (nrows, ncols) = (view.nrows(), view.ncols());
    MatF::from_fn(nrows, ncols, |i, j| view[(i, j)])
}

/// Smoke-test function exposed to Python.
#[pyfunction]
pub fn ping() -> &'static str {
    "ok"
}

/// Demo that domain errors surface as Python `ValueError`.
#[pyfunction]
pub fn fail_demo() -> PyResult<()> {
    Err(QuantRiskError::InvalidArgument("demo".into()).into())
}

/// Portfolio volatility \(\sigma_p = \sqrt{w^\top \Sigma w}\).
#[pyfunction]
pub fn portfolio_vol(
    weights: PyReadonlyArray1<'_, f64>,
    cov: PyReadonlyArray2<'_, f64>,
) -> PyResult<f64> {
    let w = to_vecf(&weights);
    let sigma = to_matf(&cov);
    risk::portfolio_vol(&w, &sigma).map_err(Into::into)
}

/// Historical VaR and CVaR as `(var, cvar)` positive-loss figures.
#[pyfunction]
pub fn historical_var_cvar(
    returns: PyReadonlyArray1<'_, f64>,
    confidence_level: f64,
) -> PyResult<(f64, f64)> {
    let r = to_vecf(&returns);
    risk::historical_var_cvar(&r, confidence_level).map_err(Into::into)
}

/// Parametric (Gaussian) VaR and CVaR as `(var, cvar)` positive-loss figures.
#[pyfunction]
pub fn parametric_var_cvar(mean: f64, vol: f64, confidence_level: f64) -> PyResult<(f64, f64)> {
    risk::parametric_var_cvar(mean, vol, confidence_level).map_err(Into::into)
}

/// Monte Carlo (Gaussian Cholesky) VaR and CVaR as `(var, cvar)` positive-loss figures.
#[pyfunction]
pub fn monte_carlo_var_cvar(
    weights: PyReadonlyArray1<'_, f64>,
    mu: PyReadonlyArray1<'_, f64>,
    cov: PyReadonlyArray2<'_, f64>,
    n_simulations: usize,
    confidence_level: f64,
) -> PyResult<(f64, f64)> {
    let w = to_vecf(&weights);
    let m = to_vecf(&mu);
    let sigma = to_matf(&cov);
    monte_carlo::monte_carlo_var_cvar(&w, &m, &sigma, n_simulations, confidence_level)
        .map_err(Into::into)
}

/// Marginal contribution to risk: \(\Sigma w / \sigma\).
#[pyfunction]
pub fn marginal_contribution_risk<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray1<'_, f64>,
    cov: PyReadonlyArray2<'_, f64>,
    vol: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let w = to_vecf(&weights);
    let sigma = to_matf(&cov);
    let mcr = risk::marginal_contribution_risk(&w, &sigma, vol).map_err(Into::<PyErr>::into)?;
    Ok(mcr.as_slice().to_pyarray(py))
}

/// Component contribution to risk: \(w \odot \mathrm{MCR}\).
#[pyfunction]
pub fn component_contribution_risk<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray1<'_, f64>,
    mcr: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let w = to_vecf(&weights);
    let m = to_vecf(&mcr);
    let ccr = risk::component_contribution_risk(&w, &m).map_err(Into::<PyErr>::into)?;
    Ok(ccr.as_slice().to_pyarray(py))
}

/// Maximum drawdown (positive) from a periodic return series.
#[pyfunction]
pub fn max_drawdown(returns: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let r = to_vecf(&returns);
    risk::max_drawdown(&r).map_err(Into::into)
}

/// Downside deviation versus `target` (often 0).
#[pyfunction]
pub fn downside_deviation(returns: PyReadonlyArray1<'_, f64>, target: f64) -> PyResult<f64> {
    let r = to_vecf(&returns);
    risk::downside_deviation(&r, target).map_err(Into::into)
}

/// Annualized Sharpe ratio (risk-free = 0) from periodic mean and vol.
#[pyfunction]
pub fn sharpe_ratio(mean_return: f64, vol: f64) -> PyResult<f64> {
    risk::sharpe_ratio(mean_return, vol).map_err(Into::into)
}

/// Annualized Sortino ratio from periodic mean and downside vol.
#[pyfunction]
pub fn sortino_ratio(mean_return: f64, downside_vol: f64) -> PyResult<f64> {
    risk::sortino_ratio(mean_return, downside_vol).map_err(Into::into)
}

/// Annualized Calmar ratio from periodic mean and positive max drawdown.
#[pyfunction]
pub fn calmar_ratio(mean_return: f64, max_dd: f64) -> PyResult<f64> {
    risk::calmar_ratio(mean_return, max_dd).map_err(Into::into)
}

/// Global minimum-variance weights (fully invested, closed-form).
#[pyfunction]
pub fn global_min_variance<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sigma = to_matf(&cov);
    let w = markowitz::global_min_variance(&sigma).map_err(Into::<PyErr>::into)?;
    Ok(w.as_slice().to_pyarray(py))
}

/// Max-Sharpe / tangency weights (rf = 0, fully invested, closed-form).
#[pyfunction]
pub fn max_sharpe<'py>(
    py: Python<'py>,
    mu: PyReadonlyArray1<'_, f64>,
    cov: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let m = to_vecf(&mu);
    let sigma = to_matf(&cov);
    let w = markowitz::max_sharpe(&m, &sigma).map_err(Into::<PyErr>::into)?;
    Ok(w.as_slice().to_pyarray(py))
}

/// Equal risk contribution (ERC) weights.
#[pyfunction]
pub fn equal_risk_contribution<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<'_, f64>,
    max_iter: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sigma = to_matf(&cov);
    let w = risk_parity::equal_risk_contribution(&sigma, max_iter, tol)
        .map_err(Into::<PyErr>::into)?;
    Ok(w.as_slice().to_pyarray(py))
}

/// Equilibrium implied returns \(\pi = \delta \Sigma w_{\mathrm{mkt}}\).
#[pyfunction]
pub fn equilibrium_returns<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<'_, f64>,
    w_mkt: PyReadonlyArray1<'_, f64>,
    risk_aversion: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sigma = to_matf(&cov);
    let w = to_vecf(&w_mkt);
    let pi = black_litterman::equilibrium_returns(&sigma, &w, risk_aversion)
        .map_err(Into::<PyErr>::into)?;
    Ok(pi.as_slice().to_pyarray(py))
}

/// Black–Litterman posterior expected returns.
#[pyfunction]
pub fn black_litterman_returns<'py>(
    py: Python<'py>,
    pi: PyReadonlyArray1<'_, f64>,
    cov: PyReadonlyArray2<'_, f64>,
    p: PyReadonlyArray2<'_, f64>,
    q: PyReadonlyArray1<'_, f64>,
    omega: PyReadonlyArray2<'_, f64>,
    tau: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let pi_v = to_vecf(&pi);
    let sigma = to_matf(&cov);
    let p_m = to_matf(&p);
    let q_v = to_vecf(&q);
    let omega_m = to_matf(&omega);
    let mu = black_litterman::black_litterman_returns(&pi_v, &sigma, &p_m, &q_v, &omega_m, tau)
        .map_err(Into::<PyErr>::into)?;
    Ok(mu.as_slice().to_pyarray(py))
}

/// BL posterior means then max-Sharpe on `cov`.
#[pyfunction]
pub fn black_litterman_max_sharpe<'py>(
    py: Python<'py>,
    pi: PyReadonlyArray1<'_, f64>,
    cov: PyReadonlyArray2<'_, f64>,
    p: PyReadonlyArray2<'_, f64>,
    q: PyReadonlyArray1<'_, f64>,
    omega: PyReadonlyArray2<'_, f64>,
    tau: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let pi_v = to_vecf(&pi);
    let sigma = to_matf(&cov);
    let p_m = to_matf(&p);
    let q_v = to_vecf(&q);
    let omega_m = to_matf(&omega);
    let w = black_litterman::black_litterman_max_sharpe(&pi_v, &sigma, &p_m, &q_v, &omega_m, tau)
        .map_err(Into::<PyErr>::into)?;
    Ok(w.as_slice().to_pyarray(py))
}

/// Long-only min historical CVaR weights (projected gradient on the simplex).
#[pyfunction]
pub fn min_cvar<'py>(
    py: Python<'py>,
    returns: PyReadonlyArray2<'_, f64>,
    confidence_level: f64,
    max_iter: usize,
    step: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let r = to_matf(&returns);
    let w =
        min_cvar_mod::min_cvar(&r, confidence_level, max_iter, step).map_err(Into::<PyErr>::into)?;
    Ok(w.as_slice().to_pyarray(py))
}

/// Linear temporary impact: \(\eta\,|q|\).
#[pyfunction]
pub fn linear_impact(qty: f64, eta: f64) -> PyResult<f64> {
    execution::linear_impact(qty, eta).map_err(Into::into)
}

/// Square-root temporary impact: \(\eta\,\sigma\,\mathrm{sign}(q)\,\sqrt{|q|/\mathrm{ADV}}\).
#[pyfunction]
pub fn sqrt_impact(qty: f64, eta: f64, vol: f64, adv: f64) -> PyResult<f64> {
    execution::sqrt_impact(qty, eta, vol, adv).map_err(Into::into)
}

/// Almgren–Chriss schedule as dict `inventory` (N+1) and `trades` (N).
#[pyfunction]
pub fn almgren_chriss<'py>(
    py: Python<'py>,
    x0: f64,
    t_horizon: f64,
    n_steps: usize,
    sigma: f64,
    eta: f64,
    gamma: f64,
    lambda: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (inventory, trades) =
        execution::almgren_chriss(x0, t_horizon, n_steps, sigma, eta, gamma, lambda)
            .map_err(Into::<PyErr>::into)?;
    let dict = PyDict::new(py);
    dict.set_item("inventory", inventory.as_slice().to_pyarray(py))?;
    dict.set_item("trades", trades.as_slice().to_pyarray(py))?;
    Ok(dict)
}

/// Walk-forward backtest with linear transaction costs (bps).
///
/// Returns a dict with NumPy arrays `pnl`, `turnover`, `costs` (each length T).
#[pyfunction]
pub fn walk_forward<'py>(
    py: Python<'py>,
    returns: PyReadonlyArray2<'_, f64>,
    weights_schedule: PyReadonlyArray2<'_, f64>,
    rebalance_index: PyReadonlyArray1<'_, i64>,
    cost_bps: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let r = to_matf(&returns);
    let w = to_matf(&weights_schedule);
    let idx: Vec<usize> = rebalance_index
        .as_array()
        .iter()
        .map(|&i| {
            if i < 0 {
                Err(QuantRiskError::InvalidArgument(
                    "rebalance_index entries must be non-negative".into(),
                ))
            } else {
                Ok(i as usize)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let out = backtest::walk_forward(&r, &w, &idx, cost_bps).map_err(Into::<PyErr>::into)?;
    let dict = PyDict::new(py);
    dict.set_item("pnl", out.pnl.as_slice().to_pyarray(py))?;
    dict.set_item("turnover", out.turnover.as_slice().to_pyarray(py))?;
    dict.set_item("costs", out.costs.as_slice().to_pyarray(py))?;
    Ok(dict)
}

/// Echo helpers used to verify NumPy ↔ nalgebra round-trips in smoke tests.
#[pyfunction]
pub fn echo_vector<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'_, f64>,
) -> Bound<'py, PyArray1<f64>> {
    to_vecf(&values).as_slice().to_pyarray(py)
}

#[pyfunction]
pub fn echo_matrix<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'_, f64>,
) -> Bound<'py, PyArray2<f64>> {
    to_matf(&values).to_pyarray(py)
}

/// Register all `#[pyfunction]` exports on the extension module.
pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    m.add_function(wrap_pyfunction!(fail_demo, m)?)?;
    m.add_function(wrap_pyfunction!(portfolio_vol, m)?)?;
    m.add_function(wrap_pyfunction!(historical_var_cvar, m)?)?;
    m.add_function(wrap_pyfunction!(parametric_var_cvar, m)?)?;
    m.add_function(wrap_pyfunction!(monte_carlo_var_cvar, m)?)?;
    m.add_function(wrap_pyfunction!(marginal_contribution_risk, m)?)?;
    m.add_function(wrap_pyfunction!(component_contribution_risk, m)?)?;
    m.add_function(wrap_pyfunction!(max_drawdown, m)?)?;
    m.add_function(wrap_pyfunction!(downside_deviation, m)?)?;
    m.add_function(wrap_pyfunction!(sharpe_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(sortino_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(calmar_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(global_min_variance, m)?)?;
    m.add_function(wrap_pyfunction!(max_sharpe, m)?)?;
    m.add_function(wrap_pyfunction!(equal_risk_contribution, m)?)?;
    m.add_function(wrap_pyfunction!(equilibrium_returns, m)?)?;
    m.add_function(wrap_pyfunction!(black_litterman_returns, m)?)?;
    m.add_function(wrap_pyfunction!(black_litterman_max_sharpe, m)?)?;
    m.add_function(wrap_pyfunction!(min_cvar, m)?)?;
    m.add_function(wrap_pyfunction!(linear_impact, m)?)?;
    m.add_function(wrap_pyfunction!(sqrt_impact, m)?)?;
    m.add_function(wrap_pyfunction!(almgren_chriss, m)?)?;
    m.add_function(wrap_pyfunction!(walk_forward, m)?)?;
    m.add_function(wrap_pyfunction!(echo_vector, m)?)?;
    m.add_function(wrap_pyfunction!(echo_matrix, m)?)?;
    Ok(())
}
