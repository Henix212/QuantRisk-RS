//! Black–Litterman posterior expected returns and tangency weights.

use crate::portfolio::markowitz::max_sharpe;
use crate::types::{MatF, Result, VecF};
use crate::utils::{
    check_len, check_non_empty_mat, check_non_empty_vec, check_positive_f64, check_shape,
    check_square, check_weights_cov, inv_spd, normalize_weights,
};

/// Equilibrium (implied) returns \(\pi = \delta\,\Sigma w_{\mathrm{mkt}}\).
pub fn equilibrium_returns(cov: &MatF, w_mkt: &VecF, risk_aversion: f64) -> Result<VecF> {
    check_weights_cov(w_mkt, cov)?;
    check_positive_f64(risk_aversion, "risk_aversion")?;
    Ok(cov * w_mkt * risk_aversion)
}

/// Black–Litterman posterior means
/// \(\mu = \bigl[(\tau\Sigma)^{-1} + P^\top\Omega^{-1}P\bigr]^{-1}
/// \bigl[(\tau\Sigma)^{-1}\pi + P^\top\Omega^{-1}Q\bigr]\).
///
/// - `pi`: prior / equilibrium returns (length N)
/// - `p`: pick matrix (K×N)
/// - `q`: view returns (length K)
/// - `omega`: view uncertainty (K×K, SPD)
/// - `tau`: scalar uncertainty on the prior covariance
pub fn black_litterman_returns(
    pi: &VecF,
    cov: &MatF,
    p: &MatF,
    q: &VecF,
    omega: &MatF,
    tau: f64,
) -> Result<VecF> {
    check_non_empty_vec(pi)?;
    check_non_empty_mat(cov, "cov")?;
    check_square(cov)?;
    check_len(pi, cov.nrows(), "pi")?;
    check_positive_f64(tau, "tau")?;

    let n = cov.nrows();
    let k = p.nrows();
    check_shape(p, k, n, "P")?;
    check_len(q, k, "q")?;
    check_shape(omega, k, k, "omega")?;

    let tau_sigma = cov * tau;
    let tau_sigma_inv = inv_spd(&tau_sigma)?;
    let omega_inv = inv_spd(omega)?;

    // A = (τΣ)^{-1} + Pᵀ Ω^{-1} P
    let a = &tau_sigma_inv + p.transpose() * &omega_inv * p;
    // b = (τΣ)^{-1} π + Pᵀ Ω^{-1} Q
    let b = &tau_sigma_inv * pi + p.transpose() * &omega_inv * q;

    let a_inv = inv_spd(&a)?;
    Ok(a_inv * b)
}

/// BL posterior means then fully-invested max-Sharpe (`rf = 0`) on `cov`.
pub fn black_litterman_max_sharpe(
    pi: &VecF,
    cov: &MatF,
    p: &MatF,
    q: &VecF,
    omega: &MatF,
    tau: f64,
) -> Result<VecF> {
    let mu = black_litterman_returns(pi, cov, p, q, omega, tau)?;
    max_sharpe(&mu, cov)
}

/// Convenience: market-cap weights → equilibrium π → BL → max-Sharpe.
pub fn black_litterman_from_market(
    cov: &MatF,
    w_mkt: &VecF,
    risk_aversion: f64,
    p: &MatF,
    q: &VecF,
    omega: &MatF,
    tau: f64,
) -> Result<VecF> {
    let w = normalize_weights(w_mkt)?;
    let pi = equilibrium_returns(cov, &w, risk_aversion)?;
    black_litterman_max_sharpe(&pi, cov, p, q, omega, tau)
}
