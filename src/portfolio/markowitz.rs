//! Mean-variance portfolio construction (closed-form, fully invested).

use crate::types::{MatF, Result, VecF};
use crate::utils::{
    check_len, check_non_empty_mat, check_non_empty_vec, check_square, normalize_weights, solve_spd,
};

/// Global minimum variance: \(w = \Sigma^{-1}\mathbf{1} / (\mathbf{1}^\top\Sigma^{-1}\mathbf{1})\).
pub fn global_min_variance(cov: &MatF) -> Result<VecF> {
    check_non_empty_mat(cov, "cov")?;
    check_square(cov)?;
    let ones = VecF::from_element(cov.nrows(), 1.0);
    let raw = solve_spd(cov, &ones)?;
    normalize_weights(&raw)
}

/// Tangency / max-Sharpe portfolio with \(r_f = 0\): \(w \propto \Sigma^{-1}\mu\), then \(1^\top w = 1\).
pub fn max_sharpe(mu: &VecF, cov: &MatF) -> Result<VecF> {
    check_non_empty_vec(mu)?;
    check_non_empty_mat(cov, "cov")?;
    check_square(cov)?;
    check_len(mu, cov.nrows(), "mu")?;
    let raw = solve_spd(cov, mu)?;
    normalize_weights(&raw)
}
