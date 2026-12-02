//! Equal risk contribution (ERC / risk parity) via multiplicative iteration.

use crate::risk::{component_contribution_risk, marginal_contribution_risk, portfolio_vol};
use crate::types::{MatF, QuantRiskError, Result, VecF};
use crate::utils::{
    check_non_empty_mat, check_positive_f64, check_positive_usize, check_square, normalize_weights,
};

/// Equal risk contribution weights: solve \(RC_i(w) = \sigma(w)/N\) with \(1^\top w = 1\).
///
/// Damped multiplicative update \(w_i \leftarrow w_i \cdot \bigl((\sigma/N)/RC_i\bigr)^{1/2}\),
/// then renormalize (avoids the classic equal-weight ↔ inverse-variance oscillation).
pub fn equal_risk_contribution(cov: &MatF, max_iter: usize, tol: f64) -> Result<VecF> {
    check_non_empty_mat(cov, "cov")?;
    check_square(cov)?;
    check_positive_usize(max_iter as u64, "max_iter")?;
    check_positive_f64(tol, "tol")?;

    let n = cov.nrows();
    let mut w = VecF::from_element(n, 1.0 / n as f64);
    const DAMP: f64 = 0.5; // exponent on (target / RC)

    for _ in 0..max_iter {
        let vol = portfolio_vol(&w, cov)?;
        let mcr = marginal_contribution_risk(&w, cov, vol)?;
        let rc = component_contribution_risk(&w, &mcr)?;
        let target = vol / n as f64;

        let mut max_err = 0.0_f64;
        let mut raw = VecF::zeros(n);
        for i in 0..n {
            let rc_i = rc[i];
            max_err = max_err.max((rc_i - target).abs());
            if rc_i.abs() < tol {
                return Err(QuantRiskError::InvalidArgument(
                    "risk contribution near zero; cannot update ERC weights".into(),
                ));
            }
            raw[i] = w[i] * (target / rc_i).powf(DAMP);
        }
        w = normalize_weights(&raw)?;
        if max_err < tol {
            return Ok(w);
        }
    }

    Ok(w)
}
