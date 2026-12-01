//! Portfolio risk metrics: volatility, VaR / CVaR, risk contributions,
//! drawdown, and annualized performance ratios (Sharpe, Sortino, Calmar).

use crate::types::*;
use crate::utils::{
    annualize_mean, annualize_vol, check_confidence_level, check_equal_len_vector,
    check_non_empty_vec, check_positive_f64, check_weights_cov,
};

/// Portfolio volatility \(\sigma_p = \sqrt{w^\top \Sigma w}\).
pub fn portfolio_vol(w: &VecF, cov: &MatF) -> Result<f64> {
    check_weights_cov(w, cov)?;
    let variance = w.dot(&(cov * w)); // wᵀ (Σ w)
    Ok(variance.sqrt())
}

/// Historical VaR and CVaR from a periodic return / PnL series.
///
/// Sorts ascending, takes the empirical left-tail quantile at `1 - confidence_level`,
/// and reports both as **positive loss** figures:
/// - VaR = `-q`
/// - CVaR = `-mean{ r | r ≤ q }`
pub fn historical_var_cvar(returns: &VecF, confidence_level: f64) -> Result<(f64, f64)> {
    check_non_empty_vec(returns)?;
    check_confidence_level(confidence_level)?;

    let mut sorted: Vec<f64> = returns.iter().copied().collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let n = sorted.len();
    let p = 1.0 - confidence_level;
    let idx = ((p * n as f64).ceil() as usize).saturating_sub(1).min(n - 1);
    let q = sorted[idx];

    let tail_n = idx + 1;
    let tail_mean = sorted.iter().take(tail_n).sum::<f64>() / tail_n as f64;
    Ok((-q, -tail_mean))
}

/// Parametric (Gaussian) VaR and CVaR from periodic mean and volatility.
///
/// With \(R \sim \mathcal{N}(\mu, \sigma^2)\) and left-tail probability
/// \(p = 1 - \alpha\), \(z = \Phi^{-1}(p)\):
/// - \(\mathrm{VaR} = -(\mu + \sigma z)\)
/// - \(\mathrm{CVaR} = -\mu + \sigma\,\phi(z) / p\)
///
/// Both reported as **positive loss**.
pub fn parametric_var_cvar(mean: f64, vol: f64, confidence_level: f64) -> Result<(f64, f64)> {
    check_positive_f64(vol, "vol")?;
    check_confidence_level(confidence_level)?;

    let p = 1.0 - confidence_level;
    let z = norm_inv(p);
    let var = -(mean + vol * z);
    let phi = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let cvar = -mean + vol * phi / p;
    Ok((var, cvar))
}

/// Marginal contribution to risk per asset: \(\mathrm{MCR} = \Sigma w / \sigma\).
pub fn marginal_contribution_risk(w: &VecF, cov: &MatF, vol: f64) -> Result<VecF> {
    check_weights_cov(w, cov)?;
    check_positive_f64(vol, "Volatility")?;
    Ok((cov * w) / vol)
}

/// Component contribution to risk: \(\mathrm{CCR}_i = w_i \cdot \mathrm{MCR}_i\).
///
/// Sums to portfolio volatility when `mcr` comes from [`marginal_contribution_risk`].
pub fn component_contribution_risk(w: &VecF, mcr: &VecF) -> Result<VecF> {
    check_non_empty_vec(w)?;
    check_equal_len_vector(w, mcr)?;
    Ok(w.component_mul(mcr))
}

/// Maximum drawdown (positive) from a periodic return series.
///
/// Builds a unit-start equity curve \(E_t = \prod(1+r_i)\), then
/// \(\mathrm{MDD} = \max_t (1 - E_t / \mathrm{peak}_t)\).
pub fn max_drawdown(returns: &VecF) -> Result<f64> {
    check_non_empty_vec(returns)?;

    let mut equity = 1.0;
    let mut peak = 1.0;
    let mut max_dd = 0.0;
    for &r in returns.iter() {
        equity *= 1.0 + r;
        if equity > peak {
            peak = equity;
        }
        let dd = 1.0 - equity / peak;
        if dd > max_dd {
            max_dd = dd;
        }
    }
    Ok(max_dd)
}

/// Downside deviation vs `target` (often 0): \(\sqrt{\mathbb{E}[\min(r - \tau, 0)^2]}\).
pub fn downside_deviation(returns: &VecF, target: f64) -> Result<f64> {
    check_non_empty_vec(returns)?;
    let n = returns.len() as f64;
    let sum_sq = returns
        .iter()
        .map(|&r| {
            let d = (r - target).min(0.0);
            d * d
        })
        .sum::<f64>();
    Ok((sum_sq / n).sqrt())
}

/// Annualized Sharpe ratio (risk-free rate = 0): \(\mu_{\mathrm{ann}} / \sigma_{\mathrm{ann}}\).
///
/// `mean_return` and `vol` are **periodic** (e.g. daily); both are annualized via
/// [`annualize_mean`] / [`annualize_vol`].
pub fn sharpe_ratio(mean_return: f64, vol: f64) -> Result<f64> {
    check_positive_f64(vol, "vol")?;
    let mu_ann = annualize_mean(mean_return);
    let sigma_ann = annualize_vol(vol);
    Ok(mu_ann / sigma_ann)
}

/// Annualized Sortino ratio: \(\mu_{\mathrm{ann}} / \sigma_{\mathrm{down,ann}}\).
///
/// `mean_return` and `downside_vol` are periodic; downside vol is typically from
/// [`downside_deviation`].
pub fn sortino_ratio(mean_return: f64, downside_vol: f64) -> Result<f64> {
    check_positive_f64(downside_vol, "downside_vol")?;
    let mu_ann = annualize_mean(mean_return);
    let dd_ann = annualize_vol(downside_vol);
    Ok(mu_ann / dd_ann)
}

/// Annualized Calmar ratio: \(\mu_{\mathrm{ann}} / \mathrm{MDD}\).
///
/// `mean_return` is periodic; `max_dd` is the positive max drawdown (not annualized).
pub fn calmar_ratio(mean_return: f64, max_dd: f64) -> Result<f64> {
    check_positive_f64(max_dd, "max_drawdown")?;
    let mu_ann = annualize_mean(mean_return);
    Ok(mu_ann / max_dd)
}

/// Approximate \(\Phi^{-1}(p)\) (Acklam, rational minimax).
fn norm_inv(p: f64) -> f64 {
    // Coefficients for central region.
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    // Coefficients for tails.
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        return (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0);
    }
    let q = (-2.0 * (1.0 - p).ln()).sqrt();
    -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
        / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
}

/// Test hook for Acklam edge branches (not part of the public desk API).
#[doc(hidden)]
pub fn norm_inv_for_test(p: f64) -> f64 {
    norm_inv(p)
}
