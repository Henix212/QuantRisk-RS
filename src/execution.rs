//! Execution costs and optimal trading schedules.

use crate::constant::DEFAULT_TOLERANCE;
use crate::types::{Result, VecF};
use crate::utils::{check_non_negative_f64, check_positive_f64, check_positive_usize};

/// Linear temporary impact: \(\eta\,|q|\).
pub fn linear_impact(qty: f64, eta: f64) -> Result<f64> {
    check_non_negative_f64(eta, "eta")?;
    Ok(eta * qty.abs())
}

/// Square-root temporary impact: \(\eta\,\sigma\,\mathrm{sign}(q)\,\sqrt{|q|/\mathrm{ADV}}\).
pub fn sqrt_impact(qty: f64, eta: f64, vol: f64, adv: f64) -> Result<f64> {
    check_non_negative_f64(eta, "eta")?;
    check_positive_f64(vol, "vol")?;
    check_positive_f64(adv, "adv")?;
    Ok(eta * vol * qty.signum() * (qty.abs() / adv).sqrt())
}

/// Almgren–Chriss optimal liquidation schedule.
///
/// Inventory path
/// \(x(t) = x_0 \sinh(\kappa(T-t)) / \sinh(\kappa T)\) with
/// \(\kappa = \sqrt{\lambda\sigma^2 / \eta}\), sampled on `n_steps` intervals.
///
/// - `lambda == 0` → TWAP (linear unwind)
/// - `eta ≈ 0` with `lambda > 0` → front-load (liquidate in the first slice)
///
/// Linear permanent impact `gamma` does not affect the optimal *shape*; kept for API.
pub fn almgren_chriss(
    x0: f64,
    t_horizon: f64,
    n_steps: usize,
    sigma: f64,
    eta: f64,
    gamma: f64,
    lambda: f64,
) -> Result<(VecF, VecF)> {
    check_positive_f64(x0, "x0")?;
    check_positive_f64(t_horizon, "t_horizon")?;
    check_positive_usize(n_steps as u64, "n_steps")?;
    check_positive_f64(sigma, "sigma")?;
    check_non_negative_f64(eta, "eta")?;
    check_non_negative_f64(gamma, "gamma")?;
    check_non_negative_f64(lambda, "lambda")?;
    let _ = gamma;

    let n = n_steps;
    let tau = t_horizon / n as f64;
    let mut inventory = VecF::zeros(n + 1);

    if lambda == 0.0 {
        // TWAP
        for k in 0..=n {
            inventory[k] = x0 * (1.0 - k as f64 / n as f64);
        }
    } else if eta < DEFAULT_TOLERANCE {
        // No temporary impact cost → liquidate ASAP
        inventory[0] = x0;
    } else {
        let kappa = (lambda * sigma * sigma / eta).sqrt();
        let sinh_kt = (kappa * t_horizon).sinh();
        if sinh_kt.abs() < DEFAULT_TOLERANCE {
            for k in 0..=n {
                inventory[k] = x0 * (1.0 - k as f64 / n as f64);
            }
        } else {
            for k in 0..=n {
                let t_k = k as f64 * tau;
                inventory[k] = x0 * (kappa * (t_horizon - t_k)).sinh() / sinh_kt;
            }
            inventory[n] = 0.0;
        }
    }

    let mut trades = VecF::zeros(n);
    for k in 0..n {
        trades[k] = inventory[k] - inventory[k + 1];
    }

    Ok((inventory, trades))
}
