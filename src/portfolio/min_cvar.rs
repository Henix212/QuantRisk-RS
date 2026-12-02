//! Minimum empirical CVaR portfolio via projected gradient on the simplex.

use crate::types::{MatF, QuantRiskError, Result, VecF};
use crate::utils::{
    check_confidence_level, check_non_empty_mat, check_positive_f64, check_positive_usize,
    project_simplex,
};

/// Long-only min historical CVaR weights (\(1^\top w = 1\), \(w \ge 0\)).
///
/// Uses projected subgradient descent on scenario returns (`T×N`):
/// gradient ≈ mean of asset returns in the left tail at level `1 - confidence_level`
/// (loss = −return), then [`project_simplex`].
pub fn min_cvar(
    returns: &MatF,
    confidence_level: f64,
    max_iter: usize,
    step: f64,
) -> Result<VecF> {
    check_non_empty_mat(returns, "returns")?;
    check_confidence_level(confidence_level)?;
    check_positive_usize(max_iter as u64, "max_iter")?;
    check_positive_f64(step, "step")?;

    let t = returns.nrows();
    let n = returns.ncols();
    if t < 2 {
        return Err(QuantRiskError::InvalidArgument(
            "min_cvar requires at least 2 return scenarios".into(),
        ));
    }

    let mut w = VecF::from_element(n, 1.0 / n as f64);
    let p_tail = 1.0 - confidence_level;
    let tail_n = ((p_tail * t as f64).ceil() as usize).max(1).min(t);

    for _ in 0..max_iter {
        // Portfolio PnL per scenario.
        let mut pnl: Vec<(f64, usize)> = (0..t)
            .map(|i| {
                let mut r = 0.0;
                for j in 0..n {
                    r += returns[(i, j)] * w[j];
                }
                (r, i)
            })
            .collect();
        pnl.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // Subgradient of CVaR (positive-loss) w.r.t. w: −mean{ r_t | t in tail }.
        let mut grad = VecF::zeros(n);
        for &(_, i) in pnl.iter().take(tail_n) {
            for j in 0..n {
                grad[j] -= returns[(i, j)] / tail_n as f64;
            }
        }
        let updated = &w - step * &grad;
        w = project_simplex(&updated)?;
    }

    Ok(w)
}
