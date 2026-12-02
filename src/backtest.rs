use crate::types::{BacktestResult, MatF, Result, VecF};
use crate::utils::{
    check_equal_ncols, check_indices_in_range, check_non_empty_mat, check_non_empty_slice,
    check_non_negative_f64, check_slice_len,
};

pub fn walk_forward(
    returns: &MatF,
    weights_schedule: &MatF,
    rebalance_index: &[usize],
    cost_bps: f64,
) -> Result<BacktestResult> {
    check_non_empty_mat(returns, "returns")?;
    check_non_empty_mat(weights_schedule, "weights_schedule")?;
    check_non_empty_slice(rebalance_index, "rebalance_index")?;
    check_non_negative_f64(cost_bps, "cost_bps")?;
    check_equal_ncols(returns, weights_schedule, "returns", "weights_schedule")?;
    check_slice_len(rebalance_index, weights_schedule.nrows(), "rebalance_index")?;
    check_indices_in_range(rebalance_index, returns.nrows(), "rebalance_index")?;

    let t_len = returns.nrows();
    let n = returns.ncols();
    let mut w = VecF::zeros(n);
    let mut pnl = Vec::with_capacity(t_len);
    let mut turnover = vec![0.0; t_len];
    let mut costs = vec![0.0; t_len];
    let mut next_reb = 0;

    for t in 0..t_len {
        let mut cost = 0.0;
        if next_reb < rebalance_index.len() && rebalance_index[next_reb] == t {
            let w_new = VecF::from_iterator(n, (0..n).map(|j| weights_schedule[(next_reb, j)]));
            let tau = 0.5 * (&w_new - &w).abs().sum();
            cost = tau * cost_bps / 10_000.0;
            turnover[t] = tau;
            costs[t] = cost;
            w = w_new;
            next_reb += 1;
        }
        let r_t = VecF::from_iterator(n, (0..n).map(|j| returns[(t, j)]));
        pnl.push(w.dot(&r_t) - cost);
    }

    Ok(BacktestResult {
        pnl: VecF::from_vec(pnl),
        turnover: VecF::from_vec(turnover),
        costs: VecF::from_vec(costs),
    })
}
