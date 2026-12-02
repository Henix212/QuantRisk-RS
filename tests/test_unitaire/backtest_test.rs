//! Tests for `quantrisk_rs::backtest` (walk-forward + transaction costs).

use quantrisk_rs::backtest::walk_forward;
use quantrisk_rs::types::{MatF, QuantRiskError};

#[test]
fn walk_forward_nominal() {
    // T=3, N=2, one rebalance at t=0, cost_bps=10.
    let returns = MatF::from_row_slice(3, 2, &[0.01, 0.02, 0.0, 0.0, -0.01, 0.01]);
    let weights = MatF::from_row_slice(1, 2, &[0.6, 0.4]);
    let rebalance = [0usize];

    let out = walk_forward(&returns, &weights, &rebalance, 10.0).unwrap();

    // tau = 0.5 * (|0.6| + |0.4|) = 0.5; cost = 0.5 * 10 / 1e4 = 5e-4
    assert!((out.turnover[0] - 0.5).abs() < 1e-12);
    assert!((out.costs[0] - 5e-4).abs() < 1e-12);
    assert!((out.pnl[0] - (0.014 - 5e-4)).abs() < 1e-12);
    assert!((out.pnl[1] - 0.0).abs() < 1e-12);
    assert!((out.pnl[2] - (-0.002)).abs() < 1e-12);
    assert!((out.turnover[1] - 0.0).abs() < 1e-12);
    assert!((out.costs[2] - 0.0).abs() < 1e-12);
}

#[test]
fn walk_forward_zero_cost() {
    let returns = MatF::from_row_slice(3, 2, &[0.01, 0.02, 0.0, 0.0, -0.01, 0.01]);
    let weights = MatF::from_row_slice(1, 2, &[0.6, 0.4]);
    let rebalance = [0usize];

    let out = walk_forward(&returns, &weights, &rebalance, 0.0).unwrap();

    assert!((out.turnover[0] - 0.5).abs() < 1e-12);
    assert!((out.costs[0] - 0.0).abs() < 1e-12);
    assert!((out.pnl[0] - 0.014).abs() < 1e-12);
    assert!((out.pnl[2] - (-0.002)).abs() < 1e-12);
}

#[test]
fn walk_forward_ncols_mismatch() {
    let returns = MatF::from_row_slice(2, 2, &[0.01, 0.02, 0.0, 0.0]);
    let weights = MatF::from_row_slice(1, 3, &[0.5, 0.3, 0.2]);
    let rebalance = [0usize];
    assert!(matches!(
        walk_forward(&returns, &weights, &rebalance, 0.0),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn walk_forward_index_out_of_range() {
    let returns = MatF::from_row_slice(2, 2, &[0.01, 0.02, 0.0, 0.0]);
    let weights = MatF::from_row_slice(1, 2, &[0.5, 0.5]);
    let rebalance = [2usize]; // T=2 → valid indices are 0..2
    assert!(matches!(
        walk_forward(&returns, &weights, &rebalance, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn walk_forward_rebalance_len_mismatch() {
    let returns = MatF::from_row_slice(2, 2, &[0.01, 0.02, 0.0, 0.0]);
    let weights = MatF::from_row_slice(1, 2, &[0.5, 0.5]);
    let rebalance = [0usize, 1usize]; // len 2 ≠ weights.nrows()=1
    assert!(matches!(
        walk_forward(&returns, &weights, &rebalance, 0.0),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}
