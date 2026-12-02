//! Tests for `quantrisk_rs::portfolio::markowitz` (GMV, max Sharpe).

use quantrisk_rs::portfolio::markowitz::{global_min_variance, max_sharpe};
use quantrisk_rs::types::{MatF, QuantRiskError, VecF};

#[test]
fn gmv_equal_vol_uncorrelated() {
    let cov = MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04]);
    let w = global_min_variance(&cov).unwrap();
    assert!((w[0] - 0.5).abs() < 1e-12);
    assert!((w[1] - 0.5).abs() < 1e-12);
    assert!((w.sum() - 1.0).abs() < 1e-12);
}

#[test]
fn gmv_lower_vol_gets_more_weight() {
    // σ₁²=0.01, σ₂²=0.04 → GMV ∝ 1/σ² → w ≈ [0.8, 0.2]
    let cov = MatF::from_row_slice(2, 2, &[0.01, 0.0, 0.0, 0.04]);
    let w = global_min_variance(&cov).unwrap();
    assert!((w[0] - 0.8).abs() < 1e-12);
    assert!((w[1] - 0.2).abs() < 1e-12);
}

#[test]
fn gmv_not_spd() {
    let cov = MatF::from_row_slice(2, 2, &[1.0, 2.0, 0.0, 1.0]);
    assert!(matches!(
        global_min_variance(&cov),
        Err(QuantRiskError::NotSpd)
    ));
}

#[test]
fn gmv_empty() {
    let cov = MatF::zeros(0, 0);
    assert!(matches!(
        global_min_variance(&cov),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn max_sharpe_prefers_higher_mu() {
    let mu = VecF::from_vec(vec![0.10, 0.05]);
    let cov = MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04]);
    let w = max_sharpe(&mu, &cov).unwrap();
    assert!(w[0] > w[1]);
    assert!((w.sum() - 1.0).abs() < 1e-12);
}

#[test]
fn max_sharpe_known_weights() {
    // Σ diag(0.04,0.04), μ=[0.10,0.05] → Σ^{-1}μ = [2.5, 1.25] → w = [2/3, 1/3]
    let mu = VecF::from_vec(vec![0.10, 0.05]);
    let cov = MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04]);
    let w = max_sharpe(&mu, &cov).unwrap();
    assert!((w[0] - 2.0 / 3.0).abs() < 1e-12);
    assert!((w[1] - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn max_sharpe_dim_mismatch() {
    let mu = VecF::from_vec(vec![0.10]);
    let cov = MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04]);
    assert!(matches!(
        max_sharpe(&mu, &cov),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}
