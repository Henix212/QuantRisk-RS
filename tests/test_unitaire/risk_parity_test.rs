//! Tests for equal risk contribution / risk parity.

use quantrisk_rs::portfolio::risk_parity::equal_risk_contribution;
use quantrisk_rs::risk::{component_contribution_risk, marginal_contribution_risk, portfolio_vol};
use quantrisk_rs::types::{MatF, QuantRiskError};

#[test]
fn erc_two_asset_uncorrelated_equal_vol() {
    let cov = MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04]);
    let w = equal_risk_contribution(&cov, 200, 1e-10).unwrap();
    assert!((w[0] - 0.5).abs() < 1e-8);
    assert!((w[1] - 0.5).abs() < 1e-8);
    assert!((w.sum() - 1.0).abs() < 1e-10);
}

#[test]
fn erc_lower_vol_gets_more_weight() {
    // Uncorrelated: ERC ⇒ w ∝ 1/σ → [2/3, 1/3] for σ=(0.1, 0.2)
    let cov = MatF::from_row_slice(2, 2, &[0.01, 0.0, 0.0, 0.04]);
    let w = equal_risk_contribution(&cov, 500, 1e-12).unwrap();
    assert!((w[0] - 2.0 / 3.0).abs() < 1e-6);
    assert!((w[1] - 1.0 / 3.0).abs() < 1e-6);
    assert!((w.sum() - 1.0).abs() < 1e-10);

    let vol = portfolio_vol(&w, &cov).unwrap();
    let mcr = marginal_contribution_risk(&w, &cov, vol).unwrap();
    let rc = component_contribution_risk(&w, &mcr).unwrap();
    assert!((rc[0] - rc[1]).abs() < 1e-6);
}

#[test]
fn erc_empty_cov() {
    let cov = MatF::zeros(0, 0);
    assert!(matches!(
        equal_risk_contribution(&cov, 10, 1e-8),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn erc_bad_tol() {
    let cov = MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04]);
    assert!(matches!(
        equal_risk_contribution(&cov, 10, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}
