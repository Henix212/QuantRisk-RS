//! Tests for `quantrisk_rs::monte_carlo` (Gaussian MC VaR / CVaR).

use quantrisk_rs::monte_carlo::monte_carlo_var_cvar;
use quantrisk_rs::risk::parametric_var_cvar;
use quantrisk_rs::types::{MatF, QuantRiskError, VecF};

#[test]
fn monte_carlo_mu_len_mismatch() {
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let mu = VecF::from_vec(vec![0.0]);
    let cov = MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04]);
    assert!(matches!(
        monte_carlo_var_cvar(&w, &mu, &cov, 1_000, 0.95),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn monte_carlo_cov_dim_mismatch() {
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let mu = VecF::from_vec(vec![0.0, 0.0]);
    let cov = MatF::from_row_slice(1, 1, &[0.04]);
    assert!(matches!(
        monte_carlo_var_cvar(&w, &mu, &cov, 1_000, 0.95),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn monte_carlo_zero_simulations() {
    let w = VecF::from_vec(vec![1.0]);
    let mu = VecF::from_vec(vec![0.0]);
    let cov = MatF::from_row_slice(1, 1, &[1.0]);
    assert!(matches!(
        monte_carlo_var_cvar(&w, &mu, &cov, 0, 0.95),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn monte_carlo_bad_confidence() {
    let w = VecF::from_vec(vec![1.0]);
    let mu = VecF::from_vec(vec![0.0]);
    let cov = MatF::from_row_slice(1, 1, &[1.0]);
    assert!(matches!(
        monte_carlo_var_cvar(&w, &mu, &cov, 1_000, 1.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn monte_carlo_not_spd() {
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let mu = VecF::from_vec(vec![0.0, 0.0]);
    // Symmetric but indefinite (neg. eigenvalue) → Cholesky fails.
    let cov = MatF::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 1.0]);
    assert!(matches!(
        monte_carlo_var_cvar(&w, &mu, &cov, 1_000, 0.95),
        Err(QuantRiskError::NotSpd)
    ));
}

#[test]
fn monte_carlo_matches_parametric_n1() {
    // N=1, μ=0, σ=1 → Gaussian MC should track parametric VaR/CVaR @ 95%.
    let w = VecF::from_vec(vec![1.0]);
    let mu = VecF::from_vec(vec![0.0]);
    let cov = MatF::from_row_slice(1, 1, &[1.0]);
    let (var, cvar) = monte_carlo_var_cvar(&w, &mu, &cov, 200_000, 0.95).unwrap();
    let (var_p, cvar_p) = parametric_var_cvar(0.0, 1.0, 0.95).unwrap();

    assert!(var >= 0.0);
    assert!(cvar >= var - 1e-12);
    assert!((var - var_p).abs() < 0.05, "var={var} parametric={var_p}");
    assert!((cvar - cvar_p).abs() < 0.08, "cvar={cvar} parametric={cvar_p}");
}

#[test]
fn monte_carlo_cvar_ge_var_multi_asset() {
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let mu = VecF::from_vec(vec![0.0004, 0.0004]);
    let cov = MatF::from_row_slice(2, 2, &[0.0004, 0.0001, 0.0001, 0.0004]);
    let (var, cvar) = monte_carlo_var_cvar(&w, &mu, &cov, 50_000, 0.99).unwrap();
    assert!(var >= 0.0);
    assert!(cvar >= var - 1e-12);
}
