//! Tests for Black–Litterman posterior returns / max-Sharpe.

use quantrisk_rs::portfolio::black_litterman::{
    black_litterman_from_market, black_litterman_max_sharpe, black_litterman_returns,
    equilibrium_returns,
};
use quantrisk_rs::types::{MatF, QuantRiskError, VecF};

fn demo_cov() -> MatF {
    MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04])
}

#[test]
fn equilibrium_returns_ok() {
    let cov = demo_cov();
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let pi = equilibrium_returns(&cov, &w, 2.5).unwrap();
    // π = 2.5 * Σ w = 2.5 * [0.02, 0.02]
    assert!((pi[0] - 0.05).abs() < 1e-12);
    assert!((pi[1] - 0.05).abs() < 1e-12);
}

#[test]
fn bl_no_views_recovers_prior() {
    // K=0 degenerate — use a tiny-confidence absolute view matching π instead:
    // With very large Ω, posterior ≈ prior.
    let cov = demo_cov();
    let pi = VecF::from_vec(vec![0.08, 0.04]);
    let p = MatF::from_row_slice(1, 2, &[1.0, 0.0]);
    let q = VecF::from_vec(vec![0.08]);
    let omega = MatF::from_row_slice(1, 1, &[1e6]);
    let mu = black_litterman_returns(&pi, &cov, &p, &q, &omega, 0.05).unwrap();
    assert!((mu[0] - pi[0]).abs() < 1e-3);
    assert!((mu[1] - pi[1]).abs() < 1e-3);
}

#[test]
fn bl_bullish_view_raises_asset0() {
    let cov = demo_cov();
    let pi = VecF::from_vec(vec![0.05, 0.05]);
    let p = MatF::from_row_slice(1, 2, &[1.0, 0.0]);
    let q = VecF::from_vec(vec![0.15]);
    let omega = MatF::from_row_slice(1, 1, &[1e-4]);
    let mu = black_litterman_returns(&pi, &cov, &p, &q, &omega, 0.05).unwrap();
    assert!(mu[0] > pi[0]);
    assert!(mu[0] > mu[1]);
}

#[test]
fn bl_max_sharpe_sums_to_one() {
    let cov = demo_cov();
    let pi = VecF::from_vec(vec![0.05, 0.05]);
    let p = MatF::from_row_slice(1, 2, &[1.0, -1.0]);
    let q = VecF::from_vec(vec![0.02]);
    let omega = MatF::from_row_slice(1, 1, &[1e-3]);
    let w = black_litterman_max_sharpe(&pi, &cov, &p, &q, &omega, 0.05).unwrap();
    assert!((w.sum() - 1.0).abs() < 1e-10);
}

#[test]
fn bl_from_market_ok() {
    let cov = demo_cov();
    let w_mkt = VecF::from_vec(vec![0.6, 0.4]);
    let p = MatF::from_row_slice(1, 2, &[1.0, -1.0]);
    let q = VecF::from_vec(vec![0.01]);
    let omega = MatF::from_row_slice(1, 1, &[1e-3]);
    let w = black_litterman_from_market(&cov, &w_mkt, 2.5, &p, &q, &omega, 0.05).unwrap();
    assert!((w.sum() - 1.0).abs() < 1e-10);
}

#[test]
fn bl_dim_mismatch() {
    let cov = demo_cov();
    let pi = VecF::from_vec(vec![0.05]);
    let p = MatF::from_row_slice(1, 2, &[1.0, 0.0]);
    let q = VecF::from_vec(vec![0.1]);
    let omega = MatF::from_row_slice(1, 1, &[0.01]);
    assert!(matches!(
        black_litterman_returns(&pi, &cov, &p, &q, &omega, 0.05),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}
