//! Tests for `quantrisk_rs::risk` (vol, VaR/CVaR, contributions, ratios).

use quantrisk_rs::constant::TRADING_DAYS;
use quantrisk_rs::risk::{
    calmar_ratio, component_contribution_risk, downside_deviation, historical_var_cvar,
    marginal_contribution_risk, max_drawdown, norm_inv_for_test, parametric_var_cvar,
    portfolio_vol, sharpe_ratio, sortino_ratio,
};
use quantrisk_rs::types::{MatF, QuantRiskError, VecF};
use quantrisk_rs::utils::{annualize_mean, annualize_vol};

fn demo_weights_cov() -> (VecF, MatF) {
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let cov = MatF::from_row_slice(2, 2, &[0.04, 0.0, 0.0, 0.04]);
    (w, cov)
}

#[test]
fn portfolio_vol_ok() {
    let (w, cov) = demo_weights_cov();
    // σ = sqrt(0.5²·0.04 + 0.5²·0.04) = sqrt(0.02) = √(1/50)
    let got = portfolio_vol(&w, &cov).unwrap();
    assert!((got - (0.02_f64).sqrt()).abs() < 1e-12);
}

#[test]
fn portfolio_vol_dim_mismatch() {
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let cov = MatF::from_row_slice(1, 1, &[0.04]);
    assert!(matches!(
        portfolio_vol(&w, &cov),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn historical_var_cvar_ok() {
    // 100 returns: -0.05 once, zeros elsewhere → 95% left tail is mild.
    let mut v = vec![0.0; 100];
    v[0] = -0.10;
    v[1] = -0.05;
    let returns = VecF::from_vec(v);
    let (var, cvar) = historical_var_cvar(&returns, 0.95).unwrap();
    // p=0.05 → ceil(5)-1 = 4 → q near 0 for this series; check positivity & CVaR≥VaR
    assert!(var >= 0.0);
    assert!(cvar >= var - 1e-12);
}

#[test]
fn historical_var_cvar_known_tail() {
    // Five equally spaced returns; 80% conf → p=0.2 → ceil(1)-1=0 → worst return.
    let returns = VecF::from_vec(vec![-0.04, -0.02, 0.0, 0.02, 0.04]);
    let (var, cvar) = historical_var_cvar(&returns, 0.80).unwrap();
    assert!((var - 0.04).abs() < 1e-12);
    assert!((cvar - 0.04).abs() < 1e-12);
}

#[test]
fn historical_var_cvar_bad_confidence() {
    let returns = VecF::from_vec(vec![0.01, -0.02]);
    assert!(matches!(
        historical_var_cvar(&returns, 1.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn historical_var_cvar_empty() {
    let returns = VecF::from_vec(vec![]);
    assert!(matches!(
        historical_var_cvar(&returns, 0.95),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn historical_var_cvar_nan_sort_fallback() {
    // NaN partial_cmp is None → unwrap_or(Equal) branch in the sort key.
    let returns = VecF::from_vec(vec![0.01, f64::NAN, -0.02]);
    let (var, cvar) = historical_var_cvar(&returns, 0.9).unwrap();
    assert!(var.is_finite() || var.is_nan());
    assert!(cvar.is_finite() || cvar.is_nan());
}

#[test]
fn norm_inv_out_of_unit_interval() {
    assert!(norm_inv_for_test(0.0).is_infinite() && norm_inv_for_test(0.0).is_sign_negative());
    assert!(norm_inv_for_test(-1.0).is_infinite() && norm_inv_for_test(-1.0).is_sign_negative());
    assert!(norm_inv_for_test(1.0).is_infinite() && norm_inv_for_test(1.0).is_sign_positive());
    assert!(norm_inv_for_test(2.0).is_infinite() && norm_inv_for_test(2.0).is_sign_positive());
}

#[test]
fn norm_inv_far_tails() {
    let z_lo = norm_inv_for_test(0.001);
    assert!(z_lo.is_finite() && z_lo < -3.0);
    let z_hi = norm_inv_for_test(0.999);
    assert!(z_hi.is_finite() && z_hi > 3.0);
    assert!((z_lo + z_hi).abs() < 1e-9);
}

#[test]
fn parametric_var_cvar_standard_normal_95() {
    // μ=0, σ=1, α=0.95 → z≈-1.64485 → VaR≈1.64485, CVaR≈2.0627
    let (var, cvar) = parametric_var_cvar(0.0, 1.0, 0.95).unwrap();
    assert!((var - 1.64485362695).abs() < 1e-6);
    assert!((cvar - 2.06271277979).abs() < 1e-5);
    assert!(cvar > var);
}

#[test]
fn parametric_var_cvar_far_left_tail_99() {
    // p=0.01 < P_LOW → Acklam left branch of norm_inv
    let (var, cvar) = parametric_var_cvar(0.0, 1.0, 0.99).unwrap();
    assert!((var - 2.32634787404).abs() < 1e-5);
    assert!(cvar > var);
}

#[test]
fn parametric_var_cvar_far_right_inv_low_alpha() {
    // p=0.99 > P_HIGH → Acklam right branch (α small ⇒ right-tail Φ^{-1})
    let (var, cvar) = parametric_var_cvar(0.0, 1.0, 0.01).unwrap();
    // VaR = -(μ + σ z) with z=Φ^{-1}(0.99)>0 → negative “loss” figure is ok mathematically
    assert!(var.is_finite() && cvar.is_finite());
}

#[test]
fn parametric_var_cvar_non_positive_vol() {
    assert!(matches!(
        parametric_var_cvar(0.0, 0.0, 0.95),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn parametric_var_cvar_bad_confidence() {
    assert!(matches!(
        parametric_var_cvar(0.0, 1.0, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn marginal_and_component_contribution_ok() {
    let (w, cov) = demo_weights_cov();
    let vol = portfolio_vol(&w, &cov).unwrap();
    let mcr = marginal_contribution_risk(&w, &cov, vol).unwrap();
    let ccr = component_contribution_risk(&w, &mcr).unwrap();

    // Equal weights + diagonal cov → equal contributions; sum(CCR) = σ
    assert!((mcr[0] - mcr[1]).abs() < 1e-12);
    assert!((ccr[0] + ccr[1] - vol).abs() < 1e-12);
}

#[test]
fn marginal_contribution_non_positive_vol() {
    let (w, cov) = demo_weights_cov();
    assert!(matches!(
        marginal_contribution_risk(&w, &cov, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn marginal_contribution_dim_mismatch() {
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let cov = MatF::from_row_slice(1, 1, &[0.04]);
    assert!(matches!(
        marginal_contribution_risk(&w, &cov, 0.1),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn component_contribution_len_mismatch() {
    let w = VecF::from_vec(vec![0.5, 0.5]);
    let mcr = VecF::from_vec(vec![0.1]);
    assert!(matches!(
        component_contribution_risk(&w, &mcr),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn component_contribution_empty() {
    let w = VecF::from_vec(vec![]);
    let mcr = VecF::from_vec(vec![]);
    assert!(matches!(
        component_contribution_risk(&w, &mcr),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn max_drawdown_ok() {
    // +10%, -50% from peak equity 1.1 → equity 0.55 → DD = 1 - 0.55/1.1 = 0.5
    let returns = VecF::from_vec(vec![0.10, -0.50]);
    let mdd = max_drawdown(&returns).unwrap();
    assert!((mdd - 0.5).abs() < 1e-12);
}

#[test]
fn max_drawdown_no_loss() {
    let returns = VecF::from_vec(vec![0.01, 0.02, 0.03]);
    let mdd = max_drawdown(&returns).unwrap();
    assert!(mdd.abs() < 1e-12);
}

#[test]
fn max_drawdown_empty() {
    let returns = VecF::from_vec(vec![]);
    assert!(matches!(
        max_drawdown(&returns),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn downside_deviation_ok() {
    // vs 0: only -0.02 contributes → sqrt(0.0004 / 3)
    let returns = VecF::from_vec(vec![0.01, -0.02, 0.03]);
    let dd = downside_deviation(&returns, 0.0).unwrap();
    assert!((dd - (0.0004_f64 / 3.0).sqrt()).abs() < 1e-12);
}

#[test]
fn downside_deviation_empty() {
    let returns = VecF::from_vec(vec![]);
    assert!(matches!(
        downside_deviation(&returns, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn sharpe_ratio_ok() {
    let mean = 0.0004;
    let vol = 0.01;
    let got = sharpe_ratio(mean, vol).unwrap();
    let expected = annualize_mean(mean) / annualize_vol(vol);
    assert!((got - expected).abs() < 1e-12);
}

#[test]
fn sharpe_ratio_non_positive_vol() {
    assert!(matches!(
        sharpe_ratio(0.001, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn sortino_ratio_ok() {
    let mean = 0.0004;
    let dvol = 0.008;
    let got = sortino_ratio(mean, dvol).unwrap();
    let expected = annualize_mean(mean) / annualize_vol(dvol);
    assert!((got - expected).abs() < 1e-12);
}

#[test]
fn sortino_ratio_non_positive_downside_vol() {
    assert!(matches!(
        sortino_ratio(0.001, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn calmar_ratio_ok() {
    let mean = 0.0004;
    let mdd = 0.20;
    let got = calmar_ratio(mean, mdd).unwrap();
    let expected = annualize_mean(mean) / mdd;
    assert!((got - expected).abs() < 1e-12);
    // Sanity: annualized mean with TRADING_DAYS compounding is > raw * days roughly
    assert!(annualize_mean(mean) > mean * (TRADING_DAYS as f64) * 0.5);
}

#[test]
fn calmar_ratio_non_positive_mdd() {
    assert!(matches!(
        calmar_ratio(0.001, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}
