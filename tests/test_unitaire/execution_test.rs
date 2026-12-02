//! Tests for `quantrisk_rs::execution` (impact models + Almgren–Chriss).

use quantrisk_rs::constant::DEFAULT_TOLERANCE;
use quantrisk_rs::execution::{almgren_chriss, linear_impact, sqrt_impact};
use quantrisk_rs::types::QuantRiskError;

#[test]
fn linear_impact_ok() {
    let c = linear_impact(10.0, 0.5).unwrap();
    assert!((c - 5.0).abs() < 1e-12);
}

#[test]
fn linear_impact_sign_invariant() {
    let a = linear_impact(10.0, 0.5).unwrap();
    let b = linear_impact(-10.0, 0.5).unwrap();
    assert!((a - b).abs() < 1e-12);
}

#[test]
fn linear_impact_zero_qty() {
    assert!((linear_impact(0.0, 1.0).unwrap()).abs() < 1e-12);
}

#[test]
fn linear_impact_bad_eta() {
    assert!(matches!(
        linear_impact(1.0, -0.1),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn sqrt_impact_ok() {
    // η=1, σ=0.02, |q|=ADV=100 → impact = 0.02 * sign
    let i = sqrt_impact(100.0, 1.0, 0.02, 100.0).unwrap();
    assert!((i - 0.02).abs() < 1e-12);
}

#[test]
fn sqrt_impact_opposite_sign() {
    let a = sqrt_impact(100.0, 1.0, 0.02, 100.0).unwrap();
    let b = sqrt_impact(-100.0, 1.0, 0.02, 100.0).unwrap();
    assert!((a + b).abs() < 1e-12);
}

#[test]
fn sqrt_impact_zero_qty() {
    assert!((sqrt_impact(0.0, 1.0, 0.02, 100.0).unwrap()).abs() < 1e-12);
}

#[test]
fn sqrt_impact_bad_eta() {
    assert!(matches!(
        sqrt_impact(1.0, -1.0, 0.02, 100.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn sqrt_impact_bad_vol() {
    assert!(matches!(
        sqrt_impact(1.0, 1.0, 0.0, 100.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn sqrt_impact_bad_adv() {
    assert!(matches!(
        sqrt_impact(1.0, 1.0, 0.02, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn almgren_chriss_twap_when_lambda_zero() {
    let x0 = 100.0;
    let n = 4;
    let (inv, trades) = almgren_chriss(x0, 1.0, n, 0.02, 1e-4, 0.0, 0.0).unwrap();
    assert_eq!(inv.len(), n + 1);
    assert_eq!(trades.len(), n);
    assert!((inv[0] - x0).abs() < 1e-12);
    assert!(inv[n].abs() < 1e-12);
    for k in 0..=n {
        let expected = x0 * (1.0 - k as f64 / n as f64);
        assert!((inv[k] - expected).abs() < 1e-12);
    }
    assert!((trades.sum() - x0).abs() < 1e-10);
    assert!(trades.iter().all(|&q| (q - x0 / n as f64).abs() < 1e-12));
}

#[test]
fn almgren_chriss_front_load_when_eta_near_zero() {
    let x0 = 50.0;
    let n = 5;
    let (inv, trades) = almgren_chriss(x0, 1.0, n, 0.02, 0.0, 0.1, 1.0).unwrap();
    assert!((inv[0] - x0).abs() < 1e-12);
    for k in 1..=n {
        assert!(inv[k].abs() < 1e-12);
    }
    assert!((trades[0] - x0).abs() < 1e-12);
    for k in 1..n {
        assert!(trades[k].abs() < 1e-12);
    }
}

#[test]
fn almgren_chriss_sinh_path() {
    let x0 = 100.0;
    let n = 10;
    let (inv, trades) = almgren_chriss(x0, 1.0, n, 0.02, 1e-4, 0.0, 1e-5).unwrap();
    assert!((inv[0] - x0).abs() < 1e-8);
    assert!(inv[n].abs() < 1e-10);
    assert!((trades.sum() - x0).abs() < 1e-8);
    // Risk aversion → more aggressive early than TWAP
    let twap_first = x0 / n as f64;
    assert!(trades[0] > twap_first);
    // Inventory monotone decreasing
    for k in 0..n {
        assert!(inv[k] >= inv[k + 1] - 1e-12);
    }
}

#[test]
fn almgren_chriss_tiny_kappa_falls_back_to_twap() {
    // κT ≪ 1 → sinh branch falls through to TWAP
    let x0 = 80.0;
    let n = 4;
    let (inv, trades) =
        almgren_chriss(x0, 1.0, n, 1.0, 1.0, 0.0, 1e-40).unwrap();
    for k in 0..=n {
        let expected = x0 * (1.0 - k as f64 / n as f64);
        assert!(
            (inv[k] - expected).abs() < 1e-8,
            "k={k}: got {} expected {}",
            inv[k],
            expected
        );
    }
    assert!((trades.sum() - x0).abs() < 1e-8);
    let _ = DEFAULT_TOLERANCE; // document why lambda is tiny
}

#[test]
fn almgren_chriss_bad_x0() {
    assert!(matches!(
        almgren_chriss(0.0, 1.0, 2, 0.02, 1e-4, 0.0, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn almgren_chriss_bad_horizon() {
    assert!(matches!(
        almgren_chriss(1.0, 0.0, 2, 0.02, 1e-4, 0.0, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn almgren_chriss_bad_n_steps() {
    assert!(matches!(
        almgren_chriss(1.0, 1.0, 0, 0.02, 1e-4, 0.0, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn almgren_chriss_bad_sigma() {
    assert!(matches!(
        almgren_chriss(1.0, 1.0, 2, 0.0, 1e-4, 0.0, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn almgren_chriss_bad_eta() {
    assert!(matches!(
        almgren_chriss(1.0, 1.0, 2, 0.02, -1.0, 0.0, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn almgren_chriss_bad_gamma() {
    assert!(matches!(
        almgren_chriss(1.0, 1.0, 2, 0.02, 1e-4, -0.1, 0.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn almgren_chriss_bad_lambda() {
    assert!(matches!(
        almgren_chriss(1.0, 1.0, 2, 0.02, 1e-4, 0.0, -1.0),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}
