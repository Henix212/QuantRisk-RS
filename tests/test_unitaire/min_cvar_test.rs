//! Tests for projected-gradient min historical CVaR.

use quantrisk_rs::portfolio::min_cvar::min_cvar;
use quantrisk_rs::types::{MatF, QuantRiskError};

#[test]
fn min_cvar_avoids_bad_asset() {
    // Asset 0 often crashes; asset 1 mild — long-only CVaR should overweight 1.
    let returns = MatF::from_row_slice(
        6,
        2,
        &[
            -0.10, 0.01, //
            -0.08, 0.00, //
            -0.05, 0.01, //
            0.02, 0.01, //
            0.01, 0.00, //
            0.00, 0.01,
        ],
    );
    let w = min_cvar(&returns, 0.80, 500, 0.05).unwrap();
    assert!((w.sum() - 1.0).abs() < 1e-8);
    assert!(w.iter().all(|&x| x >= -1e-10));
    assert!(w[1] > w[0]);
}

#[test]
fn min_cvar_sums_to_one_nonneg() {
    let returns = MatF::from_row_slice(4, 3, &[0.01, -0.02, 0.0, -0.03, 0.01, 0.02, 0.0, -0.01, 0.01, 0.02, 0.0, -0.02]);
    let w = min_cvar(&returns, 0.75, 200, 0.1).unwrap();
    assert!((w.sum() - 1.0).abs() < 1e-8);
    assert!(w.iter().all(|&x| x >= -1e-10));
}

#[test]
fn min_cvar_too_few_rows() {
    let returns = MatF::from_row_slice(1, 2, &[0.01, -0.02]);
    assert!(matches!(
        min_cvar(&returns, 0.95, 10, 0.1),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn min_cvar_bad_confidence() {
    let returns = MatF::from_row_slice(3, 2, &[0.01, 0.0, -0.02, 0.01, 0.0, -0.01]);
    assert!(matches!(
        min_cvar(&returns, 1.0, 10, 0.1),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}
