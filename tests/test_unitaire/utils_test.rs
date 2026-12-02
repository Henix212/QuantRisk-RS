//! Tests for `quantrisk_rs::utils` helpers.

use quantrisk_rs::constant::TRADING_DAYS;
use quantrisk_rs::types::{MatF, QuantRiskError, VecF};
use quantrisk_rs::utils::{
    annualize_cov, annualize_mean, annualize_vol, check_confidence_level, check_equal_ncols,
    check_equal_len_vector, check_indices_in_range, check_len, check_non_empty_mat,
    check_non_empty_slice, check_non_empty_vec, check_non_negative_f64, check_positive_f64,
    check_positive_usize, check_slice_len, check_square, check_weights_cov, ensure_spd,
    check_shape, inv_spd, normalize_weights, project_simplex, solve_spd,
};

#[test]
fn check_weights_cov_ok() {
    let mat = MatF::zeros(3, 3);
    let w = VecF::zeros(3);
    assert!(matches!(check_weights_cov(&w, &mat), Ok(())));
}

#[test]
fn check_weights_cov_mismatch() {
    let mat = MatF::zeros(3, 3);
    let w = VecF::zeros(5);
    assert!(matches!(
        check_weights_cov(&w, &mat),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn check_square_ok() {
    let mat = MatF::zeros(3, 3);
    assert!(matches!(check_square(&mat), Ok(())));
}

#[test]
fn check_square_mismatch() {
    let mat = MatF::zeros(4, 3);
    assert!(matches!(
        check_square(&mat),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn check_len_ok() {
    let w = VecF::zeros(5);
    let n = 5;
    assert!(matches!(check_len(&w, n, "test1"), Ok(())));
}

#[test]
fn check_len_mismatch() {
    let w = VecF::zeros(5);
    let n = 4;
    assert!(matches!(
        check_len(&w, n, "test1"),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn ensure_spd_ok() {
    let mat = MatF::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
    assert!(matches!(ensure_spd(&mat), Ok(())));
}

#[test]
fn ensure_spd_mismatch() {
    let not_symmetric = MatF::from_row_slice(2, 2, &[1.0, 2.0, 0.0, 1.0]);
    assert!(matches!(
        ensure_spd(&not_symmetric),
        Err(QuantRiskError::NotSpd)
    ));

    let not_pd = MatF::from_row_slice(2, 2, &[1.0, 0.0, 0.0, -1.0]);
    assert!(matches!(ensure_spd(&not_pd), Err(QuantRiskError::NotSpd)));
}

#[test]
fn check_confidence_level_ok() {
    assert!(matches!(check_confidence_level(0.95), Ok(())));
}

#[test]
fn check_confidence_level_mismatch() {
    for level in [0.0, 1.0, -0.1, 1.1] {
        assert!(matches!(
            check_confidence_level(level),
            Err(QuantRiskError::InvalidArgument(_))
        ));
    }
}

#[test]
fn check_non_empty_vec_ok() {
    let w = VecF::zeros(1);
    assert!(matches!(check_non_empty_vec(&w), Ok(())));
}

#[test]
fn check_non_empty_vec_mismatch() {
    let w = VecF::zeros(0);
    assert!(matches!(
        check_non_empty_vec(&w),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn check_non_empty_mat_ok() {
    let m = MatF::zeros(2, 3);
    assert!(matches!(check_non_empty_mat(&m, "returns"), Ok(())));
}

#[test]
fn check_non_empty_mat_zero_rows() {
    let m = MatF::zeros(0, 3);
    assert!(matches!(
        check_non_empty_mat(&m, "returns"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn check_non_empty_mat_zero_cols() {
    let m = MatF::zeros(3, 0);
    assert!(matches!(
        check_non_empty_mat(&m, "returns"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn check_positive_usize_ok() {
    assert!(matches!(check_positive_usize(1,"test"), Ok(())));
}

#[test]
fn check_positive_usize_mismatch() {
    assert!(matches!(
        check_positive_usize(0,"test"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn check_positive_f64_ok() {
    assert!(matches!(check_positive_f64(1.0, "test"), Ok(())));
}

#[test]
fn check_positive_f64_mismatch() {
    assert!(matches!(
        check_positive_f64(0.0, "test"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
    assert!(matches!(
        check_positive_f64(-1.0, "test"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn check_non_negative_f64_ok() {
    assert!(matches!(check_non_negative_f64(0.0, "cost_bps"), Ok(())));
    assert!(matches!(check_non_negative_f64(10.0, "cost_bps"), Ok(())));
}

#[test]
fn check_non_negative_f64_mismatch() {
    assert!(matches!(
        check_non_negative_f64(-1.0, "cost_bps"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
    assert!(matches!(
        check_non_negative_f64(f64::NAN, "cost_bps"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn check_non_empty_slice_ok() {
    assert!(matches!(
        check_non_empty_slice(&[0, 2], "rebalance_index"),
        Ok(())
    ));
}

#[test]
fn check_non_empty_slice_mismatch() {
    assert!(matches!(
        check_non_empty_slice(&[], "rebalance_index"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn check_slice_len_ok() {
    assert!(matches!(
        check_slice_len(&[0, 2], 2, "rebalance_index"),
        Ok(())
    ));
}

#[test]
fn check_slice_len_mismatch() {
    assert!(matches!(
        check_slice_len(&[0, 2], 3, "rebalance_index"),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn check_indices_in_range_ok() {
    assert!(matches!(
        check_indices_in_range(&[0, 2], 4, "rebalance_index"),
        Ok(())
    ));
    assert!(matches!(
        check_indices_in_range(&[], 4, "rebalance_index"),
        Ok(())
    ));
}

#[test]
fn check_indices_in_range_mismatch() {
    assert!(matches!(
        check_indices_in_range(&[0, 4], 4, "rebalance_index"),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn check_equal_ncols_ok() {
    let a = MatF::zeros(4, 2);
    let b = MatF::zeros(3, 2);
    assert!(matches!(
        check_equal_ncols(&a, &b, "returns", "weights_schedule"),
        Ok(())
    ));
}

#[test]
fn check_equal_ncols_mismatch() {
    let a = MatF::zeros(4, 2);
    let b = MatF::zeros(3, 3);
    assert!(matches!(
        check_equal_ncols(&a, &b, "returns", "weights_schedule"),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn check_equal_len_vector_ok() {
    let a = VecF::zeros(3);
    let b = VecF::zeros(3);
    assert!(matches!(check_equal_len_vector(&a, &b), Ok(())));
}

#[test]
fn check_equal_len_vector_mismatch() {
    let a = VecF::zeros(3);
    let b = VecF::zeros(2);
    assert!(matches!(
        check_equal_len_vector(&a, &b),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn annualize_mean_ok() {
    let daily = 0.001;
    let expected = (1.0_f64 + daily).powi(TRADING_DAYS as i32) - 1.0;
    let got = annualize_mean(daily);
    assert!((got - expected).abs() < 1e-12);
}

#[test]
fn annualize_vol_ok() {
    let vol = 0.01;
    let expected = vol * (TRADING_DAYS as f64).sqrt();
    let got = annualize_vol(vol);
    assert!((got - expected).abs() < 1e-12);
}

#[test]
fn annualize_cov_ok() {
    let cov = MatF::from_row_slice(2, 2, &[0.01, 0.002, 0.002, 0.02]);
    let got = annualize_cov(&cov).unwrap();
    let scale = TRADING_DAYS as f64;
    assert_eq!(got.nrows(), 2);
    assert_eq!(got.ncols(), 2);
    assert!((got[(0, 0)] - 0.01 * scale).abs() < 1e-12);
    assert!((got[(0, 1)] - 0.002 * scale).abs() < 1e-12);
    assert!((got[(1, 0)] - 0.002 * scale).abs() < 1e-12);
    assert!((got[(1, 1)] - 0.02 * scale).abs() < 1e-12);
}

#[test]
fn annualize_cov_mismatch() {
    let cov = MatF::zeros(2, 3);
    assert!(matches!(
        annualize_cov(&cov),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn solve_spd_ok() {
    // Σ = [[2,1],[1,2]], b = [3,3] → x = [1,1]
    let cov = MatF::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
    let rhs = VecF::from_vec(vec![3.0, 3.0]);
    let x = solve_spd(&cov, &rhs).unwrap();
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 1.0).abs() < 1e-12);
}

#[test]
fn solve_spd_not_spd() {
    let cov = MatF::from_row_slice(2, 2, &[1.0, 2.0, 0.0, 1.0]);
    let rhs = VecF::from_vec(vec![1.0, 1.0]);
    assert!(matches!(
        solve_spd(&cov, &rhs),
        Err(QuantRiskError::NotSpd)
    ));
}

#[test]
fn solve_spd_len_mismatch() {
    let cov = MatF::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
    let rhs = VecF::from_vec(vec![1.0]);
    assert!(matches!(
        solve_spd(&cov, &rhs),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}

#[test]
fn normalize_weights_ok() {
    let w = VecF::from_vec(vec![2.0, 2.0]);
    let got = normalize_weights(&w).unwrap();
    assert!((got[0] - 0.5).abs() < 1e-12);
    assert!((got[1] - 0.5).abs() < 1e-12);
    assert!((got.sum() - 1.0).abs() < 1e-12);
}

#[test]
fn normalize_weights_sum_near_zero() {
    let w = VecF::from_vec(vec![1e-20, -1e-20]);
    assert!(matches!(
        normalize_weights(&w),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn normalize_weights_empty() {
    let w = VecF::zeros(0);
    assert!(matches!(
        normalize_weights(&w),
        Err(QuantRiskError::InvalidArgument(_))
    ));
}

#[test]
fn inv_spd_ok() {
    let cov = MatF::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 0.5]);
    let inv = inv_spd(&cov).unwrap();
    assert!((inv[(0, 0)] - 0.5).abs() < 1e-12);
    assert!((inv[(1, 1)] - 2.0).abs() < 1e-12);
    assert!(inv[(0, 1)].abs() < 1e-12);
}

#[test]
fn inv_spd_not_spd() {
    let cov = MatF::from_row_slice(2, 2, &[1.0, 2.0, 0.0, 1.0]);
    assert!(matches!(inv_spd(&cov), Err(QuantRiskError::NotSpd)));
}

#[test]
fn project_simplex_ok() {
    let v = VecF::from_vec(vec![0.2, 0.5, 0.7]);
    let w = project_simplex(&v).unwrap();
    assert!((w.sum() - 1.0).abs() < 1e-12);
    assert!(w.iter().all(|&x| x >= -1e-12));
}

#[test]
fn project_simplex_already_on_simplex() {
    let v = VecF::from_vec(vec![0.25, 0.25, 0.5]);
    let w = project_simplex(&v).unwrap();
    assert!((w[0] - 0.25).abs() < 1e-12);
    assert!((w[1] - 0.25).abs() < 1e-12);
    assert!((w[2] - 0.5).abs() < 1e-12);
}

#[test]
fn check_shape_ok() {
    let m = MatF::zeros(2, 3);
    assert!(matches!(check_shape(&m, 2, 3, "P"), Ok(())));
}

#[test]
fn check_shape_mismatch() {
    let m = MatF::zeros(2, 3);
    assert!(matches!(
        check_shape(&m, 3, 2, "P"),
        Err(QuantRiskError::DimensionMismatch { .. })
    ));
}
