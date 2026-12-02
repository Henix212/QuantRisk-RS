//! Domain validation helpers and simple scaling utilities.
//!
//! Keep these free of PyO3 / NumPy concerns: callers in the Rust core use
//! `VecF` / `MatF`, and the Python boundary converts arrays separately.

use crate::constant::{DEFAULT_TOLERANCE, TRADING_DAYS};
use crate::types::*;

/// Ensure portfolio weights and the covariance matrix share the same dimension `n`
/// (`w` length `n`, `cov` shape `n×n`).
pub fn check_weights_cov(w: &VecF, cov: &MatF) -> Result<()> {
    let n: usize = w.len();

    if cov.ncols() != n || cov.nrows() != n {
        return Err(QuantRiskError::DimensionMismatch {
            expected: format!("{n}x{n}"),
            got: format!("{}x{}", cov.nrows(), cov.ncols()),
        });
    }
    Ok(())
}

/// Ensure `mat` is square (`nrows == ncols`).
pub fn check_square(mat: &MatF) -> Result<()> {
    if mat.ncols() != mat.nrows() {
        return Err(QuantRiskError::DimensionMismatch {
            expected: format!("We expected a n x n format"),
            got: format!(" {}x{}", mat.ncols(), mat.nrows()),
        });
    }
    Ok(())
}

/// Ensure vector `v` (labeled `name` in error messages) has length `n`.
pub fn check_len(v: &VecF, n: usize, name: &str) -> Result<()> {
    if v.len() != n {
        return Err(QuantRiskError::DimensionMismatch {
            expected: format!("{name} len {n}"),
            got: format!("{name}.len() = {}", v.len()),
        });
    }
    Ok(())
}

/// Ensure `cov` is symmetric (within [`DEFAULT_TOLERANCE`]) and positive definite
/// via a successful Cholesky factorization.
pub fn ensure_spd(cov: &MatF) -> Result<()> {
    let cov_t = cov.transpose();
    if !cov.relative_eq(&cov_t, DEFAULT_TOLERANCE, DEFAULT_TOLERANCE) {
        return Err(QuantRiskError::NotSpd);
    }
    cov.clone().cholesky().ok_or(QuantRiskError::NotSpd)?;
    Ok(())
}

/// Ensure a confidence level lies in the open unit interval `(0, 1)`.
pub fn check_confidence_level(confidence_level: f64) -> Result<()> {
    if !(0.0 < confidence_level && confidence_level < 1.0) {
        return Err(QuantRiskError::InvalidArgument(format!(
            "Confidence level must be in (0,1), got {confidence_level}"
        )));
    }
    Ok(())
}

/// Reject an empty weight / return vector.
pub fn check_non_empty_vec(w: &VecF) -> Result<()> {
    if w.len() == 0 {
        return Err(QuantRiskError::InvalidArgument(format!("Empty Vector")));
    }
    Ok(())
}

/// Reject a matrix with zero rows or zero columns (`name` appears in the error).
pub fn check_non_empty_mat(m: &MatF, name: &str) -> Result<()> {
    if m.nrows() == 0 || m.ncols() == 0 {
        return Err(QuantRiskError::InvalidArgument(format!(
            "{name} matrix must be non-empty"
        )));
    }
    Ok(())
}

/// Ensure a count-like argument (e.g. simulation paths) is strictly positive.
pub fn check_positive_usize(n: u64, name: &str) -> Result<()> {
    if n == 0 {
        return Err(QuantRiskError::InvalidArgument(format!(
            "Invalid usize argument : {name}"
        )));
    }
    Ok(())
}

/// Ensure a floating-point argument (e.g. volatility) is strictly positive.
pub fn check_positive_f64(x: f64, name: &str) -> Result<()> {
    if !(x > 0.0) {
        return Err(QuantRiskError::InvalidArgument(format!(
            "Invalid f64 argument : {name}"
        )));
    }
    Ok(())
}

/// Ensure a floating-point argument is finite and \(\ge 0\) (e.g. cost in bps).
pub fn check_non_negative_f64(x: f64, name: &str) -> Result<()> {
    if !(x >= 0.0) {
        return Err(QuantRiskError::InvalidArgument(format!(
            "Invalid f64 argument : {name} must be >= 0, got {x}"
        )));
    }
    Ok(())
}

/// Reject an empty index / id slice (`name` appears in the error).
pub fn check_non_empty_slice(xs: &[usize], name: &str) -> Result<()> {
    if xs.is_empty() {
        return Err(QuantRiskError::InvalidArgument(format!(
            "{name} must be non-empty"
        )));
    }
    Ok(())
}

/// Ensure slice `xs` (labeled `name`) has length `n`.
pub fn check_slice_len(xs: &[usize], n: usize, name: &str) -> Result<()> {
    if xs.len() != n {
        return Err(QuantRiskError::DimensionMismatch {
            expected: format!("{name} len {n}"),
            got: format!("{name}.len() = {}", xs.len()),
        });
    }
    Ok(())
}

/// Ensure every index in `xs` lies in `0..upper`.
pub fn check_indices_in_range(xs: &[usize], upper: usize, name: &str) -> Result<()> {
    for &i in xs {
        if i >= upper {
            return Err(QuantRiskError::InvalidArgument(format!(
                "{name} index {i} out of range for length {upper}"
            )));
        }
    }
    Ok(())
}

/// Ensure two matrices share the same number of columns.
pub fn check_equal_ncols(a: &MatF, b: &MatF, name_a: &str, name_b: &str) -> Result<()> {
    if a.ncols() != b.ncols() {
        return Err(QuantRiskError::DimensionMismatch {
            expected: format!("{name_a}.ncols() == {name_b}.ncols()"),
            got: format!("{} vs {}", a.ncols(), b.ncols()),
        });
    }
    Ok(())
}

/// Ensure two vectors have the same len if it should be the case
pub fn check_equal_len_vector(vec1: &VecF, vec2: &VecF) -> Result<()> {
    if vec1.len() != vec2.len() {
        return Err(QuantRiskError::InvalidArgument(format!(
            "The vectors have different length"
        )));
    }
    Ok(())
}

/// Compound a daily mean return to an annual effective rate using [`TRADING_DAYS`].
pub fn annualize_mean(daily_mean_return: f64) -> f64 {
    (1.0 + daily_mean_return).powi(TRADING_DAYS as i32) - 1.0
}

/// Scale a daily volatility to an annual figure using [`TRADING_DAYS`].
pub fn annualize_vol(vol: f64) -> f64 {
    vol * (TRADING_DAYS as f64).sqrt()
}

/// Scale a daily covariance matrix to an annual figure: `Σ_ann = Σ_daily × trading_days`.
pub fn annualize_cov(cov_daily: &MatF) -> Result<MatF> {
    check_square(cov_daily)?;
    Ok(cov_daily * (TRADING_DAYS as f64))
}

/// Solve \(\Sigma x = b\) for SPD `cov` via Cholesky (`x = Σ^{-1} b`).
pub fn solve_spd(cov: &MatF, rhs: &VecF) -> Result<VecF> {
    check_square(cov)?;
    check_len(rhs, cov.nrows(), "rhs")?;
    ensure_spd(cov)?;
    let chol = cov.clone().cholesky().ok_or(QuantRiskError::NotSpd)?;
    Ok(chol.solve(rhs))
}

/// Rescale weights so they sum to 1 (`w / 1ᵀw`). Rejects non-finite or ~0 sum.
pub fn normalize_weights(w: &VecF) -> Result<VecF> {
    check_non_empty_vec(w)?;
    let s = w.sum();
    if !s.is_finite() || s.abs() < DEFAULT_TOLERANCE {
        return Err(QuantRiskError::InvalidArgument(
            "cannot normalize weights: sum is non-finite or ≈ 0".into(),
        ));
    }
    Ok(w / s)
}

/// Inverse of an SPD matrix via Cholesky (column-by-column solves).
pub fn inv_spd(cov: &MatF) -> Result<MatF> {
    check_non_empty_mat(cov, "cov")?;
    check_square(cov)?;
    ensure_spd(cov)?;
    let chol = cov.clone().cholesky().ok_or(QuantRiskError::NotSpd)?;
    let n = cov.nrows();
    let mut inv = MatF::zeros(n, n);
    for i in 0..n {
        let e = VecF::from_fn(n, |j, _| if j == i { 1.0 } else { 0.0 });
        inv.set_column(i, &chol.solve(&e));
    }
    Ok(inv)
}

/// Euclidean projection onto the probability simplex `{ w ≥ 0, 1ᵀw = 1 }`.
///
/// Duchi et al. (2008) sorting algorithm.
pub fn project_simplex(v: &VecF) -> Result<VecF> {
    check_non_empty_vec(v)?;
    let n = v.len();
    let mut u: Vec<(f64, usize)> = v.iter().copied().enumerate().map(|(i, x)| (x, i)).collect();
    u.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut cssv = 0.0;
    let mut rho = 0usize;
    for (i, &(u_i, _)) in u.iter().enumerate() {
        cssv += u_i;
        let t = (cssv - 1.0) / (i as f64 + 1.0);
        if u_i - t > 0.0 {
            rho = i;
        }
    }
    let theta = (u.iter().take(rho + 1).map(|(x, _)| x).sum::<f64>() - 1.0) / (rho as f64 + 1.0);
    let mut w = VecF::zeros(n);
    for &(u_i, idx) in &u {
        w[idx] = (u_i - theta).max(0.0);
    }
    Ok(w)
}

/// Ensure matrix `m` (labeled `name`) has shape `nrows × ncols`.
pub fn check_shape(m: &MatF, nrows: usize, ncols: usize, name: &str) -> Result<()> {
    if m.nrows() != nrows || m.ncols() != ncols {
        return Err(QuantRiskError::DimensionMismatch {
            expected: format!("{name} {nrows}x{ncols}"),
            got: format!("{name} {}x{}", m.nrows(), m.ncols()),
        });
    }
    Ok(())
}
