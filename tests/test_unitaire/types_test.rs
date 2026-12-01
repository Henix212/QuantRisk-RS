//! Tests for `quantrisk_rs::types` (aliases + `QuantRiskError`).

use pyo3::exceptions::PyValueError;
use pyo3::types::PyAnyMethods;
use pyo3::{PyErr, Python};
use quantrisk_rs::types::{MatF, QuantRiskError, Result, VecF};
use std::error::Error;

#[test]
fn vecf_matf_aliases_construct() {
    let v = VecF::from_vec(vec![1.0, 2.0, 3.0]);
    let m = MatF::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
    assert_eq!(v.len(), 3);
    assert_eq!(m.nrows(), 2);
    assert_eq!(m.ncols(), 2);
}

#[test]
fn result_alias_ok_and_err() {
    let ok: Result<i32> = Ok(7);
    let err: Result<i32> = Err(QuantRiskError::NotSpd);
    assert_eq!(ok.unwrap(), 7);
    assert!(matches!(err, Err(QuantRiskError::NotSpd)));
}

#[test]
fn display_dimension_mismatch() {
    let err = QuantRiskError::DimensionMismatch {
        expected: "2x2".into(),
        got: "3x3".into(),
    };
    assert_eq!(err.to_string(), "dimension mismatch: expected 2x2, got 3x3");
}

#[test]
fn display_not_spd() {
    assert_eq!(
        QuantRiskError::NotSpd.to_string(),
        "matrix is not symmetric positive definite"
    );
}

#[test]
fn display_invalid_argument() {
    let err = QuantRiskError::InvalidArgument("demo".into());
    assert_eq!(err.to_string(), "invalid argument: demo");
}

#[test]
fn error_trait_source_is_none() {
    let err = QuantRiskError::NotSpd;
    assert!(err.source().is_none());
}

#[test]
fn clone_and_partial_eq() {
    let a = QuantRiskError::InvalidArgument("x".into());
    let b = a.clone();
    assert_eq!(a, b);
    assert_ne!(a, QuantRiskError::NotSpd);
}

#[test]
fn into_pyerr_is_value_error() {
    Python::initialize();
    Python::attach(|py| {
        let cases = [
            QuantRiskError::NotSpd,
            QuantRiskError::InvalidArgument("bad".into()),
            QuantRiskError::DimensionMismatch {
                expected: "n".into(),
                got: "m".into(),
            },
        ];
        for err in cases {
            let msg = err.to_string();
            let py_err: PyErr = err.into();
            assert!(py_err.is_instance_of::<PyValueError>(py));
            assert_eq!(py_err.value(py).to_string(), msg);
        }
    });
}

#[test]
fn pymodule_registers() {
    use quantrisk_rs::load_pymodule_for_test;
    Python::initialize();
    Python::attach(|py| {
        let module = load_pymodule_for_test(py);
        let ping = module.bind(py).getattr("ping").unwrap();
        let out: String = ping.call0().unwrap().extract().unwrap();
        assert_eq!(out, "ok");
    });
}
