use std::convert::Infallible;

use ganesh::{
    algorithms::gradient::{ConjugateGradient, GradientStatus, TrustRegion, LBFGSB},
    core::{MinimizationSummary, SummaryExport, Uncertainty, UncertaintyFailure},
    traits::{Algorithm, CostFunction, Gradient, ValueGradientHessian},
    LinearAlgebra, Matrix, NalgebraProvider, Vector,
};

struct Quadratic {
    final_hessian: Result<Matrix, &'static str>,
}

impl CostFunction<f64, NalgebraProvider, (), &'static str> for Quadratic {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, &'static str> {
        if !x.get(0).is_finite() {
            return Err("nonfinite trial point");
        }
        Ok((x.get(0) - 2.0).powi(2))
    }
}

impl Gradient<f64, NalgebraProvider, (), &'static str> for Quadratic {
    fn gradient(&self, x: &Vector, _: &()) -> Result<Vector, &'static str> {
        Ok([2.0 * (x.get(0) - 2.0)].into())
    }

    fn hessian(&self, _: &Vector, _: &()) -> Result<Matrix, &'static str> {
        self.final_hessian.clone()
    }

    // Trust region requests fused derivatives during the fit and a standalone Hessian at the end.
    fn evaluate_with_gradient_and_hessian(
        &self,
        x: &Vector,
        _: &(),
    ) -> Result<ValueGradientHessian<f64, NalgebraProvider>, &'static str> {
        Ok((
            self.evaluate(x, &())?,
            self.gradient(x, &())?,
            Matrix::identity(1).scale(2.0),
        ))
    }
}

#[test]
fn a_failed_final_hessian_preserves_the_fit() {
    let problem = Quadratic {
        final_hessian: Err("final Hessian failed"),
    };
    let fits = [
        LBFGSB::<f64>::default().process_default(&problem, &(), [0.0]),
        ConjugateGradient::<f64>::default().process_default(&problem, &(), [0.0]),
        TrustRegion::<f64>::default().process_default(&problem, &(), [2.0]),
    ];
    for (fit, hessian_requests) in fits.into_iter().zip([1, 1, 2]) {
        let fit = fit.unwrap();
        assert!(fit.message.success());
        assert!((fit.x.get(0) - 2.0).abs() < 1e-10);
        assert!(fit.fx < 1e-20);
        assert_eq!(fit.evals.h(), hessian_requests);
        assert!(fit.covariance().is_none());
        assert!(fit.standard_errors().is_none());
        assert!(matches!(
            fit.uncertainty,
            Uncertainty::Unavailable {
                reason: UncertaintyFailure::HessianEvaluationFailed
            }
        ));
        assert!(fit.to_string().contains("final Hessian evaluation failed"));
        let json: serde_json::Value = serde_json::from_str(&fit.to_json_string().unwrap()).unwrap();
        assert_eq!(
            json["uncertainty"],
            serde_json::json!({"status": "unavailable", "reason": "hessian_evaluation_failed"})
        );
    }
}

#[test]
fn invalid_curvature_preserves_the_fit() {
    for (hessian, expected) in [
        (Matrix::identity(2), UncertaintyFailure::InvalidHessian),
        (
            Matrix::from_vec(1, 1, vec![f64::NAN]),
            UncertaintyFailure::InvalidHessian,
        ),
        (
            Matrix::identity(1).scale(-2.0),
            UncertaintyFailure::NegativeCurvature,
        ),
    ] {
        let problem = Quadratic {
            final_hessian: Ok(hessian),
        };
        let fit = LBFGSB::<f64>::default()
            .process_default(&problem, &(), [0.0])
            .unwrap();
        assert!(fit.message.success());
        assert_eq!(fit.evals.h(), 1);
        assert!(
            matches!(fit.uncertainty, Uncertainty::Unavailable { reason } if reason == expected)
        );
    }
}

struct FlatDirection;

impl<B: LinearAlgebra<f64>> CostFunction<f64, B> for FlatDirection {
    fn evaluate(&self, x: &Vector<f64, B>, _: &()) -> Result<f64, Infallible> {
        Ok((x.get(0) + x.get(1) - 2.0).powi(2))
    }
}

impl<B: LinearAlgebra<f64>> Gradient<f64, B> for FlatDirection {
    fn gradient(&self, x: &Vector<f64, B>, _: &()) -> Result<Vector<f64, B>, Infallible> {
        let g = 2.0 * (x.get(0) + x.get(1) - 2.0);
        Ok([g, g].into())
    }

    fn hessian(&self, _: &Vector<f64, B>, _: &()) -> Result<Matrix<f64, B>, Infallible> {
        Ok(Matrix::from_vec(2, 2, vec![2.0; 4]))
    }
}

fn assert_rotated_rank_deficiency<B>(fit: &MinimizationSummary<f64, B>)
where
    B: LinearAlgebra<f64>,
{
    assert!(fit.message.success());
    assert!(fit.fx < 1e-20);
    assert_eq!(fit.uncertainty.rank(), Some(1));
    assert!(fit.covariance().is_none());
    assert!(fit.standard_errors().is_none());
    let Uncertainty::RankDeficient {
        eigenvalue_tolerance,
        unresolved_directions,
        pseudoinverse,
        ..
    } = &fit.uncertainty
    else {
        panic!("expected rank deficiency, got {:?}", fit.uncertainty);
    };
    assert!((*eigenvalue_tolerance - 8.0 * f64::EPSILON).abs() < 1e-28);
    let identified: Vector<f64, B> = [1.0, 1.0].into();
    assert_eq!(unresolved_directions.len(), 1);
    assert!((unresolved_directions[0].norm() - 1.0).abs() < 1e-12);
    assert!(unresolved_directions[0].dot(&identified).abs() < 1e-12);
    assert!((identified.dot(&pseudoinverse.mul_vec(&identified)) - 0.5).abs() < 1e-12);
}

#[test]
fn rank_deficiency_preserves_the_fit_and_identifies_the_flat_direction() {
    let initial = [0.0, 0.0];
    for fit in [
        LBFGSB::<f64>::default().process_default(&FlatDirection, &(), initial),
        ConjugateGradient::<f64>::default().process_default(&FlatDirection, &(), initial),
        TrustRegion::<f64>::default().process_default(&FlatDirection, &(), initial),
    ] {
        let fit = fit.unwrap();
        assert_rotated_rank_deficiency(&fit);
        assert!(fit
            .to_string()
            .contains("Rank-deficient Hessian (rank 1 of 2)"));
        let json: serde_json::Value = serde_json::from_str(&fit.to_json_string().unwrap()).unwrap();
        assert_eq!(json["uncertainty"]["status"], "rank_deficient");
        assert_eq!(json["uncertainty"]["rank"], 1);
    }
}

#[cfg(feature = "backend-ndarray")]
#[test]
fn ndarray_reports_the_resolved_subspace() {
    let fit = LBFGSB::<f64, ganesh::NdArrayProvider>::default()
        .process_default(&FlatDirection, &(), [0.0, 0.0])
        .unwrap();
    assert_rotated_rank_deficiency(&fit);
}

#[cfg(feature = "backend-faer")]
#[test]
fn faer_reports_the_resolved_subspace() {
    let fit = LBFGSB::<f64, ganesh::FaerProvider>::default()
        .process_default(&FlatDirection, &(), [0.0, 0.0])
        .unwrap();
    assert_rotated_rank_deficiency(&fit);
}

#[test]
fn rank_uses_relative_curvature_and_rejects_indefinite_hessians() {
    let mut status = GradientStatus::<f64>::default();
    status.initialize([0.0, 0.0].into(), 0.0);
    status.set_hess(Matrix::from_vec(2, 2, vec![1e-200, 0.0, 0.0, 2e-200]));
    let Uncertainty::Estimated { covariance, .. } = &status.uncertainty else {
        panic!(
            "expected a full-rank estimate, got {:?}",
            status.uncertainty
        );
    };
    assert_eq!(status.uncertainty.rank(), Some(2));
    assert!((covariance.get(0, 0) / 1e200 - 1.0).abs() < 1e-12);

    // This indefinite Hessian's inverse has a positive diagonal.
    status.set_hess(Matrix::from_vec(2, 2, vec![-1.0, 2.0, 2.0, -1.0]));
    assert!(matches!(
        status.uncertainty,
        Uncertainty::Unavailable {
            reason: UncertaintyFailure::NegativeCurvature
        }
    ));
}

#[test]
fn required_evaluation_errors_still_propagate() {
    let problem = Quadratic {
        final_hessian: Ok(Matrix::identity(1)),
    };
    let result = LBFGSB::<f64>::default().process_default(&problem, &(), [f64::INFINITY]);
    assert_eq!(result.unwrap_err(), "nonfinite trial point");
}

#[test]
fn invalid_fit_skips_the_final_hessian_request() {
    let problem = Quadratic {
        final_hessian: Ok(Matrix::identity(1)),
    };
    let fit = LBFGSB::<f64>::default()
        .process_default(&problem, &(), [f64::MAX])
        .unwrap();
    assert!(!fit.message.success());
    assert_eq!(fit.evals.h(), 0);
    assert!(matches!(
        fit.uncertainty,
        Uncertainty::Unavailable {
            reason: UncertaintyFailure::InvalidFit
        }
    ));
}

#[cfg(feature = "python")]
#[test]
fn python_summary_exposes_missing_uncertainty() {
    use ganesh::python::PyMinimizationSummary;
    use pyo3::prelude::*;

    let fit = LBFGSB::<f64>::default()
        .process_default(
            &Quadratic {
                final_hessian: Err("final Hessian failed"),
            },
            &(),
            [0.0],
        )
        .unwrap();
    Python::initialize();
    Python::attach(|py| {
        let summary = Py::new(py, PyMinimizationSummary::from(fit)).unwrap();
        let summary = summary.bind(py);
        assert!(summary.getattr("std").unwrap().is_none());
        assert!(summary.getattr("covariance").unwrap().is_none());
        assert_eq!(
            summary
                .getattr("uncertainty_failure")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "final Hessian evaluation failed"
        );
    });
}

#[cfg(feature = "python")]
#[test]
fn python_summary_exposes_rank_and_unresolved_directions() {
    use ganesh::python::PyMinimizationSummary;
    use pyo3::prelude::*;

    let fit = LBFGSB::<f64>::default()
        .process_default(&FlatDirection, &(), [0.0, 0.0])
        .unwrap();
    Python::initialize();
    Python::attach(|py| {
        let summary = Py::new(py, PyMinimizationSummary::from(fit)).unwrap();
        let summary = summary.bind(py);
        let rank = summary
            .getattr("uncertainty_rank")
            .unwrap()
            .extract::<usize>()
            .unwrap();
        let tolerance = summary
            .getattr("uncertainty_eigenvalue_tolerance")
            .unwrap()
            .extract::<f64>()
            .unwrap();
        assert_eq!(rank, 1);
        assert!(tolerance > 0.0);
        assert!(summary.getattr("covariance").unwrap().is_none());
        assert!(summary.getattr("std").unwrap().is_none());
        // The NumPy-backed properties require NumPy in the embedded Python environment.
        if py.import("numpy").is_ok() {
            let directions = summary
                .getattr("unresolved_directions")
                .unwrap()
                .call_method0("tolist")
                .unwrap()
                .extract::<Vec<Vec<f64>>>()
                .unwrap();
            assert_eq!(directions.len(), 1);
            assert_eq!(directions[0].len(), 2);
            assert!((directions[0][0] + directions[0][1]).abs() < 1e-12);
        }
    });
}
