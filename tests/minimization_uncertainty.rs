use ganesh::{
    algorithms::gradient::{ConjugateGradient, TrustRegion, LBFGSB},
    core::{SummaryExport, Uncertainty, UncertaintyFailure},
    traits::{Algorithm, CostFunction, Gradient, ValueGradientHessian},
    Matrix, NalgebraProvider, Vector,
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
            UncertaintyFailure::InvalidCovariance,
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
