use ganesh::{
    algorithms::least_squares::LevenbergMarquardt,
    error::GaneshError,
    traits::{Algorithm, BasisEvaluation, LeastSquaresProblem, VariableProjection},
    Matrix, NalgebraProvider, QrLeastSquares, RealScalar, Vector,
};
use std::convert::Infallible;

#[test]
fn analytic_reduced_jacobian_matches_differences_with_nonzero_residuals() {
    let times = [0.0_f64, 0.15, 0.4, 0.7, 1.0, 1.6, 2.1, 3.0];
    let observations = Vector::from_vec(vec![2.8, 2.0, 0.9, 1.0, 0.4, 0.9, 2.1, 1.7]);
    let basis = |x: &Vector, _: &()| {
        let (a, b) = (x.get(0), x.get(1));
        let mut design = Vec::new();
        let mut da = Vec::new();
        let mut db = Vec::new();
        for t in times {
            let exponential = (-a * t).exp();
            design.extend([1.0, exponential, (b * t).sin()]);
            da.extend([0.0, -t * exponential, 0.0]);
            db.extend([0.0, 0.0, t * (b * t).cos()]);
        }
        Ok::<_, Infallible>(BasisEvaluation {
            design: Matrix::from_vec(times.len(), 3, design),
            derivatives: Some(vec![
                Matrix::from_vec(times.len(), 3, da),
                Matrix::from_vec(times.len(), 3, db),
            ]),
        })
    };
    let model = VariableProjection::new(observations.clone(), basis).unwrap();
    let x: Vector = [0.9, 1.3].into();
    let fit = model.project(&x, &()).unwrap();
    let design = basis(&x, &()).unwrap().design;
    let fitted = design.mul_vec(&fit.coefficients).sub(&observations);
    assert!(fitted.sub(&fit.residuals).norm() < 1e-12);
    assert!(fit.residuals.norm() > 0.2);
    assert!(design.transpose_mul_vec(&fit.residuals).norm() < 1e-12);

    let jacobian = fit.jacobian.unwrap();
    let step = 1e-5;
    for column in 0..x.len() {
        let mut probe = x.clone();
        probe.set(column, x.get(column) + step);
        let upper = model.project(&probe, &()).unwrap().residuals;
        probe.set(column, x.get(column) - step);
        let lower = model.project(&probe, &()).unwrap().residuals;
        for row in 0..times.len() {
            let numerical = (upper.get(row) - lower.get(row)) / (2.0 * step);
            assert!((jacobian.get(row, column) - numerical).abs() < 2e-9);
        }
    }
}

fn check_decay_fit<T: RealScalar, B: QrLeastSquares<T>>(analytic: bool, tolerance: f64) {
    let times = [0.0, 0.2, 0.5, 0.9, 1.5, 2.0, 2.7, 3.5].repeat(2);
    // Opposite measurement errors keep the exact optimum while leaving a
    // nonzero residual for LM's normalized orthogonality test.
    let observations = Vector::<T, B>::from_vec(
        times
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let offset = if i < times.len() / 2 { -0.35 } else { -0.45 };
                T::literal((-0.8_f64 * t).exp().mul_add(2.5, offset))
            })
            .collect(),
    );
    let model = VariableProjection::new(observations, |rate: &Vector<T, B>, _: &()| {
        let exponentials = || {
            times
                .iter()
                .map(|&time| (T::literal(-time) * rate.get(0)).exp())
        };
        let entries = exponentials().flat_map(|value| [value, T::one()]).collect();
        let derivatives = analytic.then(|| {
            vec![Matrix::from_vec(
                times.len(),
                2,
                times
                    .iter()
                    .zip(exponentials())
                    .flat_map(|(&time, value)| [T::literal(-time) * value, T::zero()])
                    .collect(),
            )]
        });
        Ok::<_, Infallible>(BasisEvaluation {
            design: Matrix::from_vec(times.len(), 2, entries),
            derivatives,
        })
    })
    .unwrap();
    let fit = LevenbergMarquardt::<T, B>::default()
        .process_default(&model, &(), Vector::from_vec(vec![T::literal(0.4)]))
        .unwrap();
    assert!(
        fit.fit.message.success(),
        "{} using {} on {}",
        fit.fit.message,
        std::any::type_name::<T>(),
        std::any::type_name::<B>(),
    );
    assert_eq!(fit.fit.x.len(), 1);
    let projection = model.project(&fit.fit.x, &()).unwrap();
    for (actual, expected) in [
        (fit.fit.x.get(0), 0.8),
        (projection.coefficients.get(0), 2.5),
        (projection.coefficients.get(1), -0.4),
    ] {
        let actual = actual.to_f64().unwrap();
        assert!(
            (actual - expected).abs() < tolerance,
            "{actual} vs {expected}"
        );
    }
    if analytic {
        assert_eq!(fit.fit.evals.f(), fit.fit.evals.g());
    } else {
        assert!(fit.fit.evals.f() > fit.fit.evals.g());
    }
}

#[test]
fn elimination_fits_the_nonlinear_rate_on_supported_backends() {
    check_decay_fit::<f64, NalgebraProvider>(true, 1e-6);
    check_decay_fit::<f64, NalgebraProvider>(false, 1e-6);
    check_decay_fit::<f32, NalgebraProvider>(true, 1e-3);
    #[cfg(feature = "backend-faer")]
    {
        check_decay_fit::<f64, ganesh::FaerProvider>(true, 1e-6);
        check_decay_fit::<f32, ganesh::FaerProvider>(true, 1e-3);
    }
    #[cfg(feature = "backend-ndarray")]
    {
        check_decay_fit::<f64, ganesh::NdArrayProvider>(true, 1e-6);
        check_decay_fit::<f32, ganesh::NdArrayProvider>(true, 1e-3);
    }
}

#[test]
fn column_scaling_preserves_coefficients_in_original_units() {
    let basis = |_: &Vector, _: &()| {
        Ok::<BasisEvaluation, Infallible>(
            Matrix::from_vec(3, 2, vec![1e120, 0.0, 0.0, 1e-120, 1e120, 1e-120]).into(),
        )
    };
    let model = VariableProjection::new([2.0, 3.0, 5.0].into(), basis).unwrap();
    let projection = model.project(&[0.0].into(), &()).unwrap();
    assert!((projection.coefficients.get(0).mul_add(1e120, -2.0)).abs() < 1e-12);
    assert!((projection.coefficients.get(1).mul_add(1e-120, -3.0)).abs() < 1e-12);
    assert!(projection.residuals.norm() < 1e-12);
}

#[test]
fn rank_deficiency_is_reported_and_can_reject_a_trial() {
    let basis = |_: &Vector, _: &()| {
        Ok::<BasisEvaluation, Infallible>(
            Matrix::from_vec(3, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0]).into(),
        )
    };
    let model = VariableProjection::new([1.0, 2.0, 4.0].into(), basis).unwrap();
    let error = model.project(&[0.0].into(), &()).unwrap_err();
    assert!(matches!(
        error,
        GaneshError::RankDeficientLinearModel {
            rank: 1,
            columns: 2
        }
    ));
    assert!(model.is_recoverable_trial_error(&error));
    let result = LevenbergMarquardt::default().process_default(&model, &(), [0.0]);
    assert!(matches!(
        result,
        Err(GaneshError::Evaluation(
            GaneshError::RankDeficientLinearModel { .. }
        ))
    ));
}

#[test]
fn basis_and_derivative_shapes_are_checked_before_solving() {
    for (rows, cols, derivative_shape) in [(2, 2, (2, 2)), (3, 4, (3, 4)), (3, 2, (3, 1))] {
        let basis = |_: &Vector, _: &()| {
            Ok::<_, Infallible>(BasisEvaluation {
                design: Matrix::zeros(rows, cols),
                derivatives: Some(vec![Matrix::zeros(derivative_shape.0, derivative_shape.1)]),
            })
        };
        let model = VariableProjection::new([1.0, 2.0, 4.0].into(), basis).unwrap();
        assert!(matches!(
            model.project(&[0.0].into(), &()),
            Err(GaneshError::ConfigError(_))
        ));
    }
}
