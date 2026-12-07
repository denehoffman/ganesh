use ganesh::{
    algorithms::gradient::{ProjectedGradient, ProjectedGradientConfig},
    core::EvaluationBudget,
    error::GaneshError,
    traits::{
        Algorithm, FixedTracePsd, IntersectionProjection, Projection, StopReason,
        ValueGradientObjective,
    },
    ComplexMatrix, Matrix, NalgebraProvider, RealScalar, SymmetricEigen, Vector,
};

const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

fn check_hermitian_projection<T: RealScalar, B: SymmetricEigen<T>>() {
    let projection = FixedTracePsd::hermitian(&[2], T::one()).unwrap();
    // Bloch vector (0.6, 0.8, 1.2), outside the unit ball.
    let matrix = ComplexMatrix::from_parts(
        Matrix::<T, B>::from_vec(
            2,
            2,
            [1.1, 0.3, 0.3, -0.1].into_iter().map(T::literal).collect(),
        ),
        Matrix::from_vec(
            2,
            2,
            [0.0, -0.4, 0.4, 0.0].into_iter().map(T::literal).collect(),
        ),
    )
    .unwrap();
    let point = projection.pack(&[matrix]).unwrap();
    let projected = projection.project(&point).unwrap();
    let norm = 2.44_f64.sqrt();
    let expected = [
        0.5 + 0.6 / norm,
        0.6 * INV_SQRT_2 / norm,
        0.8 * INV_SQRT_2 / norm,
        0.5 - 0.6 / norm,
    ];
    let tolerance = T::literal(32.0) * T::epsilon();
    for (value, target) in projected.to_vec().into_iter().zip(expected) {
        assert!(
            (value - T::literal(target)).abs() < tolerance,
            "{value} vs {target}"
        );
    }
    let unpacked = projection.unpack(&projected).unwrap();
    let values = unpacked[0].hermitian_eigenvalues().unwrap().to_vec();
    assert!(values.iter().any(|value| value.abs() < tolerance));
    assert!(
        projected
            .sub(&projection.project(&projected).unwrap())
            .norm()
            < tolerance
    );
}

#[test]
fn projection_uses_the_frobenius_metric_on_hermitian_blocks() {
    check_hermitian_projection::<f64, NalgebraProvider>();
    check_hermitian_projection::<f32, NalgebraProvider>();
    #[cfg(feature = "backend-faer")]
    {
        check_hermitian_projection::<f64, ganesh::FaerProvider>();
        check_hermitian_projection::<f32, ganesh::FaerProvider>();
    }
    #[cfg(feature = "backend-ndarray")]
    {
        check_hermitian_projection::<f64, ganesh::NdArrayProvider>();
        check_hermitian_projection::<f32, ganesh::NdArrayProvider>();
    }
}

#[test]
fn simplex_projection_preserves_a_small_trace_across_tied_blocks() {
    let projection = FixedTracePsd::symmetric(&[2, 1], 1.0).unwrap();
    let point: Vector = [1e30, 0.0, 1e30, 1e30].into();
    let projected = projection.project(&point).unwrap();
    let expected: Vector = [1.0 / 3.0, 0.0, 1.0 / 3.0, 1.0 / 3.0].into();
    assert!(projected.sub(&expected).norm() < 1e-14);
}

fn pin_x_target(target: f64) -> impl Projection + Clone {
    move |point: &Vector| {
        let mut pinned = point.clone();
        pinned.set(1, target * INV_SQRT_2);
        Ok(pinned)
    }
}

#[test]
fn projected_gradient_matches_conic_support_bounds_and_affine_ranges() {
    let cone = FixedTracePsd::hermitian(&[2], 1.0).unwrap();
    let support = ValueGradientObjective::new(|point: &Vector, _: &()| {
        (
            -point.get(1) / INV_SQRT_2,
            [0.0, -1.0 / INV_SQRT_2, 0.0, 0.0].into(),
        )
    });
    let result = ProjectedGradient::default()
        .process_with_default_callbacks(
            &support,
            &(),
            [0.5, 0.0, 0.0, 0.5],
            ProjectedGradientConfig::new(cone.clone()),
        )
        .unwrap();
    assert!(result.fit.message.success());
    assert!((result.fit.fx + 1.0).abs() < 1e-12);

    let slice = IntersectionProjection::new(pin_x_target(0.6), cone, 1e-11, 2000).unwrap();
    let linear = ValueGradientObjective::new(|point: &Vector, sign: &f64| {
        (
            sign * (point.get(0) - point.get(3)),
            [*sign, 0.0, 0.0, -*sign].into(),
        )
    });
    for sign in [-1.0, 1.0] {
        let result = ProjectedGradient::default()
            .process_with_default_callbacks(
                &linear,
                &sign,
                [0.5, 0.0, 0.0, 0.5],
                ProjectedGradientConfig::new(slice.clone())
                    .with_step_size(0.2)
                    .unwrap(),
            )
            .unwrap();
        assert!(result.fit.message.success(), "{}", result.fit.message);
        assert!((result.fit.fx + 0.8).abs() < 1e-9);
        assert!((result.fit.x.get(1) / INV_SQRT_2 - 0.6).abs() < 2e-10);
    }
}

#[test]
fn projected_gradient_matches_the_analytic_hermitian_profile() {
    let cone = FixedTracePsd::hermitian(&[2], 1.0).unwrap();
    let objective = ValueGradientObjective::new(|point: &Vector, _: &()| {
        let z = point.get(0) - point.get(3);
        let value = -7.0 * z.ln_1p() - 3.0 * (-z).ln_1p();
        let slope = -7.0 / (1.0 + z) + 3.0 / (1.0 - z);
        (value, [slope, 0.0, 0.0, -slope].into())
    });
    for (target, expected) in [(0.6, 0.4), (0.95, (1.0 - 0.95_f64.powi(2)).sqrt())] {
        let projection =
            IntersectionProjection::new(pin_x_target(target), cone.clone(), 1e-11, 4000).unwrap();
        let result = ProjectedGradient::default()
            .process_with_default_callbacks(
                &objective,
                &(),
                [0.5, 0.0, 0.0, 0.5],
                ProjectedGradientConfig::new(projection)
                    .with_step_size(0.05)
                    .unwrap(),
            )
            .unwrap();
        assert!(result.fit.message.success(), "{}", result.fit.message);
        assert!((result.fit.x.get(1) / INV_SQRT_2 - target).abs() < 2e-10);
        assert!((result.fit.x.get(0) - result.fit.x.get(3) - expected).abs() < 2e-8);
        assert!(result.projected_gradient_norm.unwrap() <= f64::EPSILON.sqrt());
    }

    let outside = IntersectionProjection::new(pin_x_target(1.01), cone, 1e-11, 50).unwrap();
    assert!(matches!(
        outside.project(&[0.5, 0.0, 0.0, 0.5].into()),
        Err(GaneshError::NumericalError(_))
    ));
}

#[test]
fn projected_gradient_respects_the_budget_after_a_feasible_initial_evaluation() {
    let projection = |x: &Vector| Ok([x.get(0).clamp(0.0, 1.0)].into());
    let objective = ValueGradientObjective::new(|x: &Vector, _: &()| {
        let x = x.get(0);
        assert!((0.0..=1.0).contains(&x));
        let error = x - 0.4;
        (error * error, [2.0 * error].into())
    });
    let budget = EvaluationBudget::new(1);
    let result = ProjectedGradient::default()
        .process_with_default_callbacks(
            &budget.with_derivatives(&objective),
            &(),
            [2.0],
            ProjectedGradientConfig::new(projection),
        )
        .unwrap();
    assert_eq!(result.fit.x, [1.0].into());
    assert_eq!(
        result.fit.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
}
