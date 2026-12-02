use ganesh::{
    algorithms::gradient::{LBFGSBConfig, LBFGSB},
    error::{FiniteDifferenceError, GaneshError},
    traits::{Algorithm, BoundedFiniteDifferences, CostFunction, Gradient},
    NalgebraProvider, ScaleTransform, Vector,
};

struct BoxQuadratic;

impl CostFunction<f64, NalgebraProvider, (), &'static str> for BoxQuadratic {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, &'static str> {
        let x = x.get(0);
        if !(0.0..=1.0).contains(&x) {
            return Err("outside objective domain");
        }
        Ok((x + 0.5).powi(2))
    }
}

#[test]
fn lbfgsb_differentiates_and_finalizes_at_an_active_bound() {
    let bounds = [(0.0, 1.0)];
    let numerical = BoundedFiniteDifferences::new(&BoxQuadratic, bounds).unwrap();
    for start in [0.0, 0.75, 1.0] {
        let result = LBFGSB::<f64>::default()
            .process_with_default_callbacks(
                &numerical,
                &(),
                [start],
                LBFGSBConfig::default().with_bounds(bounds).unwrap(),
            )
            .unwrap();
        assert!(result.message.success());
        assert_eq!(result.x.get(0), 0.0);
        assert!((result.covariance().unwrap().get(0, 0) - 0.5).abs() < 1e-4);
    }
}

#[test]
fn scaled_lbfgsb_uses_external_finite_difference_limits() {
    let bounds = [(0.0, 1.0)];
    let numerical = BoundedFiniteDifferences::new(&BoxQuadratic, bounds).unwrap();
    let scale = ScaleTransform::from_parameter_scales([3.0])
        .unwrap()
        .with_external_bounds(bounds)
        .unwrap();
    let config = LBFGSBConfig::default()
        .with_bounds(scale.internal_bounds().unwrap().iter().copied())
        .unwrap()
        .with_transform(scale)
        .unwrap();
    let result = LBFGSB::<f64>::default()
        .process_with_default_callbacks(&numerical, &(), [1.0], config)
        .unwrap();
    assert!(result.message.success());
    assert_eq!(result.x.get(0), 0.0);
    assert!((result.covariance().unwrap().get(0, 0) - 0.5).abs() < 1e-4);
}

struct Linear;

impl CostFunction<f32> for Linear {
    fn evaluate(&self, x: &Vector<f32>, _: &()) -> Result<f32, std::convert::Infallible> {
        Ok(x.get(0))
    }
}

#[test]
fn adjacent_f32_bounds_use_the_only_representable_secant() {
    let left = 1.0_f32;
    let right = left.next_up();
    let numerical = BoundedFiniteDifferences::new(&Linear, [(left, right)]).unwrap();
    for x in [left, right] {
        assert_eq!(numerical.gradient(&[x].into(), &()).unwrap().get(0), 1.0);
    }
    assert!(matches!(
        numerical.gradient(&[0.0].into(), &()),
        Err(GaneshError::FiniteDifference(
            FiniteDifferenceError::InvalidCoordinate { index: 0 }
        ))
    ));
}

#[test]
fn the_adapter_distinguishes_geometry_errors_from_callback_errors() {
    let adapter = BoundedFiniteDifferences::new(&BoxQuadratic, [(-1.0, 1.0)]).unwrap();

    let outside_box = adapter.evaluate(&[-2.0].into(), &()).unwrap_err();
    assert!(matches!(
        outside_box,
        GaneshError::FiniteDifference(FiniteDifferenceError::InvalidCoordinate { index: 0 })
    ));
    assert!(adapter.is_recoverable_trial_error(&outside_box));

    let callback_error = adapter.evaluate(&[-0.5].into(), &()).unwrap_err();
    assert!(matches!(
        callback_error,
        GaneshError::Evaluation("outside objective domain")
    ));
    assert!(!adapter.is_recoverable_trial_error(&callback_error));
    let boxed: Box<dyn std::error::Error> = callback_error.into();
    assert!(boxed.to_string().contains("outside objective domain"));
}

struct CoupledQuadratic;

impl CostFunction<f64, NalgebraProvider, (), &'static str> for CoupledQuadratic {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, &'static str> {
        let (x, y) = (x.get(0), x.get(1));
        if !(0.0..=1.0).contains(&x) || !(-1.0..=0.0).contains(&y) {
            return Err("outside objective domain");
        }
        Ok((2.0 * x).mul_add(x, (1.25 * x).mul_add(y, 3.0 * y * y)))
    }
}

#[test]
fn one_sided_hessian_recovers_mixed_curvature_at_a_corner() {
    let numerical =
        BoundedFiniteDifferences::new(&CoupledQuadratic, [(0.0, 1.0), (-1.0, 0.0)]).unwrap();
    let (value, gradient, hessian) = numerical
        .evaluate_with_gradient_and_hessian(&[0.0, 0.0].into(), &())
        .unwrap();
    assert_eq!(value, 0.0);
    assert!(gradient.norm() < 1e-10);
    for (row, values) in [[4.0, 1.25], [1.25, 6.0]].iter().enumerate() {
        for (column, expected) in values.iter().enumerate() {
            assert!((hessian.get(row, column) - expected).abs() < 1e-8);
        }
    }
}
