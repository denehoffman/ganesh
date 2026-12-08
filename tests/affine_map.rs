use ganesh::{
    algorithms::gradient::{LBFGSBConfig, LBFGSBErrorMode, LBFGSB},
    core::EvaluationBudget,
    error::GaneshError,
    traits::{
        AffineMap, Algorithm, CostFunction, Gradient, GradientHessian, NormalizedCholesky,
        StopReason, Transform, ValueGradientHessian, ValueGradientObjective,
    },
    LinearAlgebra, Matrix, NalgebraProvider, Vector,
};
use std::cell::RefCell;

fn tied_map<B: LinearAlgebra<f64>>() -> AffineMap<f64, B> {
    AffineMap::new(
        Matrix::from_vec(3, 2, vec![1.0, 0.0, 2.0, 1.0, 0.0, 0.0]),
        [1.0, -1.0, 4.0],
    )
    .unwrap()
}

fn check_pullbacks<B: LinearAlgebra<f64>>() {
    let map = tied_map::<B>();
    assert_eq!(map.internal_dimension(), 2);
    assert_eq!(map.external_dimension(), 3);
    assert_eq!(
        map.to_external(&[2.0, 3.0].into()).unwrap().to_vec(),
        [3.0, 6.0, 4.0]
    );
    assert_eq!(
        map.pullback_gradient(&[6.0, 18.0, 16.0].into())
            .unwrap()
            .to_vec(),
        [42.0, 18.0]
    );
    let hessian = map
        .pullback_hessian(&Matrix::from_vec(
            3,
            3,
            vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0],
        ))
        .unwrap();
    assert_eq!((hessian.rows(), hessian.cols()), (2, 2));
    assert_eq!(hessian.get(0, 0), 14.0);
    assert_eq!(hessian.get(0, 1), 6.0);
    assert_eq!(hessian.get(1, 0), 6.0);
    assert_eq!(hessian.get(1, 1), 3.0);
}

#[test]
fn rectangular_map_pulls_back_derivatives() {
    check_pullbacks::<NalgebraProvider>();
    #[cfg(feature = "backend-ndarray")]
    check_pullbacks::<ganesh::NdArrayProvider>();
}

#[test]
fn many_to_one_maps_can_be_used_as_readouts() {
    let map = AffineMap::<f64>::new(Matrix::from_vec(1, 2, vec![1.0, -1.0]), [3.0]).unwrap();
    assert_eq!(map.to_external(&[1.0, 2.0].into()).unwrap(), [2.0].into());
    assert_eq!(map.to_external(&[4.0, 5.0].into()).unwrap(), [2.0].into());
}

#[test]
fn affine_operations_check_geometry() {
    assert!(AffineMap::<f64>::new(Matrix::zeros(0, 1), []).is_err());
    assert!(AffineMap::<f64>::new(Matrix::zeros(1, 0), [0.0]).is_err());
    assert!(AffineMap::<f64>::new(Matrix::identity(2), [0.0]).is_err());
    assert!(AffineMap::<f64>::new(Matrix::identity(1), [f64::NAN]).is_err());
    assert!(AffineMap::<f64>::new(Matrix::from_vec(1, 1, vec![f64::INFINITY]), [0.0]).is_err());

    let map = tied_map::<NalgebraProvider>();
    assert!(map.to_external(&[2.0].into()).is_err());
    assert!(map.pullback_gradient(&[6.0, 18.0].into()).is_err());
    assert!(map.pullback_hessian(&Matrix::zeros(2, 3)).is_err());
    assert!(map.pullback_hessian(&Matrix::zeros(3, 2)).is_err());
}

#[test]
fn checked_inverse_can_choose_one_of_several_preimages() {
    let map =
        AffineMap::<f64, NalgebraProvider>::new(Matrix::from_vec(1, 2, vec![1.0, -1.0]), [3.0])
            .unwrap();
    let output = [2.0].into();
    assert!(map.to_internal(&output).is_err());

    let map = map.with_inverse(|x| Ok([4.0, 7.0 - x.get(0)].into()));
    let internal = map.to_internal(&output).unwrap();
    assert_eq!(internal, [4.0, 5.0].into());
    assert_eq!(map.try_to_external(&internal).unwrap(), output);
    assert!(map.try_to_external(&output).is_err());
    assert!(map.to_internal(&[1.0, 2.0].into()).is_err());
    assert!(map.to_internal(&[f64::NAN].into()).is_err());
}

#[test]
fn checked_inverse_rejects_invalid_callback_outputs() {
    let map =
        AffineMap::<f64, NalgebraProvider>::new(Matrix::from_vec(1, 2, vec![1.0, -1.0]), [3.0])
            .unwrap();
    let output = [2.0].into();
    for invalid in [vec![1.0], vec![f64::INFINITY, 1.0], vec![1.0, 1.0]] {
        let invalid = Vector::from_vec(invalid);
        let map = map.clone().with_inverse(move |_| Ok(invalid.clone()));
        assert!(matches!(
            map.to_internal(&output),
            Err(GaneshError::ConfigError(_))
        ));
    }
    let map = map.with_inverse(|_| Err(GaneshError::NumericalError("inverse failed".into())));
    assert!(matches!(
        map.to_internal(&output),
        Err(GaneshError::NumericalError(message)) if message == "inverse failed"
    ));
}

#[test]
fn inverse_round_trip_checks_use_the_scale_of_each_affine_row() {
    let cancellation =
        AffineMap::<f64, NalgebraProvider>::new(Matrix::from_vec(1, 1, vec![3.0]), [-0.3])
            .unwrap()
            .with_inverse(|_| Ok([0.1].into()));
    assert!(cancellation.to_internal(&[0.0].into()).is_ok());

    let tiny = AffineMap::<f32, NalgebraProvider>::new(Matrix::from_vec(1, 1, vec![1e-12]), [0.0])
        .unwrap()
        .with_inverse(|_| Ok([0.0].into()));
    assert!(tiny.to_internal(&[1e-12].into()).is_err());
}

#[test]
fn chained_readout_can_refit_from_the_previous_external_result() {
    let chart = NormalizedCholesky::symmetric_with_trace(&[2], 1.0).unwrap();
    let readout = AffineMap::new(
        Matrix::from_vec(2, 3, vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
        [0.0, 0.0],
    )
    .unwrap()
    .with_inverse(|x| Ok([x.get(1), x.get(0), 1.0 - x.get(1)].into()));
    let chain = chart.then(readout);
    let config = || {
        LBFGSBConfig::<f64>::default()
            .with_transform(chain.clone())
            .unwrap()
            .with_error_mode(LBFGSBErrorMode::Skip)
    };
    let objective = ValueGradientObjective::new(|x: &Vector, target: &Vector| {
        let residual = x.sub(target);
        (residual.dot(&residual), residual.scale(2.0))
    });
    let target: Vector = [0.08, 0.6].into();
    let mut solver = LBFGSB::default();
    let fit = solver
        .process_with_default_callbacks(&objective, &target, [0.0, 0.5], config())
        .unwrap();
    assert!(fit.message.success(), "{}", fit.message);
    assert!(fit.x.sub(&target).norm() < 1e-5);

    let new_target: Vector = [-0.04, 0.45].into();
    let refit = solver
        .process_with_default_callbacks(&objective, &new_target, fit.x.clone(), config())
        .unwrap();
    assert!(refit.message.success(), "{}", refit.message);
    assert!(refit.x0.sub(&fit.x).norm() < 1e-14);
    assert!(refit.x.sub(&new_target).norm() < 1e-5);

    let invalid = solver
        .process_with_default_callbacks(&objective, &target, [0.6, 0.5], config())
        .unwrap();
    assert_eq!(
        invalid.message.stop_reason(),
        Some(StopReason::InvalidInitialization)
    );
    assert_eq!(invalid.evals.f(), 0);
}

#[derive(Default)]
struct Quadratic {
    calls: RefCell<Vec<&'static str>>,
}

impl Quadratic {
    fn derivatives(x: &Vector) -> ValueGradientHessian<f64, NalgebraProvider> {
        let gradient = Vector::from_vec(vec![2.0 * x.get(0), 3.0 * x.get(1), 4.0 * x.get(2)]);
        let hessian = Matrix::from_vec(3, 3, vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        (0.5 * x.dot(&gradient), gradient, hessian)
    }
}

impl CostFunction<f64, NalgebraProvider, (), &'static str> for Quadratic {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, &'static str> {
        self.calls.borrow_mut().push("value");
        if x.get(0) < 0.0 {
            return Err("outside domain");
        }
        Ok(Self::derivatives(x).0)
    }

    fn is_recoverable_trial_error(&self, error: &&'static str) -> bool {
        *error == "outside domain"
    }
}

impl Gradient<f64, NalgebraProvider, (), &'static str> for Quadratic {
    fn gradient(&self, x: &Vector, _: &()) -> Result<Vector, &'static str> {
        self.calls.borrow_mut().push("gradient");
        Ok(Self::derivatives(x).1)
    }

    fn hessian(&self, x: &Vector, _: &()) -> Result<Matrix, &'static str> {
        self.calls.borrow_mut().push("hessian");
        Ok(Self::derivatives(x).2)
    }

    fn evaluate_with_gradient(&self, x: &Vector, _: &()) -> Result<(f64, Vector), &'static str> {
        self.calls.borrow_mut().push("value and gradient");
        let (value, gradient, _) = Self::derivatives(x);
        Ok((value, gradient))
    }

    fn gradient_with_hessian(
        &self,
        x: &Vector,
        _: &(),
    ) -> Result<GradientHessian<f64, NalgebraProvider>, &'static str> {
        self.calls.borrow_mut().push("gradient and hessian");
        let (_, gradient, hessian) = Self::derivatives(x);
        Ok((gradient, hessian))
    }

    fn evaluate_with_gradient_and_hessian(
        &self,
        x: &Vector,
        _: &(),
    ) -> Result<ValueGradientHessian<f64, NalgebraProvider>, &'static str> {
        self.calls.borrow_mut().push("value, gradient and hessian");
        Ok(Self::derivatives(x))
    }
}

#[test]
fn projected_objective_preserves_fused_evaluations() {
    let map = tied_map::<NalgebraProvider>();
    let problem = Quadratic::default();
    let objective = map.project(&problem);
    let point: Vector = [2.0, 3.0].into();
    let gradient: Vector = [42.0, 18.0].into();
    let hessian = Matrix::from_vec(2, 2, vec![14.0, 6.0, 6.0, 3.0]);

    assert_eq!(objective.evaluate(&point, &()).unwrap(), 95.0);
    assert_eq!(objective.gradient(&point, &()).unwrap(), gradient);
    assert_eq!(objective.hessian(&point, &()).unwrap(), hessian);
    assert_eq!(
        objective.evaluate_with_gradient(&point, &()).unwrap(),
        (95.0, gradient.clone())
    );
    assert_eq!(
        objective.gradient_with_hessian(&point, &()).unwrap(),
        (gradient.clone(), hessian.clone())
    );
    assert_eq!(
        objective
            .evaluate_with_gradient_and_hessian(&point, &())
            .unwrap(),
        (95.0, gradient, hessian)
    );
    assert_eq!(
        *problem.calls.borrow(),
        [
            "value",
            "gradient",
            "hessian",
            "value and gradient",
            "gradient and hessian",
            "value, gradient and hessian"
        ]
    );
}

#[test]
fn projected_objective_preserves_error_policy() {
    let map = tied_map::<NalgebraProvider>();
    let problem = Quadratic::default();
    let objective = map.project(&problem);
    let wrong_dimension = objective.evaluate(&[1.0].into(), &()).unwrap_err();
    assert!(matches!(wrong_dimension, GaneshError::ConfigError(_)));
    assert!(!objective.is_recoverable_trial_error(&wrong_dimension));
    assert!(problem.calls.borrow().is_empty());

    let outside = objective.evaluate(&[-2.0, 0.0].into(), &()).unwrap_err();
    assert!(matches!(outside, GaneshError::Evaluation("outside domain")));
    assert!(objective.is_recoverable_trial_error(&outside));

    let budget = EvaluationBudget::new(0);
    let limited = budget.with_derivatives(&problem);
    let projected = map.project(&limited);
    let exhausted = projected
        .evaluate_with_gradient(&[0.0, 0.0].into(), &())
        .unwrap_err();
    assert_eq!(projected.exhausted_evaluation_limit(&exhausted), Some(0));
}
