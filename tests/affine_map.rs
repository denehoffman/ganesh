use ganesh::{
    core::EvaluationBudget,
    error::GaneshError,
    traits::{AffineMap, CostFunction, Gradient, GradientHessian, ValueGradientHessian},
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
