use ganesh::{
    algorithms::gradient::{ConjugateGradient, LBFGSB},
    core::EvaluationBudget,
    traits::{Algorithm, Gradient, Objective, ValueGradientObjective},
    LinearAlgebra, NalgebraProvider, SymmetricEigen, Vector,
};
use std::cell::Cell;

fn fit_with_numerical_gradient<B: LinearAlgebra<f32> + SymmetricEigen<f32>>() {
    let objective = Objective::new(|x: &Vector<f32, B>, target: &f32| (x.get(0) - target).powi(2));
    let fit = ConjugateGradient::<f32, B>::default()
        .process_default(&objective, &2.0, [-1.0])
        .unwrap();
    assert!(fit.message.success());
    assert!((fit.x.get(0) - 2.0).abs() < 0.01);
}

#[test]
fn value_closure_uses_numerical_gradients_for_f32() {
    fit_with_numerical_gradient::<NalgebraProvider>();
    #[cfg(feature = "backend-ndarray")]
    fit_with_numerical_gradient::<ganesh::NdArrayProvider>();
}

#[test]
fn fallible_value_closure_preserves_the_initialization_error() {
    let objective = Objective::try_new(|_: &Vector, _: &()| Err("objective unavailable"));
    let result = LBFGSB::<f64>::default().process_default(&objective, &(), [0.0]);
    assert_eq!(result.unwrap_err(), "objective unavailable");
}

#[test]
fn fused_closure_uses_one_call_under_an_evaluation_budget() {
    let calls = Cell::new(0);
    let objective = ValueGradientObjective::new(|x: &Vector, target: &f64| {
        calls.set(calls.get() + 1);
        let residual = x.get(0) - target;
        (residual * residual, [2.0 * residual].into())
    });
    let budget = EvaluationBudget::new(1);
    let objective = budget.with_derivatives(&objective);
    let (value, gradient) = objective
        .evaluate_with_gradient(&[3.0].into(), &1.0)
        .unwrap();
    assert_eq!(value, 4.0);
    assert_eq!(gradient, [4.0].into());
    assert_eq!(calls.get(), 1);
    assert_eq!(budget.attempted(), 1);
}
