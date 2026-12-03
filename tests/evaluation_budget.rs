use std::{cell::Cell, convert::Infallible, thread};

use ganesh::{
    algorithms::{
        gradient::{GradientStatus, LBFGSBConfig, LBFGSBErrorMode, LBFGSB},
        gradient_free::{DifferentialEvolution, DifferentialEvolutionConfig},
        mcmc::{AIESConfig, AIESInit, AIES},
    },
    core::{
        BudgetedObjective, Callbacks, EvalCounts, EvaluationBudget, MaxSteps, Uncertainty,
        UncertaintyFailure,
    },
    error::GaneshError,
    traits::{
        Algorithm, BoundedFiniteDifferences, CheckpointableAlgorithm, CostFunction, Gradient,
        LogDensity, StopReason,
    },
    NalgebraProvider, Vector,
};

#[derive(Default)]
struct CountedQuadratic(Cell<usize>);

impl CostFunction for CountedQuadratic {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
        self.0.set(self.0.get() + 1);
        Ok(x.dot(x))
    }
}

impl LogDensity for CountedQuadratic {
    fn log_density(&self, x: &Vector, args: &()) -> Result<f64, Infallible> {
        self.evaluate(x, args).map(|value| -value)
    }
}

#[test]
fn zero_budget_never_calls_the_evaluation() {
    let budget = EvaluationBudget::new(0);
    let result = budget.evaluate::<(), Infallible>(|| panic!("zero budget invoked the callback"));
    assert!(matches!(
        result,
        Err(GaneshError::EvaluationLimit { limit: 0 })
    ));
    assert_eq!(budget.attempted(), 0);
}

#[test]
fn failed_calls_keep_the_original_error_and_consume_the_budget() {
    struct RejectedTrial;

    impl CostFunction<f64, NalgebraProvider, (), &'static str> for RejectedTrial {
        fn evaluate(&self, _: &Vector, _: &()) -> Result<f64, &'static str> {
            Err("outside domain")
        }

        fn is_recoverable_trial_error(&self, error: &&'static str) -> bool {
            *error == "outside domain"
        }
    }

    let budget = EvaluationBudget::new(1);
    let problem = budget.value_only(&RejectedTrial);
    let point = [0.0].into();
    let original = problem.evaluate(&point, &()).unwrap_err();
    assert!(matches!(
        original,
        GaneshError::Evaluation("outside domain")
    ));
    assert!(problem.is_recoverable_trial_error(&original));
    let exhausted = problem.evaluate(&point, &()).unwrap_err();
    assert!(matches!(
        exhausted,
        GaneshError::EvaluationLimit { limit: 1 }
    ));
    assert!(!problem.is_recoverable_trial_error(&exhausted));
    assert_eq!(budget.attempted(), 1);
}

#[test]
fn a_shared_budget_reserves_calls_across_workers() {
    let budget = EvaluationBudget::new(17);
    let allowed = thread::scope(|scope| {
        let evaluate = || {
            (0..20)
                .filter(|_| budget.evaluate(|| Ok::<(), Infallible>(())).is_ok())
                .count()
        };
        let first = scope.spawn(evaluate);
        let second = scope.spawn(evaluate);
        first.join().unwrap() + second.join().unwrap()
    });
    assert_eq!(allowed, budget.limit());
    assert_eq!(budget.attempted(), allowed);
}

#[test]
fn optimizer_reports_the_limit_inside_a_population_generation() {
    let budget = EvaluationBudget::new(6);
    let problem = CountedQuadratic::default();
    let fit = DifferentialEvolution::<f64>::default()
        .process(
            &budget.value_only(&problem),
            &(),
            [2.0],
            DifferentialEvolutionConfig::default()
                .with_population_size(4)
                .unwrap(),
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
    assert_eq!(fit.message.completed_steps(), Some(0));
    assert_eq!(fit.evals.f(), 6);
    assert_eq!(problem.0.get(), 6);
    assert_eq!(budget.attempted(), 6);
}

#[test]
fn sampler_checks_the_limit_inside_ensemble_initialization() {
    let budget = EvaluationBudget::new(2);
    let problem = CountedQuadratic::default();
    let result = AIES::<f64>::default().process(
        &budget.value_only(&problem),
        &(),
        AIESInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap(),
        AIESConfig::default(),
        Callbacks::empty().with_terminator(MaxSteps(1)),
    );
    assert!(matches!(
        result,
        Err(GaneshError::EvaluationLimit { limit: 2 })
    ));
    assert_eq!(problem.0.get(), 2);
    assert_eq!(budget.attempted(), 2);
}

#[test]
fn value_only_budget_counts_probes_inside_default_fused_requests() {
    let budget = EvaluationBudget::new(4);
    let problem = CountedQuadratic::default();
    let result = budget
        .value_only(&problem)
        .evaluate_with_gradient_and_hessian(&[1.0].into(), &());
    assert!(matches!(
        result,
        Err(GaneshError::EvaluationLimit { limit: 4 })
    ));
    assert_eq!(problem.0.get(), 4);
    assert_eq!(budget.attempted(), 4);
}

#[test]
fn bounded_finite_differences_charge_each_probe_to_the_same_budget() {
    let budget = EvaluationBudget::new(2);
    let bounds = [(0.0, 1.0)];
    let problem = CountedQuadratic::default();
    let bounded = BoundedFiniteDifferences::new(&problem, bounds)
        .unwrap()
        .with_evaluation_budget(&budget);
    let result = LBFGSB::<f64>::default().process(
        &bounded,
        &(),
        [0.0],
        LBFGSBConfig::default().with_bounds(bounds).unwrap(),
        Callbacks::empty().with_terminator(MaxSteps(1)),
    );
    let Err(error) = result else {
        panic!("the third probe should exceed the budget");
    };
    assert_eq!(bounded.exhausted_evaluation_limit(&error), Some(2));
    assert_eq!(problem.0.get(), 2);
    assert_eq!(budget.attempted(), 2);
}

#[test]
fn lbfgsb_returns_the_accepted_point_when_a_line_search_exceeds_the_budget() {
    let budget = EvaluationBudget::new(7);
    let problem = CountedQuadratic::default();
    let fit = LBFGSB::<f64>::default()
        .process(
            &budget.value_only(&problem),
            &(),
            [2.0],
            LBFGSBConfig::default().with_max_step(0.125).unwrap(),
            Callbacks::empty().with_terminator(MaxSteps(2)),
        )
        .unwrap();

    approx::assert_relative_eq!(fit.x.get(0), 1.5, epsilon = 1e-9);
    approx::assert_relative_eq!(fit.fx, 2.25, epsilon = 1e-9);
    assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
    assert_eq!(fit.message.completed_steps(), Some(1));
    assert_eq!(fit.evals, EvalCounts::new(3, 3, 0));
    assert!(matches!(
        fit.uncertainty,
        Uncertainty::Unavailable {
            reason: UncertaintyFailure::EvaluationLimit
        }
    ));
    assert_eq!(problem.0.get(), 7);
    assert_eq!(budget.attempted(), 7);
}

#[test]
fn lbfgsb_can_resume_a_budget_stopped_checkpoint_with_a_fresh_budget() {
    let init = [2.0].into();
    let config = LBFGSBConfig::default().with_max_step(0.125).unwrap();
    let problem = CountedQuadratic::default();
    let first_budget = EvaluationBudget::new(7);
    let first = first_budget.value_only(&problem);
    let mut solver = LBFGSB::<f64>::default();
    let mut status = GradientStatus::default();
    solver
        .initialize(&first, &mut status, &(), &init, &config)
        .unwrap();
    solver.step(0, &first, &mut status, &(), &config).unwrap();
    solver.step(1, &first, &mut status, &(), &config).unwrap();
    assert_eq!(
        status.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    let checkpoint = CheckpointableAlgorithm::<
        BudgetedObjective<'_, CountedQuadratic>,
        _,
        (),
        GaneshError,
    >::checkpoint(&solver, &status, 1);

    let next_budget = EvaluationBudget::new(4);
    let fit = LBFGSB::<f64>::default()
        .process_from_checkpoint(
            &next_budget.value_only(&problem),
            &(),
            init,
            config,
            &checkpoint,
            Callbacks::empty().with_terminator(MaxSteps(3)),
        )
        .unwrap();
    assert!(fit.fx < checkpoint.fx);
    assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
    assert_eq!(fit.message.completed_steps(), Some(2));
    assert_eq!(next_budget.attempted(), 4);
    assert_eq!(problem.0.get(), 11);
}

#[test]
fn exhausting_the_budget_during_optional_uncertainty_preserves_the_fit() {
    let budget = EvaluationBudget::new(3);
    let problem = CountedQuadratic::default();
    let fit = LBFGSB::<f64>::default()
        .process(
            &budget.value_only(&problem),
            &(),
            [1.0],
            LBFGSBConfig::default().with_error_mode(LBFGSBErrorMode::ExactHessian),
            Callbacks::empty().with_terminator(MaxSteps(0)),
        )
        .unwrap();
    assert_eq!(fit.fx, 1.0);
    assert_eq!(fit.message.stop_reason(), Some(StopReason::StepLimit));
    assert!(matches!(
        fit.uncertainty,
        Uncertainty::Unavailable {
            reason: UncertaintyFailure::EvaluationLimit
        }
    ));
    assert_eq!(problem.0.get(), 3);
    assert_eq!(budget.attempted(), 3);
}
