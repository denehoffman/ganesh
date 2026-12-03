use std::{
    cell::{Cell, RefCell},
    convert::Infallible,
    thread,
};

use ganesh::{
    algorithms::{
        gradient::{
            Adam, AdamConfig, ConjugateGradient, ConjugateGradientConfig, GradientStatus,
            LBFGSBConfig, LBFGSBErrorMode, TrustRegion, TrustRegionConfig, LBFGSB,
        },
        gradient_free::{DifferentialEvolution, DifferentialEvolutionConfig},
        line_search::BacktrackingLineSearch,
        mcmc::{AIESConfig, AIESInit, ChainStorageMode, ESSConfig, ESSInit, AIES, ESS},
    },
    core::{
        BudgetedObjective, Callbacks, EvalCounts, EvaluationBudget, MaxSteps, Uncertainty,
        UncertaintyFailure,
    },
    error::GaneshError,
    traits::{
        Algorithm, BoundedFiniteDifferences, CheckpointableAlgorithm, CostFunction, Gradient,
        GradientHessian, LogDensity, StopReason, ValueGradientHessian,
    },
    Matrix, NalgebraProvider, ScaleTransform, Vector,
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

#[derive(Default)]
struct AnalyticQuadratic {
    calls: RefCell<Vec<&'static str>>,
    reject_value_gradient: bool,
}

impl CostFunction<f64, NalgebraProvider, (), &'static str> for AnalyticQuadratic {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, &'static str> {
        self.calls.borrow_mut().push("value");
        Ok(x.dot(x))
    }

    fn is_recoverable_trial_error(&self, error: &&'static str) -> bool {
        *error == "fused callback rejected the point"
    }
}

impl Gradient<f64, NalgebraProvider, (), &'static str> for AnalyticQuadratic {
    fn gradient(&self, x: &Vector, _: &()) -> Result<Vector, &'static str> {
        self.calls.borrow_mut().push("gradient");
        Ok(x.scale(2.0))
    }

    fn hessian(&self, x: &Vector, _: &()) -> Result<Matrix, &'static str> {
        self.calls.borrow_mut().push("hessian");
        Ok(Matrix::identity(x.len()).scale(2.0))
    }

    fn evaluate_with_gradient(&self, x: &Vector, _: &()) -> Result<(f64, Vector), &'static str> {
        self.calls.borrow_mut().push("value and gradient");
        if self.reject_value_gradient {
            return Err("fused callback rejected the point");
        }
        Ok((x.dot(x), x.scale(2.0)))
    }

    fn gradient_with_hessian(
        &self,
        x: &Vector,
        _: &(),
    ) -> Result<GradientHessian<f64, NalgebraProvider>, &'static str> {
        self.calls.borrow_mut().push("gradient and hessian");
        Ok((x.scale(2.0), Matrix::identity(x.len()).scale(2.0)))
    }

    fn evaluate_with_gradient_and_hessian(
        &self,
        x: &Vector,
        _: &(),
    ) -> Result<ValueGradientHessian<f64, NalgebraProvider>, &'static str> {
        self.calls.borrow_mut().push("value, gradient and hessian");
        Ok((x.dot(x), x.scale(2.0), Matrix::identity(x.len()).scale(2.0)))
    }
}

#[test]
fn derivative_budget_forwards_each_hook_once() {
    let budget = EvaluationBudget::new(6);
    let problem = AnalyticQuadratic::default();
    let objective = budget.with_derivatives(&problem);
    let x: Vector = [2.0].into();
    let g: Vector = [4.0].into();
    let h: Matrix = Matrix::identity(1).scale(2.0);
    assert_eq!(objective.evaluate(&x, &()).unwrap(), 4.0);
    assert_eq!(objective.gradient(&x, &()).unwrap(), g);
    assert_eq!(objective.hessian(&x, &()).unwrap(), h);
    assert_eq!(
        objective.evaluate_with_gradient(&x, &()).unwrap(),
        (4.0, g.clone())
    );
    assert_eq!(
        objective.gradient_with_hessian(&x, &()).unwrap(),
        (g.clone(), h.clone())
    );
    assert_eq!(
        objective
            .evaluate_with_gradient_and_hessian(&x, &())
            .unwrap(),
        (4.0, g, h)
    );
    assert!(matches!(
        objective.evaluate_with_gradient_and_hessian(&x, &()),
        Err(GaneshError::EvaluationLimit { limit: 6 })
    ));
    assert_eq!(budget.attempted(), 6);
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
fn fused_callback_errors_preserve_recovery_policy_and_consume_one_call() {
    let budget = EvaluationBudget::new(1);
    let problem = AnalyticQuadratic {
        reject_value_gradient: true,
        ..Default::default()
    };
    let objective = budget.with_derivatives(&problem);
    let x = [2.0].into();
    let rejected = objective.evaluate_with_gradient(&x, &()).unwrap_err();
    assert!(matches!(
        rejected,
        GaneshError::Evaluation("fused callback rejected the point")
    ));
    assert!(objective.is_recoverable_trial_error(&rejected));
    let exhausted = objective.evaluate_with_gradient(&x, &()).unwrap_err();
    assert_eq!(objective.exhausted_evaluation_limit(&exhausted), Some(1));
    assert!(!objective.is_recoverable_trial_error(&exhausted));
    assert_eq!(budget.attempted(), 1);
    assert_eq!(*problem.calls.borrow(), ["value and gradient"]);
}

#[test]
fn transformed_trust_region_preserves_fused_callbacks_and_quantity_counts() {
    let budget = EvaluationBudget::new(3);
    let problem = AnalyticQuadratic::default();
    let transform = ScaleTransform::from_parameter_scales([2.0]).unwrap();
    let fit = TrustRegion::<f64>::default()
        .process(
            &budget.with_derivatives(&problem),
            &(),
            [2.0],
            TrustRegionConfig::default().with_transform(transform),
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(fit.fx, 0.0);
    assert_eq!(fit.evals, EvalCounts::new(2, 2, 3));
    assert_eq!(budget.attempted(), 3);
    assert_eq!(
        *problem.calls.borrow(),
        [
            "value, gradient and hessian",
            "value",
            "gradient and hessian"
        ]
    );
}

#[test]
fn trust_region_returns_the_accepted_fit_when_trial_derivatives_exceed_the_budget() {
    let budget = EvaluationBudget::new(4);
    let problem = AnalyticQuadratic::default();
    let fit = TrustRegion::<f64>::default()
        .process(
            &budget.with_derivatives(&problem),
            &(),
            [2.0],
            TrustRegionConfig::default()
                .with_initial_radius(0.5)
                .unwrap(),
            Callbacks::empty().with_terminator(MaxSteps(2)),
        )
        .unwrap();

    assert_eq!(fit.x.get(0), 1.5);
    assert_eq!(fit.fx, 2.25);
    assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
    assert_eq!(fit.message.completed_steps(), Some(1));
    assert_eq!(fit.evals, EvalCounts::new(3, 2, 2));
    assert!(matches!(
        fit.uncertainty,
        Uncertainty::Unavailable {
            reason: UncertaintyFailure::EvaluationLimit
        }
    ));
    assert_eq!(budget.attempted(), 4);
    assert_eq!(
        *problem.calls.borrow(),
        [
            "value, gradient and hessian",
            "value",
            "gradient and hessian",
            "value"
        ]
    );
}

#[test]
fn trust_region_propagates_budget_errors_without_a_model_or_in_a_fixed_step_run() {
    let problem = AnalyticQuadratic::default();
    let starting_budget = EvaluationBudget::new(0);
    let result = TrustRegion::<f64>::default().process(
        &starting_budget.with_derivatives(&problem),
        &(),
        [2.0],
        TrustRegionConfig::default(),
        Callbacks::empty().with_terminator(MaxSteps(1)),
    );
    assert!(matches!(
        result,
        Err(GaneshError::EvaluationLimit { limit: 0 })
    ));

    let trial_budget = EvaluationBudget::new(2);
    let result = TrustRegion::<f64>::default().run_steps(
        &trial_budget.with_derivatives(&problem),
        &(),
        [2.0].into(),
        TrustRegionConfig::default(),
        1,
    );
    assert!(matches!(
        result,
        Err(GaneshError::Evaluation(GaneshError::EvaluationLimit {
            limit: 2
        }))
    ));
    assert_eq!(trial_budget.attempted(), 2);
    assert_eq!(
        *problem.calls.borrow(),
        ["value, gradient and hessian", "value"]
    );
}

#[test]
fn conjugate_gradient_keeps_the_last_fit_when_the_line_search_is_interrupted() {
    let budget = EvaluationBudget::new(6);
    let problem = AnalyticQuadratic::default();
    let search = BacktrackingLineSearch::default().with_rho(0.25).unwrap();
    let fit = ConjugateGradient::<f64, _, _>::default()
        .process(
            &budget.with_derivatives(&problem),
            &(),
            [2.0],
            ConjugateGradientConfig::<f64>::default().with_line_search(search),
            Callbacks::empty().with_terminator(MaxSteps(2)),
        )
        .unwrap();

    assert_eq!(fit.x.get(0), 1.0);
    assert_eq!(fit.fx, 1.0);
    assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
    assert_eq!(fit.message.completed_steps(), Some(1));
    assert_eq!(fit.evals, EvalCounts::new(5, 3, 0));
    assert!(matches!(
        fit.uncertainty,
        Uncertainty::Unavailable {
            reason: UncertaintyFailure::EvaluationLimit
        }
    ));
    assert_eq!(budget.attempted(), 6);
    assert_eq!(
        *problem.calls.borrow(),
        [
            "value and gradient",
            "value",
            "value",
            "gradient",
            "value",
            "value"
        ]
    );
}

#[test]
fn adam_and_conjugate_gradient_propagate_budget_errors_without_an_initial_fit() {
    let budget = EvaluationBudget::new(0);
    let problem = AnalyticQuadratic::default();
    let objective = budget.with_derivatives(&problem);
    let adam = Adam::<f64>::default().process(
        &objective,
        &(),
        [2.0],
        AdamConfig::default(),
        Callbacks::empty().with_terminator(MaxSteps(1)),
    );
    let conjugate_gradient = ConjugateGradient::<f64>::default().process(
        &objective,
        &(),
        [2.0],
        ConjugateGradientConfig::default(),
        Callbacks::empty().with_terminator(MaxSteps(1)),
    );

    for result in [adam, conjugate_gradient] {
        assert!(matches!(
            result,
            Err(GaneshError::EvaluationLimit { limit: 0 })
        ));
    }
    assert!(problem.calls.borrow().is_empty());
}

#[test]
fn lbfgsb_keeps_its_initial_fit_with_a_budget_on_analytic_callbacks() {
    let budget = EvaluationBudget::new(2);
    let problem = AnalyticQuadratic::default();
    let fit = LBFGSB::<f64>::default()
        .process(
            &budget.with_derivatives(&problem),
            &(),
            [2.0],
            LBFGSBConfig::default().with_max_step(0.125).unwrap(),
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(fit.fx, 4.0);
    assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
    assert_eq!(fit.message.completed_steps(), Some(0));
    assert_eq!(budget.attempted(), 2);
    assert_eq!(*problem.calls.borrow(), ["value and gradient", "value"]);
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
fn aies_returns_sampled_draws_through_the_last_completed_sweep() {
    let problem = CountedQuadratic::default();
    let init = || AIESInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap();
    let config = || {
        AIESConfig::default().with_chain_storage(ChainStorageMode::Sampled {
            keep_every: 2,
            max_samples: Some(2),
        })
    };
    let seed = Some(42);
    let complete = AIES::<f64>::new(seed)
        .process(
            &problem,
            &(),
            init(),
            config(),
            Callbacks::empty().with_terminator(MaxSteps(2)),
        )
        .unwrap();
    let budget = EvaluationBudget::new(10);
    let result = AIES::<f64>::new(seed)
        .process(
            &budget.value_only(&problem),
            &(),
            init(),
            config(),
            Callbacks::empty().with_terminator(MaxSteps(3)),
        )
        .unwrap();

    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    assert_eq!(result.message.completed_steps(), Some(2));
    assert_eq!(result.dimension, (3, 2, 1));
    assert_eq!(result.chain, complete.chain);
    assert_eq!(result.evals.f(), 10);
    assert_eq!(budget.attempted(), 10);
}

#[test]
fn ess_returns_rolling_draws_through_the_last_completed_sweep() {
    let problem = CountedQuadratic::default();
    let init = || ESSInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap();
    let config = || {
        ESSConfig::default()
            .with_chain_storage(ChainStorageMode::Rolling { window: 1 })
            .with_transform(ScaleTransform::from_parameter_scales([2.0]).unwrap())
    };
    let seed = Some(42);
    let complete = ESS::<f64>::new(seed)
        .process(
            &problem,
            &(),
            init(),
            config(),
            Callbacks::empty().with_terminator(MaxSteps(2)),
        )
        .unwrap();
    assert_eq!(complete.message.stop_reason(), Some(StopReason::StepLimit));

    let limit = complete.evals.f() + 1;
    let budget = EvaluationBudget::new(limit);
    let outer_budget = EvaluationBudget::new(limit + 2);
    let density = budget.value_only(&problem);
    let result = ESS::<f64>::new(seed)
        .process(
            &outer_budget.value_only(&density),
            &(),
            init(),
            config(),
            Callbacks::empty().with_terminator(MaxSteps(3)),
        )
        .unwrap();

    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    assert_eq!(result.message.completed_steps(), Some(2));
    assert_eq!(result.dimension, (3, 1, 1));
    assert_eq!(result.chain, complete.chain);
    assert_eq!(result.evals.f(), limit);
    assert_eq!(budget.attempted(), limit);
    assert_eq!(outer_budget.attempted(), limit + 1);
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
