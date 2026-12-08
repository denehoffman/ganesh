use ganesh::{
    algorithms::{
        gradient::{GradientStatus, LBFGSBConfig, TrustRegion, TrustRegionConfig, LBFGSB},
        gradient_free::{
            DifferentialEvolution, DifferentialEvolutionConfig, GradientFreeStatus, NelderMead,
            NelderMeadConfig,
        },
        particles::{PSOConfig, PSO},
    },
    core::{Callbacks, MaxSteps, MinimizationSummary, Uncertainty, UncertaintyFailure},
    error::{GaneshError, GaneshResult},
    traits::{
        Algorithm, Bounds, CheckpointableAlgorithm, CostFunction, Gradient, NormalizedCholesky,
        PeriodicTransform, StatusType, Transform,
    },
    Matrix, NalgebraProvider, ScaleTransform, Vector,
};
use std::{cell::Cell, convert::Infallible};

#[derive(Default)]
struct CountedQuadratic(Cell<usize>);

impl CostFunction for CountedQuadratic {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
        self.0.set(self.0.get() + 1);
        Ok(x.dot(x))
    }
}

impl Gradient for CountedQuadratic {}

#[test]
fn lbfgsb_resume_rejects_incompatible_native_bounds() {
    let problem = CountedQuadratic::default();
    let init: Vector = [1.0, 1.0].into();
    let mut solver = LBFGSB::<f64>::default();
    let mut status = GradientStatus::default();
    solver
        .initialize(&problem, &mut status, &(), &init, &LBFGSBConfig::default())
        .unwrap();
    let checkpoint =
        CheckpointableAlgorithm::<CountedQuadratic, _>::checkpoint(&solver, &status, 0);
    for bounds in [vec![(-2.0, 2.0)], vec![(-0.5, 0.5); 2]] {
        problem.0.set(0);
        let result = LBFGSB::<f64>::default().process_from_checkpoint(
            &problem,
            &(),
            init.clone(),
            LBFGSBConfig::default().with_bounds(bounds).unwrap(),
            &checkpoint,
            Callbacks::empty().with_terminator(MaxSteps(1)),
        );
        assert!(
            matches!(result, Err(GaneshError::ConfigError(message)) if message.contains("native bounds"))
        );
        assert_eq!(problem.0.get(), 0);
    }
}

#[test]
fn lbfgsb_restore_rejects_invalid_history_without_replacing_solver_state() {
    let problem = CountedQuadratic::default();
    let init: Vector = [1.0, 1.0].into();
    let mut solver = LBFGSB::<f64>::default();
    let mut status = GradientStatus::default();
    let config = LBFGSBConfig::default();
    solver
        .initialize(&problem, &mut status, &(), &init, &config)
        .unwrap();
    let saved = CheckpointableAlgorithm::<CountedQuadratic, _>::checkpoint(&solver, &status, 0);
    let mut malformed = saved.clone();
    malformed.y_history.push([1.0, 2.0].into());
    let result =
        CheckpointableAlgorithm::<CountedQuadratic, _>::restore(&mut solver, &malformed, &config);
    assert!(
        matches!(result, Err(GaneshError::ConfigError(message)) if message.contains("one gradient difference per displacement"))
    );

    let after = CheckpointableAlgorithm::<CountedQuadratic, _>::checkpoint(&solver, &status, 0);
    assert_eq!(after.x, saved.x);
    assert_eq!(after.gradient, saved.gradient);
    assert_eq!(after.s_history, saved.s_history);
    assert_eq!(after.y_history, saved.y_history);
}

#[test]
fn nelder_mead_resume_rejects_incompatible_transform_dimensions() {
    let problem = CountedQuadratic::default();
    let init: Vector = [1.0].into();
    let mut solver = NelderMead::<f64>::default();
    let mut status = GradientFreeStatus::default();
    solver
        .initialize(
            &problem,
            &mut status,
            &(),
            &init,
            &NelderMeadConfig::default(),
        )
        .unwrap();
    let checkpoint =
        CheckpointableAlgorithm::<CountedQuadratic, _>::checkpoint(&solver, &status, 0);

    problem.0.set(0);
    let config = NelderMeadConfig::default().with_transform(Bounds::new([(-2.0, 2.0); 2]).unwrap());
    let result = NelderMead::<f64>::default().process_from_checkpoint(
        &problem,
        &(),
        init,
        config,
        &checkpoint,
        Callbacks::empty().with_terminator(MaxSteps(1)),
    );
    assert!(
        matches!(result, Err(GaneshError::ConfigError(message)) if message.contains("bounds transform"))
    );
    assert_eq!(problem.0.get(), 0);
}

#[test]
fn nelder_mead_resume_matches_the_uninterrupted_run_with_a_rectangular_transform() {
    let problem = CountedQuadratic::default();
    let init: Vector = [1.5, 0.0].into();
    let config = || NelderMeadConfig::default().with_transform(EmbeddedLine);
    let callbacks = || Callbacks::empty().with_terminator(MaxSteps(6));
    let mut solver = NelderMead::<f64>::default();
    let mut status = GradientFreeStatus::default();
    solver
        .initialize(&problem, &mut status, &(), &init, &config())
        .unwrap();
    solver
        .step(0, &problem, &mut status, &(), &config())
        .unwrap();
    let checkpoint =
        CheckpointableAlgorithm::<CountedQuadratic, _>::checkpoint(&solver, &status, 1);
    let resumed = NelderMead::<f64>::default()
        .process_from_checkpoint(
            &problem,
            &(),
            init.clone(),
            config(),
            &checkpoint,
            callbacks(),
        )
        .unwrap();
    let uninterrupted = NelderMead::<f64>::default()
        .process(&problem, &(), init, config(), callbacks())
        .unwrap();
    assert_eq!(resumed.x, uninterrupted.x);
    assert_eq!(resumed.fx, uninterrupted.fx);
    assert_eq!(resumed.evals, uninterrupted.evals);
}

#[test]
fn resumed_runs_keep_the_callback_error() {
    struct FallibleQuadratic;

    impl CostFunction<f64, NalgebraProvider, bool, &'static str> for FallibleQuadratic {
        fn evaluate(&self, x: &Vector, fail: &bool) -> Result<f64, &'static str> {
            if *fail {
                return Err("objective unavailable after resume");
            }
            Ok(x.dot(x))
        }
    }

    let init: Vector = [1.0].into();
    let mut solver = NelderMead::<f64>::default();
    let mut status = GradientFreeStatus::default();
    solver
        .initialize(
            &FallibleQuadratic,
            &mut status,
            &false,
            &init,
            &NelderMeadConfig::default(),
        )
        .unwrap();
    let checkpoint =
        CheckpointableAlgorithm::<FallibleQuadratic, _, bool, &'static str>::checkpoint(
            &solver, &status, 0,
        );
    let result = solver.process_from_checkpoint(
        &FallibleQuadratic,
        &true,
        init,
        NelderMeadConfig::default(),
        &checkpoint,
        Callbacks::empty().with_terminator(MaxSteps(1)),
    );
    assert!(matches!(
        result,
        Err(GaneshError::Evaluation(
            "objective unavailable after resume"
        ))
    ));
}

fn assert_rejected(problem: &CountedQuadratic, summary: &MinimizationSummary, reason: &str) {
    assert!(matches!(summary.message.status_type, StatusType::Failed));
    assert!(
        summary.message.text_or_empty().contains(reason),
        "{}",
        summary.message
    );
    assert_eq!(summary.evals.f(), 0);
    assert!(!summary.fx.is_finite());
    assert_eq!(problem.0.get(), 0);
}

#[test]
fn differential_evolution_rejects_empty_start() {
    let problem = CountedQuadratic::default();
    let fit = DifferentialEvolution::<f64>::default()
        .process_default(&problem, &(), [])
        .unwrap();
    assert_rejected(&problem, &fit, "at least one");
}

#[test]
fn nelder_mead_rejects_transform_dimension_mismatch() {
    let problem = CountedQuadratic::default();
    let config = NelderMeadConfig::default()
        .with_transform(Bounds::new([(-2.0, 2.0), (-2.0, 2.0)]).unwrap());
    let fit = NelderMead::<f64>::default()
        .process_with_default_callbacks(&problem, &(), [1.0], config)
        .unwrap();
    assert_rejected(&problem, &fit, "bounds");
}

#[test]
fn lbfgsb_rejects_native_bounds_dimension_mismatch() {
    let problem = CountedQuadratic::default();
    let config = LBFGSBConfig::default().with_bounds([(-2.0, 2.0)]).unwrap();
    let fit = LBFGSB::<f64>::default()
        .process_with_default_callbacks(&problem, &(), [1.0, 1.0], config)
        .unwrap();
    assert_rejected(&problem, &fit, "native bounds");
    assert!(matches!(
        fit.uncertainty,
        Uncertainty::Unavailable {
            reason: UncertaintyFailure::InvalidFit
        }
    ));
}

#[test]
fn pso_rejects_uniform_initialization_dimension_mismatch() {
    let problem = CountedQuadratic::default();
    let config = PSOConfig::default()
        .with_uniform_initialization([(-2.0, 2.0)])
        .unwrap();
    let fit = PSO::<f64>::default()
        .process_with_default_callbacks(&problem, &(), [1.0, 1.0], config)
        .unwrap();
    assert_rejected(&problem, &fit, "uniform swarm bounds");
}

#[test]
fn pso_rejects_uniform_initial_points_outside_the_transform_domain() {
    let problem = CountedQuadratic::default();
    let config = PSOConfig::default()
        .with_transform(NormalizedCholesky::symmetric(&[2]).unwrap())
        .with_uniform_initialization([(-2.0, -1.0), (0.0, 0.1), (1.0, 2.0)])
        .unwrap();
    let fit = PSO::<f64>::default()
        .process_with_default_callbacks(&problem, &(), [1.0, 0.0, 1.0], config)
        .unwrap();
    assert_rejected(&problem, &fit, "positive definite");
}

#[test]
fn fixed_step_minimizers_return_initialization_errors() {
    let problem = CountedQuadratic::default();
    let de = DifferentialEvolution::<f64>::default().run_steps(
        &problem,
        &(),
        [].into(),
        DifferentialEvolutionConfig::default(),
        1,
    );
    assert!(matches!(de, Err(GaneshError::ConfigError(_))));

    let trust = TrustRegion::<f64>::default().run_steps(
        &problem,
        &(),
        [0.0].into(),
        TrustRegionConfig::default()
            .with_transform(ScaleTransform::from_multipliers([1.0, 2.0]).unwrap()),
        1,
    );
    assert!(matches!(trust, Err(GaneshError::ConfigError(_))));
    assert_eq!(problem.0.get(), 0);
}

#[test]
fn fixed_step_minimizers_keep_the_callback_error() {
    struct UnavailableObjective;

    impl CostFunction<f64, NalgebraProvider, (), &'static str> for UnavailableObjective {
        fn evaluate(&self, _: &Vector, _: &()) -> Result<f64, &'static str> {
            Err("objective unavailable")
        }
    }

    let result = DifferentialEvolution::<f64>::default().run_steps(
        &UnavailableObjective,
        &(),
        [1.0].into(),
        DifferentialEvolutionConfig::default(),
        1,
    );
    assert!(matches!(
        result,
        Err(GaneshError::Evaluation("objective unavailable"))
    ));
}

#[test]
fn checked_transforms_validate_each_stage() {
    let scale = ScaleTransform::<f64>::from_multipliers([2.0]).unwrap();
    let short = Vector::zeros(0);
    let long = [1.0, 2.0].into();
    for point in [&short, &long] {
        assert!(scale.to_internal(point).is_err());
        assert!(scale.try_to_external(point).is_err());
    }
    let periodic =
        PeriodicTransform::<f64, NalgebraProvider>::new([Some((0.0, 2.0)), None]).unwrap();
    let chain: Box<dyn Transform<f64, NalgebraProvider>> = Box::new(scale.then(periodic));
    assert!(chain.to_internal(&long).is_err());
    assert!(chain.try_to_external(&[1.0].into()).is_err());
}

struct EmbeddedLine;

impl Transform<f64, NalgebraProvider> for EmbeddedLine {
    fn to_external(&self, internal: &Vector) -> Vector {
        [internal.get(0), 0.0].into()
    }

    fn to_internal(&self, external: &Vector) -> GaneshResult<Vector> {
        Ok([external.get(0)].into())
    }

    fn to_external_jacobian(&self, _: &Vector) -> Matrix {
        Matrix::from_vec(2, 1, vec![1.0, 0.0])
    }

    fn to_external_component_hessian(&self, _: usize, _: &Vector) -> Matrix {
        Matrix::zeros(1, 1)
    }
}

#[test]
fn native_bounds_and_simplex_size_follow_the_internal_dimension() {
    let problem = CountedQuadratic::default();
    let config = LBFGSBConfig::default()
        .with_bounds([(-1.0, 1.0)])
        .unwrap()
        .with_transform(EmbeddedLine)
        .unwrap();
    let fit = LBFGSB::<f64>::default()
        .process_with_default_callbacks(&problem, &(), [2.0, 0.0], config)
        .unwrap();
    assert!(fit.message.success(), "{}", fit.message);
    assert!(fit.fx < 1e-10);

    let config = NelderMeadConfig::default()
        .with_initial_simplex(vec![[1.0, 0.0].into(), [2.0, 0.0].into()])
        .unwrap()
        .with_transform(EmbeddedLine);
    let fit = NelderMead::<f64>::default()
        .process(
            &problem,
            &(),
            [1.5, 0.0],
            config,
            Callbacks::empty().with_terminator(MaxSteps(0)),
        )
        .unwrap();
    assert_eq!(fit.evals.f(), 2);
    assert_eq!(fit.fx, 1.0);
}

#[test]
fn pso_uniform_bounds_follow_the_external_dimension() {
    let config = PSOConfig::default()
        .with_transform(EmbeddedLine)
        .with_uniform_initialization([(-1.0, 1.0), (-1.0, 1.0)])
        .unwrap();
    let fit = PSO::<f64>::default()
        .process(
            &CountedQuadratic::default(),
            &(),
            [0.0, 0.0],
            config,
            Callbacks::empty().with_terminator(MaxSteps(0)),
        )
        .unwrap();
    assert_eq!(fit.evals.f(), 20);
    assert_eq!(fit.x.get(1), 0.0);
}

#[test]
fn nelder_mead_rejects_malformed_simplex_before_evaluating_any_vertex() {
    for (vertices, message) in [
        (vec![[0.0].into()], "requires 2 vertices"),
        (vec![[0.0, 0.0].into(), [0.0, 1.0].into()], "simplex vertex"),
    ] {
        let problem = CountedQuadratic::default();
        let config = NelderMeadConfig::default()
            .with_initial_simplex(vertices)
            .unwrap();
        let fit = NelderMead::<f64>::default()
            .process_with_default_callbacks(&problem, &(), [1.0], config)
            .unwrap();
        assert_rejected(&problem, &fit, message);
    }
}
