use std::{cell::Cell, convert::Infallible};

use ganesh::{
    algorithms::mcmc::{
        AIESConfig, AIESInit, ESSConfig, ESSInit, ESSMove, EnsembleStatus, AIES, ESS,
    },
    core::{Callbacks, MCMCSummary, MaxSteps},
    error::GaneshResult,
    traits::{Algorithm, IdentityTransform, LogDensity, StatusType, StopReason, Transform},
    Bounds, Matrix, NalgebraProvider, Vector,
};

fn initialize_samplers<T: Transform<f64, NalgebraProvider> + Clone + 'static>(
    problem: &impl LogDensity,
    walkers: Vec<Vector>,
    transform: T,
) -> [MCMCSummary; 2] {
    let aies = AIES::<f64>::default()
        .process(
            problem,
            &(),
            AIESInit::new(walkers.clone()).unwrap(),
            AIESConfig::default().with_transform(transform.clone()),
            Callbacks::empty().with_terminator(MaxSteps(0)),
        )
        .unwrap();
    let ess = ESS::<f64>::default()
        .process(
            problem,
            &(),
            ESSInit::new(walkers).unwrap(),
            ESSConfig::default().with_transform(transform),
            Callbacks::empty().with_terminator(MaxSteps(0)),
        )
        .unwrap();
    [aies, ess]
}

struct CountedDensity {
    calls: Cell<usize>,
    nonnegative_value: f64,
}

impl CountedDensity {
    fn new(nonnegative_value: f64) -> Self {
        Self {
            calls: Cell::new(0),
            nonnegative_value,
        }
    }
}

impl LogDensity for CountedDensity {
    fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
        self.calls.set(self.calls.get() + 1);
        Ok(if x.get(0) >= 0.0 {
            self.nonnegative_value
        } else {
            0.0
        })
    }
}

fn assert_rejected(summary: &MCMCSummary, expected_message: &str, evaluations: usize) {
    assert!(matches!(summary.message.status_type, StatusType::Failed));
    assert!(
        summary.message.text_or_empty().contains(expected_message),
        "{}",
        summary.message
    );
    assert_eq!(summary.evals.f(), evaluations);
    assert!(summary.chain.is_empty());
    assert_eq!(summary.dimension, (0, 0, 0));
}

#[test]
fn ess_rejects_too_few_walkers_for_complement_directions() {
    let problem = CountedDensity::new(0.0);
    let walkers = vec![
        [0.01, 0.01].into(),
        [0.99, 0.01].into(),
        [0.01, 0.99].into(),
    ];
    for config in [
        ESSConfig::default(),
        ESSConfig::default()
            .with_moves([ESSMove::differential(1.0)])
            .unwrap(),
        ESSConfig::default()
            .with_moves([ESSMove::gaussian(1.0)])
            .unwrap(),
        ESSConfig::default()
            .with_moves([ESSMove::global(1.0)])
            .unwrap(),
        ESSConfig::default()
            .with_moves([
                ESSMove::differential(1.0),
                ESSMove::custom_global(0.0, None, None, Some(2)).unwrap(),
            ])
            .unwrap(),
    ] {
        let summary = ESS::<f64>::default()
            .process(
                &problem,
                &(),
                ESSInit::new(walkers.clone()).unwrap(),
                config,
                Callbacks::empty().with_terminator(MaxSteps(0)),
            )
            .unwrap();
        assert_eq!(
            summary.message.stop_reason(),
            Some(StopReason::InvalidInitialization)
        );
        assert_rejected(&summary, "requires at least 4 walkers in 2 dimensions", 0);
    }
    assert_eq!(problem.calls.get(), 0);
}

#[test]
fn ess_accepts_minimum_ensembles_and_allows_eligible_global_moves() {
    let problem = CountedDensity::new(0.0);
    let simplex = vec![[0.0, 0.0].into(), [1.0, 0.0].into(), [0.0, 1.0].into()];
    let mut four = simplex.clone();
    four.push([1.0, 1.0].into());
    let global = ESSConfig::default()
        .with_moves([ESSMove::custom_global(1.0, None, None, Some(2)).unwrap()])
        .unwrap();
    assert!(ESSInit::<f64>::new(vec![[-1.0].into(), [1.0].into()]).is_err());
    for (walkers, config) in [
        (
            vec![[-1.0].into(), [0.0].into(), [1.0].into()],
            ESSConfig::default(),
        ),
        (four, ESSConfig::default()),
        (simplex, global),
    ] {
        let walker_count = walkers.len();
        let summary = ESS::<f64>::default()
            .process(
                &problem,
                &(),
                ESSInit::new(walkers).unwrap(),
                config,
                Callbacks::empty().with_terminator(MaxSteps(0)),
            )
            .unwrap();
        assert_eq!(summary.message.stop_reason(), Some(StopReason::StepLimit));
        assert_eq!(summary.evals.f(), walker_count);
        assert_eq!(summary.chain.len(), walker_count);
    }
}

#[test]
fn samplers_reject_wrong_bounds_dimension_before_evaluating_density() {
    let problem = CountedDensity::new(0.0);
    let bounds = Bounds::new([(-2.0, 2.0), (-2.0, 2.0)]).unwrap();
    for summary in initialize_samplers(
        &problem,
        vec![[-1.0].into(), [0.0].into(), [1.0].into()],
        bounds,
    ) {
        assert_rejected(&summary, "bounds transform", 0);
    }
    assert_eq!(problem.calls.get(), 0);
}

#[derive(Clone)]
struct RaggedOutput;

impl Transform<f64, NalgebraProvider> for RaggedOutput {
    fn to_external(&self, internal: &Vector) -> Vector {
        if internal.get(0) == 0.0 {
            return [0.0, 1.0].into();
        }
        internal.clone()
    }

    fn to_internal(&self, external: &Vector) -> GaneshResult<Vector> {
        Ok(external.clone())
    }

    fn to_external_jacobian(&self, internal: &Vector) -> Matrix {
        Matrix::identity(internal.len())
    }

    fn to_external_component_hessian(&self, _: usize, internal: &Vector) -> Matrix {
        Matrix::zeros(internal.len(), internal.len())
    }

    fn log_abs_det_jacobian(&self, _: &Vector) -> Option<f64> {
        Some(0.0)
    }
}

#[test]
fn samplers_check_every_mapped_walkers_geometry_before_evaluating_density() {
    let problem = CountedDensity::new(0.0);
    let walkers = vec![[-1.0].into(), [0.0].into(), [1.0].into()];
    for summary in initialize_samplers(&problem, walkers, RaggedOutput) {
        assert_rejected(&summary, "initial walker 1", 0);
    }
    assert_eq!(problem.calls.get(), 0);
}

#[test]
fn samplers_reject_nonfinite_walker_coordinates_before_evaluation() {
    let problem = CountedDensity::new(0.0);
    let walkers = vec![[-1.0].into(), [f64::NAN].into(), [1.0].into()];
    for summary in initialize_samplers(&problem, walkers, IdentityTransform) {
        assert_rejected(&summary, "initial walker 1", 0);
    }
    assert_eq!(problem.calls.get(), 0);
}

#[test]
fn samplers_reject_nonfinite_initial_density_without_retaining_a_partial_chain() {
    for density in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        let problem = CountedDensity::new(density);
        let walkers = vec![[-1.0].into(), [0.0].into(), [1.0].into()];
        for summary in initialize_samplers(&problem, walkers, IdentityTransform) {
            assert_rejected(&summary, "initial walker 1 must have finite log density", 2);
        }
        assert_eq!(problem.calls.get(), 4);
    }
}

#[test]
fn initialization_propagates_callback_errors_without_publishing_walkers() {
    struct FallibleDensity;

    impl LogDensity<f64, NalgebraProvider, (), &'static str> for FallibleDensity {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, &'static str> {
            if x.get(0) == 0.0 {
                return Err("density unavailable");
            }
            Ok(0.0)
        }
    }

    let mut status = EnsembleStatus::default();
    let init = AIESInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap();
    let result = AIES::<f64>::default().initialize(
        &FallibleDensity,
        &mut status,
        &(),
        &init,
        &AIESConfig::default(),
    );
    assert_eq!(result, Err("density unavailable"));
    assert!(status.walkers.is_empty());
    assert!(status.log_density.is_empty());
    assert!(status.chain.is_empty());
    assert_eq!(status.evals.f(), 1);
}
