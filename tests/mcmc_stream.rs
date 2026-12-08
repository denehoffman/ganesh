use std::{
    convert::Infallible,
    io,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
};

use ganesh::{
    algorithms::mcmc::{
        AIESConfig, AIESInit, ChainStorageMode, ESSConfig, ESSInit, SampleStream, SampleSweep,
        AIES, ESS,
    },
    core::{Callbacks, EvaluationBudget, MCMCSummary, MaxSteps},
    error::{GaneshError, GaneshResult},
    traits::{Algorithm, LogDensity, StopReason, Transform},
    Matrix, NalgebraProvider, ScaleTransform, Vector,
};
use parking_lot::Mutex;

struct Normal;

impl LogDensity for Normal {
    fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
        Ok(-0.5 * x.dot(x))
    }
}

fn starting_walkers() -> Vec<Vector> {
    vec![
        [-1.0, -1.0].into(),
        [0.0, 1.0].into(),
        [1.0, 0.0].into(),
        [2.0, 2.0].into(),
    ]
}

/// Count conversions for both log-density calls and output.
struct CountedScale {
    inner: ScaleTransform,
    conversions: Arc<AtomicUsize>,
}

impl Transform<f64, NalgebraProvider> for CountedScale {
    fn to_external(&self, x: &Vector) -> Vector {
        self.conversions.fetch_add(1, Relaxed);
        self.inner.to_external(x)
    }

    fn to_internal(&self, x: &Vector) -> GaneshResult<Vector> {
        self.inner.to_internal(x)
    }

    fn to_external_jacobian(&self, x: &Vector) -> Matrix {
        self.inner.to_external_jacobian(x)
    }

    fn to_external_component_hessian(&self, component: usize, x: &Vector) -> Matrix {
        self.inner.to_external_component_hessian(component, x)
    }

    fn log_abs_det_jacobian(&self, x: &Vector) -> Option<f64> {
        self.inner.log_abs_det_jacobian(x)
    }
}

fn check_output(draws: &[(usize, Vec<Vector>)], full: &MCMCSummary) {
    assert_eq!(
        draws.iter().map(|(step, _)| *step).collect::<Vec<_>>(),
        [3, 6, 9, 12]
    );
    for (step, walkers) in draws {
        assert_eq!(walkers.len(), full.dimension.0);
        for (walker, position) in walkers.iter().enumerate() {
            assert_eq!(*position, full.chain[walker][*step]);
        }
    }
}

#[test]
fn stream_and_sampled_ring_share_external_positions() {
    let scale = ScaleTransform::from_parameter_scales([2.0, 0.25]).unwrap();
    let full = AIES::default()
        .process(
            &Normal,
            &(),
            AIESInit::new(starting_walkers()).unwrap(),
            AIESConfig::default().with_transform(scale.clone()),
            Callbacks::empty().with_terminator(MaxSteps(12)),
        )
        .unwrap();
    let draws = Arc::new(Mutex::new(Vec::new()));
    let output = draws.clone();
    let stream = SampleStream::new(move |sweep: SampleSweep<'_>| {
        assert_eq!((sweep.warmup, sweep.stride.get()), (2, 3));
        output.lock().push((sweep.step, sweep.walkers.to_vec()));
        Ok(())
    })
    .with_warmup(2)
    .with_stride(3)
    .unwrap();
    let conversions = Arc::new(AtomicUsize::new(0));
    let streamed = AIES::default()
        .process(
            &Normal,
            &(),
            AIESInit::new(starting_walkers()).unwrap(),
            AIESConfig::default()
                .with_chain_storage(ChainStorageMode::sampled(3, Some(2)).unwrap())
                .with_transform(CountedScale {
                    inner: scale,
                    conversions: conversions.clone(),
                })
                .with_sample_stream(stream),
            Callbacks::empty().with_terminator(MaxSteps(12)),
        )
        .unwrap();
    check_output(&draws.lock(), &full);
    assert_eq!(streamed.dimension, (4, 2, 2));
    assert_eq!(streamed.evals, full.evals);
    for (actual, expected) in streamed.chain.iter().zip(full.chain) {
        assert_eq!(actual, &[expected[9].clone(), expected[12].clone()]);
    }
    assert_eq!(conversions.load(Relaxed), streamed.evals.f() + 4 * 4);
}

#[test]
fn ess_can_stream_without_retaining_history() {
    let full = ESS::default()
        .process(
            &Normal,
            &(),
            ESSInit::new(starting_walkers()).unwrap(),
            ESSConfig::default(),
            Callbacks::empty().with_terminator(MaxSteps(12)),
        )
        .unwrap();
    let draws = Arc::new(Mutex::new(Vec::new()));
    let output = draws.clone();
    let stream = SampleStream::new(move |sweep: SampleSweep<'_>| {
        output.lock().push((sweep.step, sweep.walkers.to_vec()));
        Ok(())
    })
    .with_warmup(2)
    .with_stride(3)
    .unwrap();
    let streamed = ESS::default()
        .process(
            &Normal,
            &(),
            ESSInit::new(starting_walkers()).unwrap(),
            ESSConfig::default()
                .with_chain_storage(ChainStorageMode::Disabled)
                .with_sample_stream(stream),
            Callbacks::empty().with_terminator(MaxSteps(12)),
        )
        .unwrap();
    check_output(&draws.lock(), &full);
    assert_eq!(streamed.dimension, (4, 0, 2));
    assert_eq!(streamed.evals, full.evals);
    assert_eq!(streamed.message.completed_steps(), Some(12));
    assert!(streamed.chain.iter().all(Vec::is_empty));
}

#[test]
fn sink_failure_stops_after_the_completed_sweep() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let output = seen.clone();
    let stream = SampleStream::new(move |sweep: SampleSweep<'_>| {
        output.lock().push(sweep.step);
        if sweep.step == 3 {
            return Err(io::Error::other("out of space").into());
        }
        Ok(())
    });
    let result = AIES::default()
        .process_with_default_callbacks(
            &Normal,
            &(),
            AIESInit::new(starting_walkers()).unwrap(),
            AIESConfig::default().with_sample_stream(stream),
        )
        .unwrap();
    assert_eq!(*seen.lock(), [1, 2, 3]);
    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::SampleOutputFailure)
    );
    assert!(!result.message.success());
    assert!(result.message.text_or_empty().contains("out of space"));
    assert_eq!(result.message.completed_steps(), Some(3));
    assert_eq!(result.dimension, (4, 4, 2));
    assert_eq!(result.evals.f(), 16);
}

#[test]
fn interrupted_sweeps_never_reach_the_stream() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let output = seen.clone();
    let stream = SampleStream::new(move |sweep: SampleSweep<'_>| {
        output.lock().push(sweep.step);
        Ok(())
    });
    let budget = EvaluationBudget::new(13);
    let result = AIES::default()
        .process_with_default_callbacks(
            &budget.value_only(&Normal),
            &(),
            AIESInit::new(starting_walkers()).unwrap(),
            AIESConfig::default()
                .with_chain_storage(ChainStorageMode::Disabled)
                .with_sample_stream(stream),
        )
        .unwrap();
    assert_eq!(*seen.lock(), [1, 2]);
    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    assert_eq!(result.message.completed_steps(), Some(2));
    assert_eq!(result.evals.f(), 13);
    let invalid = SampleStream::<f64>::new(|_| Ok(())).with_stride(0);
    assert!(matches!(invalid, Err(GaneshError::ConfigError(_))));
}
