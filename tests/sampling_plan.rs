use std::{cell::Cell, convert::Infallible, sync::Arc};

use ganesh::{
    algorithms::mcmc::{
        AIESConfig, AIESInit, ChainStorageMode, ESSConfig, ESSInit, ProposalCounts, SampleStream,
        SampleSweep, SamplingPlan, AIES, ESS,
    },
    core::{Callbacks, EvaluationBudget, MaxSteps},
    traits::{Algorithm, LogDensity, StopReason},
    Vector,
};
use parking_lot::Mutex;

struct Normal;

impl LogDensity for Normal {
    fn log_density(&self, point: &Vector, _: &()) -> Result<f64, Infallible> {
        Ok(-0.5 * point.dot(point))
    }
}

fn walkers() -> Vec<Vector> {
    vec![[-0.9].into(), [-0.5].into(), [0.5].into(), [0.9].into()]
}

#[test]
fn plan_drives_retention_and_streaming_from_the_same_sweeps() {
    let plan = SamplingPlan::new(2, 8).unwrap().with_stride(3).unwrap();
    let baseline = AIES::new(Some(23))
        .process(
            &Normal,
            &(),
            AIESInit::new(walkers()).unwrap(),
            AIESConfig::default(),
            Callbacks::empty().with_terminator(MaxSteps(10)),
        )
        .unwrap();
    let written = Arc::new(Mutex::new(Vec::new()));
    let output = written.clone();
    let stream = SampleStream::new(move |sweep: SampleSweep<'_>| {
        assert_eq!((sweep.warmup, sweep.stride.get()), (2, 3));
        output.lock().push((sweep.step, sweep.walkers.to_vec()));
        Ok(())
    })
    .with_warmup(30)
    .with_stride(12)
    .unwrap();
    let result = AIES::new(Some(23))
        .process_with_default_callbacks(
            &Normal,
            &(),
            AIESInit::new(walkers()).unwrap(),
            AIESConfig::default()
                .with_sampling_plan(plan)
                .with_chain_storage(ChainStorageMode::sampled(12, Some(2)).unwrap())
                .with_sample_stream(stream),
        )
        .unwrap();
    let samples = written.lock();
    assert_eq!(
        samples.iter().map(|(step, _)| *step).collect::<Vec<_>>(),
        [3, 6, 9]
    );
    for (step, positions) in samples.iter() {
        for (walker, position) in positions.iter().enumerate() {
            assert_eq!(*position, baseline.chain[walker][*step]);
        }
    }
    for (walker, draws) in result.chain.iter().enumerate() {
        assert_eq!(
            draws,
            &[
                baseline.chain[walker][6].clone(),
                baseline.chain[walker][9].clone()
            ]
        );
    }
    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::SamplingComplete)
    );
    assert_eq!(result.message.completed_steps(), Some(10));
    assert_eq!(result.sampling.plan, Some(plan));
    assert_eq!(result.sampling.warmup_sweeps, 2);
    assert_eq!(result.sampling.draw_sweeps, 8);
    assert_eq!(result.sampling.retained_steps, [6, 9]);
    assert_eq!(result.sampling.proposals, baseline.sampling.proposals);
    assert_eq!(result.evals, baseline.evals);
}

#[test]
fn planned_completion_can_exceed_default_limit_without_retention() {
    let result = AIES::new(Some(23))
        .process_with_default_callbacks(
            &Normal,
            &(),
            AIESInit::new(vec![[0.0].into(); 2]).unwrap(),
            AIESConfig::default()
                .with_sampling_plan(SamplingPlan::new(10, 4_001).unwrap())
                .with_chain_storage(ChainStorageMode::Disabled),
        )
        .unwrap();
    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::SamplingComplete)
    );
    assert_eq!(result.sampling.draw_sweeps, 4_001);
    assert_eq!(result.sampling.warmup_sweeps, 10);
    assert_eq!(result.dimension, (2, 0, 1));
    assert!(result.sampling.retained_steps.is_empty());
    assert_eq!(
        result.sampling.proposals,
        [ProposalCounts {
            proposed: 4_011,
            accepted: 4_011
        }; 2]
    );
}

#[test]
fn shorter_runs_report_completed_sweeps_and_preserve_the_exit_reason() {
    let capped = AIES::new(Some(23))
        .process(
            &Normal,
            &(),
            AIESInit::new(walkers()).unwrap(),
            AIESConfig::default().with_sampling_plan(SamplingPlan::new(5, 3).unwrap()),
            Callbacks::empty().with_terminator(MaxSteps(2)),
        )
        .unwrap();
    assert_eq!(capped.message.stop_reason(), Some(StopReason::StepLimit));
    assert!(!capped.message.success());
    assert_eq!(
        (capped.sampling.warmup_sweeps, capped.sampling.draw_sweeps),
        (2, 0)
    );
    assert!(capped.sampling.retained_steps.is_empty());

    let budget = EvaluationBudget::new(9);
    let interrupted = AIES::new(Some(23))
        .process_with_default_callbacks(
            &budget.value_only(&Normal),
            &(),
            AIESInit::new(walkers()).unwrap(),
            AIESConfig::default().with_sampling_plan(SamplingPlan::new(0, 5).unwrap()),
        )
        .unwrap();
    assert_eq!(
        interrupted.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    assert_eq!(interrupted.sampling.draw_sweeps, 1);
    assert_eq!(interrupted.sampling.retained_steps, [1]);
    assert!(interrupted
        .sampling
        .proposals
        .iter()
        .all(|counts| counts.proposed == 1));
}

struct LimitedSupport;

impl LogDensity for LimitedSupport {
    fn log_density(&self, point: &Vector, _: &()) -> Result<f64, Infallible> {
        Ok(if point.get(0).abs() <= 1.0 {
            0.0
        } else {
            f64::NEG_INFINITY
        })
    }
}

#[test]
fn ess_counts_shrink_candidates_and_continues_past_outside_support() {
    let result = ESS::new(Some(12))
        .process_with_default_callbacks(
            &LimitedSupport,
            &(),
            ESSInit::new(walkers()).unwrap(),
            ESSConfig::default().with_sampling_plan(SamplingPlan::new(0, 60).unwrap()),
        )
        .unwrap();
    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::SamplingComplete)
    );
    assert!(result
        .chain
        .iter()
        .flatten()
        .all(|point| point.get(0).abs() <= 1.0));
    assert!(result
        .sampling
        .proposals
        .iter()
        .all(|counts| counts.accepted == 60));
    let attempts: usize = result
        .sampling
        .proposals
        .iter()
        .map(|counts| counts.proposed)
        .sum();
    assert!(attempts > 4 * 60);
    assert!(attempts < result.evals.f() - 4);

    let mut initial = walkers();
    initial[3] = [1.5].into();
    let invalid = ESS::new(Some(12))
        .process_with_default_callbacks(
            &LimitedSupport,
            &(),
            ESSInit::new(initial).unwrap(),
            ESSConfig::default().with_sampling_plan(SamplingPlan::new(0, 60).unwrap()),
        )
        .unwrap();
    assert_eq!(
        invalid.message.stop_reason(),
        Some(StopReason::InvalidInitialization)
    );
    assert_eq!(invalid.message.completed_steps(), Some(0));
    assert!(invalid.sampling.proposals.is_empty());
}

struct InvalidProposal(Cell<usize>, f64);

impl LogDensity for InvalidProposal {
    fn log_density(&self, _: &Vector, _: &()) -> Result<f64, Infallible> {
        let call = self.0.get();
        self.0.set(call + 1);
        Ok(if call < 5 { 0.0 } else { self.1 })
    }
}

#[test]
fn invalid_proposal_densities_abort_the_sweep() {
    let plan = SamplingPlan::new(0, 3).unwrap();
    for invalid in [f64::NAN, f64::INFINITY] {
        let aies = AIES::new(Some(12))
            .process_with_default_callbacks(
                &InvalidProposal(Cell::new(0), invalid),
                &(),
                AIESInit::new(walkers()).unwrap(),
                AIESConfig::default().with_sampling_plan(plan),
            )
            .unwrap();
        let ess = ESS::new(Some(12))
            .process_with_default_callbacks(
                &InvalidProposal(Cell::new(0), invalid),
                &(),
                ESSInit::new(walkers()).unwrap(),
                ESSConfig::default().with_sampling_plan(plan),
            )
            .unwrap();
        for result in [aies, ess] {
            assert_eq!(
                result.message.stop_reason(),
                Some(StopReason::NumericalFailure)
            );
            assert_eq!(result.message.completed_steps(), Some(0));
            assert_eq!(result.evals.f(), 6);
            assert!(result.sampling.retained_steps.is_empty());
            assert_eq!(result.sampling.proposals, [ProposalCounts::default(); 4]);
        }
    }
}

#[test]
fn validates_plan_arithmetic_and_adaptation_before_draws() {
    assert!(SamplingPlan::new(usize::MAX, 1).is_err());
    let zero = SamplingPlan::new(0, 0).unwrap();
    assert!(zero.with_stride(0).is_err());
    let empty = AIES::new(Some(12))
        .process_with_default_callbacks(
            &Normal,
            &(),
            AIESInit::new(walkers()).unwrap(),
            AIESConfig::default().with_sampling_plan(zero),
        )
        .unwrap();
    assert_eq!(
        empty.message.stop_reason(),
        Some(StopReason::SamplingComplete)
    );
    assert_eq!(empty.message.completed_steps(), Some(0));
    assert_eq!(empty.evals.f(), 4);
    assert!(empty.sampling.retained_steps.is_empty());

    let invalid = ESS::new(Some(12))
        .process_with_default_callbacks(
            &Normal,
            &(),
            ESSInit::new(walkers()).unwrap(),
            ESSConfig::default()
                .with_sampling_plan(zero)
                .with_adaptive_steps(1),
        )
        .unwrap();
    assert_eq!(
        invalid.message.stop_reason(),
        Some(StopReason::InvalidInitialization)
    );
    assert_eq!(invalid.evals.f(), 0);
}
