use std::{cell::RefCell, convert::Infallible, sync::Arc};

use ganesh::{
    algorithms::gradient_free::{
        BatchedCMAES, BatchedDifferentialEvolution, CMAESConfig, DifferentialEvolutionConfig,
    },
    core::{Callbacks, EvaluationBudget, MaxSteps, MinimizationSummary},
    error::GaneshError,
    traits::{Algorithm, AskTell, BatchCandidate, BatchScore, Bounds, CandidateBatch, StopReason},
};

fn score(candidate: BatchCandidate<'_>) -> BatchScore {
    let x = candidate.x;
    BatchScore {
        id: candidate.id,
        fx: (1.0 - x.get(0)).powi(2) + 100.0 * (x.get(1) - x.get(0).powi(2)).powi(2),
    }
}

fn scores(batch: &CandidateBatch) -> Vec<BatchScore> {
    batch.candidates().rev().map(score).collect()
}

fn cmaes_config() -> CMAESConfig {
    CMAESConfig::default()
        .with_population_size(8)
        .unwrap()
        .with_transform(Bounds::new([(-3.0, 3.0), (-2.0, 2.0)]).unwrap())
}

fn de_config() -> DifferentialEvolutionConfig {
    DifferentialEvolutionConfig::default()
        .with_population_size(8)
        .unwrap()
        .with_transform(Bounds::new([(-3.0, 3.0), (-2.0, 2.0)]).unwrap())
}

#[test]
fn ask_tell_matches_callback_batches_for_both_solvers() {
    const STEPS: usize = 20;

    let callback_points = RefCell::new(Vec::new());
    let objective = |candidates: &[BatchCandidate<'_>], _: &()| {
        callback_points
            .borrow_mut()
            .extend(candidates.iter().map(|candidate| candidate.x.clone()));
        Ok::<_, Infallible>(
            candidates
                .iter()
                .rev()
                .map(|candidate| {
                    score(BatchCandidate {
                        id: candidate.id,
                        x: candidate.x,
                    })
                })
                .collect(),
        )
    };

    let compare = |run: &mut dyn AskTell, expected: MinimizationSummary| {
        let mut points = Vec::new();
        for _ in 0..=STEPS {
            let batch = run.ask().unwrap().unwrap();
            points.extend(batch.candidates().map(|candidate| candidate.x.clone()));
            run.tell(&scores(&batch)).unwrap();
        }
        let fit = run.summary().unwrap();
        assert_eq!(fit.x, expected.x);
        assert_eq!(fit.fx, expected.fx);
        assert_eq!(fit.evals, expected.evals);
        assert_eq!(fit.message.completed_steps(), Some(STEPS));
        assert_eq!(points, callback_points.take());
    };

    let start = [1.0, -1.0];
    let de_fit = BatchedDifferentialEvolution::default()
        .process(
            &objective,
            &(),
            start,
            de_config(),
            Callbacks::empty().with_terminator(MaxSteps(STEPS)),
        )
        .unwrap();
    let mut de = BatchedDifferentialEvolution::default();
    compare(&mut de.ask_tell(start, de_config()), de_fit);

    let mut cmaes_reference = BatchedCMAES::default();
    let cmaes_fit = cmaes_reference
        .process(
            &objective,
            &(),
            start,
            cmaes_config(),
            Callbacks::empty().with_terminator(MaxSteps(STEPS)),
        )
        .unwrap();
    let mut cmaes = BatchedCMAES::default();
    compare(&mut cmaes.ask_tell(start, cmaes_config()), cmaes_fit);
    assert_eq!(
        cmaes.search_covariance(),
        cmaes_reference.search_covariance()
    );
}

#[cfg(feature = "rand-core")]
#[test]
fn batched_rng_constructors_replay_the_drawn_seed() {
    use ganesh::core::rng::FastrandAdapter;

    let compare = |actual: &mut dyn AskTell, reference: &mut dyn AskTell| {
        for _ in 0..=3 {
            let actual_batch = actual.ask().unwrap().unwrap();
            let reference_batch = reference.ask().unwrap().unwrap();
            let entries = |batch: &CandidateBatch| {
                batch
                    .candidates()
                    .map(|candidate| (candidate.id, candidate.x.clone()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(entries(&actual_batch), entries(&reference_batch));
            actual.tell(&scores(&actual_batch)).unwrap();
            reference.tell(&scores(&reference_batch)).unwrap();
        }
    };
    let start = [1.0, -1.0];
    let mut source = fastrand::Rng::with_seed(31);
    let mut reference = source.clone();

    let mut de = BatchedDifferentialEvolution::from_rng(&mut FastrandAdapter::new(&mut source));
    let mut de_reference = BatchedDifferentialEvolution::new(Some(reference.u64(..)));
    assert_eq!(source, reference);
    compare(
        &mut de.ask_tell(start, de_config()),
        &mut de_reference.ask_tell(start, de_config()),
    );

    let mut cmaes = BatchedCMAES::from_rng(&mut FastrandAdapter::new(&mut source));
    let mut cmaes_reference = BatchedCMAES::new(Some(reference.u64(..)));
    assert_eq!(source, reference);
    compare(
        &mut cmaes.ask_tell(start, cmaes_config()),
        &mut cmaes_reference.ask_tell(start, cmaes_config()),
    );
    assert_eq!(source, reference);
}

#[test]
fn malformed_replies_can_be_repaired_and_discarded_batches_get_fresh_ids() {
    let budget = Arc::new(EvaluationBudget::new(24));
    let mut solver = BatchedDifferentialEvolution::default().with_evaluation_budget(budget.clone());
    let mut run = solver.ask_tell([1.0, -1.0], de_config());
    assert!(run.summary().is_none());
    assert!(!run.discard());
    assert!(matches!(run.tell(&[]), Err(GaneshError::ConfigError(_))));
    let initial = run.ask().unwrap().unwrap();
    assert!(matches!(run.ask(), Err(GaneshError::ConfigError(_))));
    assert_eq!(run.status().evals.f(), 8);
    assert_eq!(budget.attempted(), 8);
    let response = scores(&initial);
    let mut duplicate = response.clone();
    duplicate[0] = duplicate[1];
    assert!(matches!(
        run.tell(&response[1..]),
        Err(GaneshError::ConfigError(_))
    ));
    assert!(matches!(
        run.tell(&duplicate),
        Err(GaneshError::ConfigError(_))
    ));
    assert!(run.summary().is_none());
    run.tell(&response).unwrap();
    assert_eq!(run.status().evals.f(), 8);
    assert_eq!(run.status().message.completed_steps(), Some(0));

    let abandoned = run.ask().unwrap().unwrap();
    assert!(run.discard());
    let retry = run.ask().unwrap().unwrap();
    for (old, new) in abandoned.candidates().zip(retry.candidates()) {
        assert_eq!(old.x, new.x);
        assert_eq!(old.id.index, new.id.index);
        assert_ne!(old.id.generation, new.id.generation);
    }
    assert!(matches!(
        run.tell(&scores(&abandoned)),
        Err(GaneshError::ConfigError(_))
    ));
    assert_eq!(run.status().message.completed_steps(), Some(0));
    run.tell(&scores(&retry)).unwrap();
    assert!(run.ask().unwrap().is_none());
    assert_eq!(run.status().evals.f(), 24);
    assert_eq!(budget.attempted(), 24);
    assert_eq!(run.status().message.completed_steps(), Some(1));
    assert_eq!(
        run.status().message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
}

#[test]
fn initialization_errors_and_nonfinite_scores_report_the_stop() {
    let mut solver = BatchedCMAES::default();
    let mut invalid = solver.ask_tell([1.0], cmaes_config());
    assert!(invalid.ask().unwrap().is_none());
    assert_eq!(
        invalid.status().message.stop_reason(),
        Some(StopReason::InvalidInitialization)
    );
    assert!(invalid.summary().is_none());
    assert_eq!(invalid.status().evals.f(), 0);
    drop(invalid);

    let budget = Arc::new(EvaluationBudget::new(0));
    let mut limited = BatchedCMAES::default().with_evaluation_budget(budget.clone());
    let mut empty = limited.ask_tell([1.0, -1.0], cmaes_config());
    assert!(matches!(
        empty.ask(),
        Err(GaneshError::EvaluationLimit { limit: 0 })
    ));
    assert_eq!(budget.attempted(), 0);

    let mut run = solver.ask_tell([1.0, -1.0], cmaes_config());
    let initial = run.ask().unwrap().unwrap();
    assert_eq!(initial.candidates().len(), 1);
    run.tell(&scores(&initial)).unwrap();
    let fit = run.summary().unwrap();
    let generation = run.ask().unwrap().unwrap();
    let mut values = scores(&generation);
    values[0].fx = f64::NAN;
    run.tell(&values).unwrap();
    assert!(run.ask().unwrap().is_none());
    assert_eq!(
        run.status().message.stop_reason(),
        Some(StopReason::NumericalFailure)
    );
    assert_eq!(run.status().message.completed_steps(), Some(0));
    assert_eq!(run.status().x, fit.x);
    assert_eq!(run.status().fx, fit.fx);
    assert_eq!(run.status().evals.f(), 9);
}
