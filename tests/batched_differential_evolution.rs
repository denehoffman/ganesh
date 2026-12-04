use std::{
    cell::{Cell, RefCell},
    convert::Infallible,
    sync::Arc,
};

use ganesh::{
    algorithms::gradient_free::{
        BatchedDifferentialEvolution, DifferentialEvolution, DifferentialEvolutionConfig,
        GradientFreeStatus,
    },
    core::{Callbacks, EvaluationBudget, MaxSteps},
    error::GaneshError,
    traits::{Algorithm, BatchCandidate, BatchScore, Bounds, Objective, StopReason},
    Vector,
};

fn scores(candidates: &[BatchCandidate<'_>], value: f64) -> Vec<BatchScore> {
    candidates
        .iter()
        .map(|candidate| BatchScore {
            id: candidate.id,
            fx: value,
        })
        .collect()
}

fn bounded_config() -> DifferentialEvolutionConfig {
    DifferentialEvolutionConfig::default()
        .with_population_size(12)
        .unwrap()
        .with_transform(Bounds::new([(-3.0, 3.0), (-2.0, 2.0)]).unwrap())
}

#[test]
fn shuffled_batch_scores_preserve_the_serial_trajectory_with_transforms() {
    let serial_points = RefCell::new(Vec::new());
    let serial = Objective::new(|x: &Vector, _: &()| {
        serial_points.borrow_mut().push(x.clone());
        x.dot(x)
    });
    let serial_fit = DifferentialEvolution::new(Some(7))
        .process(
            &serial,
            &(),
            [1.0, -1.0],
            bounded_config(),
            Callbacks::empty().with_terminator(MaxSteps(50)),
        )
        .unwrap();

    let batch_points = RefCell::new(Vec::new());
    let next_generation = Cell::new(0);
    let batch = |candidates: &[BatchCandidate<'_>], _: &()| {
        assert_eq!(candidates.len(), 12);
        for (index, candidate) in candidates.iter().enumerate() {
            assert_eq!(candidate.id.generation, next_generation.get());
            assert_eq!(candidate.id.index, index);
            assert!((-3.0..=3.0).contains(&candidate.x.get(0)));
            assert!((-2.0..=2.0).contains(&candidate.x.get(1)));
            batch_points.borrow_mut().push(candidate.x.clone());
        }
        next_generation.set(next_generation.get() + 1);
        Ok::<_, Infallible>(
            candidates
                .iter()
                .rev()
                .map(|candidate| BatchScore {
                    id: candidate.id,
                    fx: candidate.x.dot(candidate.x),
                })
                .collect(),
        )
    };
    let fit = BatchedDifferentialEvolution::new(Some(7))
        .process(
            &batch,
            &(),
            [1.0, -1.0],
            bounded_config(),
            Callbacks::empty().with_terminator(MaxSteps(50)),
        )
        .unwrap();
    assert_eq!(next_generation.get(), 51);
    assert_eq!(batch_points.into_inner(), serial_points.into_inner());
    assert_eq!(
        serde_json::to_value(fit).unwrap(),
        serde_json::to_value(serial_fit).unwrap()
    );
}

#[test]
fn invalid_responses_and_callback_errors_leave_the_generation_uncommitted() {
    for fault in ["missing", "duplicate", "generation", "index", "callback"] {
        let failed_points = RefCell::new(Vec::new());
        let problem = |candidates: &[BatchCandidate<'_>], _: &()| {
            let generation = candidates[0].id.generation;
            let mut response = scores(candidates, if generation == 0 { 10.0 } else { 1.0 });
            if generation == 1 {
                failed_points.replace(
                    candidates
                        .iter()
                        .map(|candidate| candidate.x.clone())
                        .collect(),
                );
                match fault {
                    "missing" => {
                        response.pop();
                    }
                    "duplicate" => response[1] = response[0],
                    "generation" => response[1].id.generation = 0,
                    "index" => response[1].id.index = candidates.len(),
                    _ => return Err("callback failed"),
                }
            } else if generation == 2 {
                let points: Vec<_> = candidates
                    .iter()
                    .map(|candidate| candidate.x.clone())
                    .collect();
                assert_eq!(points, *failed_points.borrow());
            }
            Ok(response)
        };
        let mut optimizer = BatchedDifferentialEvolution::new(Some(7));
        let config = bounded_config();
        let mut status = GradientFreeStatus::default();
        optimizer
            .initialize(&problem, &mut status, &(), &[1.0, -1.0].into(), &config)
            .unwrap();
        let x = status.x.clone();
        let error = optimizer
            .step(0, &problem, &mut status, &(), &config)
            .unwrap_err();
        match fault {
            "callback" => assert!(matches!(error, GaneshError::Evaluation("callback failed"))),
            _ => assert!(matches!(error, GaneshError::ConfigError(_)), "{error}"),
        }
        assert_eq!(
            (status.x.clone(), status.fx, status.evals.f()),
            (x, 10.0, 24)
        );
        optimizer
            .step(0, &problem, &mut status, &(), &config)
            .unwrap();
        assert_eq!((status.fx, status.evals.f()), (1.0, 36));
    }
}

#[test]
fn nonfinite_scores_reject_candidates_without_discarding_valid_scores() {
    let problem = |candidates: &[BatchCandidate<'_>], _: &()| {
        let mut response = scores(candidates, 10.0);
        if candidates[0].id.generation == 1 {
            response[0].fx = f64::NEG_INFINITY;
            response[1].fx = f64::NAN;
            response[2].fx = 1.0;
        }
        Ok::<_, Infallible>(response)
    };
    let fit = BatchedDifferentialEvolution::default()
        .process(
            &problem,
            &(),
            [0.0, 0.0],
            bounded_config(),
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(fit.fx, 1.0);
    assert_eq!(fit.evals.f(), 24);
}

#[test]
fn shared_budget_reserves_whole_batches_and_returns_the_last_completed_fit() {
    let calls = Cell::new(0);
    let problem = |candidates: &[BatchCandidate<'_>], _: &()| {
        let generation = calls.get();
        calls.set(generation + 1);
        Ok::<_, Infallible>(scores(candidates, 10.0 - generation as f64))
    };
    let small_budget = Arc::new(EvaluationBudget::new(11));
    let error = BatchedDifferentialEvolution::default()
        .with_evaluation_budget(small_budget.clone())
        .process_with_default_callbacks(&problem, &(), [0.0, 0.0], bounded_config())
        .unwrap_err();
    assert!(matches!(error, GaneshError::EvaluationLimit { limit: 11 }));
    assert_eq!(small_budget.attempted(), 0);
    assert_eq!(calls.get(), 0);

    let budget = Arc::new(EvaluationBudget::new(25));
    let fit = BatchedDifferentialEvolution::default()
        .with_evaluation_budget(budget.clone())
        .process_with_default_callbacks(&problem, &(), [0.0, 0.0], bounded_config())
        .unwrap();
    assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
    assert_eq!(fit.message.completed_steps(), Some(1));
    assert_eq!(fit.fx, 9.0);
    assert_eq!(fit.evals.f(), 24);
    assert_eq!(budget.attempted(), 24);
    assert_eq!(calls.get(), 2);
}

#[cfg(feature = "parallel")]
#[test]
fn threaded_batch_evaluation_is_reproducible_across_pool_sizes() {
    use rayon::prelude::*;

    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let problem = |candidates: &[BatchCandidate<'_>], _: &()| {
            Ok::<_, Infallible>(pool.install(|| {
                candidates
                    .par_iter()
                    .rev()
                    .map(|candidate| {
                        let x = candidate.x;
                        BatchScore {
                            id: candidate.id,
                            fx: x.dot(x),
                        }
                    })
                    .collect()
            }))
        };
        BatchedDifferentialEvolution::new(Some(7))
            .process(
                &problem,
                &(),
                [1.0, -1.0],
                bounded_config(),
                Callbacks::empty().with_terminator(MaxSteps(25)),
            )
            .unwrap()
    };
    assert_eq!(
        serde_json::to_value(run(1)).unwrap(),
        serde_json::to_value(run(4)).unwrap()
    );
}
