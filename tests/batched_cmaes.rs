use std::{
    cell::{Cell, RefCell},
    convert::Infallible,
    sync::Arc,
};

use ganesh::{
    algorithms::gradient_free::{BatchedCMAES, CMAESConfig, GradientFreeStatus, CMAES},
    core::{Callbacks, EvaluationBudget, MaxSteps},
    error::GaneshError,
    traits::{Algorithm, BatchCandidate, BatchScore, Bounds, Objective, StopReason},
    Vector,
};

fn config() -> CMAESConfig {
    CMAESConfig::default()
        .with_population_size(8)
        .unwrap()
        .with_transform(Bounds::new([(-3.0, 3.0), (-2.0, 2.0)]).unwrap())
}

fn scores(
    candidates: &[BatchCandidate<'_>],
    objective: impl Fn(&Vector) -> f64,
) -> Vec<BatchScore> {
    candidates
        .iter()
        .rev()
        .map(|candidate| BatchScore {
            id: candidate.id,
            fx: objective(candidate.x),
        })
        .collect()
}

#[test]
fn reversed_scores_preserve_the_serial_trajectory_and_default_stopping() {
    for objective in [|x: &Vector| x.dot(x), |_: &Vector| 1.0] {
        let serial_points = RefCell::new(Vec::new());
        let serial_problem = Objective::new(|x: &Vector, _: &()| {
            serial_points.borrow_mut().push(x.clone());
            objective(x)
        });
        let mut serial = CMAES::new(Some(7));
        let serial_fit = serial
            .process_with_default_callbacks(&serial_problem, &(), [1.0, -1.0], config())
            .unwrap();

        let batch_points = RefCell::new(Vec::new());
        let calls = Cell::new(0);
        let batch_problem = |candidates: &[BatchCandidate<'_>], _: &()| {
            assert_eq!(candidates.len(), if calls.get() == 0 { 1 } else { 8 });
            for (index, candidate) in candidates.iter().enumerate() {
                assert_eq!(candidate.id.generation, calls.get());
                assert_eq!(candidate.id.index, index);
                assert!((-3.0..=3.0).contains(&candidate.x.get(0)));
                assert!((-2.0..=2.0).contains(&candidate.x.get(1)));
                batch_points.borrow_mut().push(candidate.x.clone());
            }
            calls.set(calls.get() + 1);
            Ok::<_, Infallible>(scores(candidates, objective))
        };
        let mut batched = BatchedCMAES::new(Some(7));
        let fit = batched
            .process_with_default_callbacks(&batch_problem, &(), [1.0, -1.0], config())
            .unwrap();
        assert!(calls.get() > 1);
        assert_eq!(batch_points.into_inner(), serial_points.into_inner());
        assert_eq!(batched.search_covariance(), serial.search_covariance());
        assert_eq!(
            serde_json::to_value(fit).unwrap(),
            serde_json::to_value(serial_fit).unwrap()
        );
    }
}

#[test]
fn budget_preserves_the_last_complete_generation() {
    let calls = Cell::new(0);
    let problem = |candidates: &[BatchCandidate<'_>], _: &()| {
        calls.set(calls.get() + 1);
        Ok::<_, Infallible>(scores(candidates, |x| x.dot(x)))
    };
    let empty_budget = Arc::new(EvaluationBudget::new(0));
    let error = BatchedCMAES::default()
        .with_evaluation_budget(empty_budget.clone())
        .process_with_default_callbacks(&problem, &(), [1.0, -1.0], config())
        .unwrap_err();
    assert!(matches!(error, GaneshError::EvaluationLimit { limit: 0 }));
    assert_eq!(calls.get(), 0);
    assert_eq!(empty_budget.attempted(), 0);

    let budget = Arc::new(EvaluationBudget::new(11));
    let mut limited = BatchedCMAES::default().with_evaluation_budget(budget.clone());
    let fit = limited
        .process_with_default_callbacks(&problem, &(), [1.0, -1.0], config())
        .unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(budget.attempted(), 9);
    assert_eq!(fit.evals.f(), 9);
    assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
    assert_eq!(fit.message.completed_steps(), Some(1));

    let mut reference = BatchedCMAES::default();
    let accepted = reference
        .process(
            &problem,
            &(),
            [1.0, -1.0],
            config(),
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!((fit.x, fit.fx), (accepted.x, accepted.fx));
    assert_eq!(limited.search_covariance(), reference.search_covariance());
}

#[test]
fn failed_batches_preserve_covariance_and_reuse_the_same_proposals_on_retry() {
    let attempted = RefCell::new(Vec::new());
    let problem = |candidates: &[BatchCandidate<'_>], _: &()| {
        let mut response = scores(candidates, |x| x.dot(x));
        if candidates[0].id.generation > 0 {
            let points: Vec<_> = candidates
                .iter()
                .map(|candidate| candidate.x.clone())
                .collect();
            match candidates[0].id.generation {
                1 => {
                    attempted.replace(points);
                    response[0].fx = f64::NAN;
                }
                2 => {
                    assert_eq!(points, *attempted.borrow());
                    response[0].id.generation = 1;
                }
                _ => assert_eq!(points, *attempted.borrow()),
            }
        }
        Ok::<_, Infallible>(response)
    };
    let mut solver = BatchedCMAES::new(Some(7));
    let config = config();
    let mut status = GradientFreeStatus::default();
    let initial = [1.0, -1.0].into();
    solver
        .initialize(&problem, &mut status, &(), &initial, &config)
        .unwrap();
    let mut failed_status = status.clone();
    let covariance = solver.search_covariance();
    solver
        .step(0, &problem, &mut failed_status, &(), &config)
        .unwrap();
    assert_eq!(
        failed_status.message.stop_reason(),
        Some(StopReason::NumericalFailure)
    );
    assert_eq!(
        (failed_status.x, failed_status.fx),
        (status.x.clone(), status.fx)
    );
    assert_eq!(failed_status.evals.f(), 9);
    assert_eq!(solver.search_covariance(), covariance);

    let error = solver
        .step(0, &problem, &mut status, &(), &config)
        .unwrap_err();
    assert!(matches!(error, GaneshError::ConfigError(_)));
    assert_eq!(status.x, initial);
    assert_eq!(status.evals.f(), 9);
    assert_eq!(solver.search_covariance(), covariance);
    solver.step(0, &problem, &mut status, &(), &config).unwrap();
    assert_ne!(solver.search_covariance(), covariance);
}
