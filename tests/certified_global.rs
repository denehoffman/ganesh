#![cfg(feature = "certified")]

use std::{cell::Cell, convert::Infallible};

use ganesh::{
    algorithms::global::{
        CertifiedConfig, CertifiedMinimizer, CertifiedSecondOrder, EnclosureObjective,
        EnclosureOps, Interval, IntervalOps,
    },
    core::{AtomicAbortSignal, Callbacks, CheckpointOnSignal, CheckpointStore, MaxSteps},
    error::GaneshError,
    traits::{AbortSignal, Algorithm, CheckpointableAlgorithm, StopReason},
};

fn boundary_quadratic(x: &[Interval], _: &()) -> Result<Interval, Infallible> {
    Ok((x[0] + Interval::ONE).sqr() + x[1].sqr())
}

fn boundary_config() -> CertifiedConfig {
    CertifiedConfig::new(&[(0.0, 2.0), (-2.0, 2.0)], 1e-6).unwrap()
}

#[test]
fn resumed_seed_is_verified_against_the_additional_budget() {
    let config = boundary_config();
    let mut search = CertifiedMinimizer::default();
    let first = search
        .process_with_default_callbacks(
            &boundary_quadratic,
            &(),
            (),
            config.clone().with_max_evaluations(2),
        )
        .unwrap();
    let checkpoint = search.save_checkpoint().unwrap();
    assert!(checkpoint.clone().with_seed_point(&[3.0, 0.0]).is_err());
    let seeded = checkpoint.clone().with_seed_point(&[0.0, 0.0]).unwrap();
    let result = search
        .process_from_checkpoint(
            &boundary_quadratic,
            &(),
            (),
            config.clone().with_max_evaluations(1),
            &seeded,
            Callbacks::empty(),
        )
        .unwrap();
    assert_eq!(
        result.progress.box_evaluations,
        first.progress.box_evaluations
    );
    assert_eq!(
        result.progress.singleton_evaluations,
        first.progress.singleton_evaluations + 1
    );
    assert_eq!(result.progress.minimum.unwrap().sup(), 1.0);
    let result = search
        .process_from_checkpoint(
            &boundary_quadratic,
            &(),
            (),
            config.with_max_evaluations(0),
            &checkpoint,
            Callbacks::empty(),
        )
        .unwrap();
    assert_eq!(result.progress.minimum, first.progress.minimum);
}

#[test]
fn final_summary_preserves_viable_pending_and_terminal_boxes() {
    let budgets = [0, 2];
    for budget in budgets {
        let config = boundary_config().with_max_evaluations(budget);
        let result = CertifiedMinimizer::default()
            .process_with_default_callbacks(&boundary_quadratic, &(), (), config)
            .unwrap();
        assert!(!result.viable_boxes.is_empty());
        assert!(result.viable_boxes.iter().any(|region| region
            .bounds
            .iter()
            .all(|axis| { axis.inf() <= 0.0 && axis.sup() >= 0.0 })));
        if let Some(minimum) = result.progress.minimum {
            assert!(result
                .viable_boxes
                .iter()
                .all(|region| region.lower_bound <= minimum.sup()));
        }
    }
    let config = CertifiedConfig::new(&[(0.0, 0.0), (0.0, 0.0)], 1e-6).unwrap();
    let result = CertifiedMinimizer::default()
        .process_with_default_callbacks(&boundary_quadratic, &(), (), config)
        .unwrap();
    assert_eq!(result.viable_boxes.len(), 1);
    assert_eq!(result.viable_boxes[0].bounds.as_ref(), &[Interval::ZERO; 2]);
    assert_eq!(result.viable_boxes[0].lower_bound, 1.0);
}

#[test]
fn taylor_search_certifies_a_quadratic_with_a_loose_natural_bound() {
    struct Quadratic;

    impl EnclosureObjective for Quadratic {
        fn enclose(&self, x: &[Interval], _: &()) -> Result<Interval, Infallible> {
            let repeated = x[0] + x[1];
            Ok((x[0] - 0.25).sqr() + (x[1] - 0.5).sqr() + repeated - repeated)
        }

        fn enclose_with_gradient(
            &self,
            x: &[Interval],
            args: &(),
        ) -> Result<(Interval, Option<Vec<Interval>>), Infallible> {
            Ok((
                self.enclose(x, args)?,
                Some(vec![(x[0] - 0.25) * 2.0, (x[1] - 0.5) * 2.0]),
            ))
        }

        fn enclose_with_hessian(
            &self,
            x: &[Interval],
            args: &(),
        ) -> Result<CertifiedSecondOrder, Infallible> {
            let (value, gradient) = self.enclose_with_gradient(x, args)?;
            Ok(CertifiedSecondOrder {
                value,
                gradient,
                hessian: Some(vec![
                    Interval::from(2.0),
                    Interval::ZERO,
                    Interval::from(2.0),
                ]),
            })
        }
    }

    let config = CertifiedConfig::new(&[(0.0, 0.5), (0.0, 1.0)], 1e-9)
        .unwrap()
        .with_taylor_width_fraction(1.0)
        .unwrap()
        .with_taylor_bounds(true);
    let result = CertifiedMinimizer::default()
        .process_with_default_callbacks(&Quadratic, &(), (), config)
        .unwrap();
    assert_eq!(result.message.stop_reason(), Some(StopReason::Converged));
    assert_eq!(result.progress.minimum, Some(Interval::ZERO));
    assert_eq!(result.progress.hessian_evaluations, 1);
    assert_eq!(result.progress.hessian_enclosures, 1);
    assert_eq!(result.progress.taylor_improvements, 1);
}

#[test]
fn protects_seed_work_on_budget_stop_and_tracks_the_sample_on_resume() {
    let options = boundary_config();
    for invalid in [&[1.0][..], &[0.0, f64::NAN], &[3.0, 0.0]] {
        assert!(options.clone().with_seed_point(invalid).is_err());
    }
    let options = options
        .with_seed_point(&[0.0, 0.0])
        .unwrap()
        .with_taylor_bounds(true);
    let mut search = CertifiedMinimizer::default();
    let result = search
        .process(
            &boundary_quadratic,
            &(),
            (),
            options.clone().with_max_evaluations(1),
            Callbacks::empty(),
        )
        .unwrap();
    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    assert_eq!(result.progress.singleton_evaluations, 1);
    assert_eq!(result.progress.box_evaluations, 0);
    assert_eq!(result.progress.minimum.unwrap().sup(), 1.0);
    assert_eq!(
        result.progress.best_sample_box.unwrap().as_ref(),
        &[Interval::new(0.0, 2.0), Interval::new(-2.0, 2.0)]
    );
    let checkpoint = search.save_checkpoint().unwrap();
    let result = search
        .process_from_checkpoint(
            &boundary_quadratic,
            &(),
            (),
            options,
            &checkpoint,
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(result.progress.singleton_evaluations, 1);
    assert_eq!(
        result.progress.best_sample_box.unwrap()[0],
        Interval::new(0.0, 1.0)
    );
}

#[test]
fn centered_enclosure_resolves_repeated_variable_cancellation() {
    struct Cancellation;
    impl EnclosureObjective for Cancellation {
        fn enclose(&self, x: &[Interval], _: &()) -> Result<Interval, Infallible> {
            Ok(x[0] - x[0])
        }
        fn enclose_with_gradient(
            &self,
            x: &[Interval],
            args: &(),
        ) -> Result<(Interval, Option<Vec<Interval>>), Infallible> {
            Ok((self.enclose(x, args)?, Some(vec![Interval::ZERO])))
        }
    }
    let config = CertifiedConfig::new(&[(-2.0, 3.0)], 1e-6)
        .unwrap()
        .with_taylor_bounds(true);
    let result = CertifiedMinimizer::default()
        .process_with_default_callbacks(&Cancellation, &(), (), config)
        .unwrap();
    assert_eq!(result.progress.minimum, Some(Interval::ZERO));
    assert_eq!(result.progress.box_evaluations, 1);
}

#[test]
fn parent_mean_value_bound_can_prune_an_unevaluated_child() {
    struct Linear;
    impl EnclosureObjective for Linear {
        fn enclose(&self, x: &[Interval], _: &()) -> Result<Interval, Infallible> {
            Ok(x[0])
        }
        fn enclose_with_gradient(
            &self,
            x: &[Interval],
            args: &(),
        ) -> Result<(Interval, Option<Vec<Interval>>), Infallible> {
            Ok((self.enclose(x, args)?, Some(vec![Interval::ONE])))
        }
    }
    let config = CertifiedConfig::new(&[(0.0, 4.0)], 1e-8)
        .unwrap()
        .with_seed_point(&[0.5])
        .unwrap()
        .with_taylor_bounds(true);
    let result = CertifiedMinimizer::default()
        .process(
            &Linear,
            &(),
            (),
            config,
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(result.progress.children_pruned, 1);
    assert_eq!(result.progress.pending_boxes, 1);
    assert_eq!(result.progress.box_evaluations, 1);
    assert_eq!(result.progress.minimum, Some(Interval::new(0.0, 0.5)));
}

#[test]
fn rejects_empty_or_invalid_boxes_and_tolerances() {
    for bounds in [
        &[][..],
        &[(1.0, 0.0)],
        &[(0.0, f64::INFINITY)],
        &[(f64::NAN, 1.0)],
    ] {
        assert!(matches!(
            CertifiedConfig::new(bounds, 1e-6),
            Err(GaneshError::ConfigError(_))
        ));
    }
    for tolerance in [0.0, -1e-6, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            CertifiedConfig::new(&[(0.0, 1.0)], tolerance),
            Err(GaneshError::ConfigError(_))
        ));
    }
}

#[test]
fn process_honors_zero_step_and_evaluation_limits() {
    let mut search = CertifiedMinimizer::default();
    for (steps, expected) in [
        (0, StopReason::StepLimit),
        (10, StopReason::EvaluationLimit),
    ] {
        let report = search
            .process(
                &boundary_quadratic,
                &(),
                (),
                boundary_config().with_max_evaluations(0),
                Callbacks::empty().with_terminator(MaxSteps(steps)),
            )
            .unwrap();
        assert_eq!(report.message.stop_reason(), Some(expected));
        assert_eq!(report.message.completed_steps(), Some(0));
        assert!(report.progress.minimum.is_none());
        assert!(report.progress.best_sample.is_none());
        assert_eq!(report.progress.pending_boxes, 1);
        assert_eq!(
            (
                report.progress.box_evaluations,
                report.progress.singleton_evaluations
            ),
            (0, 0)
        );
    }
}

#[test]
fn checkpoint_retries_the_box_interrupted_between_box_and_midpoint() {
    let mut search = CertifiedMinimizer::default();
    let interrupted = search
        .process_with_default_callbacks(
            &boundary_quadratic,
            &(),
            (),
            boundary_config().with_max_evaluations(1),
        )
        .unwrap();
    assert_eq!(
        interrupted.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    assert_eq!(interrupted.message.completed_steps(), Some(0));
    assert_eq!(interrupted.progress.domain_steps, 0);
    assert_eq!(interrupted.progress.pending_boxes, 1);
    assert_eq!(
        (
            interrupted.progress.box_evaluations,
            interrupted.progress.singleton_evaluations
        ),
        (1, 0)
    );
    assert!(interrupted.progress.minimum.is_none());
    assert!(interrupted.progress.best_sample.is_none());
    let checkpoint = search.save_checkpoint().unwrap();

    let resumed = search
        .process_from_checkpoint(
            &boundary_quadratic,
            &(),
            (),
            boundary_config().with_max_evaluations(2),
            &checkpoint,
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(resumed.message.stop_reason(), Some(StopReason::StepLimit));
    assert_eq!(resumed.message.completed_steps(), Some(1));
    assert_eq!(resumed.progress.domain_steps, 1);
    assert_eq!(
        (
            resumed.progress.box_evaluations,
            resumed.progress.singleton_evaluations
        ),
        (2, 1)
    );
    assert_eq!(resumed.progress.minimum, Some(Interval::new(1.0, 4.0)));
    let sample = resumed.progress.best_sample.unwrap();
    assert_eq!(sample.coordinates().collect::<Vec<_>>(), [1.0, 0.0]);
    assert_eq!(sample.value, Interval::singleton(4.0));

    let later = search.save_checkpoint().unwrap();
    let certified = search
        .process_from_checkpoint(
            &boundary_quadratic,
            &(),
            (),
            boundary_config(),
            &later,
            Callbacks::empty().with_terminator(MaxSteps(20_000)),
        )
        .unwrap();
    assert_eq!(certified.message.stop_reason(), Some(StopReason::Converged));
    assert_eq!(
        certified.message.completed_steps(),
        Some(certified.progress.domain_steps)
    );
    let minimum = certified.progress.minimum.unwrap();
    assert!(minimum.inf() <= 1.0 && minimum.sup() >= 1.0);
    assert!(minimum.wid() <= 1e-6);
    let sample = certified.progress.best_sample.unwrap();
    let coordinates = sample.coordinates().collect::<Vec<_>>();
    assert!((0.0..=2.0).contains(&coordinates[0]));
    assert!((-2.0..=2.0).contains(&coordinates[1]));
    assert_eq!(
        sample.value,
        boundary_quadratic(&sample.point, &()).unwrap()
    );
}

#[test]
fn uses_checkpoint_callbacks_and_supports_replaying_the_same_snapshot() {
    let mut search = CertifiedMinimizer::default();
    let signal = AtomicAbortSignal::new();
    signal.abort();
    let store = CheckpointStore::default();
    let sink = store.clone();
    let stopped = search
        .process(
            &boundary_quadratic,
            &(),
            (),
            boundary_config(),
            Callbacks::empty()
                .with_terminator(CheckpointOnSignal::new(signal, move |checkpoint| {
                    sink.save(checkpoint)
                })),
        )
        .unwrap();
    assert_eq!(stopped.message.stop_reason(), Some(StopReason::Checkpoint));
    assert_eq!(stopped.message.completed_steps(), Some(1));
    let checkpoint = store.load().unwrap();
    for _ in 0..2 {
        let resumed = search
            .process_from_checkpoint(
                &boundary_quadratic,
                &(),
                (),
                boundary_config(),
                &checkpoint,
                Callbacks::empty().with_terminator(MaxSteps(2)),
            )
            .unwrap();
        assert_eq!(resumed.message.completed_steps(), Some(2));
        assert_eq!(resumed.progress.box_evaluations, 2);
        assert_eq!(resumed.progress.singleton_evaluations, 2);
    }
    let wrong_box = CertifiedConfig::new(&[(-1.0, 2.0), (-2.0, 2.0)], 1e-6).unwrap();
    let result = search.process_from_checkpoint(
        &boundary_quadratic,
        &(),
        (),
        wrong_box,
        &checkpoint,
        Callbacks::empty().with_terminator(MaxSteps(2)),
    );
    assert!(matches!(result, Err(GaneshError::ConfigError(_))));
}

#[test]
fn a_box_can_give_a_tighter_upper_bound_than_the_best_sample() {
    let objective = |x: &[Interval], _: &()| {
        // Both intervals enclose the constant function f(x) = 1.
        Ok::<_, Infallible>(if x[0].is_singleton() {
            Interval::new(0.0, 2.0)
        } else {
            Interval::new(0.0, 1.0)
        })
    };
    let report = CertifiedMinimizer::default()
        .process(
            &objective,
            &(),
            (),
            CertifiedConfig::new(&[(0.0, 1.0)], 1e-8).unwrap(),
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(report.progress.minimum, Some(Interval::new(0.0, 1.0)));
    let sample = report.progress.best_sample.unwrap();
    assert_eq!(sample.coordinates().collect::<Vec<_>>(), [0.5]);
    assert_eq!(sample.value, Interval::new(0.0, 2.0));
}

#[test]
fn callback_errors_preserve_original_error_and_pending_work() {
    let calls = Cell::new(0);
    let objective = |x: &[Interval], _: &()| {
        calls.set(calls.get() + 1);
        if calls.get() == 2 {
            Err("midpoint failed")
        } else {
            Ok(x[0].sqr())
        }
    };
    let mut search = CertifiedMinimizer::default();
    let config = CertifiedConfig::new(&[(-1.0, 1.0)], 1e-8).unwrap();
    let result = search.process_with_default_callbacks(&objective, &(), (), config.clone());
    assert!(matches!(
        result,
        Err(GaneshError::Evaluation("midpoint failed"))
    ));
    let checkpoint = search.save_checkpoint().unwrap();
    let report = search
        .process_from_checkpoint(
            &objective,
            &(),
            (),
            config.clone(),
            &checkpoint,
            Callbacks::empty().with_terminator(MaxSteps(0)),
        )
        .unwrap();
    assert_eq!(report.progress.domain_steps, 0);
    assert_eq!(report.progress.pending_boxes, 1);
    assert_eq!(
        (
            report.progress.box_evaluations,
            report.progress.singleton_evaluations
        ),
        (1, 1)
    );
    assert!(report.progress.minimum.is_none());
    let fit = search
        .process_from_checkpoint(
            &objective,
            &(),
            (),
            config,
            &checkpoint,
            Callbacks::empty().with_terminator(MaxSteps(1)),
        )
        .unwrap();
    assert_eq!(fit.message.stop_reason(), Some(StopReason::Converged));
    assert_eq!(fit.message.completed_steps(), Some(1));
    assert_eq!(fit.progress.minimum, Some(Interval::ZERO));
}

#[test]
fn an_empty_enclosure_is_an_error_and_does_not_prune_a_box() {
    let mut search = CertifiedMinimizer::default();
    let config = CertifiedConfig::new(&[(0.0, 1.0)], 1e-8).unwrap();
    let objective = |_: &[Interval], _: &()| Ok::<_, Infallible>(Interval::EMPTY);
    let result = search.process_with_default_callbacks(&objective, &(), (), config.clone());
    assert!(matches!(result, Err(GaneshError::NumericalError(_))));
    let checkpoint = search.save_checkpoint().unwrap();
    let report = search
        .process_from_checkpoint(
            &objective,
            &(),
            (),
            config,
            &checkpoint,
            Callbacks::empty().with_terminator(MaxSteps(0)),
        )
        .unwrap();
    assert_eq!(report.progress.pending_boxes, 1);
    assert_eq!(report.progress.domain_steps, 0);
    assert!(report.progress.minimum.is_none());
}

#[test]
fn exhaustion_and_certification_have_distinct_outcomes() {
    let mut search = CertifiedMinimizer::default();
    let loose_enclosure = |_: &[Interval], _: &()| {
        // A valid but loose enclosure of the constant function f(x) = 1.
        Ok::<_, Infallible>(Interval::new(0.0, 2.0))
    };
    let unresolved = search
        .process_with_default_callbacks(
            &loose_enclosure,
            &(),
            (),
            CertifiedConfig::new(&[(1.0, 1.0_f64.next_up())], 1e-8).unwrap(),
        )
        .unwrap();
    assert_eq!(
        unresolved.message.stop_reason(),
        Some(StopReason::SearchExhausted)
    );
    assert_eq!(unresolved.message.completed_steps(), Some(1));
    assert_eq!(unresolved.progress.minimum, Some(Interval::new(0.0, 2.0)));
    assert_eq!(unresolved.progress.pending_boxes, 0);
    assert_eq!(unresolved.progress.unresolved_boxes, 1);

    let shifted_quadratic = |x: &[Interval], shift: &f64| {
        Ok::<_, Infallible>((x[0] - Interval::singleton(*shift)).sqr() + x[1].sqr())
    };
    let exact = search
        .process_with_default_callbacks(
            &shifted_quadratic,
            &-1.0_f64,
            (),
            CertifiedConfig::new(&[(2.0, 2.0), (1.0, 1.0)], 1e-8)
                .unwrap()
                .with_max_evaluations(1),
        )
        .unwrap();
    assert_eq!(exact.message.stop_reason(), Some(StopReason::Converged));
    assert_eq!(exact.message.completed_steps(), Some(1));
    assert_eq!(exact.progress.minimum, Some(Interval::singleton(10.0)));
    assert_eq!(
        (
            exact.progress.box_evaluations,
            exact.progress.singleton_evaluations
        ),
        (0, 1)
    );
}
