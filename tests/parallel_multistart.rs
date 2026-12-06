#![cfg(feature = "parallel")]

use std::{
    cell::Cell,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

use ganesh::{
    algorithms::gradient_free::{GradientFreeStatus, NelderMead},
    core::{
        minimize_multistart, minimize_multistart_parallel, restart_seed, AtomicAbortSignal,
        EvalCounts, FixedRestarts, MaxSteps, MultiStartState, ParallelRestarts,
    },
    traits::{AbortSignal, Algorithm, Objective, RunPhase, RunSnapshot, StopReason},
    Vector,
};
use rayon::{ThreadPool, ThreadPoolBuilder};

fn pool(threads: usize) -> ThreadPool {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn seeded_runs_match_serial_results_across_pool_sizes() {
    let problem = Objective::new(|x: &Vector, _: &()| {
        (0..x.len())
            .map(|i| {
                let x = x.get(i);
                x * x + 10.0 * (1.0 - (std::f64::consts::TAU * x).cos())
            })
            .sum::<f64>()
    });
    let make_run = |_, seed| {
        let mut rng = fastrand::Rng::with_seed(seed);
        let initial = [rng.f64() * 8.0 - 4.0, rng.f64() * 8.0 - 4.0];
        let started = Rc::new(Cell::new(false));
        let callbacks = NelderMead::default_callbacks()
            .with_terminator(MaxSteps(150))
            .with_run_observer(move |snapshot: RunSnapshot<'_, GradientFreeStatus>| {
                if snapshot.phase == RunPhase::Started {
                    started.set(true);
                } else if snapshot.phase == RunPhase::Finished {
                    assert!(started.get());
                }
            });
        (
            NelderMead::default(),
            initial.into(),
            Default::default(),
            callbacks,
        )
    };

    #[cfg(feature = "rand-core")]
    let (base_seed, restarts) = {
        let mut source = fastrand::Rng::with_seed(7);
        let mut reference = source.clone();
        let base_seed = reference.u64(..);
        let restarts = ParallelRestarts::from_rng(
            12,
            &mut ganesh::core::rng::FastrandAdapter::new(&mut source),
        );
        assert_eq!(source, reference);
        (base_seed, restarts)
    };
    #[cfg(not(feature = "rand-core"))]
    let (base_seed, restarts) = (7, ParallelRestarts::new(12, 7));

    let serial = minimize_multistart(
        &problem,
        &(),
        &mut |index, _: &MultiStartState| make_run(index, restart_seed(base_seed, index)),
        &mut FixedRestarts::new(12),
    )
    .unwrap();
    for threads in [1, 4] {
        let parallel = minimize_multistart_parallel(
            &problem,
            &(),
            &pool(threads),
            restarts.clone(),
            |index, seed| {
                assert_eq!(rayon::current_num_threads(), threads);
                make_run(index, seed)
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&parallel).unwrap(),
            serde_json::to_value(&serial).unwrap()
        );
        assert_eq!(
            parallel.total_evaluations(),
            EvalCounts::new(serial.runs.iter().map(|run| run.evals.f()).sum(), 0, 0)
        );
    }
}

#[test]
fn fixed_runs_keep_index_order_and_break_objective_ties_by_index() {
    let problem = Objective::new(|_: &Vector, _: &()| 5.0);
    let make_run = |index, _| {
        (
            NelderMead::default(),
            [index as f64].into(),
            Default::default(),
            NelderMead::default_callbacks().with_terminator(MaxSteps(0)),
        )
    };
    let pool = pool(4);
    let summary =
        minimize_multistart_parallel(&problem, &(), &pool, ParallelRestarts::new(6, 7), make_run)
            .unwrap();
    assert_eq!(summary.best_run_index, Some(0));
    assert_eq!(summary.restart_count, 5);
    for (index, run) in summary.runs.iter().enumerate() {
        assert_eq!(run.x0, [index as f64].into());
        assert_eq!(run.message.stop_reason(), Some(StopReason::StepLimit));
    }

    let empty =
        minimize_multistart_parallel(&problem, &(), &pool, ParallelRestarts::new(0, 7), make_run)
            .unwrap();
    assert_eq!(empty.completed_runs(), 0);
    assert!(empty.best().is_none());
    assert_eq!(empty.total_evaluations(), EvalCounts::default());
}

#[test]
fn callback_errors_finish_the_batch_and_return_the_lowest_failing_index() {
    let attempts = AtomicUsize::new(0);
    let problem = Objective::try_new(|x: &Vector, _: &()| {
        attempts.fetch_add(1, Ordering::Relaxed);
        Err::<f64, usize>(x.get(0) as usize)
    });
    let result = minimize_multistart_parallel(
        &problem,
        &(),
        &pool(4),
        ParallelRestarts::new(12, 7),
        |index, _| {
            (
                NelderMead::default(),
                [index as f64].into(),
                Default::default(),
                NelderMead::default_callbacks(),
            )
        },
    );
    assert_eq!(result.unwrap_err(), 0);
    assert_eq!(attempts.load(Ordering::Relaxed), 12);
}

#[test]
fn shared_abort_signal_stops_every_run_at_the_start_boundary() {
    let signal = AtomicAbortSignal::new();
    signal.abort();
    let problem = Objective::new(|x: &Vector, _: &()| x.dot(x));
    let summary = minimize_multistart_parallel(
        &problem,
        &(),
        &pool(4),
        ParallelRestarts::new(12, 7).with_abort_signal(signal.clone()),
        |index, _| {
            (
                NelderMead::default(),
                [index as f64 + 1.0].into(),
                Default::default(),
                NelderMead::default_callbacks(),
            )
        },
    )
    .unwrap();
    assert_eq!(summary.completed_runs(), 12);
    assert!(signal.is_aborted());
    assert!(summary.total_evaluations().f() > 0);
    for run in summary.runs {
        assert_eq!(run.message.stop_reason(), Some(StopReason::Cancelled));
        assert_eq!(run.message.completed_steps(), Some(0));
    }
}
