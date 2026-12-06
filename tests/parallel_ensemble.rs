#![cfg(feature = "parallel")]

use std::{
    convert::Infallible,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    thread,
    time::Duration,
};

use ganesh::{
    algorithms::mcmc::{
        AIESConfig, AIESInit, AIESMove, ESSConfig, ESSInit, ESSMove, ParallelEnsemble,
        SamplingPlan, AIES, ESS,
    },
    core::{EvaluationBudget, MCMCSummary},
    traits::{Algorithm, LogDensity, StopReason},
    NalgebraProvider, ScaleTransform, Vector,
};
use rayon::{ThreadPool, ThreadPoolBuilder};

struct Normal;

impl LogDensity for Normal {
    fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
        Ok(-0.5 * x.dot(x))
    }
}

fn pool(threads: usize) -> ThreadPool {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|index| format!("ensemble-test-{index}"))
        .build()
        .unwrap()
}

fn walkers() -> Vec<Vector> {
    (0..12)
        .map(|walker| {
            let angle = f64::from(walker) * std::f64::consts::TAU / 12.0;
            [angle.cos(), angle.sin()].into()
        })
        .collect()
}

fn same_completed_draws(result: &MCMCSummary, baseline: &MCMCSummary) {
    assert_eq!(result.chain, baseline.chain);
    assert_eq!(
        result.sampling.retained_steps,
        baseline.sampling.retained_steps
    );
    assert_eq!(result.sampling.proposals, baseline.sampling.proposals);
}

#[test]
fn parallel_aies_reproduces_serial_stretch_and_walk() {
    let multi = pool(4);
    for move_type in [AIESMove::stretch(1.0), AIESMove::walk(1.0)] {
        let config = || {
            AIESConfig::default()
                .with_moves([move_type])
                .unwrap()
                .with_transform(ScaleTransform::from_parameter_scales([0.5, 2.0]).unwrap())
                .with_sampling_plan(SamplingPlan::new(3, 30).unwrap().with_stride(2).unwrap())
        };
        let init = AIESInit::new(walkers()).unwrap();
        let serial = AIES::new(Some(59))
            .process_with_default_callbacks(&Normal, &(), init.clone(), config())
            .unwrap();
        let parallel = ParallelEnsemble::new(AIES::new(Some(59)), &multi)
            .process_with_default_callbacks(&Normal, &(), init, config())
            .unwrap();

        assert_eq!(
            parallel.message.stop_reason(),
            Some(StopReason::SamplingComplete)
        );
        same_completed_draws(&parallel, &serial);
        assert_eq!(parallel.evals, serial.evals);
    }
}

#[test]
fn parallel_ess_reproduces_differential_gaussian_and_global_moves_across_pools() {
    let one = pool(1);
    let multi = pool(4);
    for movement in [
        ESSMove::differential(1.0),
        ESSMove::gaussian(1.0),
        ESSMove::global(1.0),
    ] {
        let config = || {
            ESSConfig::default()
                .with_moves([movement])
                .unwrap()
                .with_adaptive_steps(3)
                .with_sampling_plan(SamplingPlan::new(5, 40).unwrap())
        };
        let init = ESSInit::new(walkers()).unwrap();
        let baseline = ParallelEnsemble::new(ESS::new(Some(42)), &one)
            .process_with_default_callbacks(&Normal, &(), init.clone(), config())
            .unwrap();
        let parallel = ParallelEnsemble::new(ESS::new(Some(42)), &multi)
            .process_with_default_callbacks(&Normal, &(), init, config())
            .unwrap();
        assert_eq!(
            parallel.message.stop_reason(),
            Some(StopReason::SamplingComplete)
        );
        assert_eq!(
            baseline.message.stop_reason(),
            Some(StopReason::SamplingComplete)
        );
        same_completed_draws(&parallel, &baseline);
        assert_eq!(parallel.evals, baseline.evals);
        assert!(parallel
            .sampling
            .proposals
            .iter()
            .any(|counts| counts.proposed > 45));
    }
}

#[test]
fn budgets_discard_interrupted_sweeps_after_an_active_group() {
    let one = pool(1);
    let multi = pool(4);
    let plan = SamplingPlan::new(0, 1).unwrap();
    let longer = SamplingPlan::new(0, 3).unwrap();
    let init_aies = AIESInit::new(walkers()).unwrap();
    let init_ess = ESSInit::new(walkers()).unwrap();
    let aies = ParallelEnsemble::new(AIES::new(Some(42)), &one)
        .process_with_default_callbacks(
            &Normal,
            &(),
            init_aies.clone(),
            AIESConfig::default().with_sampling_plan(plan),
        )
        .unwrap();
    let ess = ParallelEnsemble::new(ESS::new(Some(42)), &one)
        .process_with_default_callbacks(
            &Normal,
            &(),
            init_ess.clone(),
            ESSConfig::default().with_sampling_plan(plan),
        )
        .unwrap();

    // The AIES interruption happens during the second group of the next sweep.
    // The ESS cap lands during a later sweep with a variable number of trials.
    let budget_aies = aies.evals.f() + 8;
    let budget_ess = ess.evals.f() + 6;
    for pool in [&one, &multi] {
        let aies_budget = EvaluationBudget::new(budget_aies);
        let stopped_aies = ParallelEnsemble::new(AIES::new(Some(42)), pool)
            .process_with_default_callbacks(
                &aies_budget.value_only(&Normal),
                &(),
                init_aies.clone(),
                AIESConfig::default().with_sampling_plan(longer),
            )
            .unwrap();
        let ess_budget = EvaluationBudget::new(budget_ess);
        let stopped_ess = ParallelEnsemble::new(ESS::new(Some(42)), pool)
            .process_with_default_callbacks(
                &ess_budget.value_only(&Normal),
                &(),
                init_ess.clone(),
                ESSConfig::default().with_sampling_plan(longer),
            )
            .unwrap();
        for (stopped, baseline, budget) in [
            (&stopped_aies, &aies, &aies_budget),
            (&stopped_ess, &ess, &ess_budget),
        ] {
            assert_eq!(
                stopped.message.stop_reason(),
                Some(StopReason::EvaluationLimit)
            );
            assert_eq!(stopped.message.completed_steps(), Some(1));
            assert_eq!(stopped.evals.f(), budget.limit());
            assert_eq!(budget.attempted(), budget.limit());
            same_completed_draws(stopped, baseline);
        }
    }
}

#[derive(Default)]
struct ConcurrentDensity {
    active: AtomicUsize,
    peak: AtomicUsize,
}

impl LogDensity for ConcurrentDensity {
    fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
        if rayon::current_thread_index().is_some() {
            assert!(thread::current()
                .name()
                .unwrap_or("")
                .starts_with("ensemble-test-"));
            let active = self.active.fetch_add(1, Relaxed) + 1;
            self.peak.fetch_max(active, Relaxed);
            thread::sleep(Duration::from_millis(3));
            self.active.fetch_sub(1, Relaxed);
        }
        Normal.log_density(x, &())
    }
}

#[test]
fn aies_and_ess_run_density_calls_concurrently_on_the_caller_pool() {
    let multi = pool(4);
    let plan = SamplingPlan::new(0, 1).unwrap();
    let density = ConcurrentDensity::default();
    ParallelEnsemble::new(AIES::new(Some(42)), &multi)
        .process_with_default_callbacks(
            &density,
            &(),
            AIESInit::new(walkers()).unwrap(),
            AIESConfig::default().with_sampling_plan(plan),
        )
        .unwrap();
    assert!(density.peak.load(Relaxed) > 1);

    let density = ConcurrentDensity::default();
    ParallelEnsemble::new(ESS::new(Some(42)), &multi)
        .process_with_default_callbacks(
            &density,
            &(),
            ESSInit::new(walkers()).unwrap(),
            ESSConfig::default().with_sampling_plan(plan),
        )
        .unwrap();
    assert!(density.peak.load(Relaxed) > 1);
}

#[derive(Default)]
struct RejectWorkerCalls(AtomicUsize);

impl LogDensity<f64, NalgebraProvider, (), Vec<f64>> for RejectWorkerCalls {
    fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Vec<f64>> {
        if rayon::current_thread_index().is_some() {
            self.0.fetch_add(1, Relaxed);
            return Err(x.to_vec());
        }
        Ok(-0.5 * x.dot(x))
    }
}

#[test]
fn callback_errors_follow_active_order_across_pool_sizes() {
    let errors = [pool(1), pool(4)].map(|pool| {
        let plan = SamplingPlan::new(0, 1).unwrap();
        let problem = RejectWorkerCalls::default();
        let aies = ParallelEnsemble::new(AIES::new(Some(42)), &pool)
            .process_with_default_callbacks(
                &problem,
                &(),
                AIESInit::new(walkers()).unwrap(),
                AIESConfig::default().with_sampling_plan(plan),
            )
            .unwrap_err();
        assert_eq!(problem.0.load(Relaxed), 6);

        let problem = RejectWorkerCalls::default();
        let ess = ParallelEnsemble::new(ESS::new(Some(42)), &pool)
            .process_with_default_callbacks(
                &problem,
                &(),
                ESSInit::new(walkers()).unwrap(),
                ESSConfig::default().with_sampling_plan(plan),
            )
            .unwrap_err();
        assert_eq!(problem.0.load(Relaxed), 6);
        (aies, ess)
    });
    assert_eq!(errors[0], errors[1]);
}
