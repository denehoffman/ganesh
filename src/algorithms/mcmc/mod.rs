//! Generic Markov-chain Monte Carlo algorithms.
//!
//! [AIES], [ESS], and [`HMC`] default to 4,000 transitions, though you can give
//! [`Algorithm::process`] a different limit with a callback set such as
//! `Callbacks::empty().with_terminator(MaxSteps(20_000))`. ESS has its own
//! [limit on attempts to shrink a slice](ESSConfig::with_max_shrink_steps), and
//! [ChainStorageMode] controls how many draws the sampler retains. You can use
//! [SampleStream] to process completed sweeps as they arrive.
//! [`SamplingPlan`] sets the run length and the schedule for both retained and
//! streamed draws. A configured plan takes precedence over the default sweep limit.
//! With the `parallel` feature, `ParallelEnsemble` can evaluate each active group
//! on a caller-owned Rayon pool.
//!
//! You provide the [log density](crate::traits::LogDensity) in external coordinates, which
//! are also the coordinates of the returned draws. If you use a parameter transform, the
//! sampler computes the internal target by adding the
//! [log absolute Jacobian determinant](crate::traits::Transform::log_abs_det_jacobian)
//! for bounds, scaling, identity maps, or a chain of supported maps. In all cases, each
//! initial walker needs finite coordinates and a finite log density in the sampling chart.
//! You can return negative infinity for proposals outside the target's support.
//! A NaN or positive infinity from the log density ends the run with a numerical failure.
//!
//! You can cap log-density calls by wrapping the density with
//! [`EvaluationBudget::value_only`](crate::core::EvaluationBudget::value_only). If the limit
//! interrupts a sweep, AIES and ESS return the draws retained through the last completed sweep
//! with [`crate::traits::StopReason::EvaluationLimit`]. Calls made during the interrupted sweep
//! still count. If the budget runs out while evaluating the starting ensemble, the run returns
//! an error.
//!
//! [`HMC`] runs a single fixed-time Hamiltonian chain with a fused log density
//! and gradient in sampling coordinates. It shares the sampling plan and
//! retention controls with the ensemble solvers.

use crate::core::{EvalCounts, LinearAlgebra, RandomScalar, Vector};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::{Algorithm, LogDensity, StopReason, Terminator};
use fastrand::Rng;
use nalgebra::DVector;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::{ops::ControlFlow, sync::Arc};

/// Controls how much MCMC chain history is retained in memory.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Default, PartialEq, Eq)]
pub enum ChainStorageMode {
    /// Retain the full chain for every walker.
    #[default]
    Full,
    /// Retain only the most recent samples for every walker.
    Rolling {
        /// The maximum number of samples retained per walker.
        window: usize,
    },
    /// Retain only periodic samples for every walker.
    /// With a [`SamplingPlan`], the plan supplies the interval.
    Sampled {
        /// Retain every `keep_every`th sample after the initial point.
        keep_every: usize,
        /// Optionally cap the number of retained samples per walker.
        max_samples: Option<usize>,
    },
    /// Keep the current ensemble for sampling without retaining any draws.
    Disabled,
}

impl ChainStorageMode {
    /// Retain a rolling window of draws for each walker.
    ///
    /// # Errors
    /// Returns a configuration error if the window is zero.
    pub fn rolling(window: usize) -> GaneshResult<Self> {
        if window == 0 {
            return Err(GaneshError::ConfigError("window must be positive".into()));
        }
        Ok(Self::Rolling { window })
    }

    /// Retain every `keep_every`th draw, with an optional limit per walker.
    ///
    /// # Errors
    /// Returns a configuration error if the interval or the supplied limit is zero.
    pub fn sampled(keep_every: usize, max_samples: Option<usize>) -> GaneshResult<Self> {
        if keep_every == 0 {
            return Err(GaneshError::ConfigError(
                "keep_every must be positive".into(),
            ));
        }
        if max_samples == Some(0) {
            return Err(GaneshError::ConfigError(
                "max_samples must be positive".into(),
            ));
        }
        Ok(Self::Sampled {
            keep_every,
            max_samples,
        })
    }

    pub(crate) const fn history_limit(self) -> Option<usize> {
        match self {
            Self::Full => None,
            Self::Rolling { window } => Some(window),
            Self::Sampled { max_samples, .. } => max_samples,
            Self::Disabled => Some(0),
        }
    }

    const fn retains(self, step: usize) -> bool {
        match self {
            Self::Full | Self::Rolling { .. } => true,
            Self::Sampled { keep_every, .. } => {
                step == 0 || (keep_every != 0 && step.is_multiple_of(keep_every))
            }
            Self::Disabled => false,
        }
    }
}

mod stream;
pub use stream::{SampleStream, SampleSweep};

mod plan;
pub use plan::{ProposalCounts, SamplingPlan, SamplingProgress};

/// Affine-invariant ensemble sampling.
pub mod aies;
pub use aies::{AIESConfig, AIESInit, AIESMove, EnsembleStatus, AIES};

/// Ensemble slice sampling.
pub mod ess;
pub use ess::{ESSConfig, ESSInit, ESSMove, ESS};

/// Fixed-time Hamiltonian Monte Carlo.
pub mod hmc;
pub use hmc::{HMCConfig, HMC};

#[cfg(feature = "parallel")]
mod parallel;
#[cfg(feature = "parallel")]
pub use parallel::ParallelEnsemble;

pub use crate::core::mcmc_diagnostics::integrated_autocorrelation_times;

pub(crate) fn validate_move_weight<T: RandomScalar>(weight: T) -> GaneshResult<()> {
    if !weight.is_finite() || weight < T::zero() {
        return Err(GaneshError::ConfigError(
            "move weight must be finite and non-negative".into(),
        ));
    }
    Ok(())
}

struct MoveMixture<M, T> {
    entries: Vec<(M, T)>,
    total: T,
}

impl<M: Copy, T: RandomScalar> MoveMixture<M, T> {
    fn new(
        moves: impl IntoIterator<Item = (M, T)>,
        family: &str,
        validate: impl Fn(M) -> GaneshResult<()>,
    ) -> GaneshResult<Self> {
        let mut entries = Vec::new();
        let mut total = T::zero();
        for (proposal, weight) in moves {
            validate_move_weight(weight)?;
            validate(proposal)?;
            if weight > T::zero() {
                total = total + weight;
                entries.push((proposal, weight));
            }
        }
        if entries.is_empty() || !total.is_finite() {
            return Err(GaneshError::ConfigError(format!(
                "{family} move weights must have a finite positive sum"
            )));
        }
        Ok(Self { entries, total })
    }

    fn draw(&self, rng: &mut Rng) -> M {
        let mut draw = T::random_unit(rng) * self.total;
        for &(proposal, weight) in &self.entries {
            if draw < weight {
                return proposal;
            }
            draw = draw - weight;
        }
        // Rounding can leave a draw at the end of the final interval.
        self.entries[self.entries.len() - 1].0
    }
}

// Move order is independent of walker positions. Smaller groups leave more
// complementary walkers for moves that need them, down to serial updates.
fn ensemble_groups(
    walker_count: usize,
    minimum_complement: usize,
    rng: &mut Rng,
) -> impl Iterator<Item = (Vec<usize>, Vec<usize>)> {
    let group_size = walker_count
        .div_ceil(2)
        .min(walker_count.saturating_sub(minimum_complement))
        .max(1);
    let mut order: Vec<_> = (0..walker_count).collect();
    if group_size > 1 {
        rng.shuffle(&mut order);
    }
    (0..walker_count).step_by(group_size).map(move |start| {
        let end = (start + group_size).min(walker_count);
        let complement = order[..start]
            .iter()
            .chain(&order[end..])
            .copied()
            .collect();
        (order[start..end].to_vec(), complement)
    })
}

struct WalkerUpdate<T: RandomScalar, B: LinearAlgebra<T>> {
    index: usize,
    position: Vector<T, B>,
    density: T,
}

struct ActiveGroup<'a, T: RandomScalar, B: LinearAlgebra<T>> {
    active: Vec<usize>,
    complement: Vec<usize>,
    walkers: &'a mut [Vector<T, B>],
    densities: &'a mut [T],
}

impl<T: RandomScalar, B: LinearAlgebra<T>> ActiveGroup<'_, T, B> {
    fn replace(&mut self, update: WalkerUpdate<T, B>) -> WalkerUpdate<T, B> {
        let index = update.index;
        let position = std::mem::replace(&mut self.walkers[index], update.position);
        let density = std::mem::replace(&mut self.densities[index], update.density);
        WalkerUpdate {
            index,
            position,
            density,
        }
    }
}

enum ProposalFailure<E> {
    Callback(E),
    Budget(usize),
    InvalidDensity,
    SliceShrinkLimit,
}

impl<E> ProposalFailure<E> {
    fn stop(self, status: &mut crate::traits::StatusMessage) -> Result<(), E> {
        match self {
            Self::Callback(error) => return Err(error),
            Self::Budget(limit) => status.stop_at_evaluation_limit(limit),
            Self::InvalidDensity => {
                status
                    .fail_with_message("proposed log density must be finite or negative infinity");
                status.set_stop_reason(StopReason::NumericalFailure);
            }
            Self::SliceShrinkLimit => {
                status.fail_with_message("ESS slice shrink limit reached");
                status.set_stop_reason(StopReason::SliceShrinkLimit);
            }
        }
        Ok(())
    }
}

fn evaluate_proposal<T, B, U, E>(
    problem: &impl LogDensity<T, B, U, E>,
    point: &Vector<T, B>,
    args: &U,
    evals: &mut EvalCounts,
) -> Result<T, ProposalFailure<E>>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    match problem.log_density(point, args) {
        Ok(density) => {
            evals.record_f();
            if density.is_finite() || density == -T::infinity() {
                Ok(density)
            } else {
                Err(ProposalFailure::InvalidDensity)
            }
        }
        Err(error) => Err(problem
            .exhausted_log_density_limit(&error)
            .map_or_else(|| ProposalFailure::Callback(error), ProposalFailure::Budget)),
    }
}

fn centered_walkers<T: RandomScalar, B: LinearAlgebra<T>>(
    walkers: &[Vector<T, B>],
    complement: &[usize],
) -> Vec<Vector<T, B>> {
    let mean = complement
        .iter()
        .fold(Vector::zeros(walkers[0].len()), |sum, &index| {
            sum.add(&walkers[index])
        })
        .scale(T::one() / T::literal(complement.len() as f64));
    complement
        .iter()
        .map(|&index| walkers[index].sub(&mean))
        .collect()
}

fn positive_uniform<T: RandomScalar>(rng: &mut Rng) -> T {
    let mut value = T::random_unit(rng);
    while value <= T::zero() {
        value = T::random_unit(rng);
    }
    value
}

/// Periodically checks ensemble integrated autocorrelation times and optionally terminates.
#[derive(Clone)]
pub struct AutocorrelationTerminator {
    n_check: usize,
    n_taus_threshold: usize,
    dtau_threshold: f64,
    discard: f64,
    terminate: bool,
    c: Option<f64>,
    verbose: bool,
    previous_taus: Option<DVector<f64>>,
    last_checked_draw: Option<usize>,
    /// Mean integrated autocorrelation times in ensemble sweeps for the current run.
    pub taus: Vec<f64>,
}

impl AutocorrelationTerminator {
    /// Set the number of completed sweeps between checks. Zero disables checks.
    pub const fn with_n_check(mut self, n_check: usize) -> Self {
        self.n_check = n_check;
        self
    }
    /// Set the number of autocorrelation times required in each retained trace after discard.
    pub const fn with_n_taus_threshold(mut self, value: usize) -> Self {
        self.n_taus_threshold = value;
        self
    }
    /// Set the maximum relative change allowed for each parameter's estimate.
    pub const fn with_dtau_threshold(mut self, value: f64) -> Self {
        self.dtau_threshold = value;
        self
    }
    /// Set the fraction of the retained draws discarded from the start of each trace.
    pub const fn with_discard(mut self, value: f64) -> Self {
        self.discard = value;
        self
    }
    /// Select whether convergence terminates the run.
    pub const fn with_terminate(mut self, value: bool) -> Self {
        self.terminate = value;
        self
    }
    /// Set Sokal's autocorrelation window parameter.
    pub const fn with_sokal_window(mut self, value: f64) -> Self {
        self.c = Some(value);
        self
    }
    /// Select verbose diagnostic output.
    pub const fn with_verbose(mut self, value: bool) -> Self {
        self.verbose = value;
        self
    }
    /// Wrap the terminator for shared inspection after a run.
    pub fn build(self) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(self))
    }
}

impl Default for AutocorrelationTerminator {
    fn default() -> Self {
        Self {
            n_check: 50,
            n_taus_threshold: 50,
            dtau_threshold: 0.01,
            discard: 0.5,
            terminate: true,
            c: None,
            verbose: false,
            previous_taus: None,
            last_checked_draw: None,
            taus: Vec::new(),
        }
    }
}

impl<T, B, A, P, U, E, C> Terminator<A, P, EnsembleStatus<T, B>, U, E, C>
    for AutocorrelationTerminator
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    A: Algorithm<P, EnsembleStatus<T, B>, U, E, Config = C>,
{
    fn check_for_termination(
        &mut self,
        current_step: usize,
        _algorithm: &mut A,
        _problem: &P,
        status: &mut EnsembleStatus<T, B>,
        _args: &U,
        _config: &C,
    ) -> ControlFlow<()> {
        if current_step == 0 {
            self.taus.clear();
            self.previous_taus = None;
            self.last_checked_draw = None;
        }
        let sweeps = status.chain_steps;
        if self.n_check == 0
            || sweeps == 0
            || !sweeps.is_multiple_of(self.n_check)
            || !(0.0..1.0).contains(&self.discard)
            || !self.dtau_threshold.is_finite()
            || self.dtau_threshold <= 0.0
        {
            return ControlFlow::Continue(());
        }
        let storage_stride = match status.chain_storage {
            ChainStorageMode::Disabled | ChainStorageMode::Sampled { keep_every: 0, .. } => {
                return ControlFlow::Continue(());
            }
            ChainStorageMode::Sampled { keep_every, .. } => keep_every,
            ChainStorageMode::Full | ChainStorageMode::Rolling { .. } => 1,
        };
        let stride = status
            .sampling_plan
            .map_or(storage_stride, |plan| plan.stride().get());
        let draw = status
            .retained_steps
            .back()
            .copied()
            .unwrap_or(sweeps / stride);
        if self.last_checked_draw == Some(draw) {
            return ControlFlow::Continue(());
        }
        self.last_checked_draw = Some(draw);
        let retained = status.chain.first().map_or(0, |chain| chain.len());
        let discard = (retained as f64 * self.discard) as usize;
        let usable = retained.saturating_sub(discard);
        if usable < 4 {
            self.previous_taus = None;
            return ControlFlow::Continue(());
        }
        let samples = status
            .chain
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .skip(discard)
                    .map(|sample| {
                        let values = (0..sample.len())
                            .map(|index| sample.get(index).to_f64())
                            .collect::<Option<Vec<_>>>()?;
                        Some(DVector::from_vec(values))
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>();
        let Some(samples) = samples else {
            self.previous_taus = None;
            return ControlFlow::Continue(());
        };
        let taus = integrated_autocorrelation_times(samples, self.c);
        if taus.is_empty() || taus.iter().any(|&tau| !tau.is_finite() || tau <= 0.0) {
            self.previous_taus = None;
            return ControlFlow::Continue(());
        }
        let longest = taus.iter().copied().fold(0.0, f64::max);
        let minimum_draws = longest * self.n_taus_threshold as f64;
        let enough_steps = (usable as f64) >= minimum_draws;
        let dtau = self
            .previous_taus
            .as_ref()
            .filter(|previous| previous.len() == taus.len())
            .map_or(f64::INFINITY, |previous| {
                previous
                    .iter()
                    .zip(taus.iter())
                    .map(|(previous, tau)| (previous - tau).abs() / tau)
                    .fold(0.0, f64::max)
            });
        let converged = enough_steps && dtau < self.dtau_threshold;
        let mean = taus.iter().sum::<f64>() / taus.len() as f64;
        if self.verbose {
            println!("Integrated Autocorrelation Analysis");
            println!("τ in retained draws = \n{taus}");
            println!(
                "Usable draws = {usable}, required draws = {}",
                minimum_draws.ceil()
            );
            println!("Sweeps completed = {sweeps}");
            println!("Δτ/τ = {dtau} (converges if < {})", self.dtau_threshold);
            println!("Converged = {converged}\n");
        }
        self.taus.push(mean * stride as f64);
        self.previous_taus = Some(taus);
        if converged && self.terminate {
            status
                .message
                .succeed_with_message("AUTOCORRELATION CONVERGED");
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

#[cfg(test)]
mod transition_tests {
    use super::*;
    use crate::core::{utils::sample_standard_normal, Callbacks, MaxSteps};
    use crate::traits::{LogDensity, PeriodicTransform};
    use crate::Bounds;
    use std::{cell::Cell, convert::Infallible};

    #[test]
    fn sampler_configs_reject_invalid_move_mixtures() {
        for weights in [
            [0.0, 0.0],
            [1.0, -1.0],
            [1.0, f64::NAN],
            [1.0, f64::INFINITY],
            [f64::MAX, f64::MAX],
        ] {
            assert!(AIESConfig::<f64>::default()
                .with_moves(weights.map(AIESMove::walk))
                .is_err());
            assert!(ESSConfig::<f64>::default()
                .with_moves(weights.map(ESSMove::differential))
                .is_err());
        }
        assert!(AIESConfig::<f64>::default()
            .with_moves([(AIESMove::Stretch { scale: f64::NAN }, 1.0)])
            .is_err());
        assert!(ESSConfig::<f64>::default()
            .with_moves([(
                ESSMove::Global {
                    scale: 1.0,
                    rescale_covariance: f64::INFINITY,
                    components: 5,
                },
                1.0,
            )])
            .is_err());
    }

    #[test]
    fn rounded_move_draws_never_select_a_zero_weight_move() {
        let mixture =
            MoveMixture::new([('a', f32::from_bits(1)), ('b', 0.0)], "test", |_| Ok(())).unwrap();
        let mut rng = Rng::with_seed(6);
        for _ in 0..32 {
            assert_eq!(mixture.draw(&mut rng), 'a');
        }
    }
    struct StandardNormal;

    impl LogDensity for StandardNormal {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            Ok(-0.5 * x.dot(x))
        }
    }

    struct GuardedNormal {
        calls: Cell<usize>,
        limit: usize,
    }

    impl GuardedNormal {
        const fn new(limit: usize) -> Self {
            Self {
                calls: Cell::new(0),
                limit,
            }
        }
    }

    impl LogDensity<f64, crate::NalgebraProvider, (), &'static str> for GuardedNormal {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, &'static str> {
            let calls = self.calls.get() + 1;
            self.calls.set(calls);
            if calls > self.limit {
                return Err("the sampler exceeded the evaluation guard");
            }
            Ok(-0.5 * x.dot(x))
        }
    }

    #[test]
    fn aies_default_run_stops_at_the_default_step_limit() {
        let init = AIESInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap();
        let steps = MaxSteps::default().0;
        let problem = GuardedNormal::new(3 * (steps + 1));
        let summary = AIES::<f64>::default()
            .process_default(&problem, &(), init)
            .unwrap();
        assert!(summary.message.success());
        assert_eq!(summary.dimension, (3, steps + 1, 1));
        assert_eq!(summary.evals.f(), 3 * (steps + 1));
    }

    #[test]
    fn ess_default_callbacks_limit_steps_with_rolling_storage() {
        let init = ESSInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap();
        let steps = MaxSteps::default().0;
        let shrink_limit = 24;
        let problem = GuardedNormal::new(3 + 3 * steps * (2 * shrink_limit + 2));
        let config = ESSConfig::default()
            .with_max_shrink_steps(shrink_limit)
            .unwrap()
            .with_chain_storage(ChainStorageMode::Rolling { window: 2 });
        let summary = ESS::<f64>::default()
            .process_with_default_callbacks(&problem, &(), init, config)
            .unwrap();
        assert!(summary.message.success());
        assert_eq!(
            summary.message.text_or_empty(),
            format!("Maximum number of steps reached ({steps})")
        );
        assert_eq!(summary.dimension, (3, 2, 1));
        assert_eq!(summary.message.completed_steps(), Some(steps));
        assert!(summary.evals.f() >= 3 * (steps + 1));
    }

    #[test]
    fn zero_autocorrelation_check_interval_disables_checks() {
        let init = AIESInit::new(vec![[-1.0].into(), [1.0].into()]).unwrap();
        let diagnostics = AutocorrelationTerminator::default().with_n_check(0).build();
        let summary = AIES::<f64>::new(Some(42))
            .process(
                &StandardNormal,
                &(),
                init,
                AIESConfig::default(),
                Callbacks::empty()
                    .with_terminator(diagnostics.clone())
                    .with_terminator(MaxSteps(10)),
            )
            .unwrap();
        assert_eq!(summary.dimension, (2, 11, 1));
        assert!(diagnostics.lock().taus.is_empty());
    }

    fn check_autocorrelation(
        terminator: &mut AutocorrelationTerminator,
        status: &mut EnsembleStatus,
    ) -> ControlFlow<()> {
        terminator.check_for_termination(
            status.chain_steps - 1,
            &mut AIES::<f64>::default(),
            &StandardNormal,
            status,
            &(),
            &AIESConfig::default(),
        )
    }

    fn autocorrelation_fixture(retained: usize) -> Vec<Vector> {
        let mut rng = Rng::with_seed(15);
        (0..retained)
            .map(|_| [sample_standard_normal::<f64>(&mut rng)].into())
            .collect()
    }

    #[test]
    fn autocorrelation_checks_each_thinned_history_once() {
        let mut status = EnsembleStatus {
            chain: vec![autocorrelation_fixture(256).into()],
            chain_steps: 2550,
            chain_storage: ChainStorageMode::Sampled {
                keep_every: 10,
                max_samples: None,
            },
            ..Default::default()
        };
        let mut term = AutocorrelationTerminator::default()
            .with_n_check(1)
            .with_n_taus_threshold(1)
            .with_dtau_threshold(1.0);
        assert!(check_autocorrelation(&mut term, &mut status).is_continue());
        assert_eq!(term.taus.len(), 1);
        assert_eq!(term.taus[0], term.previous_taus.as_ref().unwrap()[0] * 10.0);
        status.chain_steps += 1;
        assert!(check_autocorrelation(&mut term, &mut status).is_continue());
        assert_eq!(term.taus.len(), 1);
        status.chain_steps += 9;
        status.chain[0].push_back([0.0].into());
        assert!(check_autocorrelation(&mut term, &mut status).is_break());
        assert!(status.message.success());
    }

    #[test]
    fn elapsed_sweeps_cannot_make_up_for_a_short_rolling_history() {
        let mut status = EnsembleStatus {
            chain: vec![autocorrelation_fixture(256).into()],
            chain_steps: 10_000,
            chain_storage: ChainStorageMode::Rolling { window: 256 },
            ..Default::default()
        };
        let mut term = AutocorrelationTerminator::default()
            .with_n_check(1)
            .with_n_taus_threshold(1000);
        assert!(check_autocorrelation(&mut term, &mut status).is_continue());
        status.chain_steps += 1;
        assert!(check_autocorrelation(&mut term, &mut status).is_continue());
        assert_eq!(term.taus.len(), 2);
        assert!(128.0 < 1000.0 * term.taus[1] && 1000.0 * term.taus[1] < 10_000.0);
    }

    #[test]
    fn a_slow_parameters_autocorrelation_cannot_be_hidden_by_the_mean() {
        let trace = autocorrelation_fixture(256)
            .into_iter()
            .enumerate()
            .map(|(index, value)| [value.get(0), (index % 128) as f64].into())
            .collect();
        let mut status = EnsembleStatus {
            chain: vec![trace],
            chain_steps: 1024,
            chain_storage: ChainStorageMode::Rolling { window: 256 },
            ..Default::default()
        };
        let mut term = AutocorrelationTerminator::default()
            .with_n_check(1)
            .with_discard(0.0)
            .with_sokal_window(2.0);
        assert!(check_autocorrelation(&mut term, &mut status).is_continue());
        let taus = term.previous_taus.as_ref().unwrap();
        let mean = term.taus[0];
        let longest = taus.max();
        let threshold = (256.0 / mean) as usize;
        assert!(mean * threshold as f64 <= 256.0);
        assert!(longest * threshold as f64 > 256.0);
        term = term.with_n_taus_threshold(threshold);
        status.chain_steps += 1;
        assert!(check_autocorrelation(&mut term, &mut status).is_continue());
        assert_eq!(term.taus.len(), 2);
    }

    struct UniformInterval;

    impl LogDensity for UniformInterval {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            assert!(
                (-1.0..=1.0).contains(&x.get(0)),
                "callback must receive external coordinates"
            );
            Ok(0.0)
        }
    }

    #[test]
    fn transformed_samplers_preserve_a_uniform_density_in_external_coordinates() {
        let mut rng = Rng::with_seed(72);
        let bounds = Bounds::new([(-1.0, 1.0)]).unwrap();
        let trials = 4096;
        let mut moments = [(0.0, 0.0); 2];
        for _ in 0..trials {
            let walkers: Vec<Vector> = (0..5)
                .map(|_| [2.0_f64.mul_add(rng.f64(), -1.0)].into())
                .collect();
            let seed = rng.u64(..);
            let aies = AIES::<f64>::new(Some(seed))
                .process(
                    &UniformInterval,
                    &(),
                    AIESInit::new(walkers.clone()).unwrap(),
                    AIESConfig::default().with_transform(bounds.clone()),
                    Callbacks::empty().with_terminator(MaxSteps(1)),
                )
                .unwrap();
            let ess = ESS::<f64>::new(Some(seed))
                .process(
                    &UniformInterval,
                    &(),
                    ESSInit::new(walkers).unwrap(),
                    ESSConfig::default().with_transform(bounds.clone()),
                    Callbacks::empty().with_terminator(MaxSteps(1)),
                )
                .unwrap();
            for ((sum, squares), summary) in moments.iter_mut().zip([aies, ess]) {
                assert!(summary.message.success(), "{}", summary.message);
                for chain in summary.chain {
                    let x = chain[1].get(0);
                    *sum += x;
                    *squares = x.mul_add(x, *squares);
                }
            }
        }
        let count = f64::from(5 * trials);
        for (name, (sum, squares)) in ["AIES", "ESS"].into_iter().zip(moments) {
            let mean = sum / count;
            let second_moment = squares / count;
            assert!(mean.abs() < 0.02, "{name}: mean {mean}");
            assert!(
                (second_moment - 1.0 / 3.0).abs() < 0.02,
                "{name}: second moment {second_moment}"
            );
        }
    }

    #[test]
    fn samplers_report_an_unsupported_transform_before_evaluating_the_density() {
        let walkers = vec![[-0.25].into(), [0.0].into(), [0.25].into()];
        let periodic = PeriodicTransform::new([Some((-1.0, 1.0))]).unwrap();
        let aies = AIES::<f64>::new(Some(42))
            .process(
                &StandardNormal,
                &(),
                AIESInit::new(walkers.clone()).unwrap(),
                AIESConfig::default().with_transform(periodic.clone()),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        let ess = ESS::<f64>::new(Some(42))
            .process(
                &StandardNormal,
                &(),
                ESSInit::new(walkers).unwrap(),
                ESSConfig::default().with_transform(periodic),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        for summary in [aies, ess] {
            assert!(summary
                .message
                .text_or_empty()
                .contains("transform does not support sampling densities"));
            assert!(matches!(
                summary.message.status_type,
                crate::traits::StatusType::Failed
            ));
            assert_eq!(summary.evals.f(), 0);
        }
    }

    struct CorrelatedNormal;

    impl LogDensity for CorrelatedNormal {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            let u = x.get(0);
            let v = (-0.8_f64).mul_add(u, x.get(1)) / 0.6;
            Ok(-0.5 * v.mul_add(v, u * u))
        }
    }

    fn check_stationary_ensemble(step: impl Fn(u64, Vec<Vector>) -> [[f64; 2]; 5]) {
        let mut rng = Rng::with_seed(294);
        let trials = 8_192;
        let mut sum = [0.0; 2];
        let mut squares = [0.0; 2];
        let mut within_walker = 0.0;
        let mut across_walkers = 0.0;
        for _ in 0..trials {
            let init = (0..5)
                .map(|_| {
                    let u = sample_standard_normal::<f64>(&mut rng);
                    let v = sample_standard_normal::<f64>(&mut rng);
                    [u, 0.8_f64.mul_add(u, 0.6 * v)].into()
                })
                .collect();
            let updated = step(rng.u64(..), init);
            for (i, &[x, y]) in updated.iter().enumerate() {
                sum[0] += x;
                sum[1] += y;
                squares[0] = x.mul_add(x, squares[0]);
                squares[1] = y.mul_add(y, squares[1]);
                within_walker = x.mul_add(y, within_walker);
                across_walkers += updated[..i]
                    .iter()
                    .map(|&[u, v]| y.mul_add(v, x * u))
                    .sum::<f64>();
            }
        }
        let count = (5 * trials) as f64;
        for dimension in 0..2 {
            let mean = sum[dimension] / count;
            let second_moment = squares[dimension] / count;
            assert!(mean.abs() < 0.035, "mean {mean}");
            assert!(
                (second_moment - 1.0).abs() < 0.04,
                "second moment {second_moment}"
            );
        }
        let correlation = within_walker / count;
        let cross_moment = across_walkers / (4.0 * count);
        assert!(
            (correlation - 0.8).abs() < 0.04,
            "within-walker correlation {correlation}"
        );
        assert!(
            cross_moment.abs() < 0.035,
            "cross-walker moment {cross_moment}"
        );
    }

    fn parallel(displacement: &Vector, direction: &Vector) -> bool {
        let scale = displacement.dot(direction) / direction.dot(direction);
        displacement.add_scaled(direction, -scale).norm() < 1e-12
    }

    #[test]
    fn aies_stretch_uses_the_complement_of_each_active_group() {
        let init: Vec<Vector> = vec![
            [0.0, 0.0, 0.0].into(),
            [1.0, 0.0, 0.0].into(),
            [0.0, 1.0, 0.0].into(),
            [0.0, 0.0, 1.0].into(),
        ];
        let seed = 42;
        let mut order = [0, 1, 2, 3];
        Rng::with_seed(seed).shuffle(&mut order);
        let (first, second) = order.split_at(2);
        let result = AIES::<f64>::new(Some(seed))
            .process(
                &StandardNormal,
                &(),
                AIESInit::new(init.clone()).unwrap(),
                AIESConfig::default(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        for (active, passive, passive_step) in [(first, second, 0), (second, first, 1)] {
            assert!(active.iter().any(|&i| result.chain[i][1] != init[i]));
            for &i in active {
                let displacement = result.chain[i][1].sub(&init[i]);
                assert!(
                    passive.iter().any(|&j| {
                        parallel(&displacement, &result.chain[j][passive_step].sub(&init[i]))
                    }),
                    "walker {i} used a partner outside its current complement"
                );
            }
        }
    }

    #[test]
    fn ess_differential_uses_updated_complement_with_four_walkers() {
        let init: Vec<Vector> = vec![
            [0.0, 0.0].into(),
            [1.0, 0.0].into(),
            [0.0, 1.0].into(),
            [1.5, 2.0].into(),
        ];
        let seed = 42;
        let mut order = [0, 1, 2, 3];
        Rng::with_seed(seed).shuffle(&mut order);
        let (first, second) = order.split_at(2);
        let result = ESS::<f64>::new(Some(seed))
            .process(
                &StandardNormal,
                &(),
                ESSInit::new(init.clone()).unwrap(),
                ESSConfig::default(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        for (active, complement, complement_step) in [(first, second, 0), (second, first, 1)] {
            let j = complement[0];
            let k = complement[1];
            let direction = result.chain[j][complement_step].sub(&result.chain[k][complement_step]);
            if complement_step == 1 {
                assert!(!parallel(&direction, &init[j].sub(&init[k])));
            }
            for &i in active {
                let displacement = result.chain[i][1].sub(&init[i]);
                assert!(displacement.norm() > 0.0);
                assert!(
                    parallel(&displacement, &direction),
                    "walker {i} used a stale complement"
                );
            }
        }
    }

    #[test]
    fn aies_sweep_preserves_the_joint_normal_target() {
        for moves in [AIESMove::stretch(1.0), AIESMove::walk(1.0)] {
            check_stationary_ensemble(|seed, walkers| {
                let summary = AIES::<f64>::new(Some(seed))
                    .process(
                        &CorrelatedNormal,
                        &(),
                        AIESInit::new(walkers).unwrap(),
                        AIESConfig::default().with_moves([moves]).unwrap(),
                        Callbacks::empty().with_terminator(MaxSteps(1)),
                    )
                    .unwrap();
                assert!(summary.message.success());
                std::array::from_fn(|i| [summary.chain[i][1].get(0), summary.chain[i][1].get(1)])
            });
        }
    }

    #[test]
    fn ess_sweep_preserves_the_joint_normal_target() {
        for moves in [ESSMove::differential(1.0), ESSMove::gaussian(1.0)] {
            check_stationary_ensemble(|seed, walkers| {
                let summary = ESS::<f64>::new(Some(seed))
                    .process(
                        &CorrelatedNormal,
                        &(),
                        ESSInit::new(walkers).unwrap(),
                        ESSConfig::default().with_moves([moves]).unwrap(),
                        Callbacks::empty().with_terminator(MaxSteps(1)),
                    )
                    .unwrap();
                assert!(summary.message.success());
                std::array::from_fn(|i| [summary.chain[i][1].get(0), summary.chain[i][1].get(1)])
            });
        }
    }
}
