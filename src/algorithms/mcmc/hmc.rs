//! Fixed-time Hamiltonian Monte Carlo.

use super::{
    plan::DefaultSamplingLimit, ChainStorageMode, EnsembleStatus, SampleStream, SamplingPlan,
};
use crate::{
    core::{utils::sample_standard_normal, Callbacks, MCMCSummary},
    error::{GaneshError, GaneshResult},
    traits::{Algorithm, DifferentiableLogDensity, StopReason, SupportsParameterNames},
    LinearAlgebra, NalgebraProvider, RandomScalar, Vector,
};
use fastrand::Rng;
use std::ops::ControlFlow;

/// Configuration for one fixed-time HMC chain.
pub struct HMCConfig<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    step_size: T,
    leapfrog_steps: usize,
    sampling_plan: Option<SamplingPlan>,
    chain_storage: ChainStorageMode,
    sample_stream: Option<SampleStream<T, B>>,
    parameter_names: Option<Vec<String>>,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> Default for HMCConfig<T, B> {
    fn default() -> Self {
        Self {
            step_size: T::literal(0.1),
            leapfrog_steps: 10,
            sampling_plan: None,
            chain_storage: ChainStorageMode::Full,
            sample_stream: None,
            parameter_names: None,
        }
    }
}

impl<T: RandomScalar, B: LinearAlgebra<T>> HMCConfig<T, B> {
    /// Use the same step size and number of leapfrog steps for each trajectory.
    /// Their product is the integration time.
    ///
    /// # Errors
    /// Returns a configuration error for a nonpositive or nonfinite step size
    /// or a zero number of leapfrog steps.
    pub fn new(step_size: T, leapfrog_steps: usize) -> GaneshResult<Self> {
        if !step_size.is_finite() || step_size <= T::zero() || leapfrog_steps == 0 {
            return Err(GaneshError::ConfigError(
                "HMC needs a finite positive step size and at least one leapfrog step".into(),
            ));
        }
        Ok(Self {
            step_size,
            leapfrog_steps,
            ..Self::default()
        })
    }

    /// Set the warmup and output schedule for the chain.
    pub const fn with_sampling_plan(mut self, plan: SamplingPlan) -> Self {
        self.sampling_plan = Some(plan);
        self
    }

    /// Set how much chain history is retained.
    pub const fn with_chain_storage(mut self, storage: ChainStorageMode) -> Self {
        self.chain_storage = storage;
        self
    }

    /// Stream selected transitions, including repeated positions after rejection.
    pub fn with_sample_stream(mut self, stream: SampleStream<T, B>) -> Self {
        self.sample_stream = Some(stream);
        self
    }
}

impl<T: RandomScalar, B: LinearAlgebra<T>> SupportsParameterNames for HMCConfig<T, B> {
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

/// Single-chain Hamiltonian Monte Carlo with an identity mass matrix.
///
/// Each transition draws a fresh standard-normal momentum, integrates with
/// leapfrog, and applies a Metropolis correction to the change in Hamiltonian.
/// The step size and integration time stay fixed throughout the run, including
/// warmup. Very long trajectories or a time close to an orbital period can
/// give highly correlated draws.
///
/// The callback returns the log density and its gradient in sampling coordinates.
/// If the model uses a change of variables, you can supply the transformed log
/// density and gradient directly. The single chain is returned in those coordinates.
/// A trajectory that leaves the support or overflows during integration is rejected.
/// A malformed gradient or a NaN or positive-infinite log density stops the run.
///
/// `EvaluationBudget::with_derivatives` reserves one call per fused evaluation.
/// If the budget interrupts a trajectory, the summary retains the previous
/// completed transitions and counts the evaluations made before interruption.
///
/// ```
/// use ganesh::{
///     algorithms::mcmc::{HMCConfig, SamplingPlan, HMC},
///     traits::Algorithm,
///     Vector,
/// };
/// use std::convert::Infallible;
///
/// let normal = |x: &Vector, _: &()| Ok::<_, Infallible>((-0.5 * x.dot(x), x.neg()));
/// let config = HMCConfig::new(0.2, 8)?.with_sampling_plan(SamplingPlan::new(100, 500)?);
/// let result = HMC::new(Some(42)).process_with_default_callbacks(&normal, &(), [1.0], config)?;
/// assert_eq!(result.dimension, (1, 500, 1));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # References
///
/// - [Duane et al. (1987)](https://doi.org/10.1016/0370-2693(87)91197-X) — The original hybrid Monte Carlo algorithm.
/// - [Neal (2011)](https://doi.org/10.1201/b10905-6) — The fixed-trajectory Hamiltonian Monte Carlo formulation.
#[derive(Clone, Debug)]
pub struct HMC<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    rng: Rng,
    gradient: Vector<T, B>,
}

#[derive(Clone, Copy)]
enum Transition {
    Accepted,
    Rejected,
    Interrupted,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> HMC<T, B> {
    /// Construct a solver with an optional reproducible seed.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            rng: seed.map_or_else(Rng::new, Rng::with_seed),
            gradient: Vector::zeros(0),
        }
    }

    /// Seed this solver with one draw from a caller-owned RNG.
    #[cfg(feature = "rand-core")]
    pub fn from_rng(rng: &mut (impl rand_core::Rng + ?Sized)) -> Self {
        Self::new(Some(rng.next_u64()))
    }

    fn transition<P, U, E>(
        &mut self,
        problem: &P,
        args: &U,
        status: &mut EnsembleStatus<T, B>,
        config: &HMCConfig<T, B>,
        rng: &mut Rng,
    ) -> Result<Transition, E>
    where
        P: DifferentiableLogDensity<T, B, U, E>,
    {
        let mut position = status.walkers[0].clone();
        let dimension = position.len();
        let mut momentum = Vector::from_vec(
            (0..dimension)
                .map(|_| sample_standard_normal(rng))
                .collect(),
        );
        let half = T::literal(0.5);
        let initial_kinetic = half * momentum.dot(&momentum);
        let half_step = half * config.step_size;
        momentum.add_scaled_mut(&self.gradient, half_step);

        let initial_density = status.log_density[0];
        let mut trial = (initial_density, Vector::zeros(0));
        for step in 1..=config.leapfrog_steps {
            position.add_scaled_mut(&momentum, config.step_size);
            if !position.all_finite() {
                return Ok(Transition::Rejected);
            }
            trial = match problem.log_density_with_gradient(&position, args) {
                Ok(trial) => trial,
                Err(error) => {
                    let Some(limit) = problem.exhausted_log_density_limit(&error) else {
                        return Err(error);
                    };
                    status.message.stop_at_evaluation_limit(limit);
                    return Ok(Transition::Interrupted);
                }
            };
            status.evals.record_fg();
            if trial.0 == -T::infinity() {
                return Ok(Transition::Rejected);
            }
            if !trial.0.is_finite() || trial.1.len() != dimension || !trial.1.all_finite() {
                status.message.fail_with_message(format!(
                    "invalid HMC log density or gradient at leapfrog step {step}"
                ));
                status.message.set_stop_reason(StopReason::NumericalFailure);
                return Ok(Transition::Interrupted);
            }
            let kick = if step == config.leapfrog_steps {
                half_step
            } else {
                config.step_size
            };
            momentum.add_scaled_mut(&trial.1, kick);
        }

        let (density, gradient) = trial;
        // Reversing the final momentum leaves the kinetic energy unchanged. Only the
        // position survives this transition, since the next trajectory refreshes momentum.
        let kinetic = half * momentum.dot(&momentum);
        let log_acceptance = (density - initial_density) + (initial_kinetic - kinetic);
        if !log_acceptance.is_finite() || super::positive_uniform::<T>(rng).ln() >= log_acceptance {
            return Ok(Transition::Rejected);
        }
        status.walkers[0] = position;
        status.log_density[0] = density;
        self.gradient = gradient;
        Ok(Transition::Accepted)
    }
}

impl<T: RandomScalar, B: LinearAlgebra<T>> Default for HMC<T, B> {
    fn default() -> Self {
        Self::new(Some(0))
    }
}

impl<T, B, P, U, E> Algorithm<P, EnsembleStatus<T, B>, U, E> for HMC<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    P: DifferentiableLogDensity<T, B, U, E>,
{
    type Summary = MCMCSummary<T, B>;
    type Config = HMCConfig<T, B>;
    type Init = Vector<T, B>;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<(), E> {
        status.reset_sampling(config.chain_storage, config.sampling_plan);
        if init.is_empty() || !init.all_finite() {
            status
                .message
                .fail_with_message("HMC needs a nonempty finite initial position");
            status
                .message
                .set_stop_reason(StopReason::InvalidInitialization);
            return Ok(());
        }
        let (density, gradient) = problem.log_density_with_gradient(init, args)?;
        status.evals.record_fg();
        if !density.is_finite() || gradient.len() != init.len() || !gradient.all_finite() {
            status.message.fail_with_message(
                "HMC needs a finite initial log density and matching finite gradient",
            );
            status
                .message
                .set_stop_reason(StopReason::InvalidInitialization);
            return Ok(());
        }
        status.set_initial_walkers([(init.clone(), init.clone())], vec![density]);
        self.gradient = gradient;
        Ok(())
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        let mut rng = self.rng.clone();
        let accepted = match self.transition(problem, args, status, config, &mut rng)? {
            Transition::Accepted => true,
            Transition::Rejected => false,
            Transition::Interrupted => return Ok(()),
        };
        self.rng = rng;
        status.proposals[0].record(1, usize::from(accepted));
        status.message.step_with_message(if accepted {
            "HMC trajectory accepted"
        } else {
            "HMC trajectory rejected"
        });
        status.finish_sweep(None, config.sample_stream.as_ref());
        Ok(())
    }

    fn check_termination(
        &self,
        status: &mut EnsembleStatus<T, B>,
        _config: &Self::Config,
    ) -> ControlFlow<()> {
        status.check_sampling_termination()
    }

    fn summarize(
        &self,
        _current_step: usize,
        _problem: &P,
        status: &EnsembleStatus<T, B>,
        _args: &U,
        _init: &Self::Init,
        config: &Self::Config,
    ) -> Result<Self::Summary, E> {
        Ok(status.summary(config.parameter_names.clone()))
    }

    fn default_callbacks() -> Callbacks<Self, P, EnsembleStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty().with_terminator(DefaultSamplingLimit::default())
    }
}
