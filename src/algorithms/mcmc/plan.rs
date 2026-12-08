use crate::{
    core::MaxSteps,
    error::{GaneshError, GaneshResult},
    traits::{Algorithm, Terminator},
    LinearAlgebra, RandomScalar,
};
use serde::Serialize;
use std::{num::NonZeroUsize, ops::ControlFlow};

use super::EnsembleStatus;

/// Warmup, post-warmup sweeps, and output stride for a sampler.
///
/// Warmup advances the ensemble. The first output draw is sweep `warmup + 1`,
/// then every `stride` sweeps. The requested draw count is the number of
/// post-warmup sweeps before thinning. A zero draw count allows a warmup-only
/// run. An explicit callback or a sampler failure can stop the run early.
///
/// Both the chain and the sample stream use the plan's warmup and stride.
/// The chain storage mode still controls the amount of retained history.
///
/// ```
/// use ganesh::{
///     algorithms::mcmc::{ESSConfig, ESSInit, SamplingPlan, ESS},
///     traits::{Algorithm, LogDensity},
///     Vector,
/// };
/// use std::convert::Infallible;
///
/// struct Normal;
/// impl LogDensity for Normal {
///     fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
///         Ok(-0.5 * x.dot(x))
///     }
/// }
///
/// let plan = SamplingPlan::new(20, 50)?.with_stride(2)?;
/// let config = ESSConfig::default().with_sampling_plan(plan).with_adaptive_steps(10);
/// let init = ESSInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()])?;
/// let result = ESS::new(Some(42)).process_with_default_callbacks(&Normal, &(), init, config)?;
/// assert_eq!(result.sampling.warmup_sweeps, 20);
/// assert_eq!(result.sampling.draw_sweeps, 50);
/// assert_eq!(result.sampling.retained_steps.len(), 25);
/// assert_eq!(result.sampling.retained_steps[0], 21);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct SamplingPlan {
    warmup: usize,
    draws: usize,
    stride: NonZeroUsize,
}

impl SamplingPlan {
    /// Configure a run that retains every post-warmup sweep.
    ///
    /// # Errors
    /// Returns a configuration error if the total number of sweeps overflows.
    pub fn new(warmup: usize, draws: usize) -> GaneshResult<Self> {
        warmup.checked_add(draws).ok_or_else(|| {
            GaneshError::ConfigError("sampling plan sweep count overflows usize".into())
        })?;
        Ok(Self {
            warmup,
            draws,
            stride: NonZeroUsize::MIN,
        })
    }

    /// Select every `stride`th post-warmup sweep for retention and streaming.
    ///
    /// # Errors
    /// Returns a configuration error if the stride is zero.
    pub fn with_stride(mut self, stride: usize) -> GaneshResult<Self> {
        self.stride = NonZeroUsize::new(stride).ok_or_else(|| {
            GaneshError::ConfigError("sampling plan stride must be positive".into())
        })?;
        Ok(self)
    }

    /// Number of initial warmup sweeps.
    pub const fn warmup(self) -> usize {
        self.warmup
    }

    /// Number of draw sweeps before applying stride.
    pub const fn draws(self) -> usize {
        self.draws
    }

    /// Interval in sweeps between output draws.
    pub const fn stride(self) -> NonZeroUsize {
        self.stride
    }

    /// Total number of requested sweeps.
    pub const fn total_sweeps(self) -> usize {
        self.warmup + self.draws
    }

    pub(super) const fn includes(self, step: usize) -> bool {
        selects_sweep(step, self.warmup, self.stride)
    }
}

pub(super) const fn selects_sweep(step: usize, warmup: usize, stride: NonZeroUsize) -> bool {
    step > warmup && (step - warmup - 1).is_multiple_of(stride.get())
}

/// Proposal counts for one walker across completed sweeps.
///
/// AIES attempts one proposal per sweep and HMC one per trajectory. ESS counts
/// shrink-stage candidates and accepts one per completed sweep. A zero direction
/// counts as one accepted repeat without a density evaluation. Bracket
/// expansion contributes to density evaluations. Attempts from rolled-back
/// sweeps are reported through evaluation counts, while proposal totals
/// describe the completed transition history.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ProposalCounts {
    /// Number of proposed transitions or shrink candidates.
    pub proposed: usize,
    /// Number of accepted proposals, including those that repeat a position.
    pub accepted: usize,
}

impl ProposalCounts {
    /// Fraction of proposals accepted, when at least one proposal was made.
    pub fn acceptance_rate(self) -> Option<f64> {
        (self.proposed > 0).then(|| self.accepted as f64 / self.proposed as f64)
    }

    pub(super) const fn record(&mut self, proposed: usize, accepted: usize) {
        self.proposed = self.proposed.saturating_add(proposed);
        self.accepted = self.accepted.saturating_add(accepted);
    }
}

/// Completed sweep counts and the origin of each retained draw.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SamplingProgress {
    /// The requested plan, when the sampler was configured with one.
    pub plan: Option<SamplingPlan>,
    /// Number of completed warmup sweeps.
    pub warmup_sweeps: usize,
    /// Number of completed draw sweeps, including sweeps skipped by stride.
    /// For a run without a plan, this includes all completed sweeps.
    pub draw_sweeps: usize,
    /// Original sweep number for each retained sample of every walker.
    /// Zero denotes the initial point when using legacy retention.
    pub retained_steps: Vec<usize>,
    /// Proposal counts in walker order, including warmup.
    pub proposals: Vec<ProposalCounts>,
}

/// Preserve the default limit for runs that leave their length to the callbacks.
#[derive(Clone, Default)]
pub(super) struct DefaultSamplingLimit(MaxSteps);

impl<T, B, A, P, U, E, C> Terminator<A, P, EnsembleStatus<T, B>, U, E, C> for DefaultSamplingLimit
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    A: Algorithm<P, EnsembleStatus<T, B>, U, E, Config = C>,
{
    fn check_for_termination(
        &mut self,
        current_step: usize,
        algorithm: &mut A,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        config: &C,
    ) -> ControlFlow<()> {
        if status.sampling_plan.is_some() {
            return ControlFlow::Continue(());
        }
        self.0
            .check_for_termination(current_step, algorithm, problem, status, args, config)
    }
}
