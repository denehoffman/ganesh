//! Scalar- and linear-algebra-generic affine-invariant ensemble sampling.

use super::{
    centered_walkers, ensemble_groups, evaluate_proposal, plan::DefaultSamplingLimit,
    validate_move_weight, ActiveGroup, ChainStorageMode, MoveMixture, ProposalCounts,
    ProposalFailure, SampleStream, SamplingPlan, SamplingProgress, WalkerUpdate,
};
use crate::core::{
    utils::sample_standard_normal, Callbacks, EvalCounts, LinearAlgebra, MCMCSummary,
    NalgebraProvider, RandomScalar, Vector,
};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::transform::check_dimension;
use crate::traits::{
    Algorithm, LogDensity, ProgressStatus, Status, StatusMessage, StatusType, StopReason,
    SupportsParameterNames, Transform, TransformedProblem,
};
use fastrand::Rng;
use std::{collections::VecDeque, marker::PhantomData, ops::ControlFlow};

/// Generic ensemble sampler status and retained chain.
#[derive(Clone, Debug)]
pub struct EnsembleStatus<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Current status message.
    pub message: StatusMessage,
    /// Current internal walker positions.
    pub walkers: Vec<Vector<T, B>>,
    /// Current walker log densities.
    pub log_density: Vec<T>,
    /// Retained external positions grouped by walker, from oldest to newest.
    pub chain: Vec<VecDeque<Vector<T, B>>>,
    /// Log-density evaluation counts.
    pub evals: EvalCounts,
    /// Chain retention policy for the current run.
    pub chain_storage: ChainStorageMode,
    /// Number of completed ensemble steps, excluding initialization.
    pub chain_steps: usize,
    /// Optional run length and output schedule.
    pub sampling_plan: Option<SamplingPlan>,
    /// Original sweep numbers, in the order of the retained chain.
    pub retained_steps: VecDeque<usize>,
    /// Counts of proposed and accepted transitions in walker order.
    pub proposals: Vec<ProposalCounts>,
}

impl<T, B> Default for EnsembleStatus<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            message: StatusMessage::default(),
            walkers: Vec::new(),
            log_density: Vec::new(),
            chain: Vec::new(),
            evals: EvalCounts::default(),
            chain_storage: ChainStorageMode::default(),
            chain_steps: 0,
            sampling_plan: None,
            retained_steps: VecDeque::new(),
            proposals: Vec::new(),
        }
    }
}

struct InitialWalker<T: RandomScalar, B: LinearAlgebra<T>> {
    internal: Vector<T, B>,
    external: Vector<T, B>,
    log_jacobian: Option<T>,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> InitialWalker<T, B> {
    fn prepare(
        point: &Vector<T, B>,
        transform: Option<&dyn Transform<T, B>>,
    ) -> GaneshResult<Self> {
        if !point.all_finite() {
            return Err(GaneshError::ConfigError(
                "coordinates must be finite".into(),
            ));
        }
        let Some(transform) = transform else {
            return Ok(Self {
                internal: point.clone(),
                external: point.clone(),
                log_jacobian: None,
            });
        };
        let internal = transform.to_internal(point)?;
        check_dimension("internal sampling coordinates", internal.len(), point.len())?;
        if !internal.all_finite() {
            return Err(GaneshError::ConfigError(
                "internal sampling coordinates must be finite".into(),
            ));
        }
        let log_jacobian = transform.log_abs_det_jacobian(&internal).ok_or_else(|| {
            GaneshError::ConfigError("transform does not support sampling densities".into())
        })?;
        if !log_jacobian.is_finite() {
            return Err(GaneshError::ConfigError(
                "sampling log Jacobian must be finite".into(),
            ));
        }
        let external = transform.try_to_external(&internal)?;
        check_dimension("external sampling coordinates", external.len(), point.len())?;
        if !external.all_finite() {
            return Err(GaneshError::ConfigError(
                "external sampling coordinates must be finite".into(),
            ));
        }
        Ok(Self {
            internal,
            external,
            log_jacobian: Some(log_jacobian),
        })
    }
}

impl<T, B> EnsembleStatus<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    pub(super) fn summary(&self, parameter_names: Option<Vec<String>>) -> MCMCSummary<T, B> {
        let mut message = self.message.clone();
        if self.sampling_plan.is_none() && message.stop_reason() == Some(StopReason::StepLimit) {
            message.status_type = StatusType::Success;
        }
        let first_chain = self.chain.first();
        let steps = first_chain.map_or(0, VecDeque::len);
        let variables = first_chain
            .and_then(VecDeque::front)
            .or_else(|| self.walkers.first())
            .map_or(0, Vector::len);
        let warmup_sweeps = self
            .sampling_plan
            .map_or(0, |plan| self.chain_steps.min(plan.warmup()));
        MCMCSummary {
            parameter_names,
            message,
            chain: self
                .chain
                .iter()
                .map(|walker| walker.iter().cloned().collect())
                .collect(),
            evals: self.evals,
            dimension: (self.chain.len(), steps, variables),
            sampling: SamplingProgress {
                plan: self.sampling_plan,
                warmup_sweeps,
                draw_sweeps: self.chain_steps - warmup_sweeps,
                retained_steps: self.retained_steps.iter().copied().collect(),
                proposals: self.proposals.clone(),
            },
        }
    }

    pub(crate) fn initialize_walkers<P, U, E>(
        &mut self,
        problem: &P,
        args: &U,
        walkers: &[Vector<T, B>],
        transform: Option<&dyn Transform<T, B>>,
        storage: ChainStorageMode,
        plan: Option<SamplingPlan>,
    ) -> Result<(), E>
    where
        P: LogDensity<T, B, U, E>,
    {
        self.reset_sampling(storage, plan);
        let mut prepared = Vec::with_capacity(walkers.len());
        for (index, point) in walkers.iter().enumerate() {
            match InitialWalker::prepare(point, transform) {
                Ok(walker) => prepared.push(walker),
                Err(error) => {
                    self.message
                        .fail_with_message(format!("initial walker {index}: {error}"));
                    self.message
                        .set_stop_reason(StopReason::InvalidInitialization);
                    return Ok(());
                }
            }
        }
        let mut log_density = Vec::with_capacity(walkers.len());
        for (index, walker) in prepared.iter().enumerate() {
            let raw = problem.log_density(&walker.external, args)?;
            self.evals.record_f();
            let density = walker.log_jacobian.map_or(raw, |jacobian| raw + jacobian);
            if !density.is_finite() {
                self.message.fail_with_message(format!(
                    "initial walker {index} must have finite log density"
                ));
                self.message
                    .set_stop_reason(StopReason::InvalidInitialization);
                return Ok(());
            }
            log_density.push(density);
        }
        self.set_initial_walkers(
            prepared
                .into_iter()
                .map(|walker| (walker.internal, walker.external)),
            log_density,
        );
        Ok(())
    }

    pub(super) fn reset_sampling(&mut self, storage: ChainStorageMode, plan: Option<SamplingPlan>) {
        self.reset();
        self.chain_storage = storage;
        self.sampling_plan = plan;
    }

    pub(super) fn set_initial_walkers(
        &mut self,
        walkers: impl IntoIterator<Item = (Vector<T, B>, Vector<T, B>)>,
        log_density: Vec<T>,
    ) {
        let retain_initial = self.sampling_plan.is_none() && self.chain_storage.retains(0);
        (self.walkers, self.chain) = walkers
            .into_iter()
            .map(|(internal, external)| {
                let chain = if retain_initial {
                    VecDeque::from([external])
                } else {
                    VecDeque::new()
                };
                (internal, chain)
            })
            .unzip();
        self.log_density = log_density;
        self.proposals
            .resize(self.walkers.len(), ProposalCounts::default());
        if retain_initial {
            self.retained_steps.push_back(0);
        }
        self.message.initialize();
    }

    pub(super) fn finish_sweep(
        &mut self,
        transform: Option<&dyn Transform<T, B>>,
        stream: Option<&SampleStream<T, B>>,
    ) {
        self.chain_steps += 1;
        let plan = self.sampling_plan;
        let stream = stream.filter(|stream| stream.includes(self.chain_steps, plan));
        // Untransformed output can borrow the live ensemble. When a transform is present,
        // share the mapped positions between the callback and retention on streamed sweeps.
        let external: Option<Vec<_>> = stream.and(transform).map(|transform| {
            self.walkers
                .iter()
                .map(|walker| transform.to_external(walker))
                .collect()
        });
        let result = stream.map_or(Ok(()), |stream| {
            stream.emit(
                self.chain_steps,
                plan,
                external.as_deref().unwrap_or(&self.walkers),
            )
        });
        let limit = self.chain_storage.history_limit();
        let retain = plan.map_or_else(
            || self.chain_storage.retains(self.chain_steps),
            |plan| limit != Some(0) && plan.includes(self.chain_steps),
        );
        if retain {
            Self::retain(&mut self.retained_steps, self.chain_steps, limit);
            if let Some(external) = external {
                Self::retain_walkers(&mut self.chain, external, limit);
            } else {
                let external = self.walkers.iter().map(|walker| {
                    transform
                        .map_or_else(|| walker.clone(), |transform| transform.to_external(walker))
                });
                Self::retain_walkers(&mut self.chain, external, limit);
            }
        }
        if let Err(error) = result {
            self.message.fail_with_message(format!(
                "sample output failed at sweep {}: {error}",
                self.chain_steps
            ));
            self.message
                .set_stop_reason(StopReason::SampleOutputFailure);
        }
    }

    fn retain_walkers(
        chains: &mut [VecDeque<Vector<T, B>>],
        external: impl IntoIterator<Item = Vector<T, B>>,
        limit: Option<usize>,
    ) {
        for (chain, walker) in chains.iter_mut().zip(external) {
            Self::retain(chain, walker, limit);
        }
    }

    fn retain<V>(history: &mut VecDeque<V>, value: V, limit: Option<usize>) {
        if let Some(limit) = limit {
            if limit == 0 {
                history.clear();
                return;
            }
            if history.len() >= limit {
                history.drain(..=history.len() - limit);
            }
        }
        history.push_back(value);
    }

    pub(super) fn check_sampling_termination(&mut self) -> ControlFlow<()> {
        if self.message.stop_reason() == Some(StopReason::SampleOutputFailure) {
            return ControlFlow::Break(());
        }
        if self
            .sampling_plan
            .is_some_and(|plan| self.chain_steps >= plan.total_sweeps())
        {
            self.message.succeed_with_message("sampling plan completed");
            self.message.set_stop_reason(StopReason::SamplingComplete);
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
}

/// Proposal move used by linear-algebra-generic AIES.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AIESMove<T: RandomScalar = f64> {
    /// Goodman–Weare stretch move.
    Stretch {
        /// Stretch distribution scale, greater than one.
        scale: T,
    },
    /// Goodman–Weare ensemble walk move. Requires at least three walkers.
    Walk,
}

impl<T: RandomScalar> AIESMove<T> {
    /// A default stretch move paired with a selection weight.
    pub fn stretch(weight: T) -> (Self, T) {
        (
            Self::Stretch {
                scale: T::literal(2.0),
            },
            weight,
        )
    }

    /// A stretch move with a custom scale paired with a selection weight.
    ///
    /// # Errors
    /// Returns a configuration error unless the scale is finite and greater than one and
    /// the weight is finite and nonnegative.
    pub fn custom_stretch(scale: T, weight: T) -> crate::error::GaneshResult<(Self, T)> {
        validate_move_weight(weight)?;
        let proposal = Self::Stretch { scale };
        proposal.validate()?;
        Ok((proposal, weight))
    }

    /// A walk move paired with a selection weight.
    pub const fn walk(weight: T) -> (Self, T) {
        (Self::Walk, weight)
    }

    fn validate(self) -> GaneshResult<()> {
        match self {
            Self::Stretch { scale } if !scale.is_finite() || scale <= T::one() => {
                Err(GaneshError::ConfigError(
                    "AIES stretch scale must be finite and greater than one".into(),
                ))
            }
            _ => Ok(()),
        }
    }
}

impl<T, B> Status for EnsembleStatus<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn message(&self) -> &StatusMessage {
        &self.message
    }

    fn set_message(&mut self) -> &mut StatusMessage {
        &mut self.message
    }

    fn check_invariants(&mut self) -> ControlFlow<()> {
        // Output errors stop at the post-step termination check so the completed sweep counts.
        if (matches!(self.message.status_type, StatusType::Failed)
            && self.message.stop_reason() != Some(StopReason::SampleOutputFailure))
            || self.message.stop_reason() == Some(StopReason::EvaluationLimit)
        {
            return ControlFlow::Break(());
        }
        if self.log_density.iter().any(|value| !value.is_finite()) {
            self.message
                .fail_with_message("current walker log densities must be finite");
            self.message.set_stop_reason(StopReason::NumericalFailure);
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
}

impl<T, B> ProgressStatus for EnsembleStatus<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn write_progress(&self, out: &mut String) -> std::fmt::Result {
        use std::fmt::Write;
        write!(
            out,
            "status={} walkers={} density_evals={}",
            self.message,
            self.walkers.len(),
            self.evals.f()
        )
    }
}

/// Configuration for linear-algebra-generic AIES.
pub struct AIESConfig<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Stretch-move scale, required to be greater than one.
    stretch_scale: T,
    /// Weighted proposal moves, with the default stretch move used when omitted.
    moves: Option<MoveMixture<AIESMove<T>, T>>,
    /// Chain retention policy.
    chain_storage: ChainStorageMode,
    sample_stream: Option<SampleStream<T, B>>,
    sampling_plan: Option<SamplingPlan>,
    /// Optional names for the sampled parameters.
    parameter_names: Option<Vec<String>>,
    /// Optional coordinate transform.
    transform: Option<Box<dyn Transform<T, B>>>,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> SupportsParameterNames for AIESConfig<T, B> {
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

impl<T, B> Default for AIESConfig<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            stretch_scale: T::literal(2.0),
            moves: None,
            chain_storage: ChainStorageMode::default(),
            sample_stream: None,
            sampling_plan: None,
            parameter_names: None,
            transform: None,
        }
    }
}

impl<T, B> AIESConfig<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Create a configuration with default move settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the fallback stretch-move scale used when no explicit move mixture is supplied.
    ///
    /// # Errors
    /// Returns a configuration error unless the scale is finite and greater than one.
    pub fn with_stretch_scale(mut self, stretch_scale: T) -> crate::error::GaneshResult<Self> {
        AIESMove::Stretch {
            scale: stretch_scale,
        }
        .validate()?;
        self.stretch_scale = stretch_scale;
        Ok(self)
    }

    /// Replace the weighted proposal-move mixture.
    ///
    /// # Errors
    /// Returns a configuration error for invalid moves or weights, or if the
    /// weights do not have a finite positive sum.
    pub fn with_moves<I>(mut self, moves: I) -> crate::error::GaneshResult<Self>
    where
        I: IntoIterator<Item = (AIESMove<T>, T)>,
    {
        self.moves = Some(MoveMixture::new(moves, "AIES", AIESMove::validate)?);
        Ok(self)
    }

    /// Select how much chain history is retained.
    pub const fn with_chain_storage(mut self, chain_storage: ChainStorageMode) -> Self {
        self.chain_storage = chain_storage;
        self
    }

    /// Set the run length and output schedule.
    pub const fn with_sampling_plan(mut self, plan: SamplingPlan) -> Self {
        self.sampling_plan = Some(plan);
        self
    }

    /// Send selected completed sweeps to an output callback.
    pub fn with_sample_stream(mut self, stream: SampleStream<T, B>) -> Self {
        self.sample_stream = Some(stream);
        self
    }

    /// Configure a sampling transform for a density in external coordinates.
    ///
    /// The sampler applies [`Transform::log_abs_det_jacobian`] before acceptance.
    pub fn with_transform<X>(mut self, transform: X) -> Self
    where
        X: Transform<T, B> + 'static,
    {
        self.transform = Some(Box::new(transform));
        self
    }
}

/// Validated starting walkers for an [`AIES`] run.
#[derive(Clone, Debug)]
pub struct AIESInit<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    walkers: Vec<Vector<T, B>>,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> AIESInit<T, B> {
    /// Validate and store starting walker positions.
    pub fn new(walkers: Vec<Vector<T, B>>) -> crate::error::GaneshResult<Self> {
        validate_walkers(&walkers, "AIES", 2)?;
        Ok(Self { walkers })
    }
}

pub(crate) fn validate_walkers<T: RandomScalar, B: LinearAlgebra<T>>(
    walkers: &[Vector<T, B>],
    family: &str,
    minimum: usize,
) -> crate::error::GaneshResult<()> {
    if walkers.len() < minimum {
        return Err(crate::error::GaneshError::ConfigError(format!(
            "{family} requires at least {minimum} walkers"
        )));
    }
    let dimension = walkers[0].len();
    if dimension == 0 {
        return Err(crate::error::GaneshError::ConfigError(format!(
            "{family} walker dimension must be at least 1"
        )));
    }
    if walkers.iter().any(|walker| walker.len() != dimension) {
        return Err(crate::error::GaneshError::ConfigError(format!(
            "{family} walkers must all have the same dimension"
        )));
    }
    Ok(())
}

/// Scalar- and linear-algebra-generic affine-invariant ensemble sampler.
///
/// Each group proposes moves using only its current complementary walkers.
/// For full-dimensional sampling, the initial walkers must affinely span the sampling space.
///
/// # References
///
/// - [Goodman and Weare (2010)](https://doi.org/10.2140/camcos.2010.5.65) — Affine-invariant stretch and walk moves.
/// - [Foreman-Mackey et al. (2013), §2.2](https://doi.org/10.1086/670067) — Updates using complementary subensembles.
#[derive(Clone, Debug)]
pub struct AIES<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    rng: Rng,
    _provider: PhantomData<(T, B)>,
}

struct AiesTrial<T: RandomScalar, B: LinearAlgebra<T>> {
    index: usize,
    position: Vector<T, B>,
    jacobian: T,
    log_uniform: T,
}

impl<T, B> AIES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Construct with an optional deterministic seed.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            rng: seed.map_or_else(Rng::new, Rng::with_seed),
            _provider: PhantomData,
        }
    }

    /// Seed this solver with one `u64` from a caller-owned RNG.
    ///
    /// The solver owns the resulting stream. See [`crate::core::rng`] for reproducibility details.
    #[cfg(feature = "rand-core")]
    pub fn from_rng(rng: &mut (impl rand_core::Rng + ?Sized)) -> Self {
        Self::new(Some(rng.next_u64()))
    }

    fn stretch(scale: T, rng: &mut Rng) -> T {
        let root = T::one() + (scale - T::one()) * T::random_unit(rng);
        root * root / scale
    }

    fn trial(
        group: &ActiveGroup<'_, T, B>,
        index: usize,
        selected_move: AIESMove<T>,
        deviations: &[Vector<T, B>],
        rng: &mut Rng,
    ) -> AiesTrial<T, B> {
        let walker = &group.walkers[index];
        let dimension = walker.len();
        let (position, jacobian) = match selected_move {
            AIESMove::Stretch { scale } => {
                let partner =
                    &group.walkers[group.complement[rng.usize(0..group.complement.len())]];
                let z = Self::stretch(scale, rng);
                (
                    partner.add_scaled(&walker.sub(partner), z),
                    T::literal(dimension.saturating_sub(1) as f64) * z.ln(),
                )
            }
            AIESMove::Walk => {
                let displacement = deviations
                    .iter()
                    .fold(Vector::zeros(dimension), |sum, deviation| {
                        sum.add_scaled(deviation, sample_standard_normal(rng))
                    });
                (walker.add(&displacement), T::zero())
            }
        };
        AiesTrial {
            index,
            position,
            jacobian,
            log_uniform: super::positive_uniform::<T>(rng).ln(),
        }
    }

    fn accept_trial(
        group: &mut ActiveGroup<'_, T, B>,
        trial: AiesTrial<T, B>,
        density: T,
        previous: &mut Vec<WalkerUpdate<T, B>>,
    ) {
        if trial.log_uniform < trial.jacobian + density - group.densities[trial.index] {
            previous.push(group.replace(WalkerUpdate {
                index: trial.index,
                position: trial.position,
                density,
            }));
        }
    }

    fn sweep<E>(
        &mut self,
        status: &mut EnsembleStatus<T, B>,
        config: &AIESConfig<T, B>,
        mut update_group: impl FnMut(
            &mut ActiveGroup<'_, T, B>,
            AIESMove<T>,
            &[Vector<T, B>],
            &mut Rng,
            &mut EvalCounts,
            &mut Vec<WalkerUpdate<T, B>>,
        ) -> Result<(), ProposalFailure<E>>,
    ) -> Result<(), E> {
        let mut rng = self.rng.clone();
        let selected_move = config.moves.as_ref().map_or(
            AIESMove::Stretch {
                scale: config.stretch_scale,
            },
            |moves| moves.draw(&mut rng),
        );
        let (minimum_complement, message) = match selected_move {
            AIESMove::Stretch { .. } => (1, "Stretch Move"),
            AIESMove::Walk => (2, "Walk Move"),
        };
        let mut previous = Vec::with_capacity(status.walkers.len());
        for (active, complement) in
            ensemble_groups(status.walkers.len(), minimum_complement, &mut rng)
        {
            let deviations = if matches!(selected_move, AIESMove::Walk) {
                centered_walkers(&status.walkers, &complement)
            } else {
                Vec::new()
            };
            let mut group = ActiveGroup {
                active,
                complement,
                walkers: &mut status.walkers,
                densities: &mut status.log_density,
            };
            if let Err(error) = update_group(
                &mut group,
                selected_move,
                &deviations,
                &mut rng,
                &mut status.evals,
                &mut previous,
            ) {
                for WalkerUpdate {
                    index,
                    position,
                    density,
                } in previous
                {
                    status.walkers[index] = position;
                    status.log_density[index] = density;
                }
                return error.stop(&mut status.message);
            }
        }
        self.rng = rng;
        for counts in &mut status.proposals {
            counts.record(1, 0);
        }
        for update in previous {
            status.proposals[update.index].record(0, 1);
        }
        status.message.step_with_message(message);
        status.finish_sweep(config.transform.as_deref(), config.sample_stream.as_ref());
        Ok(())
    }
}

impl<T, B> Default for AIES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self::new(Some(0))
    }
}

impl<T, B, P, U, E> Algorithm<P, EnsembleStatus<T, B>, U, E> for AIES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    P: LogDensity<T, B, U, E>,
{
    type Summary = MCMCSummary<T, B>;
    type Config = AIESConfig<T, B>;
    type Init = AIESInit<T, B>;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<(), E> {
        if init.walkers.len() < 3
            && config.moves.as_ref().is_some_and(|moves| {
                moves
                    .entries
                    .iter()
                    .any(|(proposal, _)| matches!(proposal, AIESMove::Walk))
            })
        {
            status.reset();
            status.sampling_plan = config.sampling_plan;
            status
                .message
                .fail_with_message("AIES walk move requires at least three walkers");
            status
                .message
                .set_stop_reason(StopReason::InvalidInitialization);
            return Ok(());
        }
        status.initialize_walkers(
            problem,
            args,
            &init.walkers,
            config.transform.as_deref(),
            config.chain_storage,
            config.sampling_plan,
        )
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        self.sweep(
            status,
            config,
            |group, movement, deviations, rng, evals, previous| {
                for offset in 0..group.active.len() {
                    let trial = Self::trial(group, group.active[offset], movement, deviations, rng);
                    let density = evaluate_proposal(&transformed, &trial.position, args, evals)?;
                    Self::accept_trial(group, trial, density, previous);
                }
                Ok(())
            },
        )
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

    fn reset(&mut self) {}

    fn default_callbacks() -> Callbacks<Self, P, EnsembleStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty().with_terminator(DefaultSamplingLimit::default())
    }
}

#[cfg(feature = "parallel")]
impl<T, B, P, U, E> super::parallel::ParallelSweep<P, EnsembleStatus<T, B>, U, E> for AIES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    P: LogDensity<T, B, U, E> + Sync,
    U: Sync,
    E: Send,
{
    fn step_parallel(
        &mut self,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        config: &Self::Config,
        pool: &rayon::ThreadPool,
    ) -> Result<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        self.sweep(
            status,
            config,
            |group, movement, deviations, rng, evals, previous| {
                let trials = group
                    .active
                    .iter()
                    .map(|&index| Self::trial(group, index, movement, deviations, rng))
                    .collect();
                let evaluated = super::parallel::evaluate_group(
                    pool,
                    trials,
                    evals,
                    |trial: AiesTrial<T, B>, counts| {
                        let density =
                            evaluate_proposal(&transformed, &trial.position, args, counts)?;
                        Ok((trial, density))
                    },
                )?;
                for (trial, density) in evaluated {
                    Self::accept_trial(group, trial, density, previous);
                }
                Ok(())
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{EvaluationBudget, MaxSteps};
    use std::convert::Infallible;

    struct StandardNormal;

    impl<T, B> LogDensity<T, B> for StandardNormal
    where
        T: RandomScalar,
        B: LinearAlgebra<T>,
    {
        fn log_density(&self, x: &Vector<T, B>, _: &()) -> Result<T, Infallible> {
            Ok(-T::literal(0.5) * x.dot(x))
        }
    }

    struct Flat;

    impl LogDensity for Flat {
        fn log_density(&self, _: &Vector, _: &()) -> Result<f64, Infallible> {
            Ok(0.0)
        }
    }

    #[test]
    fn budget_stop_rolls_back_an_accepted_move_and_rng() {
        let init = AIESInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap();
        let config = AIESConfig::default();
        let mut sampler = AIES::<f64>::new(Some(42));
        let mut status = EnsembleStatus::default();
        // The first proposal is accepted on the flat one-dimensional target.
        let budget = EvaluationBudget::new(4);
        let problem = budget.value_only(&Flat);
        sampler
            .initialize(&problem, &mut status, &(), &init, &config)
            .unwrap();
        let initial = status.clone();
        let initial_rng = sampler.rng.clone();

        sampler
            .step(0, &problem, &mut status, &(), &config)
            .unwrap();

        assert_eq!(
            status.message.stop_reason(),
            Some(StopReason::EvaluationLimit)
        );
        assert_eq!(status.evals.f(), 4);
        assert_eq!(budget.attempted(), 4);
        assert_eq!(status.walkers, initial.walkers);
        assert_eq!(status.log_density, initial.log_density);
        assert_eq!(status.chain, initial.chain);
        assert_eq!(status.chain_steps, 0);
        assert_eq!(sampler.rng, initial_rng);
    }

    fn check_provider_native_f32_chain<B: LinearAlgebra<f32>>() {
        let init: Vec<Vector<f32, B>> = (0..8)
            .map(|index| {
                Vector::from_vec(vec![
                    0.25_f32.mul_add(index as f32, -1.0),
                    (-0.1_f32).mul_add(index as f32, 0.5),
                ])
            })
            .collect();
        let mut sampler = AIES::<f32, B>::new(Some(23));
        let result = sampler
            .process(
                &StandardNormal,
                &(),
                AIESInit::new(init).unwrap(),
                AIESConfig::<f32, B>::default(),
                Callbacks::empty().with_terminator(MaxSteps(100)),
            )
            .unwrap();
        assert_eq!(result.dimension, (8, 101, 2));
        assert_eq!(result.evals.f(), 808);
    }

    #[test]
    fn aies_retains_provider_native_f32_chain() {
        check_provider_native_f32_chain::<NalgebraProvider>();
        #[cfg(feature = "backend-faer")]
        check_provider_native_f32_chain::<crate::FaerProvider>();
    }

    #[test]
    fn aies_supports_weighted_moves_metadata_and_rolling_storage() {
        let init: Vec<Vector> = (0..8)
            .map(|index| Vector::from_vec(vec![index as f64 * 0.1, index as f64 * -0.05]))
            .collect();
        let names = vec!["x".to_string(), "y".to_string()];
        let config = AIESConfig {
            parameter_names: Some(names.clone()),
            ..AIESConfig::<f64>::default()
        }
        .with_moves([AIESMove::stretch(0.25), AIESMove::walk(0.75)])
        .unwrap()
        .with_chain_storage(ChainStorageMode::Rolling { window: 3 });
        let result = AIES::<f64>::new(Some(9))
            .process(
                &StandardNormal,
                &(),
                AIESInit::new(init).unwrap(),
                config,
                Callbacks::empty().with_terminator(MaxSteps(20)),
            )
            .unwrap();
        assert_eq!(result.parameter_names, Some(names));
        assert!(result.chain.iter().all(|chain| chain.len() == 3));
    }

    #[test]
    fn aies_initialization_reports_invalid_ensembles() {
        assert!(AIESInit::<f64>::new(vec![[0.0].into()]).is_err());
        assert!(AIESInit::<f64>::new(vec![[0.0].into(), [0.0, 1.0].into()]).is_err());
    }

    #[test]
    fn aies_walk_requires_two_complementary_walkers() {
        let init = AIESInit::new(vec![[0.0].into(), [1.0].into()]).unwrap();
        let config = AIESConfig::default()
            .with_moves([AIESMove::walk(1.0)])
            .unwrap();
        let result = AIES::<f64>::new(Some(42))
            .process_with_default_callbacks(&StandardNormal, &(), init, config)
            .unwrap();
        assert!(matches!(result.message.status_type, StatusType::Failed));
        assert_eq!(result.evals.f(), 0);
    }
}
