//! Scalar- and linear-algebra-generic affine-invariant ensemble sampling.

use crate::algorithms::mcmc::{centered_walkers, ensemble_groups, ChainStorageMode};
use crate::core::{
    utils::sample_standard_normal, Callbacks, EvalCounts, LinearAlgebra, MCMCSummary, MaxSteps,
    NalgebraProvider, RandomScalar, Vector,
};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::transform::check_dimension;
use crate::traits::{
    Algorithm, LogDensity, ProgressStatus, Status, StatusMessage, StatusType, StopReason,
    SupportsParameterNames, Transform, TransformedProblem,
};
use fastrand::Rng;
use std::marker::PhantomData;
use std::ops::ControlFlow;

/// Generic ensemble sampler status and retained chain.
#[derive(Clone, Debug)]
pub struct EnsembleStatus<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Current status message.
    pub message: StatusMessage,
    /// Current internal walker positions.
    pub walkers: Vec<Vector<T, B>>,
    /// Current walker log densities.
    pub log_density: Vec<T>,
    /// Retained external positions grouped by walker.
    pub chain: Vec<Vec<Vector<T, B>>>,
    /// Log-density evaluation counts.
    pub evals: EvalCounts,
    /// Chain retention policy for the current run.
    pub chain_storage: ChainStorageMode,
    /// Number of completed ensemble steps, excluding initialization.
    pub chain_steps: usize,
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
        let internal = transform.try_to_internal(point)?;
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
    pub(super) fn summary_message(&self) -> StatusMessage {
        let mut message = self.message.clone();
        if message.stop_reason() == Some(StopReason::StepLimit) {
            message.status_type = StatusType::Success;
        }
        message
    }

    pub(crate) fn initialize_walkers<P, U, E>(
        &mut self,
        problem: &P,
        args: &U,
        walkers: &[Vector<T, B>],
        transform: Option<&dyn Transform<T, B>>,
        storage: ChainStorageMode,
    ) -> Result<(), E>
    where
        P: LogDensity<T, B, U, E>,
    {
        self.reset();
        self.chain_storage = storage;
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
        (self.walkers, self.chain) = prepared
            .into_iter()
            .map(|walker| (walker.internal, vec![walker.external]))
            .unzip();
        self.log_density = log_density;
        self.message.initialize();
        Ok(())
    }

    pub(crate) fn retain_walkers(&mut self, external: Vec<Vector<T, B>>) {
        let retain = match self.chain_storage {
            ChainStorageMode::Full | ChainStorageMode::Rolling { .. } => true,
            ChainStorageMode::Sampled { keep_every, .. } => {
                keep_every != 0 && self.chain_steps.is_multiple_of(keep_every)
            }
        };
        if !retain {
            return;
        }
        for (chain, walker) in self.chain.iter_mut().zip(external) {
            chain.push(walker);
            if let Some(limit) = self.chain_storage.history_limit() {
                if chain.len() > limit {
                    let excess = chain.len() - limit;
                    chain.drain(..excess);
                }
            }
        }
    }

    pub(super) fn evaluate_proposal<U, E>(
        &mut self,
        problem: &impl LogDensity<T, B, U, E>,
        point: &Vector<T, B>,
        args: &U,
    ) -> Result<Option<T>, E> {
        match problem.log_density(point, args) {
            Ok(density) => {
                self.evals.record_f();
                Ok(Some(density))
            }
            Err(error) => {
                let Some(limit) = problem.exhausted_log_density_limit(&error) else {
                    return Err(error);
                };
                self.message.stop_at_evaluation_limit(limit);
                Ok(None)
            }
        }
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
    /// Returns a configuration error when `scale` is not finite and greater than one.
    pub fn custom_stretch(scale: T, weight: T) -> crate::error::GaneshResult<(Self, T)> {
        if !scale.is_finite() || scale <= T::one() {
            return Err(crate::error::GaneshError::ConfigError(
                "AIES stretch scale must be finite and greater than one".to_string(),
            ));
        }
        Ok((Self::Stretch { scale }, weight))
    }

    /// A walk move paired with a selection weight.
    pub const fn walk(weight: T) -> (Self, T) {
        (Self::Walk, weight)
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
        if matches!(self.message.status_type, StatusType::Failed)
            || self.message.stop_reason() == Some(StopReason::EvaluationLimit)
        {
            return ControlFlow::Break(());
        }
        if self.log_density.iter().any(|value| value.is_nan()) {
            self.message.fail_with_message("walker log density is NaN");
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
    /// Weighted proposal moves; an empty list uses `stretch_scale` for compatibility.
    moves: Vec<(AIESMove<T>, T)>,
    /// Chain retention policy.
    chain_storage: ChainStorageMode,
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
            moves: Vec::new(),
            chain_storage: ChainStorageMode::default(),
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
        if !stretch_scale.is_finite() || stretch_scale <= T::one() {
            return Err(crate::error::GaneshError::ConfigError(
                "AIES stretch scale must be finite and greater than one".to_string(),
            ));
        }
        self.stretch_scale = stretch_scale;
        Ok(self)
    }

    /// Replace the weighted proposal-move mixture.
    ///
    /// # Errors
    /// Returns a configuration error when weights are invalid or all zero.
    pub fn with_moves<I>(mut self, moves: I) -> crate::error::GaneshResult<Self>
    where
        I: IntoIterator<Item = (AIESMove<T>, T)>,
    {
        let moves: Vec<_> = moves.into_iter().collect();
        if moves.is_empty()
            || moves
                .iter()
                .any(|(_, weight)| !weight.is_finite() || *weight < T::zero())
            || moves.iter().all(|(_, weight)| *weight == T::zero())
        {
            return Err(crate::error::GaneshError::ConfigError(
                "AIES move weights must be finite, non-negative, and include a positive entry"
                    .to_string(),
            ));
        }
        self.moves = moves;
        Ok(self)
    }

    /// Select how much chain history is retained.
    pub const fn with_chain_storage(mut self, chain_storage: ChainStorageMode) -> Self {
        self.chain_storage = chain_storage;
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
/// See [Goodman and Weare (2010), *Ensemble samplers with affine invariance*](https://doi.org/10.2140/camcos.2010.5.65).
#[derive(Clone, Debug)]
pub struct AIES<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    rng: Rng,
    _provider: PhantomData<(T, B)>,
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

    fn stretch(scale: T, rng: &mut Rng) -> T {
        let root = T::one() + (scale - T::one()) * T::random_unit(rng);
        root * root / scale
    }

    fn choose_move(moves: &[(AIESMove<T>, T)], rng: &mut Rng) -> AIESMove<T> {
        let total = moves
            .iter()
            .fold(T::zero(), |sum, (_, weight)| sum + *weight);
        let mut draw = T::random_unit(rng) * total;
        for (proposal, weight) in moves {
            if draw < *weight {
                return *proposal;
            }
            draw = draw - *weight;
        }
        moves[moves.len() - 1].0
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
            && config
                .moves
                .iter()
                .any(|(proposal, weight)| matches!(proposal, AIESMove::Walk) && *weight > T::zero())
        {
            status.reset();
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
        let dimension = status.walkers[0].len();
        let mut rng = self.rng.clone();
        let selected_move = if config.moves.is_empty() {
            AIESMove::Stretch {
                scale: config.stretch_scale,
            }
        } else {
            Self::choose_move(&config.moves, &mut rng)
        };
        let (minimum_complement, message) = match selected_move {
            AIESMove::Stretch { .. } => (1, "Stretch Move"),
            AIESMove::Walk => (2, "Walk Move"),
        };
        // Keep the old positions of accepted moves so an interrupted sweep can roll back.
        let mut previous = Vec::with_capacity(status.walkers.len());
        for (active, complement) in
            ensemble_groups(status.walkers.len(), minimum_complement, &mut rng)
        {
            let deviations: Vec<_> = if matches!(selected_move, AIESMove::Walk) {
                centered_walkers(&status.walkers, &complement)
            } else {
                Vec::new()
            };
            for walker_index in active {
                let walker = &status.walkers[walker_index];
                let (proposal, jacobian) = match selected_move {
                    AIESMove::Stretch { scale } => {
                        let partner = &status.walkers[complement[rng.usize(0..complement.len())]];
                        let z = Self::stretch(scale, &mut rng);
                        (
                            partner.add_scaled(&walker.sub(partner), z),
                            T::literal(dimension.saturating_sub(1) as f64) * z.ln(),
                        )
                    }
                    AIESMove::Walk => {
                        let displacement =
                            deviations
                                .iter()
                                .fold(Vector::zeros(dimension), |sum, deviation| {
                                    sum.add_scaled(deviation, sample_standard_normal(&mut rng))
                                });
                        (walker.add(&displacement), T::zero())
                    }
                };
                let result = status.evaluate_proposal(&transformed, &proposal, args);
                let Ok(Some(proposal_log_density)) = result else {
                    for (index, walker, density) in previous {
                        status.walkers[index] = walker;
                        status.log_density[index] = density;
                    }
                    return result.map(|_| ());
                };
                let log_acceptance =
                    jacobian + proposal_log_density - status.log_density[walker_index];
                let log_uniform = {
                    let mut uniform = T::random_unit(&mut rng);
                    while uniform <= T::zero() {
                        uniform = T::random_unit(&mut rng);
                    }
                    uniform.ln()
                };
                if log_uniform < log_acceptance {
                    let walker = std::mem::replace(&mut status.walkers[walker_index], proposal);
                    let density = status.log_density[walker_index];
                    status.log_density[walker_index] = proposal_log_density;
                    previous.push((walker_index, walker, density));
                }
            }
        }
        self.rng = rng;
        status.message.step_with_message(message);
        status.chain_steps += 1;
        let external = status
            .walkers
            .iter()
            .map(|walker| transformed.to_external(walker))
            .collect();
        status.retain_walkers(external);
        Ok(())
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
        let walkers = status.chain.len();
        let steps = status.chain.first().map_or(0, Vec::len);
        let variables = status
            .chain
            .first()
            .and_then(|walker| walker.first())
            .map_or(0, Vector::len);
        Ok(MCMCSummary {
            parameter_names: config.parameter_names.clone(),
            message: status.summary_message(),
            chain: status.chain.clone(),
            evals: status.evals,
            dimension: (walkers, steps, variables),
        })
    }

    fn reset(&mut self) {}

    fn default_callbacks() -> Callbacks<Self, P, EnsembleStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty().with_terminator(MaxSteps::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::EvaluationBudget;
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

    #[test]
    fn aies_retains_provider_native_f32_chain() {
        let init: Vec<Vector<f32>> = (0..8)
            .map(|index| {
                Vector::from_vec(vec![
                    0.25_f32.mul_add(index as f32, -1.0),
                    (-0.1_f32).mul_add(index as f32, 0.5),
                ])
            })
            .collect();
        let mut sampler = AIES::<f32>::new(Some(23));
        let result = sampler
            .process(
                &StandardNormal,
                &(),
                AIESInit::new(init).unwrap(),
                AIESConfig::<f32>::default(),
                Callbacks::empty().with_terminator(MaxSteps(100)),
            )
            .unwrap();
        assert_eq!(result.dimension, (8, 101, 2));
        assert_eq!(result.evals.f(), 808);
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
