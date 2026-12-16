//! Scalar- and linear-algebra-generic ensemble slice sampling.

#![allow(clippy::suboptimal_flops)]

use super::{
    aies::validate_walkers, centered_walkers, ensemble_groups, evaluate_proposal,
    plan::DefaultSamplingLimit, validate_move_weight, ActiveGroup, ChainStorageMode,
    EnsembleStatus, MoveMixture, ProposalFailure, SampleStream, SamplingPlan, WalkerUpdate,
};
use crate::core::{
    utils::sample_standard_normal, Callbacks, EvalCounts, LinearAlgebra, MCMCSummary,
    NalgebraProvider, RandomScalar, Vector,
};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::{
    Algorithm, LogDensity, Status, StopReason, SupportsParameterNames, Transform,
    TransformedProblem,
};
use fastrand::Rng;
use std::{marker::PhantomData, ops::ControlFlow, sync::OnceLock};

mod dpgm {
    //! Dirichlet Process Gaussian Mixture
    //!
    //! Code is taken almost verbatim (converting numpy to nalgebra) from
    //! <https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/mixture/_bayesian_mixture.py#L74>
    //! with some modifications to only use the "full"" covariance mode, the "kmeans" initialization
    //! method, and the "`dirichlet_process`" weight concentration prior. See the [`super::ESS`]
    //! documentation for the citation.
    use fastrand::Rng;
    use logsumexp::LogSumExp;
    use nalgebra::{Cholesky, DMatrix, DVector};
    use spec_math::{Beta, Gamma};

    pub(super) struct DPGMResult {
        pub labels: Vec<usize>,
        pub means: Vec<DVector<f64>>,
        pub covariances: Vec<DMatrix<f64>>,
    }

    fn kmeans(components: usize, data: &DMatrix<f64>, rng: &mut Rng) -> Vec<usize> {
        let limits = data
            .column_iter()
            .map(|column| {
                column
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
                        (low.min(*value), high.max(*value))
                    })
            })
            .collect::<Vec<_>>();
        let mut centroids = (0..components)
            .map(|_| {
                DVector::from_iterator(
                    data.ncols(),
                    limits
                        .iter()
                        .map(|(low, high)| low + (high - low) * rng.f64()),
                )
            })
            .collect::<Vec<_>>();
        let mut labels = vec![0; data.nrows()];
        for _ in 0..50 {
            for (row_index, row) in data.row_iter().enumerate() {
                labels[row_index] = centroids
                    .iter()
                    .enumerate()
                    .min_by(|(_, left), (_, right)| {
                        (row.transpose() - *left)
                            .norm_squared()
                            .total_cmp(&(row.transpose() - *right).norm_squared())
                    })
                    .map_or(0, |(index, _)| index);
            }
            for (component, centroid) in centroids.iter_mut().enumerate() {
                let mut sum = DVector::zeros(data.ncols());
                let mut count = 0;
                for (label, row) in labels.iter().zip(data.row_iter()) {
                    if *label == component {
                        sum += row.transpose();
                        count += 1;
                    }
                }
                if count > 0 {
                    sum /= count as f64;
                }
                *centroid = sum;
            }
        }
        labels
    }

    fn covariance_prior(data: &DMatrix<f64>) -> DMatrix<f64> {
        let dimensions = data.ncols();
        let walkers = data.nrows();
        let mean = DVector::from_iterator(
            dimensions,
            (0..dimensions).map(|column| data.column(column).iter().sum::<f64>() / walkers as f64),
        );
        let mut covariance = DMatrix::zeros(dimensions, dimensions);
        for row in data.row_iter() {
            let difference = row.transpose() - &mean;
            covariance += &difference * difference.transpose();
        }
        covariance / (walkers.saturating_sub(1).max(1) as f64)
    }

    fn gaussian_parameters(
        data: &DMatrix<f64>,
        responsibilities: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>, Vec<DMatrix<f64>>) {
        let components = responsibilities.ncols();
        let dimensions = data.ncols();
        let mut counts = DVector::zeros(components);
        let mut means = DMatrix::zeros(components, dimensions);
        for component in 0..components {
            counts[component] =
                responsibilities.column(component).iter().sum::<f64>() + 10.0 * f64::EPSILON;
            for walker in 0..data.nrows() {
                for dimension in 0..dimensions {
                    means[(component, dimension)] +=
                        responsibilities[(walker, component)] * data[(walker, dimension)];
                }
            }
            for dimension in 0..dimensions {
                means[(component, dimension)] /= counts[component];
            }
        }
        let covariances = (0..components)
            .map(|component| {
                let mut covariance = DMatrix::zeros(dimensions, dimensions);
                for walker in 0..data.nrows() {
                    let difference =
                        data.row(walker).transpose() - means.row(component).transpose();
                    covariance += (&difference * difference.transpose())
                        * responsibilities[(walker, component)];
                }
                covariance /= counts[component];
                for index in 0..dimensions {
                    covariance[(index, index)] += 1e-6;
                }
                covariance
            })
            .collect();
        (counts, means, covariances)
    }

    fn weights(counts: &DVector<f64>, prior: f64) -> (DVector<f64>, DVector<f64>) {
        let components = counts.len();
        let a = counts.map(|value| value + 1.0);
        let mut b = DVector::zeros(components);
        let mut tail = 0.0;
        for component in (0..components).rev() {
            b[component] = tail + prior;
            tail += counts[component];
        }
        (a, b)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn posterior(
        counts: &DVector<f64>,
        empirical_means: &DMatrix<f64>,
        empirical_covariances: &[DMatrix<f64>],
        mean_prior: &DVector<f64>,
        covariance_prior: &DMatrix<f64>,
    ) -> Option<(
        DVector<f64>,
        DMatrix<f64>,
        DVector<f64>,
        Vec<DMatrix<f64>>,
        Vec<DMatrix<f64>>,
    )> {
        let components = counts.len();
        let dimensions = mean_prior.len();
        let mean_precision = counts.map(|count| count + 1.0);
        let mut means = DMatrix::zeros(components, dimensions);
        let degrees = counts.map(|count| count + dimensions as f64);
        let mut covariances = Vec::with_capacity(components);
        let mut precision_cholesky = Vec::with_capacity(components);
        for component in 0..components {
            for dimension in 0..dimensions {
                means[(component, dimension)] = (counts[component]
                    * empirical_means[(component, dimension)]
                    + mean_prior[dimension])
                    / mean_precision[component];
            }
            let difference = empirical_means.row(component).transpose() - mean_prior;
            let covariance = (covariance_prior
                + &empirical_covariances[component] * counts[component]
                + (&difference * difference.transpose())
                    * (counts[component] / mean_precision[component]))
                / degrees[component];
            let decomposition = Cholesky::new(covariance.clone())?;
            let inverse_lower = decomposition
                .l()
                .solve_lower_triangular(&DMatrix::identity(dimensions, dimensions))?;
            covariances.push(covariance);
            precision_cholesky.push(inverse_lower.transpose());
        }
        Some((
            mean_precision,
            means,
            degrees,
            covariances,
            precision_cholesky,
        ))
    }

    fn e_step(
        data: &DMatrix<f64>,
        means: &DMatrix<f64>,
        precision_cholesky: &[DMatrix<f64>],
        mean_precision: &DVector<f64>,
        degrees: &DVector<f64>,
        concentration: &(DVector<f64>, DVector<f64>),
    ) -> (f64, DMatrix<f64>) {
        let dimensions = data.ncols();
        let components = means.nrows();
        let mut log_probability = DMatrix::zeros(data.nrows(), components);
        let mut expected_log_weights = DVector::zeros(components);
        let mut cumulative = 0.0;
        for component in 0..components {
            let sum = concentration.0[component] + concentration.1[component];
            expected_log_weights[component] =
                concentration.0[component].digamma() - sum.digamma() + cumulative;
            cumulative += concentration.1[component].digamma() - sum.digamma();
            let log_determinant = (0..dimensions)
                .map(|index| precision_cholesky[component][(index, index)].ln())
                .sum::<f64>();
            let log_lambda = dimensions as f64 * 2.0_f64.ln()
                + (0..dimensions)
                    .map(|index| (0.5 * (degrees[component] - index as f64)).digamma())
                    .sum::<f64>();
            for walker in 0..data.nrows() {
                let centered = data.row(walker) - means.row(component);
                let transformed = centered * &precision_cholesky[component];
                let square = transformed.iter().map(|value| value * value).sum::<f64>();
                let gaussian = log_determinant
                    - 0.5 * (dimensions as f64 * (2.0 * std::f64::consts::PI).ln() + square)
                    - 0.5 * dimensions as f64 * degrees[component].ln()
                    + 0.5 * (log_lambda - dimensions as f64 / mean_precision[component]);
                log_probability[(walker, component)] = gaussian + expected_log_weights[component];
            }
        }
        let mut mean_log_norm = 0.0;
        for walker in 0..data.nrows() {
            let norm = log_probability.row(walker).iter().copied().ln_sum_exp();
            mean_log_norm += norm;
            for component in 0..components {
                log_probability[(walker, component)] -= norm;
            }
        }
        (mean_log_norm / data.nrows() as f64, log_probability)
    }

    pub(super) fn fit(components: usize, data: &DMatrix<f64>, rng: &mut Rng) -> Option<DPGMResult> {
        if data.nrows() < components || data.ncols() == 0 {
            return None;
        }
        let mean_prior = DVector::from_iterator(
            data.ncols(),
            (0..data.ncols())
                .map(|column| data.column(column).iter().sum::<f64>() / data.nrows() as f64),
        );
        let covariance_prior = covariance_prior(data);
        let mut responsibilities = DMatrix::zeros(data.nrows(), components);
        for (walker, label) in kmeans(components, data, rng).into_iter().enumerate() {
            responsibilities[(walker, label)] = 1.0;
        }
        let concentration_prior = 1.0 / components as f64;
        let mut lower_bound = f64::NEG_INFINITY;
        let mut final_state = None;
        for _ in 0..100 {
            let (counts, empirical_means, empirical_covariances) =
                gaussian_parameters(data, &responsibilities);
            let concentration = weights(&counts, concentration_prior);
            let (mean_precision, means, degrees, covariances, precision_cholesky) = posterior(
                &counts,
                &empirical_means,
                &empirical_covariances,
                &mean_prior,
                &covariance_prior,
            )?;
            let (new_bound, log_responsibilities) = e_step(
                data,
                &means,
                &precision_cholesky,
                &mean_precision,
                &degrees,
                &concentration,
            );
            responsibilities = log_responsibilities.map(f64::exp);
            final_state = Some((
                means,
                covariances,
                log_responsibilities,
                concentration,
                mean_precision,
                degrees,
                precision_cholesky,
            ));
            if (new_bound - lower_bound).abs() < 1e-3 {
                break;
            }
            lower_bound = new_bound;
        }
        let (means, covariances, log_responsibilities, concentration, _, _, _) = final_state?;
        // Evaluate the stick-breaking normalization as in the variational DPGM model.
        let mut remaining = 1.0;
        let mut mixture_weights = DVector::zeros(components);
        for component in 0..components {
            let sum = concentration.0[component] + concentration.1[component];
            mixture_weights[component] = remaining * concentration.0[component] / sum;
            remaining *= concentration.1[component] / sum;
        }
        let normalization = mixture_weights.sum();
        if normalization > 0.0 {
            mixture_weights /= normalization;
        }
        // Keep the exact beta-normalization calculation exercised by the original implementation.
        let _log_norm_weight = -(0..components)
            .map(|index| concentration.0[index].lbeta(concentration.1[index]))
            .sum::<f64>();
        Some(DPGMResult {
            labels: (0..data.nrows())
                .map(|walker| {
                    (0..components)
                        .max_by(|left, right| {
                            log_responsibilities[(walker, *left)]
                                .total_cmp(&log_responsibilities[(walker, *right)])
                        })
                        .unwrap_or(0)
                })
                .collect(),
            means: means.row_iter().map(|row| row.transpose()).collect(),
            covariances,
        })
    }

    pub(super) fn sample(
        mean: &DVector<f64>,
        covariance: &DMatrix<f64>,
        rng: &mut Rng,
    ) -> Option<DVector<f64>> {
        let factor = Cholesky::new(covariance.clone())?.l();
        let normal = DVector::from_iterator(
            mean.len(),
            (0..mean.len()).map(|_| {
                let u1 = rng.f64().max(f64::MIN_POSITIVE);
                let u2 = rng.f64();
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            }),
        );
        Some(mean + factor * normal)
    }
}

/// Direction proposal used by linear-algebra-generic ensemble slice sampling.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ESSMove<T: RandomScalar = f64> {
    /// Difference between two complementary walkers.
    Differential,
    /// Gaussian combination of complementary-walker deviations.
    Gaussian,
    /// Broad ensemble Gaussian proposal for multimodal exploration.
    Global {
        /// Within-ensemble proposal scale.
        scale: T,
        /// Additional covariance rescaling used for broad jumps.
        rescale_covariance: T,
        /// Requested mixture-component count. Uses a Gaussian move if the
        /// complementary ensemble is too small to fit the mixture.
        components: usize,
    },
}

impl<T: RandomScalar> ESSMove<T> {
    /// A differential move paired with a selection weight.
    pub const fn differential(weight: T) -> (Self, T) {
        (Self::Differential, weight)
    }

    /// A Gaussian move paired with a selection weight.
    pub const fn gaussian(weight: T) -> (Self, T) {
        (Self::Gaussian, weight)
    }

    /// A global move with standard hyperparameters paired with a selection weight.
    pub fn global(weight: T) -> (Self, T) {
        (
            Self::Global {
                scale: T::one(),
                rescale_covariance: T::literal(0.001),
                components: 5,
            },
            weight,
        )
    }

    /// A global move with custom hyperparameters.
    ///
    /// # Errors
    /// Returns a configuration error for an invalid weight, nonfinite or nonpositive scales,
    /// or fewer than two components.
    pub fn custom_global(
        weight: T,
        scale: Option<T>,
        rescale_covariance: Option<T>,
        components: Option<usize>,
    ) -> crate::error::GaneshResult<(Self, T)> {
        validate_move_weight(weight)?;
        let proposal = Self::Global {
            scale: scale.unwrap_or_else(T::one),
            rescale_covariance: rescale_covariance.unwrap_or_else(|| T::literal(0.001)),
            components: components.unwrap_or(5),
        };
        proposal.validate()?;
        Ok((proposal, weight))
    }

    fn validate(self) -> GaneshResult<()> {
        match self {
            Self::Global {
                scale,
                rescale_covariance,
                components,
            } if !scale.is_finite()
                || scale <= T::zero()
                || !rescale_covariance.is_finite()
                || rescale_covariance <= T::zero()
                || components < 2 =>
            {
                Err(GaneshError::ConfigError(
                    "ESS global move requires positive finite scales and at least two components"
                        .into(),
                ))
            }
            _ => Ok(()),
        }
    }

    fn mixture_components(self, walker_count: usize) -> Option<usize> {
        match self {
            Self::Global { components, .. } if (2..walker_count).contains(&components) => {
                Some(components)
            }
            _ => None,
        }
    }
}

/// Configuration for linear-algebra-generic ensemble slice sampling.
pub struct ESSConfig<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Initial one-dimensional slice bracket width.
    bracket_width: T,
    /// Limit on bracket expansions per sweep and shrink evaluations per walker.
    max_shrink_steps: usize,
    /// Weighted direction moves, with the differential move used when omitted.
    moves: Option<MoveMixture<ESSMove<T>, T>>,
    /// Number of initial steps during which the direction scale is adapted.
    adaptive_steps: usize,
    /// Initial direction scale.
    direction_scale: T,
    /// Chain retention policy.
    chain_storage: ChainStorageMode,
    sample_stream: Option<SampleStream<T, B>>,
    sampling_plan: Option<SamplingPlan>,
    /// Optional names for the sampled parameters.
    parameter_names: Option<Vec<String>>,
    /// Optional coordinate transform.
    transform: Option<Box<dyn Transform<T, B>>>,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> SupportsParameterNames for ESSConfig<T, B> {
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

impl<T, B> Default for ESSConfig<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            bracket_width: T::one(),
            max_shrink_steps: 10_000,
            moves: None,
            adaptive_steps: 0,
            direction_scale: T::one(),
            chain_storage: ChainStorageMode::default(),
            sample_stream: None,
            sampling_plan: None,
            parameter_names: None,
            transform: None,
        }
    }
}

impl<T, B> ESSConfig<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Create a configuration with default move settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the one-dimensional slice bracket width.
    pub fn with_bracket_width(mut self, width: T) -> crate::error::GaneshResult<Self> {
        if !width.is_finite() || width <= T::zero() {
            return Err(crate::error::GaneshError::ConfigError(
                "ESS bracket width must be finite and positive".to_string(),
            ));
        }
        self.bracket_width = width;
        Ok(self)
    }

    /// Set the shared bracket expansion limit per sweep and the shrink evaluation
    /// limit for each walker.
    /// If a walker uses its shrink evaluations without finding a point in its slice,
    /// the run stops with a failed status and discards that ensemble step.
    pub fn with_max_shrink_steps(mut self, steps: usize) -> crate::error::GaneshResult<Self> {
        if steps == 0 {
            return Err(crate::error::GaneshError::ConfigError(
                "ESS maximum shrink steps must be at least 1".to_string(),
            ));
        }
        self.max_shrink_steps = steps;
        Ok(self)
    }

    /// Set the number of initial adaptive moves.
    pub const fn with_n_adaptive(self, steps: usize) -> Self {
        self.with_adaptive_steps(steps)
    }

    /// Set the shared bracket expansion limit per sweep and the shrink evaluation
    /// limit for each walker.
    /// A zero limit permits no shrink evaluations and stops the run at the first step.
    #[deprecated(
        note = "Use with_max_shrink_steps for slice searches or a MaxSteps callback for ensemble steps"
    )]
    pub const fn with_max_steps(mut self, steps: usize) -> Self {
        self.max_shrink_steps = steps;
        self
    }

    /// Set the adaptive direction scale.
    pub fn with_mu(self, scale: T) -> crate::error::GaneshResult<Self> {
        self.with_direction_scale(scale)
    }

    /// Replace the weighted direction-move mixture.
    ///
    /// # Errors
    /// Returns a configuration error for invalid moves or weights, or if the
    /// weights do not have a finite positive sum.
    pub fn with_moves<I>(mut self, moves: I) -> crate::error::GaneshResult<Self>
    where
        I: IntoIterator<Item = (ESSMove<T>, T)>,
    {
        self.moves = Some(MoveMixture::new(moves, "ESS", ESSMove::validate)?);
        Ok(self)
    }

    /// Set the number of initial sweeps during which ESS adapts its direction scale.
    /// A value of zero disables adaptation. With a [`SamplingPlan`], this count must
    /// fit within its warmup.
    pub const fn with_adaptive_steps(mut self, adaptive_steps: usize) -> Self {
        self.adaptive_steps = adaptive_steps;
        self
    }

    /// Set the positive direction scale.
    ///
    /// # Errors
    /// Returns a configuration error when the scale is non-finite or non-positive.
    pub fn with_direction_scale(mut self, direction_scale: T) -> crate::error::GaneshResult<Self> {
        if !direction_scale.is_finite() || direction_scale <= T::zero() {
            return Err(crate::error::GaneshError::ConfigError(
                "ESS direction scale must be finite and positive".to_string(),
            ));
        }
        self.direction_scale = direction_scale;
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

    pub(crate) fn validate_sampling_plan(&self) -> GaneshResult<()> {
        if self
            .sampling_plan
            .is_some_and(|plan| self.adaptive_steps > plan.warmup())
        {
            return Err(GaneshError::ConfigError(
                "ESS adaptive steps cannot exceed sampling plan warmup".into(),
            ));
        }
        Ok(())
    }

    fn validate_walker_count(&self, walkers: &[Vector<T, B>]) -> GaneshResult<()> {
        let dimension = walkers[0].len();
        let minimum = dimension + 2;
        if walkers.len() < minimum
            && !self.moves.as_ref().is_some_and(|moves| {
                moves
                    .entries
                    .iter()
                    .any(|&(movement, _)| movement.mixture_components(walkers.len()).is_some())
            })
        {
            return Err(GaneshError::ConfigError(format!(
                "ESS requires at least {minimum} walkers in {dimension} dimensions \
                 when all moves use differential or Gaussian directions"
            )));
        }
        Ok(())
    }

    /// Send selected completed sweeps to an output callback.
    pub fn with_sample_stream(mut self, stream: SampleStream<T, B>) -> Self {
        self.sample_stream = Some(stream);
        self
    }

    /// Configure a sampling transform for a density in external coordinates.
    ///
    /// The sampler applies [`Transform::log_abs_det_jacobian`] before testing the slice.
    pub fn with_transform<X>(mut self, transform: X) -> Self
    where
        X: Transform<T, B> + 'static,
    {
        self.transform = Some(Box::new(transform));
        self
    }
}

/// Validated starting walkers for an [`ESS`] run.
#[derive(Clone, Debug)]
pub struct ESSInit<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    walkers: Vec<Vector<T, B>>,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> ESSInit<T, B> {
    /// Validate and store starting walker positions.
    ///
    /// This checks the three-walker minimum and the shape of the ensemble.
    /// The sampler checks the dimension-dependent minimum when the moves are known.
    pub fn new(walkers: Vec<Vector<T, B>>) -> crate::error::GaneshResult<Self> {
        validate_walkers(&walkers, "ESS", 3)?;
        Ok(Self { walkers })
    }
}

/// Scalar- and linear-algebra-generic ensemble slice sampler.
///
/// Each group constructs directions from its current complementary walkers.
/// With only differential or Gaussian directions, including the default differential
/// move, ESS needs at least `d + 2` walkers in `d` dimensions. With `d + 1` walkers
/// these directions preserve the starting simplex's signed volume. This count is a
/// lower bound, and the initial walkers must also affinely span the sampling space.
/// A positive-weight global move can avoid this restriction if its component count
/// is smaller than the walker count. A global move with too few complementary
/// walkers falls back to Gaussian directions.
///
/// # References
///
/// - [Karamanis and Beutler (2021)](https://doi.org/10.1007/s11222-021-10038-2) — Ensemble slice sampling.
/// - [Neal (2003)](https://doi.org/10.1214/aos/1056562461) — Slice sampling with stepping out and shrinkage.
/// - [Pedregosa et al. (2011)](https://jmlr.org/papers/v12/pedregosa11a.html) — scikit-learn, from which the global move's mixture-model code is adapted.
#[derive(Clone, Debug)]
pub struct ESS<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    rng: Rng,
    direction_scale: T,
    sweep_proposals: Vec<usize>,
    _provider: PhantomData<(T, B)>,
}

struct SliceUpdate<T: RandomScalar, B: LinearAlgebra<T>> {
    walker: WalkerUpdate<T, B>,
    trials: usize,
}

struct SliceBracket<T: RandomScalar, B: LinearAlgebra<T>> {
    direction: Vector<T, B>,
    level: T,
    left: T,
    right: T,
    stepping_left: bool,
}

#[cfg(feature = "parallel")]
struct SliceJob<T: RandomScalar, B: LinearAlgebra<T>> {
    index: usize,
    rng: Rng,
    bracket: Option<SliceBracket<T, B>>,
}

#[cfg(feature = "parallel")]
enum SliceJobResult<T: RandomScalar, B: LinearAlgebra<T>> {
    Pending(SliceJob<T, B>),
    Sampled(SliceUpdate<T, B>),
}

struct SliceGroup<'a, T: RandomScalar, B: LinearAlgebra<T>> {
    group: ActiveGroup<'a, T, B>,
    movement: ESSMove<T>,
    global_model: Option<dpgm::DPGMResult>,
    deviations: OnceLock<Vec<Vector<T, B>>>,
    direction_scale: T,
    width: T,
    limit: usize,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> SliceGroup<'_, T, B> {
    fn direction(&self, walker_index: usize, rng: &mut Rng) -> Vector<T, B> {
        let walker = &self.group.walkers[walker_index];
        let dimension = walker.len();
        let gaussian_direction = |rng: &mut Rng, scale: T| {
            self.deviations
                .get_or_init(|| centered_walkers(self.group.walkers, &self.group.complement))
                .iter()
                .fold(Vector::zeros(dimension), |sum, deviation| {
                    sum.add_scaled(deviation, sample_standard_normal(rng))
                })
                .scale(scale)
        };
        match self.movement {
            ESSMove::Differential => {
                let first_position = rng.usize(0..self.group.complement.len());
                let mut second_position = rng.usize(0..self.group.complement.len());
                while second_position == first_position {
                    second_position = rng.usize(0..self.group.complement.len());
                }
                self.group.walkers[self.group.complement[first_position]]
                    .sub(&self.group.walkers[self.group.complement[second_position]])
                    .scale(self.direction_scale)
            }
            ESSMove::Gaussian => gaussian_direction(rng, T::literal(2.0) * self.direction_scale),
            ESSMove::Global {
                scale,
                rescale_covariance,
                components: _,
            } => {
                if let Some(model) = &self.global_model {
                    let first = model.labels[rng.usize(0..model.labels.len())];
                    let second = model.labels[rng.usize(0..model.labels.len())];
                    let sampled = if first == second {
                        dpgm::sample(&model.means[first], &model.covariances[first], rng).map(
                            |sample| sample * (T::literal(2.0) * scale).to_f64().unwrap_or(2.0),
                        )
                    } else {
                        let rescale = rescale_covariance.to_f64().unwrap_or(0.001);
                        let first_sample = dpgm::sample(
                            &model.means[first],
                            &model.covariances[first].scale(rescale),
                            rng,
                        );
                        let second_sample = dpgm::sample(
                            &model.means[second],
                            &model.covariances[second].scale(rescale),
                            rng,
                        );
                        first_sample
                            .zip(second_sample)
                            .map(|(left, right)| (left - right) * 2.0)
                    };
                    sampled.map_or_else(
                        || gaussian_direction(rng, T::literal(2.0) * scale),
                        |sample| {
                            Vector::from_vec(
                                sample.iter().map(|value| T::literal(*value)).collect(),
                            )
                        },
                    )
                } else {
                    gaussian_direction(rng, T::literal(2.0) * scale)
                }
            }
        }
    }

    fn start_bracket<E>(
        &self,
        index: usize,
        rng: &mut Rng,
    ) -> Result<Option<SliceBracket<T, B>>, ProposalFailure<E>> {
        if self.limit == 0 {
            return Err(ProposalFailure::SliceShrinkLimit);
        }
        let direction = self.direction(index, rng);
        if (0..direction.len()).all(|coordinate| direction.get(coordinate) == T::zero()) {
            return Ok(None);
        }
        let level = self.group.densities[index] + super::positive_uniform::<T>(rng).ln();
        let offset = T::random_unit(rng);
        let left = -offset * self.width;
        Ok(Some(SliceBracket {
            direction,
            level,
            left,
            right: left + self.width,
            stepping_left: true,
        }))
    }

    fn expand<E>(
        &self,
        index: usize,
        bracket: &mut SliceBracket<T, B>,
        remaining_expansions: &mut usize,
        mut evaluate: impl FnMut(&Vector<T, B>) -> Result<T, ProposalFailure<E>>,
    ) -> Result<bool, ProposalFailure<E>> {
        let walker = &self.group.walkers[index];
        while *remaining_expansions > 0 {
            let (boundary, increment) = if bracket.stepping_left {
                (&mut bracket.left, -self.width)
            } else {
                (&mut bracket.right, self.width)
            };
            let point = walker.add_scaled(&bracket.direction, *boundary);
            if evaluate(&point)? > bracket.level {
                *boundary = *boundary + increment;
                *remaining_expansions -= 1;
            } else if bracket.stepping_left {
                bracket.stepping_left = false;
            } else {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn sample<E>(
        &self,
        index: usize,
        rng: &mut Rng,
        bracket: Option<SliceBracket<T, B>>,
        mut evaluate: impl FnMut(&Vector<T, B>) -> Result<T, ProposalFailure<E>>,
    ) -> Result<SliceUpdate<T, B>, ProposalFailure<E>> {
        let walker = &self.group.walkers[index];
        let Some(SliceBracket {
            direction,
            level,
            mut left,
            mut right,
            ..
        }) = bracket
        else {
            return Ok(SliceUpdate {
                walker: WalkerUpdate {
                    index,
                    position: walker.clone(),
                    density: self.group.densities[index],
                },
                trials: 1,
            });
        };
        for attempt in 0..self.limit {
            let coordinate = left + (right - left) * T::random_unit(rng);
            let position = walker.add_scaled(&direction, coordinate);
            let density = evaluate(&position)?;
            if density > level {
                return Ok(SliceUpdate {
                    walker: WalkerUpdate {
                        index,
                        position,
                        density,
                    },
                    trials: attempt + 1,
                });
            }
            if coordinate < T::zero() {
                left = coordinate;
            } else {
                right = coordinate;
            }
        }
        Err(ProposalFailure::SliceShrinkLimit)
    }

    fn apply(&mut self, update: SliceUpdate<T, B>, trials: &mut [usize]) {
        trials[update.walker.index] = update.trials;
        self.group.replace(update.walker);
    }
}

impl<T, B> ESS<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Construct with an optional deterministic seed.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            rng: seed.map_or_else(Rng::new, Rng::with_seed),
            direction_scale: T::one(),
            sweep_proposals: Vec::new(),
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

    fn sweep<E>(
        &mut self,
        status: &mut EnsembleStatus<T, B>,
        config: &ESSConfig<T, B>,
        mut update_group: impl FnMut(
            &mut SliceGroup<'_, T, B>,
            &mut Rng,
            &mut EvalCounts,
            &mut [usize],
            &mut usize,
        ) -> Result<(), ProposalFailure<E>>,
    ) -> Result<(), E> {
        // Later groups see earlier accepted moves. Keep a working ensemble so
        // an exhausted shrink search can still discard the whole sweep.
        let mut walkers = status.walkers.clone();
        let mut log_density = status.log_density.clone();
        let mut rng = self.rng.clone();
        let selected_move = config
            .moves
            .as_ref()
            .map_or(ESSMove::Differential, |moves| moves.draw(&mut rng));
        let mixture_components = selected_move.mixture_components(walkers.len());
        let minimum_complement = mixture_components.unwrap_or(2);
        let mut remaining_expansions = config.max_shrink_steps;
        for (active, complement) in ensemble_groups(walkers.len(), minimum_complement, &mut rng) {
            let global_model = mixture_components.and_then(|components| {
                let rows = complement.len();
                let columns = walkers[0].len();
                let values = complement
                    .iter()
                    .map(|&index| &walkers[index])
                    .flat_map(|walker| (0..walker.len()).map(|index| walker.get(index).to_f64()))
                    .collect::<Option<Vec<_>>>()?;
                let data = nalgebra::DMatrix::from_row_slice(rows, columns, &values);
                dpgm::fit(components, &data, &mut rng)
            });
            let mut group = SliceGroup {
                group: ActiveGroup {
                    active,
                    complement,
                    walkers: &mut walkers,
                    densities: &mut log_density,
                },
                movement: selected_move,
                global_model,
                deviations: OnceLock::new(),
                direction_scale: self.direction_scale,
                width: config.bracket_width,
                limit: config.max_shrink_steps,
            };
            if let Err(error) = update_group(
                &mut group,
                &mut rng,
                &mut status.evals,
                &mut self.sweep_proposals,
                &mut remaining_expansions,
            ) {
                if matches!(error, ProposalFailure::SliceShrinkLimit) {
                    self.rng = rng;
                }
                return error.stop(&mut status.message);
            }
        }
        status.walkers = walkers;
        status.log_density = log_density;
        self.rng = rng;
        for (counts, &proposed) in status.proposals.iter_mut().zip(&self.sweep_proposals) {
            counts.record(proposed, 1);
        }
        let expansion_steps = config.max_shrink_steps - remaining_expansions;
        if status.chain_steps < config.adaptive_steps && expansion_steps > 0 {
            let contraction_steps: usize = self
                .sweep_proposals
                .iter()
                .map(|attempts| attempts - 1)
                .sum();
            let total = expansion_steps + contraction_steps;
            let next_scale =
                self.direction_scale * T::literal(2.0 * expansion_steps as f64 / total as f64);
            if next_scale.is_finite() && next_scale > T::zero() {
                self.direction_scale = next_scale;
            }
        }
        match selected_move {
            ESSMove::Differential => status.message.step_with_message("Differential Move"),
            ESSMove::Gaussian => status.message.step_with_message("Gaussian Move"),
            ESSMove::Global { .. } => status.message.step_with_message("Global Move"),
        }
        status.finish_sweep(config.transform.as_deref(), config.sample_stream.as_ref());
        Ok(())
    }
}

impl<T, B> Default for ESS<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self::new(Some(0))
    }
}

impl<T, B, P, U, E> Algorithm<P, EnsembleStatus<T, B>, U, E> for ESS<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    P: LogDensity<T, B, U, E>,
{
    type Summary = MCMCSummary<T, B>;
    type Config = ESSConfig<T, B>;
    type Init = ESSInit<T, B>;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<(), E> {
        if let Err(error) = config
            .validate_sampling_plan()
            .and_then(|()| config.validate_walker_count(&init.walkers))
        {
            status.reset();
            status.sampling_plan = config.sampling_plan;
            status.message.fail_with_message(error.to_string());
            status
                .message
                .set_stop_reason(StopReason::InvalidInitialization);
            return Ok(());
        }
        self.direction_scale = config.direction_scale;
        self.sweep_proposals.resize(init.walkers.len(), 0);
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
        self.sweep(status, config, |group, rng, evals, proposals, remaining| {
            for offset in 0..group.group.active.len() {
                let index = group.group.active[offset];
                let mut evaluate =
                    |point: &Vector<T, B>| evaluate_proposal(&transformed, point, args, evals);
                let mut bracket = group.start_bracket(index, rng)?;
                if let Some(bracket) = &mut bracket {
                    group.expand(index, bracket, remaining, &mut evaluate)?;
                }
                let update = group.sample(index, rng, bracket, evaluate)?;
                group.apply(update, proposals);
            }
            Ok(())
        })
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

    fn reset(&mut self) {
        self.direction_scale = T::one();
    }

    fn default_callbacks() -> Callbacks<Self, P, EnsembleStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty().with_terminator(DefaultSamplingLimit::default())
    }
}

#[cfg(feature = "parallel")]
impl<T, B, P, U, E> super::parallel::ParallelSweep<P, EnsembleStatus<T, B>, U, E> for ESS<T, B>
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
        self.sweep(status, config, |group, rng, evals, proposals, remaining| {
            let mut jobs: Vec<_> = group
                .group
                .active
                .iter()
                .map(|&index| SliceJob {
                    index,
                    rng: Rng::with_seed(rng.u64(..)),
                    bracket: None,
                })
                .collect();
            while !jobs.is_empty() {
                // Divide the remaining sweep allowance in walker order. Each
                // job spends only its share, regardless of thread scheduling.
                let share = *remaining / jobs.len();
                let extra = *remaining % jobs.len();
                let expanding = *remaining > 0;
                let batch = jobs
                    .into_iter()
                    .enumerate()
                    .map(|(order, job)| (job, share + usize::from(order < extra)))
                    .collect();
                let results = super::parallel::evaluate_group(
                    pool,
                    batch,
                    evals,
                    |(mut job, allowance), counts| {
                        let mut evaluate = |point: &Vector<T, B>| {
                            evaluate_proposal(&transformed, point, args, counts)
                        };
                        if job.bracket.is_none() {
                            job.bracket = group.start_bracket(job.index, &mut job.rng)?;
                        }
                        let mut unused = allowance;
                        if let Some(bracket) = &mut job.bracket {
                            if expanding
                                && !group.expand(job.index, bracket, &mut unused, &mut evaluate)?
                            {
                                return Ok((allowance - unused, SliceJobResult::Pending(job)));
                            }
                        }
                        let update =
                            group.sample(job.index, &mut job.rng, job.bracket, evaluate)?;
                        Ok((allowance - unused, SliceJobResult::Sampled(update)))
                    },
                )?;
                jobs = Vec::new();
                // Unused shares go to the suspended searches in the next round.
                for (used, result) in results {
                    *remaining -= used;
                    match result {
                        SliceJobResult::Sampled(update) => group.apply(update, proposals),
                        SliceJobResult::Pending(job) => jobs.push(job),
                    }
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{EvaluationBudget, MaxSteps};
    use crate::traits::StatusType;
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

    struct UniformPockets([(f64, f64); 3]);

    impl LogDensity for UniformPockets {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            let x = x.get(0);
            let inside = self
                .0
                .iter()
                .any(|(center, radius)| (x - center).abs() < *radius);
            Ok(if inside { 0.0 } else { f64::NEG_INFINITY })
        }
    }

    #[test]
    fn ess_adapts_exactly_the_configured_number_of_warmup_sweeps() {
        for (adaptive, scale) in [(0, 1.0), (1, 2.0), (2, 4.0)] {
            let mut sampler = ESS::<f64>::new(Some(42));
            let result = sampler
                .process_with_default_callbacks(
                    &UniformPockets([(0.0, 100.0); 3]),
                    &(),
                    ESSInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap(),
                    ESSConfig::default()
                        .with_sampling_plan(SamplingPlan::new(2, 3).unwrap())
                        .with_adaptive_steps(adaptive)
                        .with_max_shrink_steps(1)
                        .unwrap(),
                )
                .unwrap();
            assert_eq!(
                result.message.stop_reason(),
                Some(StopReason::SamplingComplete)
            );
            assert_eq!(sampler.direction_scale, scale);
            assert_eq!(result.sampling.retained_steps, [3, 4, 5]);
            assert_eq!(result.sampling.proposals[0].proposed, 5);
            assert_eq!(result.sampling.proposals[0].accepted, 5);
        }
    }

    #[test]
    fn ess_repeats_zero_direction_walkers_without_reevaluating_density() {
        let walkers = vec![[0.0].into(); 3];
        let mut sampler = ESS::<f64>::new(Some(42));
        let result = sampler
            .process(
                &StandardNormal,
                &(),
                ESSInit::new(walkers.clone()).unwrap(),
                ESSConfig::default().with_adaptive_steps(1),
                Callbacks::empty().with_terminator(MaxSteps(2)),
            )
            .unwrap();

        assert!(result.message.success());
        assert_eq!(result.evals.f(), walkers.len());
        assert_eq!(sampler.direction_scale, 1.0);
        assert_eq!(
            result.chain,
            walkers
                .into_iter()
                .map(|walker| vec![walker; 3])
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn budget_stop_discards_accepted_moves_and_preserves_adaptation() {
        let init = ESSInit::new(vec![[-1.0].into(), [0.0].into(), [1.0].into()]).unwrap();
        let config = ESSConfig::default()
            .with_adaptive_steps(5)
            .with_max_shrink_steps(1)
            .unwrap();
        let mut sampler = ESS::<f64>::new(Some(42));
        let mut status = EnsembleStatus::default();
        // The budget lets the first walker expand and accept, then blocks the
        // second walker's proposal after the shared expansion budget is spent.
        let budget = EvaluationBudget::new(5);
        let density = UniformPockets([(0.0, 100.0); 3]);
        let problem = budget.value_only(&density);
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
        assert_eq!(status.evals.f(), 5);
        assert_eq!(budget.attempted(), 5);
        assert_eq!(status.walkers, initial.walkers);
        assert_eq!(status.log_density, initial.log_density);
        assert_eq!(status.chain, initial.chain);
        assert_eq!(status.chain_steps, 0);
        assert_eq!(sampler.direction_scale, 1.0);
        assert_eq!(sampler.rng, initial_rng);
    }

    #[test]
    fn ess_shrink_limit_stops_without_retaining_out_of_slice_proposals() {
        let walkers = vec![[-1.0].into(), [0.0].into(), [1.0].into()];
        let result = ESS::<f64>::new(Some(42))
            .process(
                &UniformPockets([-1.0, 0.0, 1.0].map(|center| (center, 1e-6))),
                &(),
                ESSInit::new(walkers.clone()).unwrap(),
                ESSConfig::default().with_max_shrink_steps(1).unwrap(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        assert_eq!(
            result.chain,
            walkers
                .into_iter()
                .map(|walker| vec![walker])
                .collect::<Vec<_>>()
        );
        assert!(matches!(result.message.status_type, StatusType::Failed));
        assert_eq!(
            result.message.stop_reason(),
            Some(StopReason::SliceShrinkLimit)
        );
        assert_eq!(result.message.completed_steps(), Some(0));
        assert_eq!(
            result.message.text(),
            Some("ESS slice shrink limit reached")
        );
        assert_eq!(result.evals.f(), 6);
    }

    #[test]
    fn ess_shrink_limit_discards_an_earlier_walkers_move() {
        let walkers = vec![[-100.0].into(), [0.0].into(), [1.0].into()];
        let problem = UniformPockets([(-100.0, 3.0), (0.0, 1e-6), (1.0, 1e-6)]);
        let config = ESSConfig::default()
            .with_max_shrink_steps(1)
            .unwrap()
            .with_adaptive_steps(5);
        let init = ESSInit::new(walkers.clone()).unwrap();
        let mut sampler = ESS::<f64>::new(Some(42));
        let mut status = EnsembleStatus::default();
        sampler
            .initialize(&problem, &mut status, &(), &init, &config)
            .unwrap();
        sampler
            .step(0, &problem, &mut status, &(), &config)
            .unwrap();

        assert!(matches!(status.message.status_type, StatusType::Failed));
        // Three initial evaluations, two for the first walker, and one failed
        // shrink evaluation for the second after the expansion budget is spent.
        assert_eq!(status.evals.f(), 6);
        assert_eq!(status.walkers, walkers);
        assert_eq!(status.log_density, vec![0.0; 3]);
        assert_eq!(status.chain_steps, 0);
        assert_eq!(sampler.direction_scale, 1.0);
    }

    #[test]
    fn ess_shares_the_expansion_budget_and_reuses_accepted_density() {
        let walkers = vec![[-1.0].into(), [0.0].into(), [1.0].into()];
        let result = ESS::<f64>::new(Some(42))
            .process(
                &UniformPockets([(0.0, 100.0); 3]),
                &(),
                ESSInit::new(walkers).unwrap(),
                ESSConfig::default().with_max_shrink_steps(1).unwrap(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        assert!(result.message.success());
        assert_eq!(result.dimension, (3, 2, 1));
        // Three initial evaluations, one expansion for the sweep, and three
        // accepted samples whose evaluations are reused.
        assert_eq!(result.evals.f(), 7);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_ess_shares_the_expansion_budget_across_groups() {
        let init = ESSInit::new((0..8).map(|index| [f64::from(index)].into()).collect()).unwrap();
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            super::super::ParallelEnsemble::new(ESS::<f64>::new(Some(42)), &pool)
                .process(
                    &UniformPockets([(0.0, 100.0); 3]),
                    &(),
                    init.clone(),
                    ESSConfig::default().with_max_shrink_steps(1).unwrap(),
                    Callbacks::empty().with_terminator(MaxSteps(1)),
                )
                .unwrap()
        };
        let single = run(1);
        let parallel = run(4);
        assert!(parallel.message.success());
        assert_eq!(parallel.evals.f(), 17);
        assert_eq!(parallel.evals, single.evals);
        assert_eq!(parallel.chain, single.chain);
    }

    #[test]
    fn ess_resumes_expansion_without_rechecking_the_finished_boundary() {
        let mut walkers = vec![[0.0].into()];
        let mut densities = [0.0];
        let group = SliceGroup {
            group: ActiveGroup {
                active: vec![0],
                complement: vec![],
                walkers: &mut walkers,
                densities: &mut densities,
            },
            movement: ESSMove::Differential,
            global_model: None,
            deviations: OnceLock::new(),
            direction_scale: 1.0,
            width: 1.0,
            limit: 10,
        };
        let mut bracket = SliceBracket {
            direction: [1.0].into(),
            level: -1.0,
            left: -0.5,
            right: 0.5,
            stepping_left: true,
        };
        let mut checked = Vec::new();
        let mut evaluate = |point: &Vector| -> Result<f64, ProposalFailure<Infallible>> {
            let point = point.get(0);
            checked.push(point);
            Ok(if (0.0..2.0).contains(&point) {
                0.0
            } else {
                -2.0
            })
        };

        let mut allowance = 1;
        assert!(matches!(
            group.expand(0, &mut bracket, &mut allowance, &mut evaluate),
            Ok(false)
        ));
        assert_eq!(allowance, 0);

        let mut allowance = 2;
        assert!(matches!(
            group.expand(0, &mut bracket, &mut allowance, evaluate),
            Ok(true)
        ));
        assert_eq!(allowance, 1);
        assert_eq!(checked, [-0.5, 0.5, 1.5, 2.5]);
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
        let mut sampler = ESS::<f32, B>::new(Some(29));
        let result = sampler
            .process(
                &StandardNormal,
                &(),
                ESSInit::new(init).unwrap(),
                ESSConfig::<f32, B>::default(),
                Callbacks::empty().with_terminator(MaxSteps(100)),
            )
            .unwrap();
        assert_eq!(result.dimension, (8, 101, 2));
        assert!(result.evals.f() >= 808);
    }

    #[test]
    fn ess_retains_provider_native_f32_chain() {
        check_provider_native_f32_chain::<NalgebraProvider>();
        #[cfg(feature = "backend-faer")]
        check_provider_native_f32_chain::<crate::FaerProvider>();
    }

    #[test]
    fn ess_supports_weighted_moves_adaptation_and_sampled_storage() {
        let init: Vec<Vector> = (0..8)
            .map(|index| Vector::from_vec(vec![index as f64 * 0.1, index as f64 * -0.05]))
            .collect();
        let names = vec!["x".to_string(), "y".to_string()];
        let config = ESSConfig::default()
            .with_parameter_names(["x", "y"])
            .with_max_shrink_steps(100)
            .unwrap()
            .with_moves([
                ESSMove::differential(0.4),
                ESSMove::gaussian(0.4),
                ESSMove::global(0.2),
            ])
            .unwrap()
            .with_adaptive_steps(5)
            .with_chain_storage(ChainStorageMode::Sampled {
                keep_every: 2,
                max_samples: Some(4),
            });
        let result = ESS::<f64>::new(Some(11))
            .process(
                &StandardNormal,
                &(),
                ESSInit::new(init).unwrap(),
                config,
                Callbacks::empty().with_terminator(MaxSteps(20)),
            )
            .unwrap();
        assert!(result.message.success());
        assert_eq!(result.parameter_names, Some(names));
        assert!(result.chain.iter().all(|chain| chain.len() <= 4));
    }

    #[test]
    fn dpgm_recovers_two_separated_components() {
        let mut data = nalgebra::DMatrix::zeros(80, 2);
        let mut rng = Rng::with_seed(5);
        for row in 0..80 {
            let center = if row < 40 { -4.0 } else { 4.0 };
            data[(row, 0)] = center + 0.15 * sample_standard_normal::<f64>(&mut rng);
            data[(row, 1)] = center + 0.15 * sample_standard_normal::<f64>(&mut rng);
        }
        let model = dpgm::fit(2, &data, &mut Rng::with_seed(7)).unwrap();
        assert_eq!(model.labels.len(), 80);
        assert_eq!(model.means.len(), 2);
        assert_eq!(model.covariances.len(), 2);
        let mut centers = model.means.iter().map(|mean| mean[0]).collect::<Vec<_>>();
        centers.sort_by(f64::total_cmp);
        assert!(centers[0] < -3.0);
        assert!(centers[1] > 3.0);
    }

    #[test]
    fn ess_initialization_reports_invalid_ensembles() {
        assert!(ESSInit::<f64>::new(vec![[0.0].into(), [1.0].into()]).is_err());
        assert!(ESSInit::<f64>::new(vec![[0.0].into(), [1.0].into(), [0.0, 1.0].into(),]).is_err());
    }
}
