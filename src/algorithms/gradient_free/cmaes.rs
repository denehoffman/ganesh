//! Scalar- and linear-algebra-generic full-covariance CMA-ES.

use crate::algorithms::{gradient_free::GradientFreeStatus, stop_on_evaluation_limit};
use crate::core::utils::sample_standard_normal;
use crate::core::{
    Callbacks, LinearAlgebra, Matrix, MaxSteps, MinimizationSummary, NalgebraProvider,
    RandomScalar, SymmetricEigen, Vector,
};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::{
    Algorithm, CostFunction, Status, StopReason, SupportsParameterNames, Terminator, Transform,
    TransformedProblem,
};
use fastrand::Rng;
use std::collections::VecDeque;
use std::{marker::PhantomData, ops::ControlFlow};

mod batched;
pub use batched::BatchedCMAES;

#[derive(Clone, Debug)]
struct Candidate<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    x: Vector<T, B>,
    y: Vector<T, B>,
    fx: T,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> SupportsParameterNames for CMAESConfig<T, B> {
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

/// Configuration for linear-algebra-generic CMA-ES.
pub struct CMAESConfig<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Population size; zero selects the standard logarithmic default.
    population_size: usize,
    /// Initial global step size.
    initial_sigma: T,
    /// Optional names for the optimized parameters.
    parameter_names: Option<Vec<String>>,
    /// Optional coordinate transform.
    transform: Option<Box<dyn Transform<T, B>>>,
}

impl<T, B> Default for CMAESConfig<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            population_size: 0,
            initial_sigma: T::literal(0.5),
            parameter_names: None,
            transform: None,
        }
    }
}

impl<T, B> CMAESConfig<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Create a configuration with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the offspring population size.
    pub fn with_population_size(mut self, population_size: usize) -> GaneshResult<Self> {
        if population_size < 2 {
            return Err(GaneshError::ConfigError(
                "CMA-ES population size must be at least 2".to_string(),
            ));
        }
        self.population_size = population_size;
        Ok(self)
    }

    /// Set the initial global step size.
    pub fn with_initial_sigma(mut self, sigma: T) -> GaneshResult<Self> {
        if !sigma.is_finite() || sigma <= T::zero() {
            return Err(GaneshError::ConfigError(
                "CMA-ES sigma must be finite and greater than 0".to_string(),
            ));
        }
        self.initial_sigma = sigma;
        Ok(self)
    }

    fn population_size(&self, dimension: usize) -> usize {
        if self.population_size == 0 {
            4 + (3.0 * (dimension as f64).ln()).floor() as usize
        } else {
            self.population_size.max(2)
        }
    }

    /// Configure a coordinate transform or smooth bounds.
    pub fn with_transform<X>(mut self, transform: X) -> Self
    where
        X: Transform<T, B> + 'static,
    {
        self.transform = Some(Box::new(transform));
        self
    }
}

/// Terminates [`CMAES`] when its effective global step becomes sufficiently small.
#[derive(Clone, Copy)]
pub struct CMAESSigmaTerminator<T: RandomScalar = f64> {
    /// Absolute effective-step tolerance.
    pub eps_abs: T,
}
impl<T: RandomScalar> Default for CMAESSigmaTerminator<T> {
    fn default() -> Self {
        Self {
            eps_abs: T::literal(1e-10),
        }
    }
}

/// Terminates when a principal-axis perturbation no longer changes the mean.
#[derive(Clone, Copy, Default)]
pub struct CMAESNoEffectAxisTerminator;
/// Terminates when a coordinate perturbation no longer changes the mean.
#[derive(Clone, Copy, Default)]
pub struct CMAESNoEffectCoordTerminator;

/// Terminates when the covariance condition number is too large.
#[derive(Clone, Copy)]
pub struct CMAESConditionCovTerminator<T: RandomScalar = f64> {
    /// Maximum covariance condition number.
    pub max_condition: T,
}
impl<T: RandomScalar> Default for CMAESConditionCovTerminator<T> {
    fn default() -> Self {
        Self {
            max_condition: T::literal(1e14),
        }
    }
}

/// Terminates when the recent best values are exactly equal.
#[derive(Clone, Copy, Default)]
pub struct CMAESEqualFunValuesTerminator;
/// Terminates when recent best and median histories stagnate.
#[derive(Clone, Copy, Default)]
pub struct CMAESStagnationTerminator;

/// Terminates when the coordinate scale grows too far beyond its initial value.
#[derive(Clone, Copy)]
pub struct CMAESTolXUpTerminator<T: RandomScalar = f64> {
    /// Maximum growth relative to the initial sigma.
    pub max_growth: T,
}
impl<T: RandomScalar> Default for CMAESTolXUpTerminator<T> {
    fn default() -> Self {
        Self {
            max_growth: T::literal(1e4),
        }
    }
}

/// Terminates when the recent function-value range is sufficiently small.
#[derive(Clone, Copy)]
pub struct CMAESTolFunTerminator<T: RandomScalar = f64> {
    /// Absolute recent-fitness tolerance.
    pub eps_abs: T,
}
impl<T: RandomScalar> Default for CMAESTolFunTerminator<T> {
    fn default() -> Self {
        Self {
            eps_abs: T::literal(1e-12),
        }
    }
}

/// Terminates when coordinate deviations and the covariance path are sufficiently small.
#[derive(Clone, Copy)]
pub struct CMAESTolXTerminator<T: RandomScalar = f64> {
    /// Absolute coordinate tolerance; zero selects `1e-12 * initial_sigma`.
    pub eps_abs: T,
}
impl<T: RandomScalar> Default for CMAESTolXTerminator<T> {
    fn default() -> Self {
        Self { eps_abs: T::zero() }
    }
}

/// Scalar- and linear-algebra-generic covariance-matrix adaptation evolution strategy.
///
/// If the [evaluation budget](crate::core::EvaluationBudget) runs out partway through a
/// generation, CMA-ES returns the best fit through the last completed generation with
/// [`StopReason::EvaluationLimit`], while still counting the calls made in the interrupted
/// generation. The run returns an error if the budget blocks the initial evaluation.
///
/// # References
///
/// - [Hansen and Ostermeier (2001)](https://doi.org/10.1162/106365601750190398) — Covariance matrix adaptation.
/// - [Hansen et al. (2003)](https://doi.org/10.1162/106365603321828970) — The rank-μ covariance update.
/// - [Jastrebski and Arnold (2006)](https://doi.org/10.1109/CEC.2006.1688662) — Active covariance adaptation using unsuccessful candidates.
/// - [Hansen (2016), Appendix A](https://arxiv.org/abs/1604.00772) — The signed-weight covariance update equations.
#[derive(Clone, Debug)]
pub struct CMAES<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    rng: Rng,
    mean: Vector<T, B>,
    covariance: Matrix<T, B>,
    path_c: Vector<T, B>,
    path_sigma: Vector<T, B>,
    sigma: T,
    weights: Vec<T>,
    mu_eff: T,
    generation: usize,
    population_size: usize,
    initial_sigma: T,
    best_history: VecDeque<T>,
    median_history: VecDeque<T>,
    recent_generation_values: Vec<T>,
    best_x: Vector<T, B>,
    best_fx: T,
    _provider: PhantomData<B>,
}

impl<T, B> CMAES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Construct with an optional deterministic seed.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            rng: seed.map_or_else(Rng::new, Rng::with_seed),
            mean: Vector::zeros(0),
            covariance: Matrix::zeros(0, 0),
            path_c: Vector::zeros(0),
            path_sigma: Vector::zeros(0),
            sigma: T::one(),
            weights: Vec::new(),
            mu_eff: T::one(),
            generation: 0,
            population_size: 0,
            initial_sigma: T::one(),
            best_history: VecDeque::new(),
            median_history: VecDeque::new(),
            recent_generation_values: Vec::new(),
            best_x: Vector::zeros(0),
            best_fx: T::infinity(),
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

    /// Current sampling covariance in internal coordinates, after initialization.
    pub fn search_covariance(&self) -> Option<Matrix<T, B>> {
        (self.covariance.rows() > 0).then(|| self.covariance.scale(self.sigma * self.sigma))
    }

    fn outer(left: &Vector<T, B>, right: &Vector<T, B>) -> Matrix<T, B> {
        let mut matrix = Matrix::zeros(left.len(), right.len());
        for row in 0..left.len() {
            for column in 0..right.len() {
                matrix.set(row, column, left.get(row) * right.get(column));
            }
        }
        matrix
    }

    fn parameters(&self, dimension: usize) -> (T, T, T, T, T, T) {
        let n = T::literal(dimension as f64);
        let one = T::one();
        let cc = (T::literal(4.0) + self.mu_eff / n)
            / (n + T::literal(4.0) + T::literal(2.0) * self.mu_eff / n);
        let cs = (self.mu_eff + T::literal(2.0)) / (n + self.mu_eff + T::literal(5.0));
        let c1 = T::literal(2.0) / ((n + T::literal(1.3)).powi(2) + self.mu_eff);
        let cmu_candidate = T::literal(2.0) * (self.mu_eff - T::literal(2.0) + one / self.mu_eff)
            / ((n + T::literal(2.0)).powi(2) + self.mu_eff);
        let cmu = if cmu_candidate < one - c1 {
            cmu_candidate
        } else {
            one - c1
        };
        let damping_extra = ((self.mu_eff - one) / (n + one)).sqrt() - one;
        let damping = one
            + T::literal(2.0)
                * if damping_extra > T::zero() {
                    damping_extra
                } else {
                    T::zero()
                }
            + cs;
        let chi = n.sqrt() * (one - one / (T::literal(4.0) * n) + one / (T::literal(21.0) * n * n));
        (cc, cs, c1, cmu, damping, chi)
    }

    fn equal_fun_values_window(&self) -> usize {
        10 + (30.0 * self.mean.len() as f64 / self.population_size.max(1) as f64).ceil() as usize
    }

    fn stagnation_window(&self) -> usize {
        let minimum = 120
            + (30.0 * self.mean.len() as f64 / self.population_size.max(1) as f64).ceil() as usize;
        let proportional = (self.generation as f64 * 0.2).ceil() as usize;
        proportional.max(minimum).min(20_000)
    }

    fn record_generation_history(&mut self, population: &[Candidate<T, B>]) {
        self.best_history.push_back(population[0].fx);
        self.median_history
            .push_back(population[population.len() / 2].fx);
        self.recent_generation_values = population.iter().map(|candidate| candidate.fx).collect();
        let history_limit = self.equal_fun_values_window().max(self.stagnation_window());
        while self.best_history.len() > history_limit {
            self.best_history.pop_front();
        }
        while self.median_history.len() > self.stagnation_window() {
            self.median_history.pop_front();
        }
    }

    fn median(values: &[T]) -> T {
        let mut sorted = values.to_vec();
        sorted.sort_by(|left, right| left.total_cmp(right));
        let middle = sorted.len() / 2;
        if sorted.len().is_multiple_of(2) {
            (sorted[middle - 1] + sorted[middle]) / T::literal(2.0)
        } else {
            sorted[middle]
        }
    }

    fn equal_fun_values(&self) -> bool {
        let equal_window = self.equal_fun_values_window();
        if self.best_history.len() < equal_window {
            return false;
        }
        let (minimum, maximum) = self
            .best_history
            .iter()
            .rev()
            .take(equal_window)
            .copied()
            .fold(
                (T::infinity(), -T::infinity()),
                |(minimum, maximum), value| {
                    (
                        if value < minimum { value } else { minimum },
                        if value > maximum { value } else { maximum },
                    )
                },
            );
        maximum.total_cmp(&minimum).is_eq()
    }

    fn stagnated(&self) -> bool {
        let window = self.stagnation_window();
        if self.best_history.len() < window || self.median_history.len() < window {
            return false;
        }
        let section = (window as f64 * 0.3).ceil() as usize;
        let best: Vec<T> = self
            .best_history
            .iter()
            .rev()
            .take(window)
            .copied()
            .collect();
        let median: Vec<T> = self
            .median_history
            .iter()
            .rev()
            .take(window)
            .copied()
            .collect();
        Self::median(&best[..section]) >= Self::median(&best[(window - section)..])
            && Self::median(&median[..section]) >= Self::median(&median[(window - section)..])
    }

    fn tol_fun(&self, tolerance: T) -> bool {
        let window = self.equal_fun_values_window();
        if self.best_history.len() < window || self.recent_generation_values.is_empty() {
            return false;
        }
        let (minimum, maximum) = self
            .recent_generation_values
            .iter()
            .copied()
            .chain(self.best_history.iter().rev().take(window).copied())
            .fold(
                (T::infinity(), -T::infinity()),
                |(minimum, maximum), value| {
                    (
                        if value < minimum { value } else { minimum },
                        if value > maximum { value } else { maximum },
                    )
                },
            );
        maximum - minimum < tolerance
    }

    fn tol_x(&self, tolerance: T) -> bool {
        let coordinates_small = (0..self.mean.len()).all(|index| {
            let variance = self.covariance.get(index, index);
            self.sigma
                * (if variance > T::zero() {
                    variance
                } else {
                    T::zero()
                })
                .sqrt()
                < tolerance
        });
        let path_small =
            (0..self.mean.len()).all(|index| self.sigma * self.path_c.get(index).abs() < tolerance);
        coordinates_small && path_small
    }

    fn eigensystem(&self) -> Option<(Vector<T, B>, Matrix<T, B>)>
    where
        B: SymmetricEigen<T>,
    {
        self.covariance.symmetric_eigen()
    }
}

trait CmaesState<T: RandomScalar, B: LinearAlgebra<T>> {
    fn cmaes(&self) -> &CMAES<T, B>;
}

impl<T: RandomScalar, B: LinearAlgebra<T>> CmaesState<T, B> for CMAES<T, B> {
    fn cmaes(&self) -> &Self {
        self
    }
}

macro_rules! cmaes_history_terminator {
    ($terminator:ty, |$algorithm:ident, $this:ident| $condition:expr, $message:literal, $reason:expr) => {
        impl<A, T, B, P, U, E> Terminator<A, P, GradientFreeStatus<T, B>, U, E, CMAESConfig<T, B>>
            for $terminator
        where
            T: RandomScalar,
            B: LinearAlgebra<T> + SymmetricEigen<T>,
            A: Algorithm<P, GradientFreeStatus<T, B>, U, E, Config = CMAESConfig<T, B>>
                + CmaesState<T, B>,
        {
            fn check_for_termination(
                &mut self,
                _current_step: usize,
                algorithm: &mut A,
                _problem: &P,
                status: &mut GradientFreeStatus<T, B>,
                _args: &U,
                _config: &CMAESConfig<T, B>,
            ) -> ControlFlow<()> {
                let $algorithm = algorithm.cmaes();
                let $this = self;
                if $condition {
                    status.message.succeed_with_message($message);
                    status.message.set_stop_reason($reason);
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            }
        }
    };
}

cmaes_history_terminator!(
    CMAESEqualFunValuesTerminator,
    |algorithm, _this| algorithm.equal_fun_values(),
    "EQUAL FUNCTION VALUES",
    StopReason::Stagnation
);
cmaes_history_terminator!(
    CMAESStagnationTerminator,
    |algorithm, _this| algorithm.stagnated(),
    "STAGNATION",
    StopReason::Stagnation
);
cmaes_history_terminator!(
    CMAESTolFunTerminator<T>,
    |algorithm, this| algorithm.tol_fun(this.eps_abs),
    "TOL FUN",
    StopReason::Converged
);
cmaes_history_terminator!(
    CMAESTolXTerminator<T>,
    |algorithm, this| {
        let tolerance = if this.eps_abs > T::zero() {
            this.eps_abs
        } else {
            T::literal(1e-12) * algorithm.initial_sigma
        };
        algorithm.tol_x(tolerance)
    },
    "TOL X",
    StopReason::Converged
);

impl<A, T, B, P, U, E> Terminator<A, P, GradientFreeStatus<T, B>, U, E, CMAESConfig<T, B>>
    for CMAESSigmaTerminator<T>
where
    T: RandomScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    A: Algorithm<P, GradientFreeStatus<T, B>, U, E, Config = CMAESConfig<T, B>> + CmaesState<T, B>,
{
    fn check_for_termination(
        &mut self,
        _: usize,
        algorithm: &mut A,
        _: &P,
        status: &mut GradientFreeStatus<T, B>,
        _: &U,
        _: &CMAESConfig<T, B>,
    ) -> ControlFlow<()> {
        let algorithm = algorithm.cmaes();
        let Some((values, _)) = algorithm.eigensystem() else {
            return ControlFlow::Continue(());
        };
        let maximum = (0..values.len()).fold(T::zero(), |max, index| {
            if values.get(index) > max {
                values.get(index)
            } else {
                max
            }
        });
        if algorithm.sigma * maximum.sqrt() <= self.eps_abs {
            status
                .set_message()
                .succeed_with_message("SIGMA WITHIN TOLERANCE");
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

impl<A, T, B, P, U, E> Terminator<A, P, GradientFreeStatus<T, B>, U, E, CMAESConfig<T, B>>
    for CMAESConditionCovTerminator<T>
where
    T: RandomScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    A: Algorithm<P, GradientFreeStatus<T, B>, U, E, Config = CMAESConfig<T, B>> + CmaesState<T, B>,
{
    fn check_for_termination(
        &mut self,
        _: usize,
        algorithm: &mut A,
        _: &P,
        status: &mut GradientFreeStatus<T, B>,
        _: &U,
        _: &CMAESConfig<T, B>,
    ) -> ControlFlow<()> {
        let algorithm = algorithm.cmaes();
        let Some((values, _)) = algorithm.eigensystem() else {
            return ControlFlow::Continue(());
        };
        let (minimum, maximum) =
            (0..values.len()).fold((T::infinity(), T::zero()), |(min, max), index| {
                let value = values.get(index);
                (
                    if value < min { value } else { min },
                    if value > max { value } else { max },
                )
            });
        if minimum <= T::epsilon() || maximum / minimum > self.max_condition {
            status
                .set_message()
                .succeed_with_message("CONDITION COVARIANCE");
            status.message.set_stop_reason(StopReason::NumericalFailure);
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

impl<A, T, B, P, U, E> Terminator<A, P, GradientFreeStatus<T, B>, U, E, CMAESConfig<T, B>>
    for CMAESTolXUpTerminator<T>
where
    T: RandomScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    A: Algorithm<P, GradientFreeStatus<T, B>, U, E, Config = CMAESConfig<T, B>> + CmaesState<T, B>,
{
    fn check_for_termination(
        &mut self,
        _: usize,
        algorithm: &mut A,
        _: &P,
        status: &mut GradientFreeStatus<T, B>,
        _: &U,
        _: &CMAESConfig<T, B>,
    ) -> ControlFlow<()> {
        let algorithm = algorithm.cmaes();
        let Some((values, _)) = algorithm.eigensystem() else {
            return ControlFlow::Continue(());
        };
        let maximum = (0..values.len()).fold(T::zero(), |max, index| {
            if values.get(index) > max {
                values.get(index)
            } else {
                max
            }
        });
        if algorithm.sigma * maximum.sqrt() > self.max_growth * algorithm.initial_sigma {
            status.set_message().succeed_with_message("TOL X UP");
            status.message.set_stop_reason(StopReason::NumericalFailure);
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

impl<A, T, B, P, U, E> Terminator<A, P, GradientFreeStatus<T, B>, U, E, CMAESConfig<T, B>>
    for CMAESNoEffectAxisTerminator
where
    T: RandomScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    A: Algorithm<P, GradientFreeStatus<T, B>, U, E, Config = CMAESConfig<T, B>> + CmaesState<T, B>,
{
    fn check_for_termination(
        &mut self,
        _: usize,
        algorithm: &mut A,
        _: &P,
        status: &mut GradientFreeStatus<T, B>,
        _: &U,
        _: &CMAESConfig<T, B>,
    ) -> ControlFlow<()> {
        let algorithm = algorithm.cmaes();
        let Some((values, vectors)) = algorithm.eigensystem() else {
            return ControlFlow::Continue(());
        };
        for axis in 0..algorithm.mean.len() {
            let variance = if values.get(axis) > T::zero() {
                values.get(axis)
            } else {
                T::zero()
            };
            let unchanged = (0..algorithm.mean.len()).all(|coordinate| {
                algorithm.mean.get(coordinate)
                    + T::literal(0.1)
                        * algorithm.sigma
                        * variance.sqrt()
                        * vectors.get(coordinate, axis)
                    == algorithm.mean.get(coordinate)
            });
            if unchanged {
                status.set_message().succeed_with_message("NO EFFECT AXIS");
                status.message.set_stop_reason(StopReason::Stagnation);
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    }
}

impl<A, T, B, P, U, E> Terminator<A, P, GradientFreeStatus<T, B>, U, E, CMAESConfig<T, B>>
    for CMAESNoEffectCoordTerminator
where
    T: RandomScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    A: Algorithm<P, GradientFreeStatus<T, B>, U, E, Config = CMAESConfig<T, B>> + CmaesState<T, B>,
{
    fn check_for_termination(
        &mut self,
        _: usize,
        algorithm: &mut A,
        _: &P,
        status: &mut GradientFreeStatus<T, B>,
        _: &U,
        _: &CMAESConfig<T, B>,
    ) -> ControlFlow<()> {
        let algorithm = algorithm.cmaes();
        for coordinate in 0..algorithm.mean.len() {
            let variance = algorithm.covariance.get(coordinate, coordinate);
            let variance = if variance > T::zero() {
                variance
            } else {
                T::zero()
            };
            if algorithm.mean.get(coordinate) + T::literal(0.2) * algorithm.sigma * variance.sqrt()
                == algorithm.mean.get(coordinate)
            {
                status.set_message().succeed_with_message("NO EFFECT COORD");
                status.message.set_stop_reason(StopReason::Stagnation);
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    }
}

impl<T, B> Default for CMAES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self::new(Some(0))
    }
}

impl<T, B> CMAES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn initialize_search(&mut self, position: Vector<T, B>, config: &CMAESConfig<T, B>) {
        self.mean = position;
        let dimension = self.mean.len();
        self.covariance = Matrix::identity(dimension);
        self.path_c = Vector::zeros(dimension);
        self.path_sigma = Vector::zeros(dimension);
        self.sigma = config.initial_sigma;
        self.initial_sigma = config.initial_sigma;
        self.generation = 0;
        let lambda = config.population_size(dimension);
        self.population_size = lambda;
        self.best_history.clear();
        self.median_history.clear();
        self.recent_generation_values.clear();
        let raw_weights = (0..lambda)
            .map(|index| T::literal((((lambda + 1) as f64) / 2.0).ln() - ((index + 1) as f64).ln()))
            .collect::<Vec<_>>();
        let positive_sum = raw_weights
            .iter()
            .copied()
            .filter(|weight| *weight > T::zero())
            .fold(T::zero(), |sum, weight| sum + weight);
        let negative_sum = raw_weights
            .iter()
            .copied()
            .filter(|weight| *weight < T::zero())
            .fold(T::zero(), |sum, weight| sum + weight.abs());
        let positive_weights = raw_weights
            .iter()
            .copied()
            .filter(|weight| *weight > T::zero())
            .map(|weight| weight / positive_sum)
            .collect::<Vec<_>>();
        self.mu_eff = T::one()
            / positive_weights
                .iter()
                .copied()
                .map(|weight| weight * weight)
                .fold(T::zero(), |sum, value| sum + value);
        let negative_weights = raw_weights
            .iter()
            .copied()
            .filter(|weight| *weight < T::zero())
            .map(|weight| weight / negative_sum)
            .collect::<Vec<_>>();
        let mu_eff_minus = if negative_weights.is_empty() {
            T::zero()
        } else {
            T::one()
                / negative_weights
                    .iter()
                    .copied()
                    .map(|weight| weight * weight)
                    .fold(T::zero(), |sum, value| sum + value)
        };
        let (_, _, c1, cmu, _, _) = self.parameters(dimension);
        let n = T::literal(dimension as f64);
        let alpha_mu_minus = T::one() + c1 / cmu;
        let alpha_mu_eff_minus =
            T::one() + T::literal(2.0) * mu_eff_minus / (self.mu_eff + T::literal(2.0));
        let alpha_posdef = (T::one() - c1 - cmu) / (n * cmu);
        let negative_scale = [alpha_mu_minus, alpha_mu_eff_minus, alpha_posdef]
            .into_iter()
            .fold(
                T::infinity(),
                |minimum, value| if value < minimum { value } else { minimum },
            );
        self.weights = raw_weights
            .into_iter()
            .map(|weight| {
                if weight >= T::zero() {
                    weight / positive_sum
                } else {
                    negative_scale * weight / negative_sum
                }
            })
            .collect();
        self.best_x = self.mean.clone();
    }

    fn sampling_basis(
        &self,
        status: &mut GradientFreeStatus<T, B>,
    ) -> Option<(Vector<T, B>, Matrix<T, B>)>
    where
        B: SymmetricEigen<T>,
    {
        let dimension = self.mean.len();
        let Some((eigenvalues, eigenvectors)) = self.covariance.symmetric_eigen() else {
            status
                .set_message()
                .fail_with_message("COVARIANCE EIGENDECOMPOSITION FAILED");
            status.message.set_stop_reason(StopReason::NumericalFailure);
            return None;
        };
        let clamped: Vector<T, B> = Vector::from_vec(
            (0..dimension)
                .map(|index| {
                    let value = eigenvalues.get(index);
                    if value > T::epsilon() {
                        value
                    } else {
                        T::epsilon()
                    }
                })
                .collect(),
        );
        Some((clamped, eigenvectors))
    }

    #[inline]
    fn sample_candidate(
        mean: &Vector<T, B>,
        sigma: T,
        clamped: &Vector<T, B>,
        eigenvectors: &Matrix<T, B>,
        rng: &mut Rng,
    ) -> (Vector<T, B>, Vector<T, B>) {
        let scaled: Vector<T, B> = Vector::from_vec(
            (0..mean.len())
                .map(|index| sample_standard_normal::<T>(rng) * clamped.get(index).sqrt())
                .collect(),
        );
        let y = eigenvectors.mul_vec(&scaled);
        let x = mean.add_scaled(&y, sigma);
        (x, y)
    }

    fn update_generation(
        &mut self,
        population: &mut [Candidate<T, B>],
        clamped: &Vector<T, B>,
        eigenvectors: &Matrix<T, B>,
    ) where
        B: SymmetricEigen<T>,
    {
        let dimension = self.mean.len();
        population.sort_by(|left, right| left.fx.total_cmp(&right.fx));
        self.record_generation_history(population);
        if population[0].fx < self.best_fx {
            self.best_fx = population[0].fx;
            self.best_x = population[0].x.clone();
        }
        let old_mean = self.mean.clone();
        let mut y_weighted = Vector::zeros(dimension);
        for (candidate, weight) in population.iter().zip(&self.weights) {
            if *weight <= T::zero() {
                break;
            }
            y_weighted = y_weighted.add_scaled(&candidate.y, *weight);
        }
        self.mean = old_mean.add_scaled(&y_weighted, self.sigma);
        let coordinates = eigenvectors.transpose().mul_vec(&y_weighted);
        let inverse_scaled = Vector::from_vec(
            (0..dimension)
                .map(|index| coordinates.get(index) / clamped.get(index).sqrt())
                .collect(),
        );
        let inverse_sqrt_y = eigenvectors.mul_vec(&inverse_scaled);
        let (cc, cs, c1, cmu, damping, chi) = self.parameters(dimension);
        let path_sigma_scale = (cs * (T::literal(2.0) - cs) * self.mu_eff).sqrt();
        self.path_sigma = self
            .path_sigma
            .scale(T::one() - cs)
            .add_scaled(&inverse_sqrt_y, path_sigma_scale);
        let decay_exponent =
            i32::try_from(self.generation.saturating_add(1).saturating_mul(2)).unwrap_or(i32::MAX);
        let decay = (T::one() - cs).powi(decay_exponent);
        let normalized_path = self.path_sigma.norm() / (T::one() - decay).sqrt() / chi;
        let h_sigma = normalized_path
            < T::literal(1.4) + T::literal(2.0) / (T::literal(dimension as f64) + T::one());
        self.path_c = self.path_c.scale(T::one() - cc);
        if h_sigma {
            self.path_c = self.path_c.add_scaled(
                &y_weighted,
                (cc * (T::literal(2.0) - cc) * self.mu_eff).sqrt(),
            );
        }
        let old_covariance = self.covariance.clone();
        let h_correction = if h_sigma {
            T::zero()
        } else {
            cc * (T::literal(2.0) - cc)
        };
        let covariance_decay = old_covariance.scale(T::one() - c1 - cmu + c1 * h_correction);
        let rank_one = Self::outer(&self.path_c, &self.path_c).scale(c1);
        self.covariance = &covariance_decay + &rank_one;
        for (candidate, weight) in population.iter().zip(&self.weights) {
            let mut covariance_weight = *weight;
            if covariance_weight < T::zero() {
                let coordinates = eigenvectors.transpose().mul_vec(&candidate.y);
                let norm_squared = (0..dimension).fold(T::zero(), |sum, index| {
                    sum + coordinates.get(index).powi(2) / clamped.get(index)
                });
                if norm_squared > T::epsilon() {
                    covariance_weight =
                        covariance_weight * T::literal(dimension as f64) / norm_squared;
                }
            }
            let contribution =
                Self::outer(&candidate.y, &candidate.y).scale(cmu * covariance_weight);
            self.covariance = &self.covariance + &contribution;
        }
        self.sigma =
            self.sigma * ((cs / damping) * (self.path_sigma.norm() / chi - T::one())).exp();
        self.generation += 1;
        if let Some((values, vectors)) = self.covariance.symmetric_eigen() {
            let mut diagonal = Matrix::zeros(dimension, dimension);
            for index in 0..dimension {
                let value = values.get(index);
                diagonal.set(
                    index,
                    index,
                    if value > T::epsilon() {
                        value
                    } else {
                        T::epsilon()
                    },
                );
            }
            self.covariance = vectors.mul_mat(&diagonal).mul_mat(&vectors.transpose());
        }
    }

    fn reset_search(&mut self) {
        self.mean = Vector::zeros(0);
        self.covariance = Matrix::zeros(0, 0);
        self.path_c = Vector::zeros(0);
        self.path_sigma = Vector::zeros(0);
        self.sigma = T::one();
        self.initial_sigma = T::one();
        self.population_size = 0;
        self.generation = 0;
        self.weights.clear();
        self.best_history.clear();
        self.median_history.clear();
        self.recent_generation_values.clear();
        self.best_x = Vector::zeros(0);
        self.best_fx = T::infinity();
    }
}

impl<T, B, P, U, E> Algorithm<P, GradientFreeStatus<T, B>, U, E> for CMAES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    P: CostFunction<T, B, U, E>,
{
    type Summary = MinimizationSummary<T, B>;
    type Config = CMAESConfig<T, B>;
    type Init = Vector<T, B>;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut GradientFreeStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let position = match transformed.initial_position(init) {
            Ok(position) => position,
            Err(error) => {
                status.reject_initial_geometry(init, error);
                return Ok(());
            }
        };
        self.initialize_search(position, config);
        self.best_fx = transformed.evaluate(&self.mean, args)?;
        status.evals.record_f();
        status.initialize(init.clone(), self.best_fx);
        Ok(())
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut GradientFreeStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let Some((clamped, eigenvectors)) = self.sampling_basis(status) else {
            return Ok(());
        };
        let lambda = config.population_size(self.mean.len());
        let mut population = Vec::with_capacity(lambda);
        for _ in 0..lambda {
            let (x, y) = Self::sample_candidate(
                &self.mean,
                self.sigma,
                &clamped,
                &eigenvectors,
                &mut self.rng,
            );
            let fx = match transformed.evaluate(&x, args) {
                Ok(value) => value,
                Err(error) => return stop_on_evaluation_limit(status, problem, error),
            };
            status.evals.record_f();
            population.push(Candidate { x, y, fx });
        }
        self.update_generation(&mut population, &clamped, &eigenvectors);
        status.set_position(transformed.to_external(&self.best_x), self.best_fx);
        Ok(())
    }

    fn summarize(
        &self,
        _current_step: usize,
        _problem: &P,
        status: &GradientFreeStatus<T, B>,
        _args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<Self::Summary, E> {
        Ok(status.to_summary(
            init,
            config.parameter_names.as_deref(),
            config.transform.as_deref(),
        ))
    }

    fn reset(&mut self) {
        self.reset_search();
    }

    fn default_callbacks() -> Callbacks<Self, P, GradientFreeStatus<T, B>, U, E, Self::Config> {
        default_cmaes_callbacks()
    }
}

fn default_cmaes_callbacks<A, T, B, P, U, E>(
) -> Callbacks<A, P, GradientFreeStatus<T, B>, U, E, CMAESConfig<T, B>>
where
    T: RandomScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    A: Algorithm<P, GradientFreeStatus<T, B>, U, E, Config = CMAESConfig<T, B>> + CmaesState<T, B>,
{
    Callbacks::empty()
        .with_terminator(CMAESSigmaTerminator::default())
        .with_terminator(CMAESNoEffectAxisTerminator)
        .with_terminator(CMAESNoEffectCoordTerminator)
        .with_terminator(CMAESConditionCovTerminator::default())
        .with_terminator(CMAESEqualFunValuesTerminator)
        .with_terminator(CMAESStagnationTerminator)
        .with_terminator(CMAESTolXUpTerminator::default())
        .with_terminator(CMAESTolFunTerminator::default())
        .with_terminator(CMAESTolXTerminator::default())
        .with_terminator(MaxSteps::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{EvalCounts, EvaluationBudget};
    use crate::test_functions::Rosenbrock;
    use crate::traits::Bounds;
    use std::convert::Infallible;

    struct Flat;

    impl<T, B> CostFunction<T, B> for Flat
    where
        T: RandomScalar,
        B: LinearAlgebra<T>,
    {
        fn evaluate(&self, _x: &Vector<T, B>, _: &()) -> Result<T, Infallible> {
            Ok(T::one())
        }
    }

    #[test]
    fn interrupted_generation_preserves_the_fit_and_sampling_distribution() {
        let problem = Rosenbrock { n: 2 };
        let config = || CMAESConfig::default().with_population_size(4).unwrap();
        let mut reference = CMAES::<f64>::new(Some(31));
        let accepted = reference
            .process(
                &problem,
                &(),
                [-1.2, 1.0],
                config(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();

        // One starting value, four completed candidates, and two more before the stop.
        let budget = EvaluationBudget::new(7);
        let mut solver = CMAES::<f64>::new(Some(31));
        let fit = solver
            .process(
                &budget.value_only(&problem),
                &(),
                [-1.2, 1.0],
                config(),
                Callbacks::empty().with_terminator(MaxSteps(2)),
            )
            .unwrap();

        assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
        assert_eq!(fit.message.completed_steps(), Some(1));
        assert_eq!(fit.evals, EvalCounts::new(7, 0, 0));
        assert_eq!(budget.attempted(), 7);
        assert_eq!(fit.x, accepted.x);
        assert_eq!(fit.fx, accepted.fx);
        assert_eq!(solver.generation, 1);
        assert_eq!(solver.mean, reference.mean);
        assert_eq!(solver.search_covariance(), reference.search_covariance());
        assert_eq!(solver.path_c, reference.path_c);
        assert_eq!(solver.path_sigma, reference.path_sigma);
        assert_eq!(solver.sigma, reference.sigma);
        assert_eq!(solver.best_history, reference.best_history);
        assert_eq!(solver.median_history, reference.median_history);
    }

    fn check_f32_full_covariance_and_bounds<B: SymmetricEigen<f32>>() {
        let bounds = Bounds::new([(-3.0_f32, 3.0), (-3.0, 3.0)]).unwrap();
        let config = CMAESConfig {
            population_size: 20,
            initial_sigma: 0.7,
            ..CMAESConfig::<f32, B>::default()
        }
        .with_transform(bounds);
        let mut algorithm = CMAES::<f32, B>::new(Some(31));
        assert!(algorithm.search_covariance().is_none());
        let result = algorithm
            .process(
                &Rosenbrock { n: 2 },
                &(),
                Vector::from_vec(vec![-1.2, 1.0]),
                config,
                Callbacks::empty().with_terminator(MaxSteps(2_000)),
            )
            .unwrap();
        assert!(result.fx < 1e-3);
        assert!(result.covariance().is_none());
        let search_covariance = algorithm.search_covariance().unwrap();
        assert_eq!(search_covariance.rows(), 2);
        assert!((0..2).all(|i| search_covariance.get(i, i) > 0.0));
    }

    #[test]
    fn cmaes_runs_f32_with_full_covariance_and_bounds() {
        check_f32_full_covariance_and_bounds::<NalgebraProvider>();
        #[cfg(feature = "backend-faer")]
        check_f32_full_covariance_and_bounds::<crate::FaerProvider>();
    }

    #[test]
    fn cmaes_stops_on_equal_value_policy_and_preserves_metadata() {
        let names = vec!["x".to_string(), "y".to_string()];
        let config = CMAESConfig {
            parameter_names: Some(names.clone()),
            ..CMAESConfig::<f64>::default()
        };
        let result = CMAES::<f64>::new(Some(0))
            .process(
                &Flat,
                &(),
                Vector::from_vec(vec![0.0, 0.0]),
                config,
                CMAES::default_callbacks().with_terminator(MaxSteps(500)),
            )
            .unwrap();
        assert!(result.message.success());
        assert!(
            result.message.text_or_empty().contains("FUNCTION VALUES")
                || result.message.text_or_empty().contains("TOL FUN")
        );
        assert_eq!(result.parameter_names, Some(names));
    }
}
