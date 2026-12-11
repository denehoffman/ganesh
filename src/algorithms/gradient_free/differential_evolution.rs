//! Differential-evolution minimization.

use fastrand::Rng;
use std::marker::PhantomData;

use crate::core::{
    Callbacks, EvalCounts, LinearAlgebra, MinimizationSummary, NalgebraProvider, RandomScalar,
    RealScalar, Vector,
};
use crate::error::{GaneshError, GaneshResult};
pub use crate::traits::{
    Algorithm, CostFunction, Gradient, Status, SupportsParameterNames, Transform,
    TransformedProblem,
};
use crate::{
    algorithms::{gradient_free::GradientFreeStatus, stop_on_evaluation_limit},
    core::MaxSteps,
};

mod batched;
pub use batched::BatchedDifferentialEvolution;

/// Compact result returned by fixed-step convenience runs.
#[derive(Clone, Debug)]
pub struct MinimizationResult<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Final parameters produced by the optimizer.
    pub x: Vector<T, B>,
    /// Final objective value.
    pub fx: T,
    /// Evaluation counts performed by the run.
    pub evals: EvalCounts,
}

impl<T: RealScalar, B: LinearAlgebra<T>> SupportsParameterNames
    for DifferentialEvolutionConfig<T, B>
{
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}
/// Differential-evolution configuration.
pub struct DifferentialEvolutionConfig<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider>
{
    /// Population size used during the run.
    population_size: usize,
    /// Differential weight `F`.
    differential_weight: T,
    /// Binomial crossover probability `CR`.
    crossover_probability: T,
    /// Half-width of the initial uniform perturbation around the starting point.
    initial_scale: T,
    /// Optional names for the optimized parameters.
    parameter_names: Option<Vec<String>>,
    /// Optional coordinate transform, including bounds.
    transform: Option<Box<dyn Transform<T, B>>>,
}

impl<T, B> Default for DifferentialEvolutionConfig<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            population_size: 0,
            differential_weight: T::literal(0.8),
            crossover_probability: T::literal(0.9),
            initial_scale: T::one(),
            parameter_names: None,
            transform: None,
        }
    }
}

impl<T, B> DifferentialEvolutionConfig<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Create a configuration with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the population size.
    pub fn with_population_size(mut self, population_size: usize) -> GaneshResult<Self> {
        if population_size < 4 {
            return Err(GaneshError::ConfigError(
                "Differential Evolution population size must be at least 4".to_string(),
            ));
        }
        self.population_size = population_size;
        Ok(self)
    }

    /// Set the differential mutation weight.
    pub fn with_differential_weight(mut self, value: T) -> GaneshResult<Self> {
        if !value.is_finite() || value <= T::zero() {
            return Err(GaneshError::ConfigError(
                "Differential weight must be finite and greater than 0".to_string(),
            ));
        }
        self.differential_weight = value;
        Ok(self)
    }

    /// Set the binomial crossover probability.
    pub fn with_crossover_probability(mut self, value: T) -> GaneshResult<Self> {
        if !value.is_finite() || value < T::zero() || value > T::one() {
            return Err(GaneshError::ConfigError(
                "Crossover probability must be finite and between 0 and 1".to_string(),
            ));
        }
        self.crossover_probability = value;
        Ok(self)
    }

    /// Set the initial population half-width.
    pub fn with_initial_scale(mut self, value: T) -> GaneshResult<Self> {
        if !value.is_finite() || value <= T::zero() {
            return Err(GaneshError::ConfigError(
                "Initial scale must be finite and greater than 0".to_string(),
            ));
        }
        self.initial_scale = value;
        Ok(self)
    }

    /// Configure a coordinate transform or smooth bounds transform.
    pub fn with_transform<X>(mut self, transform: X) -> Self
    where
        X: Transform<T, B> + 'static,
    {
        self.transform = Some(Box::new(transform));
        self
    }

    fn population_size(&self, dimension: usize) -> usize {
        if self.population_size == 0 {
            (10 * dimension).max(4)
        } else {
            self.population_size.max(4)
        }
    }
}

#[derive(Clone, Debug)]
struct Candidate<T: RealScalar, B: LinearAlgebra<T>> {
    x: Vector<T, B>,
    fx: T,
}

/// `DE/rand/1/bin` differential-evolution optimizer.
///
/// Nonfinite objective values are inadmissible. A run stops after initialization if the
/// entire initial population has nonfinite values.
///
/// If an [evaluation budget](crate::core::EvaluationBudget) interrupts a generation,
/// [`Algorithm::process`] returns the best fit from the last completed generation with
/// [`crate::traits::StopReason::EvaluationLimit`] and includes the calls made during the
/// interrupted generation. When the budget runs out during initialization, the run can return
/// a fit if it has already evaluated a finite candidate, and returns the budget error otherwise.
/// If you use [`Self::run_steps`], budget errors always propagate.
///
/// # References
///
/// - [Storn and Price (1997)](https://doi.org/10.1023/A:1008202821328) — The differential-evolution algorithm and its strategies.
#[derive(Clone, Debug)]
pub struct DifferentialEvolution<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    rng: Rng,
    population: Vec<Candidate<T, B>>,
    best: Candidate<T, B>,
    _provider: PhantomData<B>,
}

impl<T, B> Default for DifferentialEvolution<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self::new(Some(0))
    }
}

impl<T, B> DifferentialEvolution<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Construct a differential-evolution optimizer with an optional seed.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            rng: seed.map_or_else(Rng::new, Rng::with_seed),
            population: Vec::new(),
            best: Candidate {
                x: Vector::<T, B>::zeros(0),
                fx: T::zero(),
            },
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

    fn sample_offset(rng: &mut Rng, dim: usize, scale: T) -> Vector<T, B> {
        let two = T::literal(2.0);
        Vector::<T, B>::from_vec(
            (0..dim)
                .map(|_| T::random_unit(rng).mul_add(two * scale, -scale))
                .collect(),
        )
    }

    fn choose_distinct_indices(rng: &mut Rng, population_size: usize, target: usize) -> [usize; 3] {
        let mut a = rng.usize(0..population_size);
        while a == target {
            a = rng.usize(0..population_size);
        }
        let mut b = rng.usize(0..population_size);
        while b == target || b == a {
            b = rng.usize(0..population_size);
        }
        let mut c = rng.usize(0..population_size);
        while c == target || c == a || c == b {
            c = rng.usize(0..population_size);
        }
        [a, b, c]
    }

    #[inline]
    fn trial(
        population: &[Candidate<T, B>],
        rng: &mut Rng,
        index: usize,
        dimension: usize,
        config: &DifferentialEvolutionConfig<T, B>,
    ) -> Vector<T, B> {
        let [a, b, c] = Self::choose_distinct_indices(rng, population.len(), index);
        let forced_index = rng.usize(0..dimension);
        let [a, b, c] = [&population[a].x, &population[b].x, &population[c].x];
        let target = &population[index].x;
        Vector::from_vec(
            (0..dimension)
                .map(|coordinate| {
                    if coordinate == forced_index
                        || T::random_unit(rng) < config.crossover_probability
                    {
                        a.get(coordinate)
                            + (b.get(coordinate) - c.get(coordinate)) * config.differential_weight
                    } else {
                        target.get(coordinate)
                    }
                })
                .collect(),
        )
    }

    fn accepts(&self, index: usize, fx: T) -> bool {
        let parent_fx = self.population[index].fx;
        fx.is_finite() && (!parent_fx.is_finite() || fx <= parent_fx)
    }

    fn set_trial(&mut self, index: usize, trial: Candidate<T, B>) {
        if !self.best.fx.is_finite() || trial.fx < self.best.fx {
            self.best = trial.clone();
        }
        self.population[index] = trial;
    }

    fn push_initial(&mut self, candidate: Candidate<T, B>) {
        if self.population.is_empty()
            || (candidate.fx.is_finite()
                && (!self.best.fx.is_finite() || candidate.fx < self.best.fx))
        {
            self.best = candidate.clone();
        }
        self.population.push(candidate);
    }

    fn initialize_population<P, U, E>(
        &mut self,
        problem: &TransformedProblem<'_, P, T, B>,
        args: &U,
        init: Vector<T, B>,
        config: &DifferentialEvolutionConfig<T, B>,
    ) -> Result<(), E>
    where
        P: CostFunction<T, B, U, E>,
    {
        let pop_size = config.population_size(init.len());
        self.population.clear();
        self.population.reserve(pop_size);

        self.push_initial(Candidate {
            fx: problem.evaluate(&init, args)?,
            x: init.clone(),
        });

        for _ in 1..pop_size {
            let x = init.add(&Self::sample_offset(
                &mut self.rng,
                init.len(),
                config.initial_scale,
            ));
            let candidate = Candidate {
                fx: problem.evaluate(&x, args)?,
                x,
            };
            self.push_initial(candidate);
        }
        Ok(())
    }

    fn evolve_generation<P, U, E>(
        &mut self,
        problem: &TransformedProblem<'_, P, T, B>,
        args: &U,
        config: &DifferentialEvolutionConfig<T, B>,
        evals: &mut EvalCounts,
    ) -> Result<(), E>
    where
        P: CostFunction<T, B, U, E>,
    {
        let dimension = self.best.x.len();
        let mut accepted = Vec::new();
        for index in 0..self.population.len() {
            let trial_x = Self::trial(&self.population, &mut self.rng, index, dimension, config);
            let fx = problem.evaluate(&trial_x, args)?;
            evals.record_f();
            if self.accepts(index, fx) {
                accepted.push((index, Candidate { x: trial_x, fx }));
            }
        }

        // Every trial uses the previous generation. Publish accepted replacements together.
        for (index, trial) in accepted {
            self.set_trial(index, trial);
        }
        Ok(())
    }

    fn clear_population(&mut self) {
        self.population.clear();
        self.best = Candidate {
            x: Vector::zeros(0),
            fx: T::zero(),
        };
    }

    /// Run a fixed number of differential evolution generations.
    ///
    /// If the initial population has no finite score, returns the starting point and its
    /// nonfinite objective value with the initialization evaluation count.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid initial geometry or a failed objective evaluation.
    pub fn run_steps<P, U, E>(
        &mut self,
        problem: &P,
        args: &U,
        init: Vector<T, B>,
        config: DifferentialEvolutionConfig<T, B>,
        steps: usize,
    ) -> GaneshResult<MinimizationResult<T, B>, E>
    where
        P: CostFunction<T, B, U, E>,
    {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let initial = transformed
            .initial_position(&init)
            .map_err(GaneshError::with_evaluation_error)?;
        self.initialize_population(&transformed, args, initial, &config)
            .map_err(GaneshError::Evaluation)?;
        let mut evals = EvalCounts::new(self.population.len(), 0, 0);
        if self.best.fx.is_finite() {
            for _ in 0..steps {
                self.evolve_generation(&transformed, args, &config, &mut evals)
                    .map_err(GaneshError::Evaluation)?;
            }
        }

        Ok(MinimizationResult {
            x: transformed.to_external(&self.best.x),
            fx: self.best.fx,
            evals,
        })
    }
}

impl<T, B, P, U, E> Algorithm<P, GradientFreeStatus<T, B>, U, E> for DifferentialEvolution<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E>,
{
    type Summary = MinimizationSummary<T, B>;
    type Config = DifferentialEvolutionConfig<T, B>;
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
        let exhausted_limit = match self.initialize_population(&transformed, args, position, config)
        {
            Ok(()) => None,
            Err(error) => {
                let limit = transformed.exhausted_evaluation_limit(&error);
                if limit.is_none() || self.population.is_empty() || !self.best.fx.is_finite() {
                    return Err(error);
                }
                limit
            }
        };
        status.evals.record_many_f(self.population.len());
        status.initialize(transformed.to_external(&self.best.x), self.best.fx);
        if let Some(limit) = exhausted_limit {
            status.message.stop_at_evaluation_limit(limit);
        }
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
        if let Err(error) = self.evolve_generation(&transformed, args, config, &mut status.evals) {
            return stop_on_evaluation_limit(status, &transformed, error);
        }
        status.set_position(transformed.to_external(&self.best.x), self.best.fx);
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
        self.clear_population();
    }

    fn default_callbacks() -> Callbacks<Self, P, GradientFreeStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty().with_terminator(MaxSteps::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::EvaluationBudget,
        traits::{StatusType, StopReason},
    };
    use std::cell::Cell;

    struct ScriptedScores<'a> {
        scores: &'a [Result<f64, &'static str>],
        calls: Cell<usize>,
    }

    impl<'a> ScriptedScores<'a> {
        fn new(scores: &'a [Result<f64, &'static str>]) -> Self {
            Self {
                scores,
                calls: Cell::new(0),
            }
        }
    }

    impl CostFunction<f64, NalgebraProvider, (), &'static str> for ScriptedScores<'_> {
        fn evaluate(&self, _: &Vector, _: &()) -> Result<f64, &'static str> {
            let index = self.calls.get();
            self.calls.set(index + 1);
            self.scores[index]
        }
    }

    fn config() -> DifferentialEvolutionConfig {
        DifferentialEvolutionConfig::default()
            .with_population_size(4)
            .unwrap()
    }

    #[test]
    fn finite_candidates_recover_nonfinite_population_members() {
        let scores = [
            f64::NAN,
            f64::NEG_INFINITY,
            10.0,
            12.0,
            1.0,
            2.0,
            f64::NAN,
            f64::NEG_INFINITY,
        ];
        let scores = scores.map(Ok);
        let mut regular = DifferentialEvolution::default();
        let fit = regular
            .process(
                &ScriptedScores::new(&scores),
                &(),
                [0.0],
                config(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        assert_eq!(fit.fx, 1.0);
        assert_eq!(fit.evals.f(), 8);
        assert_eq!(
            regular
                .population
                .iter()
                .map(|candidate| candidate.fx)
                .collect::<Vec<_>>(),
            [1.0, 2.0, 10.0, 12.0]
        );

        let fixed = DifferentialEvolution::default()
            .run_steps(
                &ScriptedScores::new(&scores),
                &(),
                [0.0].into(),
                config(),
                1,
            )
            .unwrap();
        assert_eq!(fixed.fx, fit.fx);
        assert_eq!(fixed.x, fit.x);
        assert_eq!(fixed.evals, fit.evals);
    }

    #[test]
    fn wholly_invalid_initial_population_stops_before_mutation() {
        let scores = [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, f64::NAN].map(Ok);
        let problem = ScriptedScores::new(&scores);
        let fit = DifferentialEvolution::default()
            .process_with_default_callbacks(&problem, &(), [0.0], config())
            .unwrap();
        assert!(matches!(fit.message.status_type, StatusType::Failed));
        assert_eq!(fit.evals.f(), 4);
        assert_eq!(problem.calls.get(), 4);

        let problem = ScriptedScores::new(&scores);
        let fixed = DifferentialEvolution::default()
            .run_steps(&problem, &(), [0.0].into(), config(), 100)
            .unwrap();
        assert!(fixed.fx.is_nan());
        assert_eq!(fixed.evals.f(), 4);
        assert_eq!(problem.calls.get(), 4);
    }

    #[test]
    fn failing_evaluation_does_not_publish_a_partial_generation() {
        let problem = ScriptedScores::new(&[
            Ok(10.0),
            Ok(11.0),
            Ok(12.0),
            Ok(13.0),
            Ok(1.0),
            Err("trial failed"),
        ]);
        let mut algorithm = DifferentialEvolution::default();
        let config = config();
        let mut status = GradientFreeStatus::default();
        algorithm
            .initialize(&problem, &mut status, &(), &[0.0].into(), &config)
            .unwrap();

        assert_eq!(
            algorithm.step(0, &problem, &mut status, &(), &config),
            Err("trial failed")
        );
        assert_eq!(algorithm.best.fx, 10.0);
        assert_eq!(algorithm.population[0].fx, 10.0);
        assert_eq!(status.evals.f(), 5);
    }

    #[test]
    fn evaluation_limit_keeps_the_last_complete_generation() {
        let scores = [10.0, 11.0, 12.0, 13.0, 6.0, 7.0, 8.0, 9.0, 1.0, 2.0].map(Ok);
        let problem = ScriptedScores::new(&scores);
        let budget = EvaluationBudget::new(scores.len());
        let mut algorithm = DifferentialEvolution::<f64>::default();
        let fit = algorithm
            .process_with_default_callbacks(&budget.value_only(&problem), &(), [0.0], config())
            .unwrap();

        assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
        assert!(!fit.message.success());
        assert_eq!(fit.message.completed_steps(), Some(1));
        let message = serde_json::to_value(&fit.message).unwrap();
        assert_eq!(message["stop_reason"], "evaluation_limit");
        assert_eq!(fit.fx, 6.0);
        assert_eq!(fit.evals.f(), scores.len());
        assert_eq!(problem.calls.get(), budget.attempted());
        assert_eq!(
            algorithm
                .population
                .iter()
                .map(|candidate| candidate.fx)
                .collect::<Vec<_>>(),
            [6.0, 7.0, 8.0, 9.0]
        );
    }

    #[test]
    fn evaluation_limit_can_return_a_finite_initial_candidate() {
        let scores = [f64::NAN, 5.0].map(Ok);
        let problem = ScriptedScores::new(&scores);
        let mut algorithm = DifferentialEvolution::<f64>::default();
        let budget = EvaluationBudget::new(scores.len());
        let fit = algorithm
            .process_with_default_callbacks(&budget.value_only(&problem), &(), [0.0], config())
            .unwrap();
        assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
        assert_eq!(fit.message.completed_steps(), Some(0));
        assert_eq!(fit.fx, 5.0);
        assert_eq!(fit.evals.f(), 2);

        for limit in [0, 1] {
            let problem = ScriptedScores::new(&scores[..limit]);
            let budget = EvaluationBudget::new(limit);
            let result = algorithm.process_with_default_callbacks(
                &budget.value_only(&problem),
                &(),
                [0.0],
                config(),
            );
            assert!(
                matches!(result, Err(GaneshError::EvaluationLimit { limit: stop }) if stop == limit)
            );
            assert_eq!(problem.calls.get(), limit);
        }
    }
}
