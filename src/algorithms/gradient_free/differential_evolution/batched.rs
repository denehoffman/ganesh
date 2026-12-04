use super::{Candidate, DifferentialEvolution, DifferentialEvolutionConfig};
use crate::{
    algorithms::gradient_free::GradientFreeStatus,
    core::{Callbacks, EvalCounts, EvaluationBudget, MaxSteps, MinimizationSummary},
    error::{GaneshError, GaneshResult},
    traits::{Algorithm, BatchCandidate, BatchCandidateId, BatchCostFunction, TransformedProblem},
    LinearAlgebra, NalgebraProvider, RandomScalar, Vector,
};
use std::sync::Arc;

/// Differential evolution with one objective callback per population or generation.
///
/// All proposals in a generation come from the same parent population. The callback
/// receives external coordinates and can return scores in any order. The optimizer
/// validates the response and publishes accepted trials in candidate order. A failed
/// generation leaves the population and random generator at their last committed state.
///
/// ```
/// use ganesh::{
///     algorithms::gradient_free::BatchedDifferentialEvolution,
///     core::{Callbacks, MaxSteps},
///     traits::{Algorithm, BatchCandidate, BatchScore},
/// };
/// use std::convert::Infallible;
///
/// let objective = |candidates: &[BatchCandidate<'_>], _: &()| {
///     Ok::<_, Infallible>(candidates.iter().rev().map(|candidate| BatchScore {
///         id: candidate.id,
///         fx: candidate.x.dot(candidate.x),
///     }).collect())
/// };
/// let fit = BatchedDifferentialEvolution::new(Some(7)).process(
///     &objective, &(), [1.0, -1.0], Default::default(),
///     Callbacks::empty().with_terminator(MaxSteps(200)),
/// )?;
/// assert!(fit.fx < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct BatchedDifferentialEvolution<T = f64, B = NalgebraProvider>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    inner: DifferentialEvolution<T, B>,
    next_generation: usize,
    budget: Option<Arc<EvaluationBudget>>,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> Default for BatchedDifferentialEvolution<T, B> {
    fn default() -> Self {
        Self::new(Some(0))
    }
}

impl<T: RandomScalar, B: LinearAlgebra<T>> BatchedDifferentialEvolution<T, B> {
    /// Create a batched optimizer with an optional seed.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            inner: DifferentialEvolution::new(seed),
            next_generation: 0,
            budget: None,
        }
    }

    /// Reserve enough evaluations for the whole batch before dispatching it.
    ///
    /// If the initial population does not fit in the remaining budget, initialization
    /// returns an evaluation-limit error. If a later generation does not fit, the run
    /// returns the last committed population's best fit with an evaluation-limit stop.
    /// Every dispatched candidate counts as one requested evaluation, even if the callback
    /// fails or returns an invalid response.
    pub fn with_evaluation_budget(mut self, budget: Arc<EvaluationBudget>) -> Self {
        self.budget = Some(budget);
        self
    }

    fn score<P, U, E>(
        &mut self,
        problem: &P,
        args: &U,
        points: &[Vector<T, B>],
        config: &DifferentialEvolutionConfig<T, B>,
        evals: &mut EvalCounts,
    ) -> GaneshResult<Vec<T>, E>
    where
        P: BatchCostFunction<T, B, U, E>,
    {
        let generation = self.next_generation;
        let next_generation = generation.checked_add(1).ok_or_else(|| {
            GaneshError::ConfigError("differential evolution generation ID exhausted".into())
        })?;
        if let Some(budget) = &self.budget {
            budget.reserve_batch(points.len())?;
        }
        let external = config.transform.as_ref().map(|transform| {
            points
                .iter()
                .map(|point| transform.to_external(point))
                .collect::<Vec<_>>()
        });
        let request: Vec<_> = external
            .as_deref()
            .unwrap_or(points)
            .iter()
            .enumerate()
            .map(|(index, x)| BatchCandidate {
                id: BatchCandidateId { generation, index },
                x,
            })
            .collect();
        self.next_generation = next_generation;
        evals.record_many_f(request.len());
        let scores = problem
            .evaluate_batch(&request, args)
            .map_err(GaneshError::Evaluation)?;
        if scores.len() != request.len() {
            return Err(GaneshError::ConfigError(format!(
                "generation {generation} expected {} scores, received {}",
                request.len(),
                scores.len(),
            )));
        }

        let mut ordered = vec![None; scores.len()];
        for score in scores {
            let id = score.id;
            let Some(slot) = ordered
                .get_mut(id.index)
                .filter(|_| id.generation == generation)
            else {
                return Err(GaneshError::ConfigError(format!(
                    "unexpected candidate {id:?} in generation {generation}"
                )));
            };
            if slot.replace(score.fx).is_some() {
                return Err(GaneshError::ConfigError(format!(
                    "duplicate score for candidate {id:?}"
                )));
            }
        }
        ordered
            .into_iter()
            .enumerate()
            .map(|(index, score)| {
                score.ok_or_else(|| {
                    GaneshError::ConfigError(format!(
                        "missing score for candidate {index} in generation {generation}"
                    ))
                })
            })
            .collect()
    }
}

impl<T, B, P, U, E> Algorithm<P, GradientFreeStatus<T, B>, U, GaneshError<E>>
    for BatchedDifferentialEvolution<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    P: BatchCostFunction<T, B, U, E>,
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
    ) -> GaneshResult<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let position = match transformed.initial_position(init) {
            Ok(position) => position,
            Err(error) => {
                status.reject_initial_geometry(init, error);
                return Ok(());
            }
        };
        let mut rng = self.inner.rng.clone();
        let dimension = position.len();
        let population_size = config.population_size(dimension);
        let mut points = Vec::with_capacity(population_size);
        points.push(position.clone());
        for _ in 1..population_size {
            points.push(position.add(&DifferentialEvolution::sample_offset(
                &mut rng,
                dimension,
                config.initial_scale,
            )));
        }
        let values = self.score(problem, args, &points, config, &mut status.evals)?;
        self.inner.rng = rng;
        self.inner.population.clear();
        self.inner.population.reserve(population_size);
        for (x, fx) in points.into_iter().zip(values) {
            self.inner.push_initial(Candidate { x, fx });
        }
        status.initialize(
            transformed.to_external(&self.inner.best.x),
            self.inner.best.fx,
        );
        Ok(())
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut GradientFreeStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> GaneshResult<(), E> {
        if self.inner.population.is_empty() {
            return Err(GaneshError::ConfigError(
                "batched differential evolution needs an initialized population".into(),
            ));
        }
        let mut rng = self.inner.rng.clone();
        let dimension = self.inner.best.x.len();
        let points: Vec<_> = (0..self.inner.population.len())
            .map(|index| {
                DifferentialEvolution::trial(
                    &self.inner.population,
                    &mut rng,
                    index,
                    dimension,
                    config,
                )
            })
            .collect();
        let values = match self.score(problem, args, &points, config, &mut status.evals) {
            Err(GaneshError::EvaluationLimit { limit }) => {
                status.message.stop_at_evaluation_limit(limit);
                return Ok(());
            }
            result => result?,
        };
        self.inner.rng = rng;
        for (index, (x, fx)) in points.into_iter().zip(values).enumerate() {
            if self.inner.accepts(index, fx) {
                self.inner.set_trial(index, Candidate { x, fx });
            }
        }
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        status.set_position(
            transformed.to_external(&self.inner.best.x),
            self.inner.best.fx,
        );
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
    ) -> GaneshResult<Self::Summary, E> {
        Ok(status.to_summary(
            init,
            config.parameter_names.as_deref(),
            config.transform.as_deref(),
        ))
    }

    fn reset(&mut self) {
        self.inner.clear_population();
    }

    fn default_callbacks(
    ) -> Callbacks<Self, P, GradientFreeStatus<T, B>, U, GaneshError<E>, Self::Config> {
        Callbacks::empty().with_terminator(MaxSteps::default())
    }
}
