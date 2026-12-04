use super::{default_cmaes_callbacks, CMAESConfig, Candidate, CmaesState, CMAES};
use crate::{
    algorithms::gradient_free::GradientFreeStatus,
    core::{batch::BatchEvaluator, Callbacks, EvaluationBudget, MinimizationSummary},
    error::{GaneshError, GaneshResult},
    traits::{Algorithm, BatchCostFunction, StopReason, TransformedProblem},
    LinearAlgebra, Matrix, NalgebraProvider, RandomScalar, SymmetricEigen, Vector,
};
use std::sync::Arc;

/// Full-covariance CMA-ES with one objective callback per generation.
///
/// The initial callback scores the starting point alone. Each subsequent callback
/// scores the entire offspring population in external coordinates and can return
/// scores in any order. CMA-ES ranks the scores after restoring candidate order, so
/// ties are resolved the same way as in serial [`CMAES`]. A callback error or invalid
/// response leaves the search state and random generator at the last completed
/// generation. A nonfinite score stops the run with [`StopReason::NumericalFailure`],
/// since the covariance update uses both the best and worst ranks.
///
/// ```
/// use ganesh::{
///     algorithms::gradient_free::BatchedCMAES,
///     traits::{Algorithm, BatchCandidate, BatchScore},
/// };
/// use std::convert::Infallible;
///
/// let objective = |candidates: &[BatchCandidate<'_>], _: &()| {
///     Ok::<_, Infallible>(candidates.iter().map(|candidate| BatchScore {
///         id: candidate.id,
///         fx: candidate.x.dot(candidate.x),
///     }).collect())
/// };
/// let fit = BatchedCMAES::default().process_default(&objective, &(), [1.0, -1.0])?;
/// assert!(fit.fx < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct BatchedCMAES<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    inner: CMAES<T, B>,
    evaluator: BatchEvaluator,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> Default for BatchedCMAES<T, B> {
    fn default() -> Self {
        Self::new(Some(0))
    }
}

impl<T: RandomScalar, B: LinearAlgebra<T>> BatchedCMAES<T, B> {
    /// Create a batched optimizer with an optional seed.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            inner: CMAES::new(seed),
            evaluator: BatchEvaluator::default(),
        }
    }

    /// Reserve the cost of each whole batch before dispatching it.
    ///
    /// If the budget cannot cover the starting point, initialization returns an
    /// evaluation-limit error. If it cannot cover a generation, the run stops at the
    /// last completed fit. Every dispatched candidate counts toward the budget,
    /// including candidates in a failed batch.
    pub fn with_evaluation_budget(mut self, budget: Arc<EvaluationBudget>) -> Self {
        self.evaluator.set_budget(budget);
        self
    }

    /// The current search covariance in internal coordinates, after initialization.
    pub fn search_covariance(&self) -> Option<Matrix<T, B>> {
        self.inner.search_covariance()
    }
}

impl<T: RandomScalar, B: LinearAlgebra<T>> CmaesState<T, B> for BatchedCMAES<T, B> {
    fn cmaes(&self) -> &CMAES<T, B> {
        &self.inner
    }
}

impl<T, B, P, U, E> Algorithm<P, GradientFreeStatus<T, B>, U, GaneshError<E>> for BatchedCMAES<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    P: BatchCostFunction<T, B, U, E>,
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
    ) -> GaneshResult<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let position = match transformed.initial_position(init) {
            Ok(position) => position,
            Err(error) => {
                status.reject_initial_geometry(init, error);
                return Ok(());
            }
        };
        let scores = self.evaluator.score(
            problem,
            args,
            std::slice::from_ref(&position),
            config.transform.as_deref(),
            &mut status.evals,
        )?;
        let [value] = scores.as_slice() else {
            return Err(GaneshError::ConfigError(
                "CMA-ES initialization needs one score".into(),
            ));
        };
        self.inner.initialize_search(position, config);
        self.inner.best_fx = *value;
        status.initialize(init.clone(), *value);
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
        if self.inner.mean.is_empty() {
            return Err(GaneshError::ConfigError(
                "batched CMA-ES needs an initialized search".into(),
            ));
        }
        let Some((clamped, eigenvectors)) = self.inner.sampling_basis(status) else {
            return Ok(());
        };
        let mut rng = self.inner.rng.clone();
        let lambda = self.inner.population_size;
        let (points, steps): (Vec<_>, Vec<_>) = (0..lambda)
            .map(|_| {
                CMAES::sample_candidate(
                    &self.inner.mean,
                    self.inner.sigma,
                    &clamped,
                    &eigenvectors,
                    &mut rng,
                )
            })
            .unzip();
        let values = match self.evaluator.score(
            problem,
            args,
            &points,
            config.transform.as_deref(),
            &mut status.evals,
        ) {
            Err(GaneshError::EvaluationLimit { limit }) => {
                status.message.stop_at_evaluation_limit(limit);
                return Ok(());
            }
            result => result?,
        };
        if values.iter().any(|value| !value.is_finite()) {
            status
                .message
                .fail_with_message("CMA-ES GENERATION CONTAINS NONFINITE SCORES");
            status.message.set_stop_reason(StopReason::NumericalFailure);
            return Ok(());
        }
        let mut population: Vec<_> = points
            .into_iter()
            .zip(steps)
            .zip(values)
            .map(|((x, y), fx)| Candidate { x, y, fx })
            .collect();
        self.inner.rng = rng;
        self.inner
            .update_generation(&mut population, &clamped, &eigenvectors);
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        status.set_position(
            transformed.to_external(&self.inner.best_x),
            self.inner.best_fx,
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
        self.inner.reset_search();
    }

    fn default_callbacks(
    ) -> Callbacks<Self, P, GradientFreeStatus<T, B>, U, GaneshError<E>, Self::Config> {
        default_cmaes_callbacks()
    }
}
