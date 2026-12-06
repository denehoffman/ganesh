use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{
    core::{LinearAlgebra, Matrix, RealScalar, Vector},
    error::{GaneshError, GaneshResult},
    traits::{
        CostFunction, DifferentiableLogDensity, Gradient, GradientHessian, LogDensity,
        ValueGradientHessian,
    },
};

/// A hard cap on calls to a user evaluation function.
///
/// Each allowed invocation consumes one call, including invocations that return an error.
/// You can give each run its own budget or share one across objectives and workers, since
/// reservations are atomic.
///
/// [`Self::value_only`] wraps an objective or log density and counts individual calls, while
/// [`Self::with_derivatives`] also forwards analytic derivatives and fused callbacks. If you
/// use bounded numerical differences, you can attach the budget with
/// [`crate::traits::BoundedFiniteDifferences::with_evaluation_budget`] so that each probe counts.
/// [`Self::attempted`] counts reservations, while [`crate::core::EvalCounts`] records the
/// quantities requested by the solver.
///
/// When a call would exceed the limit, the adapter returns [`GaneshError::EvaluationLimit`].
/// Each algorithm's documentation explains when it can return a partial result with
/// [`crate::traits::StopReason::EvaluationLimit`] in that situation.
#[derive(Debug)]
pub struct EvaluationBudget {
    limit: usize,
    attempted: AtomicUsize,
}

impl EvaluationBudget {
    /// Create a budget. A limit of zero blocks every call.
    pub const fn new(limit: usize) -> Self {
        Self {
            limit,
            attempted: AtomicUsize::new(0),
        }
    }

    /// Return the configured maximum number of calls.
    pub const fn limit(&self) -> usize {
        self.limit
    }

    /// Return the number of reservations made so far, including in-flight calls.
    pub fn attempted(&self) -> usize {
        self.attempted.load(Ordering::Relaxed)
    }

    /// Reserve one call and invoke the supplied evaluation. Put the gate around each invocation
    /// that should count toward the limit, including a fused evaluation that returns several quantities.
    ///
    /// # Errors
    /// Returns [`GaneshError::EvaluationLimit`] if no call remains, or
    /// [`GaneshError::Evaluation`] if the evaluation returns an error.
    pub fn evaluate<T, E>(&self, evaluate: impl FnOnce() -> Result<T, E>) -> GaneshResult<T, E> {
        self.reserve()?;
        evaluate().map_err(GaneshError::Evaluation)
    }

    pub(crate) fn reserve<E>(&self) -> GaneshResult<(), E> {
        self.attempted
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |attempted| {
                (attempted < self.limit).then(|| attempted + 1)
            })
            .map(|_| ())
            .map_err(|_| GaneshError::EvaluationLimit { limit: self.limit })
    }

    pub(crate) fn reserve_batch<E>(&self, count: usize) -> GaneshResult<(), E> {
        self.attempted
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |attempted| {
                attempted
                    .checked_add(count)
                    .filter(|&total| total <= self.limit)
            })
            .map(|_| ())
            .map_err(|_| GaneshError::EvaluationLimit { limit: self.limit })
    }

    /// Wrap a value-only cost function or log density. Derivatives requested from the adapter
    /// are computed with the trait's default finite differences, with a reservation per probe.
    pub const fn value_only<'a, P>(&'a self, problem: &'a P) -> BudgetedObjective<'a, P> {
        BudgetedObjective {
            problem,
            budget: self,
        }
    }

    /// Wrap an objective or differentiable log density and forward its fused evaluations.
    ///
    /// Each method dispatched to the wrapped objective costs one call. This includes fused
    /// methods that return several quantities. Any work inside those methods, including default
    /// finite differences, is part of that one call. Use [`Self::value_only`] or
    /// [`crate::traits::BoundedFiniteDifferences::with_evaluation_budget`] for a cap on individual
    /// numerical probes.
    pub const fn with_derivatives<'a, P>(
        &'a self,
        problem: &'a P,
    ) -> BudgetedGradientObjective<'a, P> {
        BudgetedGradientObjective(self.value_only(problem))
    }
}

/// A value-only objective or log density adapted by [`EvaluationBudget::value_only`].
pub struct BudgetedObjective<'a, P> {
    problem: &'a P,
    budget: &'a EvaluationBudget,
}

impl<P> BudgetedObjective<'_, P> {
    fn invoke<T, E>(&self, evaluate: impl FnOnce(&P) -> Result<T, E>) -> GaneshResult<T, E> {
        self.budget.evaluate(|| evaluate(self.problem))
    }
}

impl<P, T, B, U, E> CostFunction<T, B, U, GaneshError<E>> for BudgetedObjective<'_, P>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E>,
{
    fn evaluate(&self, x: &Vector<T, B>, args: &U) -> GaneshResult<T, E> {
        self.invoke(|problem| problem.evaluate(x, args))
    }

    fn is_recoverable_trial_error(&self, error: &GaneshError<E>) -> bool {
        matches!(error, GaneshError::Evaluation(error) if self.problem.is_recoverable_trial_error(error))
    }

    fn exhausted_evaluation_limit(&self, error: &GaneshError<E>) -> Option<usize> {
        error.exhausted_evaluation_limit(|error| self.problem.exhausted_evaluation_limit(error))
    }
}

impl<P, T, B, U, E> Gradient<T, B, U, GaneshError<E>> for BudgetedObjective<'_, P>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E>,
{
}

impl<P, T, B, U, E> LogDensity<T, B, U, GaneshError<E>> for BudgetedObjective<'_, P>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: LogDensity<T, B, U, E>,
{
    fn log_density(&self, x: &Vector<T, B>, args: &U) -> GaneshResult<T, E> {
        self.invoke(|problem| problem.log_density(x, args))
    }

    fn exhausted_log_density_limit(&self, error: &GaneshError<E>) -> Option<usize> {
        error.exhausted_evaluation_limit(|error| self.problem.exhausted_log_density_limit(error))
    }
}

/// An objective with its derivative implementations preserved by [`EvaluationBudget::with_derivatives`].
pub struct BudgetedGradientObjective<'a, P>(BudgetedObjective<'a, P>);

impl<P, T, B, U, E> CostFunction<T, B, U, GaneshError<E>> for BudgetedGradientObjective<'_, P>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E>,
{
    fn evaluate(&self, x: &Vector<T, B>, args: &U) -> GaneshResult<T, E> {
        self.0.evaluate(x, args)
    }

    fn is_recoverable_trial_error(&self, error: &GaneshError<E>) -> bool {
        self.0.is_recoverable_trial_error(error)
    }

    fn exhausted_evaluation_limit(&self, error: &GaneshError<E>) -> Option<usize> {
        self.0.exhausted_evaluation_limit(error)
    }
}

impl<P, T, B, U, E> Gradient<T, B, U, GaneshError<E>> for BudgetedGradientObjective<'_, P>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: Gradient<T, B, U, E>,
{
    fn gradient(&self, x: &Vector<T, B>, args: &U) -> GaneshResult<Vector<T, B>, E> {
        self.0.invoke(|problem| problem.gradient(x, args))
    }

    fn hessian(&self, x: &Vector<T, B>, args: &U) -> GaneshResult<Matrix<T, B>, E> {
        self.0.invoke(|problem| problem.hessian(x, args))
    }

    fn evaluate_with_gradient(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<(T, Vector<T, B>), E> {
        self.0
            .invoke(|problem| problem.evaluate_with_gradient(x, args))
    }

    fn gradient_with_hessian(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<GradientHessian<T, B>, E> {
        self.0
            .invoke(|problem| problem.gradient_with_hessian(x, args))
    }

    fn evaluate_with_gradient_and_hessian(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<ValueGradientHessian<T, B>, E> {
        self.0
            .invoke(|problem| problem.evaluate_with_gradient_and_hessian(x, args))
    }
}

impl<P, T, B, U, E> DifferentiableLogDensity<T, B, U, GaneshError<E>>
    for BudgetedGradientObjective<'_, P>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: DifferentiableLogDensity<T, B, U, E>,
{
    fn log_density_with_gradient(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<(T, Vector<T, B>), E> {
        self.0
            .invoke(|problem| problem.log_density_with_gradient(x, args))
    }

    fn exhausted_log_density_limit(&self, error: &GaneshError<E>) -> Option<usize> {
        error.exhausted_evaluation_limit(|error| self.0.problem.exhausted_log_density_limit(error))
    }
}
