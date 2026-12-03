//! Closure adapters for scalar objectives.

use super::numeric_problem::{ScalarCostFunction, ScalarGradient};
use crate::core::{LinearAlgebra, RealScalar, Vector};
use std::convert::Infallible;

trait IntoObjectiveResult<T, E> {
    fn into_objective_result(self) -> Result<T, E>;
}

impl<T> IntoObjectiveResult<T, Infallible> for T {
    fn into_objective_result(self) -> Result<T, Infallible> {
        Ok(self)
    }
}

impl<T, E> IntoObjectiveResult<T, E> for Result<T, E> {
    fn into_objective_result(self) -> Self {
        self
    }
}

/// A scalar objective built from a closure that takes a point and user data.
///
/// Algorithms that need derivatives use the numerical defaults from [`crate::traits::Gradient`].
/// You can wrap this objective in [`crate::traits::BoundedFiniteDifferences`] when every probe
/// needs to stay inside a box.
/// [`crate::core::EvaluationBudget::value_only`] counts each numerical probe separately.
#[derive(Clone, Copy, Debug)]
pub struct Objective<F>(F);

impl<F> Objective<F> {
    /// Build an objective from a closure that returns a scalar value.
    pub const fn new<T, B, U>(value: F) -> Self
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
        F: Fn(&Vector<T, B>, &U) -> T,
    {
        Self(value)
    }

    /// Build an objective from a closure that can return an evaluation error.
    pub const fn try_new<T, B, U, E>(value: F) -> Self
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
        F: Fn(&Vector<T, B>, &U) -> Result<T, E>,
    {
        Self(value)
    }
}

impl<T, B, U, E, F, R> ScalarCostFunction<T, B, U, E> for Objective<F>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    F: Fn(&Vector<T, B>, &U) -> R,
    R: IntoObjectiveResult<T, E>,
{
    fn evaluate(&self, x: &Vector<T, B>, args: &U) -> Result<T, E> {
        (self.0)(x, args).into_objective_result()
    }
}

impl<T, B, U, E, F, R> ScalarGradient<T, B, U, E> for Objective<F>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    F: Fn(&Vector<T, B>, &U) -> R,
    R: IntoObjectiveResult<T, E>,
{
}

/// A scalar objective built from a closure that computes the value and gradient together.
///
/// This adapter is useful when value and gradient share expensive intermediate computations.
/// A value-only or gradient-only request also runs the closure once and uses the requested
/// part of its output. Hessians use numerical differences of the supplied gradient.
#[derive(Clone, Copy, Debug)]
pub struct ValueGradientObjective<F>(F);

impl<F> ValueGradientObjective<F> {
    /// Build an objective from a closure that returns the value and gradient.
    pub const fn new<T, B, U>(evaluate: F) -> Self
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
        F: Fn(&Vector<T, B>, &U) -> (T, Vector<T, B>),
    {
        Self(evaluate)
    }

    /// Build a fused objective from a closure that can return an evaluation error.
    pub const fn try_new<T, B, U, E>(evaluate: F) -> Self
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
        F: Fn(&Vector<T, B>, &U) -> Result<(T, Vector<T, B>), E>,
    {
        Self(evaluate)
    }
}

impl<T, B, U, E, F, R> ScalarCostFunction<T, B, U, E> for ValueGradientObjective<F>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    F: Fn(&Vector<T, B>, &U) -> R,
    R: IntoObjectiveResult<(T, Vector<T, B>), E>,
{
    fn evaluate(&self, x: &Vector<T, B>, args: &U) -> Result<T, E> {
        let (value, _) = (self.0)(x, args).into_objective_result()?;
        Ok(value)
    }
}

impl<T, B, U, E, F, R> ScalarGradient<T, B, U, E> for ValueGradientObjective<F>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    F: Fn(&Vector<T, B>, &U) -> R,
    R: IntoObjectiveResult<(T, Vector<T, B>), E>,
{
    fn gradient(&self, x: &Vector<T, B>, args: &U) -> Result<Vector<T, B>, E> {
        let (_, gradient) = (self.0)(x, args).into_objective_result()?;
        Ok(gradient)
    }

    fn evaluate_with_gradient(&self, x: &Vector<T, B>, args: &U) -> Result<(T, Vector<T, B>), E> {
        (self.0)(x, args).into_objective_result()
    }
}
