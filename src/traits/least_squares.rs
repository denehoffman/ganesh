//! Evaluation contract for dense nonlinear least squares.

use crate::{LinearAlgebra, Matrix, NalgebraProvider, RealScalar, Vector};
use std::convert::Infallible;

/// Residuals and optional analytic derivatives at one parameter point.
pub struct ResidualEvaluation<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// The residuals in observation order.
    pub residuals: Vector<T, B>,
    /// The Jacobian with one row per residual and one column per parameter.
    /// Leave it empty to use central differences of the residuals.
    pub jacobian: Option<Matrix<T, B>>,
}

/// A dense, real least-squares residual model.
///
/// The number and order of residuals are fixed during a run. You can use a closure with
/// the same arguments and return type as [`Self::evaluate_residuals`].
/// Return raw residuals and Jacobians when the solver is configured with weights or a robust loss.
pub trait LeastSquaresProblem<
    T: RealScalar = f64,
    B: LinearAlgebra<T> = NalgebraProvider,
    U = (),
    E = Infallible,
>
{
    /// Evaluate residuals and, when available, their Jacobian at `x`.
    ///
    /// # Errors
    /// Returns an error when the callback cannot evaluate the point.
    fn evaluate_residuals(&self, x: &Vector<T, B>, args: &U)
        -> Result<ResidualEvaluation<T, B>, E>;

    /// Whether the solver may reject a trial after this error and increase damping.
    fn is_recoverable_trial_error(&self, _error: &E) -> bool {
        false
    }

    /// The limit if the error came from a budget managed by the callback.
    fn exhausted_evaluation_limit(&self, _error: &E) -> Option<usize> {
        None
    }
}

impl<T, B, U, E, F> LeastSquaresProblem<T, B, U, E> for F
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    F: Fn(&Vector<T, B>, &U) -> Result<ResidualEvaluation<T, B>, E>,
{
    fn evaluate_residuals(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> Result<ResidualEvaluation<T, B>, E> {
        self(x, args)
    }
}
