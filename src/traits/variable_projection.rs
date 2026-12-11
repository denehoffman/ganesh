//! Elimination of linear coefficients from separable nonlinear least squares.

use crate::{
    core::linalg::PivotedQr,
    error::{GaneshError, GaneshResult},
    traits::{LeastSquaresProblem, ResidualEvaluation},
    LinearAlgebra, Matrix, NalgebraProvider, RealScalar, Vector,
};

/// The linear basis at one setting of the nonlinear parameters.
pub struct BasisEvaluation<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// One row per observation and one column per linear coefficient.
    pub design: Matrix<T, B>,
    /// Optional derivatives of the design matrix, in nonlinear parameter order.
    /// Each derivative has the same shape as the design.
    pub derivatives: Option<Vec<Matrix<T, B>>>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> From<Matrix<T, B>> for BasisEvaluation<T, B> {
    fn from(design: Matrix<T, B>) -> Self {
        Self {
            design,
            derivatives: None,
        }
    }
}

/// The conditional linear fit at one setting of the nonlinear parameters.
#[derive(Debug)]
pub struct VariableProjectionResult<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Least-squares coefficients, in the original basis column order.
    pub coefficients: Vector<T, B>,
    /// Fitted values minus observations, in observation order.
    pub residuals: Vector<T, B>,
    /// Exact reduced residual Jacobian when basis derivatives were supplied.
    pub jacobian: Option<Matrix<T, B>>,
}

/// A separable least-squares model whose linear coefficients are solved by QR.
///
/// The callback supplies the basis matrix `A(x)` at the nonlinear parameters
/// `x`. At each point this adapter solves for the linear coefficients `c` that
/// minimize the squared norm of `A(x)c - y`. The outer solver receives only `x` and
/// the reduced residuals.
///
/// Keep the number and order of basis columns fixed through a fit. The linear
/// solve requires full column rank after column scaling. When the
/// callback supplies basis derivatives, the adapter differentiates the
/// reduced residuals, including the response of the optimal coefficients.
/// Otherwise Levenberg–Marquardt can differentiate the reduced residuals
/// numerically.
///
/// Variable projection here solves the quadratic loss. For a weighted fit, you
/// can incorporate weights in the linear solve by scaling the design rows,
/// observations, and derivative rows by the square roots of their weights. The
/// outer solver then uses its default unweighted quadratic loss.
///
/// ```
/// use ganesh::{
///     algorithms::least_squares::LevenbergMarquardt,
///     traits::{Algorithm, BasisEvaluation, VariableProjection},
///     Matrix, Vector,
/// };
/// use std::convert::Infallible;
///
/// // The amplitude and offset are linear. Only the decay rate needs an initial guess.
/// let times = [0.0_f64, 0.5, 1.0, 1.5, 2.0, 3.0];
/// let observations = Vector::from_vec(times.iter().map(|&t| 2.0 * (-0.8 * t).exp() + 0.3).collect());
/// let basis = |rate: &Vector, times: &[f64; 6]| {
///     let rows = times.iter().flat_map(|&t| [(-rate.get(0) * t).exp(), 1.0]).collect();
///     Ok::<BasisEvaluation, Infallible>(Matrix::from_vec(times.len(), 2, rows).into())
/// };
/// let model = VariableProjection::new(observations, basis)?;
/// let result = LevenbergMarquardt::default().process_default(&model, &times, [0.4])?;
/// let projection = model.project(&result.fit.x, &times)?;
/// assert!(result.fit.message.success());
/// assert!((result.fit.x.get(0) - 0.8).abs() < 1e-6);
/// assert!((projection.coefficients.get(0) - 2.0).abs() < 1e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # References
///
/// - [Golub and Pereyra (1973)](https://doi.org/10.1137/0710036) — The original method for separable nonlinear least squares.
/// - [O’Leary and Rust (2013)](https://doi.org/10.1007/s10589-012-9492-9) — Practical variable projection and Jacobian evaluation.
pub struct VariableProjection<F, T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    observations: Vector<T, B>,
    basis: F,
}

impl<F, T: RealScalar, B: LinearAlgebra<T>> VariableProjection<F, T, B> {
    /// Store the observations and the callback that evaluates the basis.
    ///
    /// # Errors
    /// Returns a configuration error if the observations are empty or nonfinite.
    pub fn new(observations: Vector<T, B>, basis: F) -> GaneshResult<Self> {
        if observations.is_empty() || !observations.all_finite() {
            return Err(GaneshError::ConfigError(
                "variable projection needs nonempty finite observations".into(),
            ));
        }
        Ok(Self {
            observations,
            basis,
        })
    }

    /// Evaluate the basis and recover the linear fit at `x`.
    ///
    /// Calling this at the fitted point evaluates the basis once more to
    /// recover the coefficients. The solver's evaluation budget applies to
    /// the fit itself.
    ///
    /// # Errors
    /// Propagates basis callback errors and reports incompatible shapes,
    /// rank-deficient bases, or nonfinite calculations.
    pub fn project<U, E>(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<VariableProjectionResult<T, B>, E>
    where
        F: Fn(&Vector<T, B>, &U) -> Result<BasisEvaluation<T, B>, E>,
    {
        let BasisEvaluation {
            design,
            derivatives,
        } = (self.basis)(x, args).map_err(GaneshError::Evaluation)?;
        let (rows, cols) = (design.rows(), design.cols());
        let expected_rows = self.observations.len();
        if rows != expected_rows || cols == 0 || cols > rows {
            return Err(GaneshError::ConfigError(format!(
                "variable projection needs {expected_rows} basis rows and one to {expected_rows} columns, got {rows} by {cols}",
            )));
        }
        if let Some(derivatives) = &derivatives {
            if derivatives.len() != x.len()
                || derivatives
                    .iter()
                    .any(|matrix| (matrix.rows(), matrix.cols()) != (rows, cols))
            {
                return Err(GaneshError::ConfigError(format!(
                    "variable projection needs {} basis derivative matrices of shape {rows} by {cols}",
                    x.len(),
                )));
            }
        }
        let mut rhs = self.observations.clone();
        let qr = PivotedQr::factor(design, &mut rhs).map_err(GaneshError::with_evaluation_error)?;
        let coefficients = qr.coefficients(&rhs).ok_or_else(|| {
            GaneshError::NumericalError("nonfinite variable projection coefficients".into())
        })?;
        let residuals = qr.residual(rhs);
        if !residuals.all_finite() {
            return Err(GaneshError::NumericalError(
                "nonfinite variable projection residuals".into(),
            ));
        }
        let jacobian = derivatives
            .map(|derivatives| {
                let mut jacobian = Matrix::zeros(rows, x.len());
                for (index, derivative) in derivatives.iter().enumerate() {
                    let column = qr.residual_derivative(&coefficients, &residuals, derivative);
                    if !column.all_finite() {
                        return Err(GaneshError::NumericalError(
                            "nonfinite variable projection Jacobian".into(),
                        ));
                    }
                    for row in 0..rows {
                        jacobian.set(row, index, column.get(row));
                    }
                }
                Ok(jacobian)
            })
            .transpose()?;
        Ok(VariableProjectionResult {
            coefficients,
            residuals,
            jacobian,
        })
    }
}

impl<F, T, B, U, E> LeastSquaresProblem<T, B, U, GaneshError<E>> for VariableProjection<F, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    F: Fn(&Vector<T, B>, &U) -> Result<BasisEvaluation<T, B>, E>,
{
    fn evaluate_residuals(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<ResidualEvaluation<T, B>, E> {
        let projection = self.project(x, args)?;
        Ok(ResidualEvaluation {
            residuals: projection.residuals,
            jacobian: projection.jacobian,
        })
    }

    fn is_recoverable_trial_error(&self, error: &GaneshError<E>) -> bool {
        matches!(
            error,
            GaneshError::RankDeficientLinearModel { .. } | GaneshError::NumericalError(_)
        )
    }
}
