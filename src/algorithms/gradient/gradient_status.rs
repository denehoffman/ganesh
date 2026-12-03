use crate::{
    core::{
        EvalCounts, LinearAlgebra, Matrix, NalgebraProvider, PseudoInverse, RealScalar,
        Uncertainty, UncertaintyFailure, Vector,
    },
    error::GaneshError,
    traits::{CostFunction, ProgressStatus, Status, StatusMessage, StatusType, StopReason},
};
use std::ops::ControlFlow;

/// Scalar- and linear-algebra-generic status for gradient-based minimizers.
#[derive(Debug, Clone)]
pub struct GradientStatus<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Current status message.
    pub message: StatusMessage,
    /// Current parameters.
    pub x: Vector<T, B>,
    /// Current objective value.
    pub fx: T,
    /// Evaluation counts requested by the algorithm.
    pub evals: EvalCounts,
    /// Final Hessian, when computed.
    pub hess: Option<Matrix<T, B>>,
    /// Outcome of the final uncertainty estimate.
    pub uncertainty: Uncertainty<T, B>,
}

impl<T, B> Default for GradientStatus<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            message: StatusMessage::default(),
            x: Vector::zeros(0),
            fx: T::zero(),
            evals: EvalCounts::default(),
            hess: None,
            uncertainty: Uncertainty::NotRequested,
        }
    }
}

impl<T, B> Status for GradientStatus<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn reset(&mut self) {
        let len = self.x.len();
        *self = Self::default();
        self.x = Vector::zeros(len);
    }

    fn message(&self) -> &StatusMessage {
        &self.message
    }

    fn set_message(&mut self) -> &mut StatusMessage {
        &mut self.message
    }

    fn check_invariants(&mut self) -> ControlFlow<()> {
        if self.message.stops_minimization() {
            return ControlFlow::Break(());
        }
        if !self.fx.is_finite() {
            self.message.fail_with_message("f(x) is not finite");
            self.message.set_stop_reason(StopReason::NumericalFailure);
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
}

impl<T, B> GradientStatus<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Initialize the current position and objective value.
    pub fn initialize(&mut self, x: Vector<T, B>, fx: T) {
        self.message.initialize();
        self.x = x;
        self.fx = fx;
    }

    pub(crate) fn reject_initial_geometry(&mut self, init: &Vector<T, B>, error: GaneshError) {
        self.initialize(init.clone(), T::infinity());
        self.message.fail_with_message(error.to_string());
        self.message
            .set_stop_reason(StopReason::InvalidInitialization);
    }

    /// Update the current position and objective value.
    pub fn set_position(&mut self, x: Vector<T, B>, fx: T) {
        self.message.step();
        self.x = x;
        self.fx = fx;
    }

    pub(crate) fn stop_on_evaluation_limit<U, E>(
        &mut self,
        problem: &impl CostFunction<T, B, U, E>,
        error: E,
    ) -> Result<(), E> {
        let Some(limit) = problem.exhausted_evaluation_limit(&error) else {
            return Err(error);
        };
        self.message.stop_at_evaluation_limit(limit);
        Ok(())
    }

    pub(crate) fn estimate_uncertainty<E>(
        &mut self,
        evaluate_hessian: impl FnOnce() -> Result<Matrix<T, B>, E>,
        evaluation_limit: impl FnOnce(&E) -> Option<usize>,
    ) where
        B: PseudoInverse<T>,
    {
        self.hess = None;
        if matches!(self.message.status_type, StatusType::Failed)
            || !self.fx.is_finite()
            || !self.x.all_finite()
        {
            self.uncertainty = Uncertainty::Unavailable {
                reason: UncertaintyFailure::InvalidFit,
            };
            return;
        }
        if self.message.stop_reason() == Some(StopReason::EvaluationLimit) {
            self.uncertainty = Uncertainty::Unavailable {
                reason: UncertaintyFailure::EvaluationLimit,
            };
            return;
        }
        self.evals.record_h();
        match evaluate_hessian() {
            Ok(hessian) => self.set_hess(hessian),
            Err(error) => {
                self.uncertainty = Uncertainty::Unavailable {
                    reason: if evaluation_limit(&error).is_some() {
                        UncertaintyFailure::EvaluationLimit
                    } else {
                        UncertaintyFailure::HessianEvaluationFailed
                    },
                };
            }
        }
    }

    /// Validate and store an external-coordinate Hessian, then estimate uncertainty.
    pub fn set_hess(&mut self, hessian: Matrix<T, B>)
    where
        B: PseudoInverse<T>,
    {
        let n = self.x.len();
        if n == 0 || !is_finite_square_matrix(&hessian, n) {
            self.hess = None;
            self.uncertainty = Uncertainty::Unavailable {
                reason: UncertaintyFailure::InvalidHessian,
            };
            return;
        }
        self.uncertainty = match hessian.pseudo_inverse(T::epsilon().cbrt()) {
            Some(covariance)
                if is_finite_square_matrix(&covariance, n)
                    && (0..n).all(|i| covariance.get(i, i) >= T::zero()) =>
            {
                let standard_errors =
                    Vector::from_vec((0..n).map(|i| covariance.get(i, i).sqrt()).collect());
                Uncertainty::Estimated {
                    covariance,
                    standard_errors,
                }
            }
            Some(_) => Uncertainty::Unavailable {
                reason: UncertaintyFailure::InvalidCovariance,
            },
            None => Uncertainty::Unavailable {
                reason: UncertaintyFailure::PseudoinverseFailed,
            },
        };
        self.hess = Some(hessian);
    }
}

fn is_finite_square_matrix<T: RealScalar, B: LinearAlgebra<T>>(
    matrix: &Matrix<T, B>,
    n: usize,
) -> bool {
    matrix.rows() == n
        && matrix.cols() == n
        && (0..n).all(|row| (0..n).all(|col| matrix.get(row, col).is_finite()))
}

impl<T, B> ProgressStatus for GradientStatus<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn write_progress(&self, out: &mut String) -> std::fmt::Result {
        use std::fmt::Write;
        write!(out, "status={} fx={}", self.message, self.fx)
    }
}
