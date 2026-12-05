use crate::{
    core::{
        EvalCounts, LinearAlgebra, Matrix, MinimizationSummary, NalgebraProvider, RealScalar,
        SymmetricEigen, Uncertainty, UncertaintyFailure, Vector,
    },
    error::GaneshError,
    traits::{ProgressStatus, Status, StatusMessage, StatusType, StopReason, Transform},
};
use serde::{Deserialize, Serialize};
use std::ops::ControlFlow;

/// Scalar- and linear-algebra-generic status for gradient-based minimizers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "T: Serialize, B::VectorStorage: Serialize, B::MatrixStorage: Serialize",
    deserialize = "T: Deserialize<'de>, B::VectorStorage: Deserialize<'de>, B::MatrixStorage: Deserialize<'de>"
))]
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

    pub(crate) fn to_summary(
        &self,
        initial: &Vector<T, B>,
        parameter_names: Option<&[String]>,
        transform: Option<&dyn Transform<T, B>>,
        uncertainty: Uncertainty<T, B>,
    ) -> MinimizationSummary<T, B> {
        MinimizationSummary::from_fit(
            initial,
            (&self.x, self.fx),
            &self.message,
            self.evals,
            parameter_names,
            transform,
            uncertainty,
        )
    }

    pub(crate) fn estimate_uncertainty<E>(
        &mut self,
        evaluate_hessian: impl FnOnce() -> Result<Matrix<T, B>, E>,
        evaluation_limit: impl FnOnce(&E) -> Option<usize>,
    ) where
        B: SymmetricEigen<T>,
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
    ///
    /// The estimate uses the symmetric part of the Hessian. Eigenvalues whose magnitude is
    /// at most `n * epsilon * max(abs(eigenvalues))` are treated as unresolved, where `n` is
    /// the parameter count and `epsilon` is machine epsilon for the scalar type. This is a
    /// numerical rank test on the supplied Hessian in external coordinates. Its result can
    /// depend on parameter units and on errors in the Hessian.
    pub fn set_hess(&mut self, hessian: Matrix<T, B>)
    where
        B: SymmetricEigen<T>,
    {
        let n = self.x.len();
        if n == 0 || !is_finite_square_matrix(&hessian, n) {
            self.hess = None;
            self.uncertainty = Uncertainty::Unavailable {
                reason: UncertaintyFailure::InvalidHessian,
            };
            return;
        }
        self.uncertainty = estimate_from_hessian(&hessian)
            .unwrap_or_else(|reason| Uncertainty::Unavailable { reason });
        self.hess = Some(hessian);
    }
}

fn estimate_from_hessian<T, B>(
    hessian: &Matrix<T, B>,
) -> Result<Uncertainty<T, B>, UncertaintyFailure>
where
    T: RealScalar,
    B: SymmetricEigen<T>,
{
    let n = hessian.rows();
    let magnitude = (0..n)
        .flat_map(|i| (0..n).map(move |j| hessian.get(i, j).abs()))
        .fold(
            T::zero(),
            |largest, entry| if entry > largest { entry } else { largest },
        );
    let scale = if magnitude > T::zero() {
        magnitude
    } else {
        T::one()
    };
    let mut symmetric = Matrix::<T, B>::zeros(n, n);
    let half = T::literal(0.5);
    for row in 0..n {
        for col in 0..=row {
            // Scale before averaging to keep the eigensolver away from overflow and underflow.
            let entry = half * (hessian.get(row, col) / scale + hessian.get(col, row) / scale);
            symmetric.set(row, col, entry);
            symmetric.set(col, row, entry);
        }
    }
    let (eigenvalues, eigenvectors) = symmetric
        .symmetric_eigen()
        .ok_or(UncertaintyFailure::EigendecompositionFailed)?;
    if eigenvalues.len() != n
        || !eigenvalues.all_finite()
        || !is_finite_square_matrix(&eigenvectors, n)
    {
        return Err(UncertaintyFailure::EigendecompositionFailed);
    }
    let spectral_radius =
        (0..n)
            .map(|i| eigenvalues.get(i).abs())
            .fold(
                T::zero(),
                |largest, value| if value > largest { value } else { largest },
            );
    let cutoff = (T::literal(n as f64) * T::epsilon()) * spectral_radius;
    if (0..n).any(|i| eigenvalues.get(i) < -cutoff) {
        return Err(UncertaintyFailure::NegativeCurvature);
    }
    let eigenvalue_tolerance = cutoff * scale;
    let (resolved, unresolved): (Vec<_>, Vec<_>) =
        (0..n).partition(|&i| eigenvalues.get(i) > cutoff);
    let rank = resolved.len();

    let covariance = if rank == 0 {
        Matrix::zeros(n, n)
    } else {
        let mut factor = Matrix::zeros(n, rank);
        for (col, i) in resolved.into_iter().enumerate() {
            let inverse_root = (T::one() / scale.sqrt()) / eigenvalues.get(i).sqrt();
            for row in 0..n {
                factor.set(row, col, eigenvectors.get(row, i) * inverse_root);
            }
        }
        factor.mul_mat(&factor.transpose())
    };
    if !is_finite_square_matrix(&covariance, n) || (0..n).any(|i| covariance.get(i, i) < T::zero())
    {
        return Err(UncertaintyFailure::InvalidCovariance);
    }
    if rank < n {
        let unresolved_directions = unresolved
            .into_iter()
            .map(|col| Vector::from_vec((0..n).map(|row| eigenvectors.get(row, col)).collect()))
            .collect();
        Ok(Uncertainty::RankDeficient {
            rank,
            eigenvalue_tolerance,
            unresolved_directions,
            pseudoinverse: covariance,
        })
    } else {
        let standard_errors =
            Vector::from_vec((0..n).map(|i| covariance.get(i, i).sqrt()).collect());
        Ok(Uncertainty::Estimated {
            covariance,
            standard_errors,
            eigenvalue_tolerance,
        })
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
