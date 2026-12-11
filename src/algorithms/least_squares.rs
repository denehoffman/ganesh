//! Dense unconstrained Levenberg–Marquardt.

use std::{marker::PhantomData, ops::ControlFlow, sync::Arc};

use crate::{
    core::{Callbacks, EvalCounts, EvaluationBudget, MaxSteps, MinimizationSummary, Uncertainty},
    error::{GaneshError, GaneshResult},
    traits::{
        Algorithm, LeastSquaresProblem, ProgressStatus, ResidualEvaluation, Status, StatusMessage,
        StopReason, SupportsParameterNames,
    },
    LinearAlgebra, Matrix, NalgebraProvider, QrLeastSquares, RealScalar, Vector,
};

fn max<T: RealScalar>(a: T, b: T) -> T {
    if a < b {
        b
    } else {
        a
    }
}

fn min<T: RealScalar>(a: T, b: T) -> T {
    if a > b {
        b
    } else {
        a
    }
}

/// Loss applied to each residual after scaling by the square root of its observation weight.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum LeastSquaresLoss<T: RealScalar = f64> {
    /// Half the squared standardized residual.
    #[default]
    Squared,
    /// For a standardized residual `z`, the Huber loss is `0.5 * z²` when
    /// `abs(z) <= delta` and `delta * (abs(z) - 0.5 * delta)` otherwise.
    Huber {
        /// Positive cutoff in standardized residual units.
        delta: T,
    },
}

impl<T: RealScalar> LeastSquaresLoss<T> {
    fn cost(self, residual: T) -> T {
        let half = T::literal(0.5);
        match self {
            Self::Huber { delta } if residual.abs() > delta => {
                delta * (residual.abs() - half * delta)
            }
            _ => (half * residual) * residual,
        }
    }

    fn linearization_scale(self, residual: T) -> T {
        match self {
            Self::Huber { delta } if residual.abs() > delta => delta.sqrt() / residual.abs().sqrt(),
            _ => T::one(),
        }
    }
}

/// Settings for dense [`LevenbergMarquardt`].
///
/// The defaults for orthogonality, relative step, and relative cost are
/// `epsilon^(1/2)`, `epsilon^(2/3)`, and `epsilon^(3/4)` for the selected scalar.
#[derive(Clone, Debug)]
pub struct LevenbergMarquardtConfig<T: RealScalar = f64> {
    initial_damping: T,
    gradient_tolerance: T,
    step_tolerance: T,
    cost_tolerance: T,
    sqrt_weights: Option<Arc<[T]>>,
    loss: LeastSquaresLoss<T>,
    budget: Option<Arc<EvaluationBudget>>,
    parameter_names: Option<Vec<String>>,
}

impl<T: RealScalar> Default for LevenbergMarquardtConfig<T> {
    fn default() -> Self {
        let epsilon = T::epsilon();
        let sqrt_epsilon = epsilon.sqrt();
        Self {
            initial_damping: max(T::literal(1e-3), epsilon),
            gradient_tolerance: sqrt_epsilon,
            step_tolerance: epsilon.cbrt().powi(2),
            cost_tolerance: sqrt_epsilon * sqrt_epsilon.sqrt(),
            sqrt_weights: None,
            loss: LeastSquaresLoss::Squared,
            budget: None,
            parameter_names: None,
        }
    }
}

impl<T: RealScalar> LevenbergMarquardtConfig<T> {
    #[cfg(feature = "python")]
    pub(crate) const fn tolerances(&self) -> (T, T, T) {
        (
            self.gradient_tolerance,
            self.step_tolerance,
            self.cost_tolerance,
        )
    }

    /// Set the starting damping in column-scaled coordinates.
    ///
    /// # Errors
    /// Returns a configuration error outside the supported range `[epsilon, 1 / epsilon]`.
    pub fn with_initial_damping(mut self, damping: T) -> GaneshResult<Self> {
        let epsilon = T::epsilon();
        if !damping.is_finite() || !(epsilon..=T::one() / epsilon).contains(&damping) {
            return Err(GaneshError::ConfigError(format!(
                "initial damping must be in [{epsilon}, {}]",
                T::one() / epsilon
            )));
        }
        self.initial_damping = damping;
        Ok(self)
    }

    /// Set the residual/Jacobian orthogonality, relative step, and relative cost tolerances.
    ///
    /// # Errors
    /// Returns a configuration error unless all three tolerances are finite and positive.
    pub fn with_tolerances(mut self, gradient: T, step: T, cost: T) -> GaneshResult<Self> {
        use crate::core::utils::require_positive_finite;
        require_positive_finite(gradient, "gradient tolerance")?;
        require_positive_finite(step, "step tolerance")?;
        require_positive_finite(cost, "cost tolerance")?;
        self.gradient_tolerance = gradient;
        self.step_tolerance = step;
        self.cost_tolerance = cost;
        Ok(self)
    }

    /// Set one weight per observation in residual order, for example `1 / variance`.
    ///
    /// The loss is evaluated at `sqrt(weight) * residual`. A zero weight excludes
    /// that row from the cost, step, and rank calculation. Excluded rows may contain
    /// nonfinite residual or Jacobian entries.
    ///
    /// # Errors
    /// Weights must be finite and nonnegative, with at least one positive weight.
    /// Initialization checks that the number of weights matches the residual count.
    pub fn with_observation_weights(mut self, weights: impl AsRef<[T]>) -> GaneshResult<Self> {
        let weights = weights.as_ref();
        if weights
            .iter()
            .any(|&weight| !weight.is_finite() || weight < T::zero())
            || !weights.iter().any(|&weight| weight > T::zero())
        {
            return Err(GaneshError::ConfigError(
                "observation weights must be finite and nonnegative, with at least one positive weight"
                    .into(),
            ));
        }
        self.sqrt_weights = Some(weights.iter().copied().map(T::sqrt).collect());
        Ok(self)
    }

    /// Set the loss for each standardized residual. The default is squared loss.
    ///
    /// # Errors
    /// The Huber cutoff must be finite and positive.
    pub fn with_loss(mut self, loss: LeastSquaresLoss<T>) -> GaneshResult<Self> {
        if let LeastSquaresLoss::Huber { delta } = loss {
            crate::core::utils::require_positive_finite(delta, "Huber cutoff")?;
        }
        self.loss = loss;
        Ok(self)
    }

    /// Share a hard limit across residual callbacks, including finite-difference probes.
    ///
    /// The run returns its last accepted fit when it exhausts the budget after initialization.
    /// Exhaustion while building the starting model returns an evaluation-limit error.
    pub fn with_evaluation_budget(mut self, budget: Arc<EvaluationBudget>) -> Self {
        self.budget = Some(budget);
        self
    }

    fn sqrt_weight(&self, row: usize) -> T {
        self.sqrt_weights
            .as_ref()
            .map_or_else(T::one, |weights| weights[row])
    }

    fn is_ordinary_least_squares(&self) -> bool {
        self.sqrt_weights.is_none() && self.loss == LeastSquaresLoss::Squared
    }
}

impl<T: RealScalar> SupportsParameterNames for LevenbergMarquardtConfig<T> {
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

#[derive(Clone, Debug)]
struct Model<T: RealScalar, B: LinearAlgebra<T>> {
    x: Vector<T, B>,
    residuals: Vector<T, B>,
    linearized_residuals: Option<Vector<T, B>>,
    cost: T,
    jacobian: Matrix<T, B>,
    scales: Vector<T, B>,
    orthogonality: T,
}

/// Read-only progress information for dense least squares.
#[derive(Clone, Debug)]
pub struct LeastSquaresStatus<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    accepted: Option<Model<T, B>>,
    damping: T,
    radius: T,
    evals: EvalCounts,
    message: StatusMessage,
}

impl<T: RealScalar, B: LinearAlgebra<T>> Default for LeastSquaresStatus<T, B> {
    fn default() -> Self {
        Self {
            accepted: None,
            damping: T::zero(),
            radius: T::zero(),
            evals: EvalCounts::default(),
            message: StatusMessage::default(),
        }
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> LeastSquaresStatus<T, B> {
    /// The last accepted parameters.
    pub fn parameters(&self) -> Option<&Vector<T, B>> {
        self.accepted.as_ref().map(|model| &model.x)
    }

    /// Value of the configured loss at the last accepted point.
    pub fn cost(&self) -> Option<T> {
        self.accepted.as_ref().map(|model| model.cost)
    }

    fn reject(&mut self) {
        let maximum = T::one() / T::epsilon();
        if self.damping >= maximum {
            self.message
                .fail_with_message("LM damping reached its limit");
            self.message.set_stop_reason(StopReason::Stagnation);
        } else {
            self.damping = min(self.damping * T::literal(4.0), maximum);
            self.message.step_with_message("LM trial rejected");
        }
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Status for LeastSquaresStatus<T, B> {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn message(&self) -> &StatusMessage {
        &self.message
    }

    fn set_message(&mut self) -> &mut StatusMessage {
        &mut self.message
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> ProgressStatus for LeastSquaresStatus<T, B> {
    fn write_progress(&self, out: &mut String) -> std::fmt::Result {
        use std::fmt::Write;
        write!(out, "status={}", self.message)?;
        if let Some(cost) = self.cost() {
            write!(out, " cost={cost}")?;
        }
        Ok(())
    }
}

/// The fit and the numerical rank of its final residual Jacobian.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(bound(
    serialize = "T: serde::Serialize, B::VectorStorage: serde::Serialize, B::MatrixStorage: serde::Serialize"
))]
pub struct LeastSquaresSummary<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// The minimization result, with `fx` equal to the sum of the configured losses.
    /// Evaluation counts `f` and `g` count residual callback attempts and Jacobian evaluations.
    pub fit: MinimizationSummary<T, B>,
    /// Raw residuals in observation order at the last accepted point, including excluded rows.
    pub residuals: Vector<T, B>,
    /// Numerical rank of the undamped, column-scaled Jacobian used by the final model.
    /// Observation weights and any robust row scaling are included.
    pub jacobian_rank: usize,
    /// Absolute cutoff used on the diagonal of the scaled QR factor.
    pub rank_tolerance: T,
}

/// Dense unconstrained Levenberg–Marquardt.
///
/// The defaults use `f64` and [`NalgebraProvider`]. You can select a different
/// [`RealScalar`] and any provider that implements [`QrLeastSquares`].
///
/// Each trial solves an augmented least-squares system with Householder QR. Scaling
/// the Jacobian columns gives the step and trust radius comparable units across parameters.
/// The solver adjusts damping and the trust radius based on how well the model predicts
/// the actual reduction in cost.
/// With Huber loss, each model freezes the local robust row weights for its QR step
/// and uses the true Huber cost to accept or reject the trial.
///
/// ```
/// use ganesh::{
///     algorithms::least_squares::LevenbergMarquardt,
///     traits::{Algorithm, ResidualEvaluation},
///     Vector,
/// };
/// use std::convert::Infallible;
///
/// let observations = [1.0, 3.0, 5.0];
/// let problem = |x: &Vector, data: &[f64; 3]| {
///     Ok::<_, Infallible>(ResidualEvaluation {
///         residuals: data.map(|y| x.get(0) - y).into(),
///         jacobian: None,
///     })
/// };
/// let fit = LevenbergMarquardt::default().process_default(&problem, &observations, [0.0])?;
/// assert!((fit.fit.x.get(0) - 3.0).abs() < 1e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # References
///
/// - [Levenberg (1944)](https://doi.org/10.1090/qam/10666) — Damped least squares.
/// - [Marquardt (1963)](https://doi.org/10.1137/0111030) — The Marquardt nonlinear least-squares method.
/// - [Moré (1978)](https://doi.org/10.1007/BFb0067700) — Implementation theory and parameter scaling.
/// - [Huber (1964)](https://doi.org/10.1214/aoms/1177703732) — The robust loss.
#[derive(Clone, Copy, Debug)]
pub struct LevenbergMarquardt<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider>(
    PhantomData<(T, B)>,
);

impl<T: RealScalar, B: LinearAlgebra<T>> Default for LevenbergMarquardt<T, B> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

fn evaluate<T, B, P, U, E>(
    problem: &P,
    x: &Vector<T, B>,
    args: &U,
    config: &LevenbergMarquardtConfig<T>,
    evals: &mut EvalCounts,
) -> GaneshResult<ResidualEvaluation<T, B>, E>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: LeastSquaresProblem<T, B, U, E>,
{
    if let Some(budget) = &config.budget {
        budget.reserve()?;
    }
    evals.record_f();
    let result = problem
        .evaluate_residuals(x, args)
        .map_err(GaneshError::Evaluation)?;
    if result.jacobian.is_some() {
        evals.record_g();
    }
    Ok(result)
}

fn check_residual_count<E>(actual: usize, expected: usize) -> GaneshResult<(), E> {
    crate::traits::transform::check_dimension("least-squares residuals", actual, expected)
        .map_err(GaneshError::with_evaluation_error)
}

fn cost<T: RealScalar, B: LinearAlgebra<T>, E>(
    residuals: &Vector<T, B>,
    expected: usize,
    config: &LevenbergMarquardtConfig<T>,
) -> GaneshResult<T, E> {
    check_residual_count(residuals.len(), expected)?;
    let cost = if config.is_ordinary_least_squares() {
        T::literal(0.5) * residuals.dot(residuals)
    } else {
        (0..residuals.len()).fold(T::zero(), |sum, row| {
            let weight = config.sqrt_weight(row);
            if weight == T::zero() {
                sum
            } else {
                sum + config.loss.cost(weight * residuals.get(row))
            }
        })
    };
    if !cost.is_finite() {
        return Err(GaneshError::NumericalError(
            "nonfinite least-squares cost".into(),
        ));
    }
    Ok(cost)
}

fn linearize_residuals<T: RealScalar, B: LinearAlgebra<T>>(
    residuals: &Vector<T, B>,
    jacobian: &mut Matrix<T, B>,
    config: &LevenbergMarquardtConfig<T>,
) -> Option<Vector<T, B>> {
    if config.is_ordinary_least_squares() {
        return None;
    }
    let mut linearized = Vector::zeros(residuals.len());
    for row in 0..residuals.len() {
        let weight = config.sqrt_weight(row);
        if weight == T::zero() {
            for col in 0..jacobian.cols() {
                jacobian.set(row, col, T::zero());
            }
            continue;
        }
        // The same factor on both sides of the linearized residual gives
        // the gradient of the configured loss at this model's parameters.
        let standardized = weight * residuals.get(row);
        let robust_scale = config.loss.linearization_scale(standardized);
        linearized.set(row, robust_scale * standardized);
        let scale = robust_scale * weight;
        for col in 0..jacobian.cols() {
            jacobian.set(row, col, scale * jacobian.get(row, col));
        }
    }
    Some(linearized)
}

fn numerical_jacobian<T, B, P, U, E>(
    problem: &P,
    x: &Vector<T, B>,
    rows: usize,
    previous: Option<&Model<T, B>>,
    args: &U,
    config: &LevenbergMarquardtConfig<T>,
    evals: &mut EvalCounts,
) -> GaneshResult<Matrix<T, B>, E>
where
    T: RealScalar,
    B: QrLeastSquares<T>,
    P: LeastSquaresProblem<T, B, U, E>,
{
    let mut point = x.clone();
    let mut jacobian = Matrix::zeros(rows, x.len());
    let relative_step = T::epsilon().cbrt();
    let previous_scale = previous.map(|model| (&model.scales, model.model_residuals().norm()));
    for col in 0..x.len() {
        let center = x.get(col);
        // For a sensitive column, a unit parameter scale can give an overly wide probe.
        // Use the displacement that would change the previous linearized residual by its
        // norm, bounded below to limit cancellation and above by the original unit scale.
        let reference = previous_scale.map_or_else(T::one, |(scales, residual_norm)| {
            min(
                T::one(),
                max(relative_step, residual_norm / scales.get(col)),
            )
        });
        let step = relative_step * (center.abs() + reference);
        let (lower, upper) = (center - step, center + step);
        if !lower.is_finite() || !upper.is_finite() || upper <= lower {
            return Err(GaneshError::NumericalError(
                "least-squares finite-difference probe is not representable".into(),
            ));
        }
        point.set(col, upper);
        let plus = evaluate(problem, &point, args, config, evals)?.residuals;
        check_residual_count(plus.len(), rows)?;
        point.set(col, lower);
        let minus = evaluate(problem, &point, args, config, evals)?.residuals;
        check_residual_count(minus.len(), rows)?;
        point.set(col, center);
        for row in 0..rows {
            jacobian.set(row, col, (plus.get(row) - minus.get(row)) / (upper - lower));
        }
    }
    evals.record_g();
    Ok(jacobian)
}

impl<T: RealScalar, B: QrLeastSquares<T>> Model<T, B> {
    fn new<P, U, E>(
        problem: &P,
        point: (Vector<T, B>, ResidualEvaluation<T, B>, T),
        previous: Option<&Self>,
        args: &U,
        config: &LevenbergMarquardtConfig<T>,
        evals: &mut EvalCounts,
    ) -> GaneshResult<Self, E>
    where
        P: LeastSquaresProblem<T, B, U, E>,
    {
        let (x, evaluation, cost) = point;
        let ResidualEvaluation {
            residuals,
            jacobian,
        } = evaluation;
        let mut jacobian = match jacobian {
            Some(matrix) => matrix,
            None => {
                numerical_jacobian(problem, &x, residuals.len(), previous, args, config, evals)?
            }
        };
        if (jacobian.rows(), jacobian.cols()) != (residuals.len(), x.len()) {
            return Err(GaneshError::ConfigError(format!(
                "expected a {} by {} least-squares Jacobian, received {} by {}",
                residuals.len(),
                x.len(),
                jacobian.rows(),
                jacobian.cols()
            )));
        }

        let linearized_residuals = linearize_residuals(&residuals, &mut jacobian, config);
        let model_residuals = linearized_residuals.as_ref().unwrap_or(&residuals);
        let mut orthogonality = T::zero();
        let residual_norm = model_residuals.norm();
        let mut scales = Vector::zeros(x.len());
        for col in 0..jacobian.cols() {
            let norm = (0..jacobian.rows())
                .map(|row| jacobian.get(row, col))
                .fold(T::zero(), T::hypot);
            if !norm.is_finite() {
                return Err(GaneshError::NumericalError(
                    "nonfinite least-squares Jacobian".into(),
                ));
            }
            // Preserve previous scales as columns flatten, so a less sensitive
            // parameter does not immediately get a much larger step.
            let previous_scale = previous.map_or_else(T::zero, |model| model.scales.get(col));
            let scale = max(norm, previous_scale);
            let scale = if scale == T::zero() { T::one() } else { scale };
            scales.set(col, scale);
            if norm > T::zero() {
                let ratio = norm / scale;
                let mut dot = T::zero();
                for row in 0..jacobian.rows() {
                    let value = jacobian.get(row, col) / norm;
                    dot = value.mul_add(model_residuals.get(row), dot);
                    jacobian.set(row, col, value * ratio);
                }
                if residual_norm > T::zero() {
                    orthogonality = max(orthogonality, dot.abs() / residual_norm);
                }
            }
        }
        Ok(Self {
            x,
            residuals,
            linearized_residuals,
            cost,
            jacobian,
            scales,
            orthogonality,
        })
    }

    fn model_residuals(&self) -> &Vector<T, B> {
        self.linearized_residuals
            .as_ref()
            .unwrap_or(&self.residuals)
    }

    fn scaled_parameter_norm(&self) -> T {
        (0..self.x.len()).fold(T::zero(), |norm, i| {
            norm.hypot(self.x.get(i) * self.scales.get(i))
        })
    }
    fn scaled_step(&self, damping: T) -> Option<Vector<T, B>> {
        let (rows, cols) = (self.jacobian.rows(), self.jacobian.cols());
        let mut augmented = Matrix::<T, B>::zeros(rows + cols, cols);
        let diagonal = damping.sqrt();
        for col in 0..cols {
            for row in 0..rows {
                augmented.set(row, col, self.jacobian.get(row, col));
            }
            augmented.set(rows + col, col, diagonal);
        }
        let mut rhs = Vector::<T, B>::zeros(rows + cols);
        for row in 0..rows {
            rhs.set(row, -self.model_residuals().get(row));
        }
        B::qr_least_squares(augmented.into_storage(), rhs.into_storage()).map(Vector::from_storage)
    }

    fn rank(&self, active_rows: usize) -> (usize, T) {
        let dimension = active_rows.max(self.jacobian.cols());
        let diagonal = B::pivoted_qr_diagonal(self.jacobian.clone().into_storage());
        let magnitudes = (0..B::vector_len(&diagonal)).map(|i| B::vector_get(&diagonal, i).abs());
        let tolerance =
            T::literal(dimension as f64) * T::epsilon() * magnitudes.clone().fold(T::zero(), max);
        let rank = magnitudes.filter(|&value| value > tolerance).count();
        (rank, tolerance)
    }
}

impl<T: RealScalar, B: QrLeastSquares<T>> LevenbergMarquardt<T, B> {
    fn trial<P, U, E>(
        problem: &P,
        status: &mut LeastSquaresStatus<T, B>,
        args: &U,
        config: &LevenbergMarquardtConfig<T>,
    ) -> GaneshResult<(), E>
    where
        P: LeastSquaresProblem<T, B, U, E>,
    {
        let model = status.accepted.as_ref().ok_or_else(|| {
            GaneshError::ConfigError("least squares requires an initialized model".into())
        })?;
        let Some(step) = model.scaled_step(status.damping) else {
            status.reject();
            return Ok(());
        };
        let step_norm = step.norm();
        if !step_norm.is_finite() || step_norm > status.radius {
            status.reject();
            return Ok(());
        }
        let mut x = model.x.clone();
        for i in 0..x.len() {
            x.set(i, x.get(i) + step.get(i) / model.scales.get(i));
        }
        if !x.all_finite() || x == model.x {
            status.reject();
            return Ok(());
        }
        let change = &model.jacobian * &step;
        let half = T::literal(0.5);
        let predicted = (-half).mul_add(change.dot(&change), -model.model_residuals().dot(&change));
        if !predicted.is_finite() || predicted <= T::zero() {
            status.reject();
            return Ok(());
        }

        let evaluation = evaluate(problem, &x, args, config, &mut status.evals)?;
        let trial_cost = cost(&evaluation.residuals, model.residuals.len(), config)?;
        let actual = model.cost - trial_cost;
        let ratio = actual / predicted;
        if ratio < T::literal(0.25) {
            status.radius = min(status.radius, step_norm * half);
        }
        if ratio <= T::literal(1e-4) {
            status.reject();
            return Ok(());
        }

        let scaled_norm = model.scaled_parameter_norm();
        let small_step = scaled_norm.is_finite()
            && step_norm <= config.step_tolerance * (T::one() + scaled_norm);
        let small_reduction = max(actual, predicted) <= config.cost_tolerance * model.cost;
        let next = Model::new(
            problem,
            (x, evaluation, trial_cost),
            Some(model),
            args,
            config,
            &mut status.evals,
        )?;
        status.accepted = Some(next);
        if ratio > T::literal(0.75) && step_norm >= status.radius * half {
            status.radius = status.radius * T::literal(2.0);
        }
        let adjustment = T::literal(2.0).mul_add(min(ratio, T::one()), -T::one());
        let factor = max(T::one() - adjustment.powi(3), T::literal(1.0 / 3.0));
        let epsilon = T::epsilon();
        status.damping = min(max(status.damping * factor, epsilon), T::one() / epsilon);
        if small_reduction {
            status.message.succeed_with_message("LM cost converged");
        } else if small_step {
            status.message.succeed_with_message("LM step converged");
        } else {
            status.message.step();
        }
        Ok(())
    }
}

impl<T, B, P, U, E> Algorithm<P, LeastSquaresStatus<T, B>, U, GaneshError<E>>
    for LevenbergMarquardt<T, B>
where
    T: RealScalar,
    B: QrLeastSquares<T>,
    P: LeastSquaresProblem<T, B, U, E>,
{
    type Summary = LeastSquaresSummary<T, B>;
    type Config = LevenbergMarquardtConfig<T>;
    type Init = Vector<T, B>;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut LeastSquaresStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> GaneshResult<(), E> {
        status.reset();
        if init.is_empty() || !init.all_finite() {
            return Err(GaneshError::ConfigError(
                "least squares requires a nonempty and finite starting point".into(),
            ));
        }
        let evaluation = evaluate(problem, init, args, config, &mut status.evals)?;
        let rows = evaluation.residuals.len();
        if rows == 0 {
            return Err(GaneshError::ConfigError(
                "least squares requires at least one residual".into(),
            ));
        }
        if let Some(weights) = &config.sqrt_weights {
            crate::traits::transform::check_dimension(
                "least-squares observation weights",
                weights.len(),
                rows,
            )
            .map_err(GaneshError::with_evaluation_error)?;
        }
        let initial_cost = cost(&evaluation.residuals, rows, config)?;
        let model = Model::new(
            problem,
            (init.clone(), evaluation, initial_cost),
            None,
            args,
            config,
            &mut status.evals,
        )?;
        status.radius = max(model.scaled_parameter_norm(), T::one());
        status.accepted = Some(model);
        status.damping = config.initial_damping;
        status.message.initialize();
        Ok(())
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut LeastSquaresStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> GaneshResult<(), E> {
        if let Err(error) = Self::trial(problem, status, args, config) {
            if let Some(limit) = error
                .exhausted_evaluation_limit(|source| problem.exhausted_evaluation_limit(source))
            {
                status.message.stop_at_evaluation_limit(limit);
            } else if matches!(error, GaneshError::NumericalError(_))
                || matches!(&error, GaneshError::Evaluation(source) if problem.is_recoverable_trial_error(source))
            {
                status.reject();
            } else {
                return Err(error);
            }
        }
        Ok(())
    }

    fn check_termination(
        &self,
        status: &mut LeastSquaresStatus<T, B>,
        config: &Self::Config,
    ) -> ControlFlow<()> {
        if status.message.stops_minimization() {
            return ControlFlow::Break(());
        }
        if status
            .accepted
            .as_ref()
            .is_some_and(|model| model.orthogonality <= config.gradient_tolerance)
        {
            status
                .message
                .succeed_with_message("LM residuals orthogonal to Jacobian");
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    fn summarize(
        &self,
        _current_step: usize,
        _problem: &P,
        status: &LeastSquaresStatus<T, B>,
        _args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> GaneshResult<Self::Summary, E> {
        let model = status.accepted.as_ref().ok_or_else(|| {
            GaneshError::ConfigError("least squares requires an initialized model".into())
        })?;
        let active_rows = config
            .sqrt_weights
            .as_ref()
            .map_or(model.residuals.len(), |weights| {
                weights.iter().filter(|&&weight| weight > T::zero()).count()
            });
        let (jacobian_rank, rank_tolerance) = model.rank(active_rows);
        Ok(LeastSquaresSummary {
            fit: MinimizationSummary::from_fit(
                init,
                (&model.x, model.cost),
                &status.message,
                status.evals,
                config.parameter_names.as_deref(),
                None,
                Uncertainty::NotRequested,
            ),
            residuals: model.residuals.clone(),
            jacobian_rank,
            rank_tolerance,
        })
    }

    fn default_callbacks(
    ) -> Callbacks<Self, P, LeastSquaresStatus<T, B>, U, GaneshError<E>, Self::Config> {
        Callbacks::empty().with_terminator(MaxSteps(400))
    }
}
