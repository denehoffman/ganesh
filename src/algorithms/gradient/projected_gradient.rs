use std::ops::ControlFlow;

use super::GradientStatus;
use crate::{
    core::{
        utils::require_positive_finite, LinearAlgebra, MinimizationSummary, NalgebraProvider,
        RealScalar, Uncertainty, Vector,
    },
    error::{GaneshError, GaneshResult},
    traits::{
        projection::project_checked, transform::check_dimension, Algorithm, Gradient, Projection,
        StopReason, SupportsParameterNames,
    },
};

/// Configuration for projected gradient on a closed convex set.
pub struct ProjectedGradientConfig<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    projection: Box<dyn Projection<T, B>>,
    step_size: T,
    gradient_tolerance: T,
    max_backtracks: usize,
    parameter_names: Option<Vec<String>>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> ProjectedGradientConfig<T, B> {
    /// Use the given projection with unit trial step size and a projected gradient tolerance of `sqrt(epsilon)`.
    pub fn new(projection: impl Projection<T, B> + 'static) -> Self {
        Self {
            projection: Box::new(projection),
            step_size: T::one(),
            gradient_tolerance: T::epsilon().sqrt(),
            max_backtracks: 50,
            parameter_names: None,
        }
    }

    /// Set the step size used to compute the projected trial point.
    ///
    /// # Errors
    /// Returns a configuration error unless `step_size` is finite and positive.
    pub fn with_step_size(mut self, step_size: T) -> GaneshResult<Self> {
        require_positive_finite(step_size, "projected gradient step size")?;
        self.step_size = step_size;
        Ok(self)
    }

    /// Set the absolute tolerance for the Euclidean norm of the projected gradient mapping.
    ///
    /// # Errors
    /// Returns a configuration error unless `tolerance` is finite and positive.
    pub fn with_gradient_tolerance(mut self, tolerance: T) -> GaneshResult<Self> {
        require_positive_finite(tolerance, "projected gradient tolerance")?;
        self.gradient_tolerance = tolerance;
        Ok(self)
    }

    /// Set how many times the line search may halve its step after the first trial.
    pub const fn with_max_backtracks(mut self, max_backtracks: usize) -> Self {
        self.max_backtracks = max_backtracks;
        self
    }

    fn direction(
        &self,
        point: &Vector<T, B>,
        gradient: &Vector<T, B>,
    ) -> GaneshResult<Direction<T, B>> {
        check_dimension(
            "projected-gradient objective gradient",
            gradient.len(),
            point.len(),
        )?;
        if !gradient.all_finite() {
            return Err(GaneshError::NumericalError(
                "nonfinite objective gradient".into(),
            ));
        }
        let target = project_checked(
            self.projection.as_ref(),
            &point.add_scaled(gradient, -self.step_size),
        )?;
        let displacement = target.sub(point);
        let residual = displacement.norm() / self.step_size;
        let slope = displacement.dot(gradient);
        if !residual.is_finite() || !slope.is_finite() {
            return Err(GaneshError::NumericalError(
                "nonfinite projected-gradient direction".into(),
            ));
        }
        Ok(Direction {
            target,
            displacement,
            residual,
            slope,
        })
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> SupportsParameterNames for ProjectedGradientConfig<T, B> {
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

/// Result of projected-gradient minimization.
#[derive(Clone, Debug)]
pub struct ProjectedGradientSummary<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Fit in the original problem coordinates.
    pub fit: MinimizationSummary<T, B>,
    /// Norm of the projected gradient mapping at the returned point, when initialized.
    pub projected_gradient_norm: Option<T>,
}

#[derive(Clone, Debug)]
struct Direction<T: RealScalar, B: LinearAlgebra<T>> {
    target: Vector<T, B>,
    displacement: Vector<T, B>,
    residual: T,
    slope: T,
}

/// Smooth minimization over a closed convex set with a supplied Euclidean projection.
///
/// The optimizer projects the starting point before evaluating the objective.
/// Each iteration projects `x - step_size * gradient` once, then uses Armijo
/// backtracking on the segment between the current point and its projected trial.
/// You can provide an analytic gradient when the objective is only defined on
/// the feasible set, since the default numerical gradient can probe outside it.
///
/// ```
/// use ganesh::{
///     algorithms::gradient::{ProjectedGradient, ProjectedGradientConfig},
///     traits::{Algorithm, FixedTracePsd, ValueGradientObjective},
///     Vector,
/// };
///
/// // Maximize the off-diagonal of a trace-one PSD matrix. The optimum is 1/2.
/// let projection = FixedTracePsd::symmetric(&[2], 1.0)?;
/// let objective = ValueGradientObjective::new(|x: &Vector, _: &()| {
///     (-x.get(1) / std::f64::consts::SQRT_2, [0.0, -std::f64::consts::FRAC_1_SQRT_2, 0.0].into())
/// });
/// let result = ProjectedGradient::default().process_with_default_callbacks(
///     &objective, &(), [0.5, 0.0, 0.5], ProjectedGradientConfig::new(projection),
/// )?;
/// assert!(result.fit.message.success());
/// assert!((result.fit.fx + 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # References
///
/// - [Levitin and Polyak (1966)](https://doi.org/10.1016/0041-5553(66)90114-5) — Early gradient projection methods.
/// - [Bertsekas (1976)](https://doi.org/10.1109/TAC.1976.1101194) — Armijo search along the segment to a projected gradient trial.
#[derive(Clone, Debug)]
pub struct ProjectedGradient<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    direction: Option<Direction<T, B>>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> Default for ProjectedGradient<T, B> {
    fn default() -> Self {
        Self { direction: None }
    }
}

impl<T, B, P, U, E> Algorithm<P, GradientStatus<T, B>, U, GaneshError<E>>
    for ProjectedGradient<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: Gradient<T, B, U, E>,
{
    type Summary = ProjectedGradientSummary<T, B>;
    type Config = ProjectedGradientConfig<T, B>;
    type Init = Vector<T, B>;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut GradientStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> GaneshResult<(), E> {
        self.direction = None;
        if init.is_empty() || !init.all_finite() {
            status.reject_initial_geometry(
                init,
                GaneshError::ConfigError("the starting point must have finite coordinates".into()),
            );
            return Ok(());
        }
        let point = match project_checked(config.projection.as_ref(), init) {
            Ok(point) => point,
            Err(error @ GaneshError::ConfigError(_)) => {
                status.reject_initial_geometry(init, error);
                return Ok(());
            }
            Err(error) => return Err(error.with_evaluation_error()),
        };
        status.evals.record_fg();
        let (fx, gradient) = problem
            .evaluate_with_gradient(&point, args)
            .map_err(GaneshError::Evaluation)?;
        if fx.is_finite() {
            self.direction = Some(
                config
                    .direction(&point, &gradient)
                    .map_err(GaneshError::with_evaluation_error)?,
            );
        }
        status.initialize(point, fx);
        Ok(())
    }

    fn check_termination(
        &self,
        status: &mut GradientStatus<T, B>,
        config: &Self::Config,
    ) -> ControlFlow<()> {
        if self
            .direction
            .as_ref()
            .is_some_and(|direction| direction.residual <= config.gradient_tolerance)
        {
            status
                .message
                .succeed_with_message("projected gradient tolerance reached");
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut GradientStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> GaneshResult<(), E> {
        let Some(direction) = &self.direction else {
            return Err(GaneshError::NumericalError(
                "projected-gradient state has no direction".into(),
            ));
        };
        if direction.slope >= T::zero() {
            status
                .message
                .fail_with_message("projection did not produce a descent direction");
            status.message.set_stop_reason(StopReason::NumericalFailure);
            return Ok(());
        }

        let mut alpha = T::one();
        let mut rejected = None;
        for _ in 0..=config.max_backtracks {
            let point = if alpha == T::one() {
                direction.target.clone()
            } else {
                status.x.add_scaled(&direction.displacement, alpha)
            };
            if point == status.x {
                break;
            }
            status.evals.record_fg();
            match problem.evaluate_with_gradient(&point, args) {
                Ok((fx, gradient)) => {
                    let threshold = (alpha * T::literal(1e-4)).mul_add(direction.slope, status.fx);
                    if fx.is_finite() && fx <= threshold && gradient.all_finite() {
                        self.direction = Some(
                            config
                                .direction(&point, &gradient)
                                .map_err(GaneshError::with_evaluation_error)?,
                        );
                        status.set_position(point, fx);
                        return Ok(());
                    }
                }
                Err(error) => {
                    if let Some(limit) = problem.exhausted_evaluation_limit(&error) {
                        status.message.stop_at_evaluation_limit(limit);
                        return Ok(());
                    }
                    if !problem.is_recoverable_trial_error(&error) {
                        return Err(GaneshError::Evaluation(error));
                    }
                    rejected = Some(error);
                }
            }
            alpha = alpha * T::literal(0.5);
        }
        if let Some(error) = rejected {
            return Err(GaneshError::Evaluation(error));
        }
        status
            .message
            .fail_with_message("projected-gradient line search reached its limit");
        status.message.set_stop_reason(StopReason::Stagnation);
        Ok(())
    }

    fn summarize(
        &self,
        _current_step: usize,
        _problem: &P,
        status: &GradientStatus<T, B>,
        _args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> GaneshResult<Self::Summary, E> {
        Ok(ProjectedGradientSummary {
            fit: status.to_summary(
                init,
                config.parameter_names.as_deref(),
                None,
                Uncertainty::NotRequested,
            ),
            projected_gradient_norm: self.direction.as_ref().map(|direction| direction.residual),
        })
    }

    fn reset(&mut self) {
        self.direction = None;
    }
}
