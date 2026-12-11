use crate::algorithms::{
    gradient::GradientStatus, line_search::StrongWolfeLineSearch, stop_on_evaluation_limit,
};
use crate::core::{
    Callbacks, LinearAlgebra, MaxSteps, MinimizationSummary, NalgebraProvider, RealScalar,
    SymmetricEigen, Vector,
};
use crate::error::GaneshResult;
use crate::traits::{
    Algorithm, Gradient, LineSearch, LineSearchOutput, LineSearchStart, Status,
    SupportsParameterNames, Terminator, Transform, TransformedProblem,
};
use std::marker::PhantomData;
use std::ops::ControlFlow;

/// Terminates [`ConjugateGradient`] once the gradient norm is sufficiently small.
#[derive(Clone)]
pub struct ConjugateGradientGTerminator<T: RealScalar = f64> {
    /// Absolute gradient-norm tolerance.
    pub eps_abs: T,
}

impl<T: RealScalar, B: LinearAlgebra<T>, L> SupportsParameterNames
    for ConjugateGradientConfig<T, B, L>
{
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

impl<T: RealScalar> Default for ConjugateGradientGTerminator<T> {
    fn default() -> Self {
        Self {
            eps_abs: T::epsilon().cbrt(),
        }
    }
}

impl<T: RealScalar> ConjugateGradientGTerminator<T> {
    /// Construct a gradient terminator with a validated absolute tolerance.
    pub fn new(eps_abs: T) -> GaneshResult<Self> {
        crate::core::utils::require_positive_finite(eps_abs, "eps_abs")?;
        Ok(Self { eps_abs })
    }
}

impl<T, B, L, P, U, E>
    Terminator<
        ConjugateGradient<T, B, L>,
        P,
        GradientStatus<T, B>,
        U,
        E,
        ConjugateGradientConfig<T, B, L>,
    > for ConjugateGradientGTerminator<T>
where
    T: RealScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    P: Gradient<T, B, U, E>,
    L: for<'a> LineSearch<T, B, TransformedProblem<'a, P, T, B>, U, E>
        + Clone
        + Default
        + Send
        + Sync,
{
    fn check_for_termination(
        &mut self,
        _current_step: usize,
        algorithm: &mut ConjugateGradient<T, B, L>,
        _problem: &P,
        status: &mut GradientStatus<T, B>,
        _args: &U,
        _config: &ConjugateGradientConfig<T, B, L>,
    ) -> ControlFlow<()> {
        if algorithm.gradient.norm() < self.eps_abs {
            status
                .set_message()
                .succeed_with_message("GRADIENT CONVERGED");
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

/// The update formula used to compute the nonlinear conjugate-gradient coefficient `beta_k`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ConjugateGradientUpdate {
    /// Fletcher–Reeves update.
    FletcherReeves,
    /// Polak–Ribiere update clipped at zero.
    #[default]
    PolakRibierePlus,
    /// Hestenes–Stiefel update clipped at zero.
    HestenesStiefelPlus,
    /// Dai–Yuan update.
    DaiYuan,
    /// Hager–Zhang update.
    HagerZhang,
}

/// Configuration for the scalar- and linear-algebra-generic nonlinear conjugate-gradient optimizer.
pub struct ConjugateGradientConfig<
    T: RealScalar = f64,
    B: LinearAlgebra<T> = NalgebraProvider,
    L = StrongWolfeLineSearch<T, B>,
> {
    /// Conjugate-gradient coefficient update.
    update: ConjugateGradientUpdate,
    /// Line-search implementation.
    line_search: L,
    /// Optional user-facing parameter names copied into summaries.
    parameter_names: Option<Vec<String>>,
    /// Optional coordinate transform.
    transform: Option<Box<dyn Transform<T, B>>>,
}

impl<T, B, L> Default for ConjugateGradientConfig<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    L: Default,
{
    fn default() -> Self {
        Self {
            update: ConjugateGradientUpdate::default(),
            line_search: L::default(),
            parameter_names: None,
            transform: None,
        }
    }
}

impl<T, B, L> ConjugateGradientConfig<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Create a configuration with default hyperparameters.
    pub fn new() -> Self
    where
        L: Default,
    {
        Self::default()
    }

    /// Replace the line-search implementation, changing the configuration's line-search type.
    pub fn with_line_search<N>(self, line_search: N) -> ConjugateGradientConfig<T, B, N> {
        ConjugateGradientConfig {
            update: self.update,
            line_search,
            parameter_names: self.parameter_names,
            transform: self.transform,
        }
    }

    /// Select the coefficient update formula.
    pub const fn with_update(mut self, update: ConjugateGradientUpdate) -> Self {
        self.update = update;
        self
    }

    /// Configure a coordinate transform.
    pub fn with_transform<X>(mut self, transform: X) -> Self
    where
        X: Transform<T, B> + 'static,
    {
        self.transform = Some(Box::new(transform));
        self
    }
}

/// Scalar- and linear-algebra-generic nonlinear conjugate-gradient optimizer.
///
/// If a line search runs out of its [evaluation budget](crate::core::EvaluationBudget), you get
/// the last accepted fit with [`crate::traits::StopReason::EvaluationLimit`], and the solver skips
/// the final Hessian. The run returns an error if the budget runs out before it has both the
/// initial value and gradient.
///
/// # References
///
/// - [Hestenes and Stiefel (1952)](https://doi.org/10.6028/jres.049.044) — The linear conjugate-gradient method and the coefficient used in the Hestenes–Stiefel update.
/// - [Fletcher and Reeves (1964)](https://doi.org/10.1093/comjnl/7.2.149) — The Fletcher–Reeves nonlinear update.
/// - [Polak and Ribière (1969)](https://numdam.org/item/M2AN_1969__3_1_35_0/) — The Polak–Ribière coefficient.
/// - [Dai and Yuan (1999)](https://doi.org/10.1137/S1052623497318992) — The Dai–Yuan coefficient.
/// - [Hager and Zhang (2005)](https://doi.org/10.1137/030601880) — The Hager–Zhang coefficient and line search.
#[derive(Clone, Debug)]
pub struct ConjugateGradient<
    T: RealScalar = f64,
    B: LinearAlgebra<T> = NalgebraProvider,
    L = StrongWolfeLineSearch<T, B>,
> {
    x: Vector<T, B>,
    fx: T,
    gradient: Vector<T, B>,
    direction: Vector<T, B>,
    line_search: L,
    _provider: PhantomData<B>,
}

impl<T, B, L> Default for ConjugateGradient<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    L: Default,
{
    fn default() -> Self {
        Self {
            x: Vector::zeros(0),
            fx: T::infinity(),
            gradient: Vector::zeros(0),
            direction: Vector::zeros(0),
            line_search: L::default(),
            _provider: PhantomData,
        }
    }
}

impl<T, B, L> ConjugateGradient<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn beta(&self, update: ConjugateGradientUpdate, next: &Vector<T, B>) -> T {
        let y = next.sub(&self.gradient);
        let gradient_norm_sq = self.gradient.dot(&self.gradient);
        let next_norm_sq = next.dot(next);
        let direction_y = self.direction.dot(&y);
        let zero = T::zero();
        let beta = match update {
            ConjugateGradientUpdate::FletcherReeves => {
                if gradient_norm_sq <= T::epsilon() {
                    zero
                } else {
                    next_norm_sq / gradient_norm_sq
                }
            }
            ConjugateGradientUpdate::PolakRibierePlus => {
                if gradient_norm_sq <= T::epsilon() {
                    zero
                } else {
                    let value = next.dot(&y) / gradient_norm_sq;
                    if value > zero {
                        value
                    } else {
                        zero
                    }
                }
            }
            ConjugateGradientUpdate::HestenesStiefelPlus => {
                if direction_y.abs() <= T::epsilon() {
                    zero
                } else {
                    let value = next.dot(&y) / direction_y;
                    if value > zero {
                        value
                    } else {
                        zero
                    }
                }
            }
            ConjugateGradientUpdate::DaiYuan => {
                if direction_y.abs() <= T::epsilon() {
                    zero
                } else {
                    next_norm_sq / direction_y
                }
            }
            ConjugateGradientUpdate::HagerZhang => {
                if direction_y.abs() <= T::epsilon() {
                    zero
                } else {
                    let correction = y.sub(
                        &self
                            .direction
                            .scale(T::literal(2.0) * y.dot(&y) / direction_y),
                    );
                    correction.dot(next) / direction_y
                }
            }
        };
        if beta.is_finite() {
            beta
        } else {
            zero
        }
    }
}

impl<T, B, L, P, U, E> Algorithm<P, GradientStatus<T, B>, U, E> for ConjugateGradient<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T> + SymmetricEigen<T>,
    P: Gradient<T, B, U, E>,
    L: for<'a> LineSearch<T, B, TransformedProblem<'a, P, T, B>, U, E>
        + Clone
        + Default
        + Send
        + Sync,
{
    type Summary = MinimizationSummary<T, B>;
    type Config = ConjugateGradientConfig<T, B, L>;
    type Init = Vector<T, B>;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut GradientStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        self.x = match transformed.initial_position(init) {
            Ok(position) => position,
            Err(error) => {
                status.reject_initial_geometry(init, error);
                return Ok(());
            }
        };
        (self.fx, self.gradient) = transformed.evaluate_with_gradient(&self.x, args)?;
        self.direction = self.gradient.neg();
        self.line_search = config.line_search.clone();
        status.evals.record_fg();
        status.initialize(init.clone(), self.fx);
        Ok(())
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut GradientStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        if self.direction.dot(&self.gradient) >= T::zero() {
            self.direction = self.gradient.neg();
        }
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let LineSearchOutput {
            alpha,
            fx,
            gradient,
        } = match self.line_search.search_from(
            LineSearchStart {
                x: &self.x,
                fx: self.fx,
                gradient: &self.gradient,
            },
            &self.direction,
            None,
            &transformed,
            args,
            &mut status.evals,
        ) {
            Ok(Ok(trial)) => trial,
            Ok(Err(_)) => {
                self.direction = self.gradient.neg();
                return Ok(());
            }
            Err(error) => return stop_on_evaluation_limit(status, problem, error),
        };
        self.x = self.x.add_scaled(&self.direction, alpha);
        self.fx = fx;
        let beta = self.beta(config.update, &gradient);
        self.gradient = gradient;
        self.direction = self.gradient.neg().add_scaled(&self.direction, beta);
        if self.direction.dot(&self.gradient) >= T::zero() {
            self.direction = self.gradient.neg();
        }
        status.set_position(transformed.to_external(&self.x), self.fx);
        Ok(())
    }

    fn postprocessing(
        &mut self,
        problem: &P,
        status: &mut GradientStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        status.estimate_uncertainty(
            || {
                let transformed = TransformedProblem::new(problem, config.transform.as_deref());
                problem.hessian(&transformed.to_external(&self.x), args)
            },
            |error| problem.exhausted_evaluation_limit(error),
        );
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
    ) -> Result<Self::Summary, E> {
        Ok(status.to_summary(
            init,
            config.parameter_names.as_deref(),
            config.transform.as_deref(),
            status.uncertainty.clone(),
        ))
    }

    fn reset(&mut self) {
        self.x = Vector::zeros(0);
        self.fx = T::infinity();
        self.gradient = Vector::zeros(0);
        self.direction = Vector::zeros(0);
        self.line_search = L::default();
    }

    fn default_callbacks() -> Callbacks<Self, P, GradientStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty()
            .with_terminator(ConjugateGradientGTerminator::default())
            .with_terminator(MaxSteps::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        algorithms::line_search::HagerZhangLineSearch, core::MaxSteps, test_functions::Rosenbrock,
        traits::Bounds,
    };
    use approx::assert_relative_eq;

    #[test]
    fn test_conjugate_gradient_polak_ribiere_plus() {
        let problem = Rosenbrock { n: 2 };
        let mut solver = ConjugateGradient::<f64>::default();
        let result = solver
            .process(
                &problem,
                &(),
                Vector::from_vec(vec![-1.2, 1.0]),
                ConjugateGradientConfig::<f64>::default()
                    .with_update(ConjugateGradientUpdate::PolakRibierePlus),
                ConjugateGradient::<f64>::default_callbacks().with_terminator(MaxSteps(1_000)),
            )
            .unwrap();
        assert!(
            result.message.success(),
            "{} (fx = {})",
            result.message,
            result.fx
        );
        assert!(result.fx < 1e-10);
        assert_relative_eq!(result.x.get(0), 1.0, epsilon = 1e-5);
        assert_relative_eq!(result.x.get(1), 1.0, epsilon = 2e-5);
        assert!(result.standard_errors().unwrap().all_finite());
    }

    #[test]
    fn test_conjugate_gradient_hager_zhang() {
        let problem = Rosenbrock { n: 2 };
        let mut solver =
            ConjugateGradient::<f64, NalgebraProvider, HagerZhangLineSearch>::default();
        let result = solver
            .process(
                &problem,
                &(),
                Vector::from_vec(vec![-1.2, 1.0]),
                ConjugateGradientConfig::<f64, NalgebraProvider, HagerZhangLineSearch>::default()
                    .with_update(ConjugateGradientUpdate::HagerZhang)
                    .with_line_search(HagerZhangLineSearch::<f64>::default()),
                ConjugateGradient::<f64, NalgebraProvider, HagerZhangLineSearch>::default_callbacks().with_terminator(MaxSteps(1_000)),
            )
            .unwrap();
        assert!(result.message.success());
        assert!(result.fx < 1e-10);
    }

    #[test]
    fn test_conjugate_gradient_fletcher_reeves_with_transform() {
        let problem = Rosenbrock { n: 2 };
        let mut solver = ConjugateGradient::<f64>::default();
        let result = solver
            .process(
                &problem,
                &(),
                Vector::from_vec(vec![-1.2, 1.0]),
                ConjugateGradientConfig::<f64>::default()
                    .with_update(ConjugateGradientUpdate::FletcherReeves)
                    .with_transform(Bounds::new([(-2.0, 2.0), (-1.0, 3.0)]).unwrap()),
                ConjugateGradient::<f64>::default_callbacks().with_terminator(MaxSteps(10_000)),
            )
            .unwrap();
        assert!(
            result.message.success(),
            "{} (fx = {})",
            result.message,
            result.fx
        );
        assert!(result.fx < 1e-10);
        assert!(result.x.get(0) >= -2.0 && result.x.get(0) <= 2.0);
        assert!(result.x.get(1) >= -1.0 && result.x.get(1) <= 3.0);
    }

    #[test]
    fn provider_conjugate_gradient_runs_f32_with_bounds() {
        let problem = Rosenbrock { n: 2 };
        let bounds = Bounds::new([(-2.0_f32, 2.0), (-1.0, 3.0)]).unwrap();
        let config = ConjugateGradientConfig::<f32>::default().with_transform(bounds);
        let mut solver = ConjugateGradient::<f32>::default();
        let result = solver
            .process(
                &problem,
                &(),
                Vector::from_vec(vec![-1.2, 1.0]),
                config,
                ConjugateGradient::<f32>::default_callbacks().with_terminator(MaxSteps(5_000)),
            )
            .unwrap();
        assert!(result.fx < 1e-3);
        assert!((result.x.get(0) - 1.0).abs() < 0.05);
        assert!((result.x.get(1) - 1.0).abs() < 0.05);
    }
}
