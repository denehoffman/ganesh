//! Scalar- and linear-algebra-generic limited-memory BFGS with native box projection.

use crate::algorithms::gradient::GradientStatus;
use crate::algorithms::line_search::StrongWolfeLineSearch;
use crate::core::checkpoints::checkpoint_type_name;
use crate::core::{
    Callbacks, DiskCheckpoint, LinearAlgebra, LinearSolve, LuSolver, Matrix, MinimizationSummary,
    NalgebraProvider, RealScalar, SymmetricEigen, Vector,
};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::transform::{
    check_checkpoint_position, check_checkpoint_transform, check_dimension,
};
use crate::traits::{
    Algorithm, CheckpointableAlgorithm, Gradient, LineSearch, LineSearchOutput, LineSearchStart,
    ScalarBound, Status, StopReason, SupportsParameterNames, Terminator, Transform,
    TransformedProblem,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{marker::PhantomData, ops::ControlFlow, sync::Arc};

/// Yields positive breakpoints in stable order, deferring the heap until a second
/// breakpoint is requested. The first interval needs only a minimum scan.
struct BreakpointOrder<'a, T> {
    breakpoints: &'a [T],
    indices: Vec<usize>,
    first: Option<usize>,
    heapified: bool,
}

impl<'a, T: RealScalar> BreakpointOrder<'a, T> {
    fn new(breakpoints: &'a [T]) -> Self {
        let mut indices = Vec::with_capacity(breakpoints.len());
        let mut first = None;
        for (index, &value) in breakpoints.iter().enumerate() {
            if value > T::zero() {
                if first.is_none_or(|position| value < breakpoints[indices[position]]) {
                    first = Some(indices.len());
                }
                indices.push(index);
            }
        }
        Self {
            breakpoints,
            indices,
            first,
            heapified: false,
        }
    }

    fn earlier(&self, a: usize, b: usize) -> bool {
        self.breakpoints[a] < self.breakpoints[b]
            || (self.breakpoints[a] == self.breakpoints[b] && a < b)
    }

    fn sift_down(&mut self, mut parent: usize) {
        while 2 * parent + 1 < self.indices.len() {
            let mut child = 2 * parent + 1;
            if child + 1 < self.indices.len()
                && self.earlier(self.indices[child + 1], self.indices[child])
            {
                child += 1;
            }
            if !self.earlier(self.indices[child], self.indices[parent]) {
                break;
            }
            self.indices.swap(parent, child);
            parent = child;
        }
    }
}

impl<T: RealScalar> Iterator for BreakpointOrder<'_, T> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(position) = self.first.take() {
            return Some(self.indices.swap_remove(position));
        }
        if self.indices.is_empty() {
            return None;
        }
        if !self.heapified {
            for parent in (0..self.indices.len() / 2).rev() {
                self.sift_down(parent);
            }
            self.heapified = true;
        }
        let index = self.indices.swap_remove(0);
        self.sift_down(0);
        Some(index)
    }
}

macro_rules! lbfgsb_terminator {
    ($name:ident, $default:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone)]
        pub struct $name<T: RealScalar = f64> {
            eps_abs: T,
        }

        impl<T: RealScalar> Default for $name<T> {
            fn default() -> Self {
                Self { eps_abs: $default }
            }
        }

        impl<T: RealScalar> $name<T> {
            /// Construct the terminator with a validated absolute tolerance.
            pub fn new(eps_abs: T) -> GaneshResult<Self> {
                crate::core::utils::require_positive_finite(eps_abs, "eps_abs")?;
                Ok(Self { eps_abs })
            }
        }
    };
}

impl<T: RealScalar, L, B: LinearAlgebra<T>> SupportsParameterNames for LBFGSBConfig<T, L, B> {
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

lbfgsb_terminator!(
    LBFGSBFTerminator,
    T::epsilon().sqrt(),
    "Terminates [`LBFGSB`] when the objective change is sufficiently small."
);
lbfgsb_terminator!(
    LBFGSBGTerminator,
    T::epsilon().cbrt(),
    "Terminates [`LBFGSB`] when the gradient norm is sufficiently small."
);
lbfgsb_terminator!(
    LBFGSBInfNormGTerminator,
    T::epsilon().cbrt(),
    "Terminates [`LBFGSB`] when the projected-gradient infinity norm is sufficiently small."
);

/// Controls final Hessian/error estimation for linear-algebra-generic L-BFGS-B.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum LBFGSBErrorMode {
    /// Estimate covariance from the objective Hessian in the reported parameter coordinates.
    /// A failed estimate is reported in [`MinimizationSummary::uncertainty`].
    #[default]
    ExactHessian,
    /// Skip final Hessian and covariance estimation.
    Skip,
}

/// Configuration for linear-algebra-generic L-BFGS-B.
pub struct LBFGSBConfig<
    T: RealScalar = f64,
    L = StrongWolfeLineSearch<T, NalgebraProvider>,
    B: LinearAlgebra<T> = NalgebraProvider,
> {
    /// Number of correction pairs retained by the inverse-Hessian approximation.
    history_size: usize,
    /// Maximum line-search step before bounds are considered.
    max_step: T,
    /// Final Hessian/error-estimation policy.
    error_mode: LBFGSBErrorMode,
    /// Optional native parameter bounds.
    bounds: Option<Vec<ScalarBound<T>>>,
    /// Optional user-facing parameter names copied into summaries.
    parameter_names: Option<Vec<String>>,
    /// Optional coordinate transform.
    transform: Option<Box<dyn Transform<T, B>>>,
    /// Strong-Wolfe line search.
    line_search: L,
}

impl<T, L, B> Default for LBFGSBConfig<T, L, B>
where
    T: RealScalar,
    L: Default,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            history_size: 10,
            max_step: T::literal(1e8),
            error_mode: LBFGSBErrorMode::default(),
            bounds: None,
            parameter_names: None,
            transform: None,
            line_search: L::default(),
        }
    }
}

impl<T, L, B> LBFGSBConfig<T, L, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Create a default configuration.
    pub fn new() -> Self
    where
        L: Default,
    {
        Self::default()
    }

    /// Set the number of retained L-BFGS correction pairs.
    pub fn with_memory_limit(mut self, limit: usize) -> GaneshResult<Self> {
        if limit < 1 {
            return Err(GaneshError::ConfigError(
                "Memory limit must be at least 1".to_string(),
            ));
        }
        self.history_size = limit;
        Ok(self)
    }

    /// Set the maximum line-search step before bounds are considered.
    ///
    /// # Errors
    /// Returns a configuration error unless the step is finite and positive.
    pub fn with_max_step(mut self, max_step: T) -> GaneshResult<Self> {
        if !max_step.is_finite() || max_step <= T::zero() {
            return Err(GaneshError::ConfigError(
                "Maximum step must be finite and greater than 0".to_string(),
            ));
        }
        self.max_step = max_step;
        Ok(self)
    }

    /// Replace the line-search implementation, changing the configuration's line-search type.
    pub fn with_line_search<N>(self, line_search: N) -> LBFGSBConfig<T, N, B> {
        LBFGSBConfig {
            history_size: self.history_size,
            max_step: self.max_step,
            error_mode: self.error_mode,
            bounds: self.bounds,
            parameter_names: self.parameter_names,
            transform: self.transform,
            line_search,
        }
    }

    /// Configure native lower/upper bounds.
    ///
    /// For value-only objectives defined inside a box, wrap the objective in
    /// [`crate::traits::BoundedFiniteDifferences`] with its external-coordinate limits.
    ///
    /// # Errors
    /// Returns a configuration error for invalid endpoints.
    pub fn with_bounds<I>(mut self, bounds: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = (T, T)>,
    {
        let bounds = bounds
            .into_iter()
            .map(|(lower, upper)| ScalarBound::for_minimization(lower, upper))
            .collect::<GaneshResult<Vec<_>>>()?;
        self.bounds = Some(bounds);
        Ok(self)
    }

    /// Apply a differentiable coordinate transform around the problem.
    ///
    /// Native bounds are constraints in the optimizer's coordinate space and are not rewritten by
    /// this transform. Pass [`crate::traits::Bounds`] explicitly here when bounds should instead be
    /// implemented as a parameter transform.
    pub fn with_transform<X>(mut self, transform: X) -> GaneshResult<Self>
    where
        X: Transform<T, B> + 'static,
    {
        self.transform = Some(Box::new(transform));
        Ok(self)
    }

    /// Select final Hessian/error estimation.
    pub const fn with_error_mode(mut self, error_mode: LBFGSBErrorMode) -> Self {
        self.error_mode = error_mode;
        self
    }
}

/// Step-boundary checkpoint for linear-algebra-generic L-BFGS-B.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(
    serialize = "T: Serialize, B::VectorStorage: Serialize, B::MatrixStorage: Serialize",
    deserialize = "T: Deserialize<'de>, B::VectorStorage: Deserialize<'de>, B::MatrixStorage: Deserialize<'de>"
))]
pub struct LBFGSBCheckpoint<T: RealScalar, B: LinearAlgebra<T>> {
    /// Saved parameter vector.
    pub x: Vector<T, B>,
    /// Saved objective value.
    pub fx: T,
    /// Previous objective value used by the objective-change terminator.
    pub f_previous: T,
    /// Saved gradient.
    pub gradient: Vector<T, B>,
    /// Saved displacement history.
    pub s_history: Vec<Vector<T, B>>,
    /// Saved gradient-difference history.
    pub y_history: Vec<Vector<T, B>>,
    /// Saved compact-Hessian scaling.
    pub theta: T,
    /// Saved status and evaluation counts.
    pub status: GradientStatus<T, B>,
    /// Step index at which processing resumes.
    pub next_step: usize,
}

impl<T, B, L> DiskCheckpoint<LBFGSBConfig<T, L, B>> for LBFGSBCheckpoint<T, B>
where
    T: RealScalar + Serialize + DeserializeOwned,
    B: LinearAlgebra<T>,
    B::VectorStorage: Serialize + DeserializeOwned,
    B::MatrixStorage: Serialize + DeserializeOwned,
    L: Serialize,
{
    const SCHEMA: &'static str = "lbfgsb";
    const VERSION: u32 = 1;

    fn configuration(config: &LBFGSBConfig<T, L, B>) -> impl Serialize {
        (
            checkpoint_type_name::<(T, B, L)>(),
            config.history_size,
            config.max_step,
            config.error_mode,
            config.bounds.as_deref(),
            config.parameter_names.as_deref(),
            config.transform.is_some(),
            config
                .transform
                .as_deref()
                .and_then(Transform::parameter_bounds),
            &config.line_search,
        )
    }

    fn validate_for_file(&self, config: &LBFGSBConfig<T, L, B>) -> GaneshResult<()> {
        self.validate(config)?;
        check_checkpoint_position(
            config.transform.as_deref(),
            &self.x,
            &self.status.x,
            config.parameter_names.as_deref(),
        )
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> LBFGSBCheckpoint<T, B> {
    fn validate<L>(&self, config: &LBFGSBConfig<T, L, B>) -> GaneshResult<()> {
        let dimension = self.x.len();
        if dimension == 0 {
            return Err(GaneshError::ConfigError(
                "the L-BFGS-B checkpoint must contain at least one coordinate".into(),
            ));
        }
        check_dimension("saved L-BFGS-B gradient", self.gradient.len(), dimension)?;
        if self.s_history.len() != self.y_history.len() {
            return Err(GaneshError::ConfigError(
                "the L-BFGS-B checkpoint must contain one gradient difference per displacement"
                    .into(),
            ));
        }
        if self.s_history.len() > config.history_size {
            return Err(GaneshError::ConfigError(
                "the L-BFGS-B checkpoint exceeds the configured memory limit".into(),
            ));
        }
        for (displacement, gradient_difference) in self.s_history.iter().zip(&self.y_history) {
            check_dimension("saved L-BFGS-B displacement", displacement.len(), dimension)?;
            check_dimension(
                "saved L-BFGS-B gradient difference",
                gradient_difference.len(),
                dimension,
            )?;
        }
        if let Some(bounds) = &config.bounds {
            check_dimension("native bounds", bounds.len(), dimension)?;
            for (index, bound) in bounds.iter().copied().enumerate() {
                let (lower, upper) = bound.limits();
                let value = self.x.get(index);
                if value < lower || value > upper {
                    return Err(GaneshError::ConfigError(format!(
                        "saved L-BFGS-B coordinate {index} is outside the native bounds"
                    )));
                }
            }
        }
        check_checkpoint_transform(config.transform.as_deref(), &self.x, self.status.x.len())
    }
}

/// Unscaled products for the current correction history.
#[derive(Clone, Debug)]
struct HistoryProducts<T: RealScalar, B: LinearAlgebra<T>> {
    sty: Matrix<T, B>,
    sts: Matrix<T, B>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> HistoryProducts<T, B> {
    fn from_history(s: &[Vector<T, B>], y: &[Vector<T, B>]) -> Self {
        let m = s.len();
        let mut result = Self {
            sty: Matrix::zeros(m, m),
            sts: Matrix::zeros(m, m),
        };
        for (row, s_row) in s.iter().enumerate() {
            for (column, y_column) in y.iter().enumerate() {
                result.sty.set(row, column, s_row.dot(y_column));
            }
            for (column, s_column) in s.iter().enumerate().take(row + 1) {
                let value = s_row.dot(s_column);
                result.sts.set(row, column, value);
                result.sts.set(column, row, value);
            }
        }
        result
    }

    fn with_newest(&self, s: &[Vector<T, B>], y: &[Vector<T, B>], discarded_oldest: bool) -> Self {
        let m = s.len();
        let offset = usize::from(discarded_oldest);
        debug_assert_eq!(self.sty.rows() + 1, m + offset);
        let mut result = Self {
            sty: Matrix::zeros(m, m),
            sts: Matrix::zeros(m, m),
        };
        // Retained pairs have not changed, even when theta changes.
        for row in 0..m - 1 {
            for column in 0..m - 1 {
                result
                    .sty
                    .set(row, column, self.sty.get(row + offset, column + offset));
                result
                    .sts
                    .set(row, column, self.sts.get(row + offset, column + offset));
            }
        }
        let last = m - 1;
        for index in 0..last {
            result.sty.set(last, index, s[last].dot(&y[index]));
            result.sty.set(index, last, s[index].dot(&y[last]));
            let value = s[last].dot(&s[index]);
            result.sts.set(last, index, value);
            result.sts.set(index, last, value);
        }
        result.sty.set(last, last, s[last].dot(&y[last]));
        result.sts.set(last, last, s[last].dot(&s[last]));
        result
    }
}

/// Scalar- and linear-algebra-generic limited-memory BFGS optimizer with native box projection.
///
/// The default callbacks check the gradient and projected gradient. A small decrease
/// alone can occur far from a minimum on poorly scaled problems. Add
/// [`LBFGSBFTerminator`] explicitly to stop on objective changes alone.
///
/// If a line search runs out of its [evaluation budget](crate::core::EvaluationBudget), the
/// solver returns the last accepted fit with [`StopReason::EvaluationLimit`] and skips the final
/// Hessian. This also applies when you resume from a checkpoint with the original objective and
/// coordinate mapping. The run returns an error if the budget runs out before the initial value
/// and gradient are available.
///
/// A run that pauses after saving a checkpoint defers final Hessian estimation until completion.
///
/// # References
///
/// - [Byrd et al. (1995)](https://doi.org/10.1137/0916069) — The bound-constrained limited-memory BFGS method.
#[derive(Clone, Debug)]
pub struct LBFGSB<
    T: RealScalar = f64,
    B: LinearAlgebra<T> = NalgebraProvider,
    L = StrongWolfeLineSearch<T, B>,
> {
    x: Vector<T, B>,
    fx: T,
    f_previous: T,
    gradient: Vector<T, B>,
    s_history: Vec<Vector<T, B>>,
    y_history: Vec<Vector<T, B>>,
    history_products: Option<Box<HistoryProducts<T, B>>>,
    theta: T,
    w_matrix: Matrix<T, B>,
    m_system: Option<Arc<dyn LuSolver<T, B>>>,
    line_search: L,
    _provider: PhantomData<B>,
}

impl<T, B, L> Default for LBFGSB<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    L: Default,
{
    fn default() -> Self {
        Self {
            x: Vector::zeros(0),
            fx: T::infinity(),
            f_previous: T::infinity(),
            gradient: Vector::zeros(0),
            s_history: Vec::new(),
            y_history: Vec::new(),
            history_products: None,
            theta: T::one(),
            w_matrix: Matrix::zeros(0, 0),
            m_system: None,
            line_search: L::default(),
            _provider: PhantomData,
        }
    }
}

impl<T, B, L> LBFGSB<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T> + LinearSolve<T>,
{
    fn reset_history(&mut self) {
        self.s_history.clear();
        self.y_history.clear();
        self.history_products = None;
        self.theta = T::one();
        self.w_matrix = Matrix::zeros(self.x.len(), 0);
        self.m_system = None;
    }

    fn m_dot_vec(&self, value: &Vector<T, B>) -> Vector<T, B> {
        self.m_system
            .as_ref()
            .and_then(|system| system.solve(value.as_storage()))
            .map(Vector::from_storage)
            .unwrap_or_else(|| Vector::zeros(value.len()))
    }

    fn is_unconstrained(bounds: Option<&[ScalarBound<T>]>) -> bool {
        bounds.is_none_or(|bounds| {
            bounds
                .iter()
                .all(|bound| matches!(bound, ScalarBound::Unbounded))
        })
    }

    fn unconstrained_direction(&self) -> Vector<T, B> {
        if self.s_history.is_empty() {
            return self.gradient.scale(-T::one() / self.theta);
        }

        // Apply the inverse Hessian to -g using the L-BFGS two-loop recursion.
        let mut direction = self.gradient.neg();
        let mut coefficients = Vec::with_capacity(self.s_history.len());
        for (s, y) in self.s_history.iter().zip(&self.y_history).rev() {
            let curvature = s.dot(y);
            let alpha = s.dot(&direction) / curvature;
            direction.add_scaled_mut(y, -alpha);
            coefficients.push((curvature, alpha));
        }
        direction.scale_mut(T::one() / self.theta);
        for ((s, y), (curvature, alpha)) in self
            .s_history
            .iter()
            .zip(&self.y_history)
            .zip(coefficients.into_iter().rev())
        {
            let beta = y.dot(&direction) / curvature;
            direction.add_scaled_mut(s, alpha - beta);
        }
        direction
    }

    fn m_dot_mat(&self, value: &Matrix<T, B>) -> Matrix<T, B> {
        self.m_system
            .as_ref()
            .and_then(|system| system.solve_matrix(value.as_storage()))
            .map(Matrix::from_storage)
            .unwrap_or_else(|| Matrix::zeros(value.rows(), value.cols()))
    }

    fn update_compact_matrices(&mut self) {
        let m = self.s_history.len();
        let n = self.x.len();
        self.w_matrix = Matrix::zeros(n, 2 * m);
        for (column, (s_column, y_column)) in self.s_history.iter().zip(&self.y_history).enumerate()
        {
            for row in 0..n {
                let s_value = s_column.get(row);
                let y_value = y_column.get(row);
                self.w_matrix.set(row, column, y_value);
                self.w_matrix.set(row, m + column, self.theta * s_value);
            }
        }
        let products = self.history_products.get_or_insert_with(|| {
            Box::new(HistoryProducts::from_history(
                &self.s_history,
                &self.y_history,
            ))
        });
        let mut system: Matrix<T, B> = Matrix::zeros(2 * m, 2 * m);
        for row in 0..m {
            system.set(row, row, -products.sty.get(row, row));
            for column in 0..m {
                if row > column {
                    system.set(m + row, column, products.sty.get(row, column));
                    system.set(column, m + row, products.sty.get(row, column));
                }
                system.set(
                    m + row,
                    m + column,
                    self.theta * products.sts.get(row, column),
                );
            }
        }
        self.m_system = Some(B::lu_factorize(system.as_storage()));
    }

    fn generalized_cauchy_point(
        &self,
        bounds: Option<&[ScalarBound<T>]>,
    ) -> (Vector<T, B>, Vector<T, B>, Vec<usize>) {
        let n = self.x.len();
        let mut breakpoints = vec![T::infinity(); n];
        let mut direction = self.gradient.neg();
        let mut moving = 0;
        for index in 0..n {
            let (lower, upper) = bounds
                .map(|values| values[index].limits())
                .unwrap_or_else(|| (-T::infinity(), T::infinity()));
            let gradient = self.gradient.get(index);
            breakpoints[index] = if gradient < T::zero() {
                (self.x.get(index) - upper) / gradient
            } else if gradient > T::zero() {
                (self.x.get(index) - lower) / gradient
            } else {
                T::infinity()
            };
            // A steep slope can make the time to a distinct bound very small.
            // Keep every positive time, just as BreakpointOrder does.
            if breakpoints[index] <= T::zero() {
                direction.set(index, T::zero());
            } else if gradient != T::zero() {
                moving += 1;
            }
        }
        let mut xcp = self.x.clone();
        let mut order = BreakpointOrder::new(&breakpoints);
        let mut p = self.w_matrix.transpose_mul_vec(&direction);
        let mut c = Vector::zeros(p.len());
        let mut w_row = Vector::zeros(0);
        let Some(mut breakpoint) = order.next() else {
            return (xcp, c, Vec::new());
        };
        let mut t_old = T::zero();
        let mut t_break = breakpoints[breakpoint];
        let mut delta_break = t_break;
        let mut df = -direction.dot(&direction);
        let mut ddf = -self.theta * df - p.dot(&self.m_dot_vec(&p));
        let mut delta_min = if moving == 0 { T::zero() } else { -df / ddf };
        // Equal-time bounds have no interval between them: update the whole
        // direction before testing whether the next segment contains a minimum.
        while delta_min >= delta_break || delta_break == T::zero() {
            let (lower, upper) = bounds
                .map(|values| values[breakpoint].limits())
                .unwrap_or_else(|| (-T::infinity(), T::infinity()));
            xcp.set(
                breakpoint,
                if direction.get(breakpoint) > T::zero() {
                    upper
                } else {
                    lower
                },
            );
            let z = xcp.get(breakpoint) - self.x.get(breakpoint);
            c.add_scaled_mut(&p, delta_break);
            let g = self.gradient.get(breakpoint);
            if w_row.len() != self.w_matrix.cols() {
                w_row = Vector::zeros(self.w_matrix.cols());
            }
            for column in 0..self.w_matrix.cols() {
                w_row.set(column, self.w_matrix.get(breakpoint, column));
            }
            df = df + delta_break * ddf + g * (self.theta * z + g - w_row.dot(&self.m_dot_vec(&c)));
            // Removing d_i = -g changes p to p + g*w_i. Both compact
            // cross terms therefore subtract from d^T B d.
            ddf = ddf
                - g * (self.theta * g
                    + T::literal(2.0) * w_row.dot(&self.m_dot_vec(&p))
                    + g * w_row.dot(&self.m_dot_vec(&w_row)));
            p.add_scaled_mut(&w_row, g);
            moving -= usize::from(direction.get(breakpoint) != T::zero());
            direction.set(breakpoint, T::zero());
            // A stationary path has no next minimum to solve for. In particular,
            // do not let 0/0 contaminate free coordinates with zero gradients.
            delta_min = if moving == 0 { T::zero() } else { -df / ddf };
            t_old = t_break;
            if let Some(next) = order.next() {
                breakpoint = next;
                t_break = breakpoints[breakpoint];
                delta_break = t_break - t_old;
            } else {
                t_break = T::infinity();
                break;
            }
        }
        if delta_min < T::zero() {
            delta_min = T::zero();
        }
        t_old = t_old + delta_min;
        for (index, &breakpoint_value) in breakpoints.iter().enumerate() {
            if breakpoint_value >= t_break {
                xcp.set(index, xcp.get(index) + t_old * direction.get(index));
            }
        }
        c.add_scaled_mut(&p, delta_min);
        let free = (0..n)
            .filter(|&index| {
                let (lower, upper) = bounds
                    .map(|values| values[index].limits())
                    .unwrap_or_else(|| (-T::infinity(), T::infinity()));
                xcp.get(index) > lower && xcp.get(index) < upper
            })
            .collect();
        (xcp, c, free)
    }

    fn subspace_minimum(
        &self,
        xcp: &Vector<T, B>,
        c: &Vector<T, B>,
        free: &[usize],
        bounds: Option<&[ScalarBound<T>]>,
    ) -> Vector<T, B> {
        if free.is_empty() {
            return xcp.clone();
        }
        let k = free.len();
        let two_m = self.w_matrix.cols();
        let r_full = self
            .gradient
            .add_scaled(&xcp.sub(&self.x), self.theta)
            .sub(&self.w_matrix.mul_vec(&self.m_dot_vec(c)));
        let mut unconstrained =
            Vector::from_vec(free.iter().map(|&index| r_full.get(index)).collect());
        if two_m != 0 {
            let mut wt_z = Matrix::zeros(two_m, k);
            for (column, &index) in free.iter().enumerate() {
                for row in 0..two_m {
                    wt_z.set(row, column, self.w_matrix.get(index, row));
                }
            }
            let zt_w = wt_z.transpose();
            let correction = self
                .m_dot_mat(&wt_z.mul_mat(&zt_w))
                .scale(T::one() / self.theta);
            let n_matrix = &Matrix::identity(two_m) - &correction;
            let rhs = self.m_dot_vec(&wt_z.mul_vec(&unconstrained));
            let v = n_matrix
                .lu_solve(&rhs)
                .unwrap_or_else(|| Vector::zeros(two_m));
            let mut correction = zt_w.mul_vec(&v);
            correction.scale_mut(T::one() / self.theta);
            unconstrained.add_scaled_mut(&correction, T::one());
        }
        unconstrained.scale_mut(-T::one() / self.theta);
        let mut alpha = T::one();
        for (position, &index) in free.iter().enumerate() {
            let (lower, upper) = bounds
                .map(|values| values[index].limits())
                .unwrap_or_else(|| (-T::infinity(), T::infinity()));
            let d = unconstrained.get(position);
            let candidate = if d > T::zero() {
                (upper - xcp.get(index)) / d
            } else if d < T::zero() {
                (lower - xcp.get(index)) / d
            } else {
                T::one()
            };
            if candidate < alpha {
                alpha = candidate;
            }
        }
        let mut result = xcp.clone();
        for (position, &index) in free.iter().enumerate() {
            result.set(
                index,
                result.get(index) + alpha * unconstrained.get(position),
            );
        }
        result
    }

    fn bound_constrained_direction(&self, bounds: Option<&[ScalarBound<T>]>) -> Vector<T, B> {
        let (xcp, c, free) = self.generalized_cauchy_point(bounds);
        self.subspace_minimum(&xcp, &c, &free, bounds).sub(&self.x)
    }
    fn clip(mut x: Vector<T, B>, bounds: Option<&[ScalarBound<T>]>) -> Vector<T, B> {
        if let Some(bounds) = bounds {
            for (index, bound) in bounds.iter().copied().enumerate() {
                let value = match bound {
                    ScalarBound::Unbounded => x.get(index),
                    ScalarBound::Lower(lower) => {
                        if x.get(index) < lower {
                            lower
                        } else {
                            x.get(index)
                        }
                    }
                    ScalarBound::Upper(upper) => {
                        if x.get(index) > upper {
                            upper
                        } else {
                            x.get(index)
                        }
                    }
                    ScalarBound::Both(lower, upper) => {
                        if x.get(index) < lower {
                            lower
                        } else if x.get(index) > upper {
                            upper
                        } else {
                            x.get(index)
                        }
                    }
                };
                x.set(index, value);
            }
        }
        x
    }

    fn projected_gradient(&self, bounds: Option<&[ScalarBound<T>]>) -> Vector<T, B> {
        let mut projected = self.gradient.clone();
        if let Some(bounds) = bounds {
            for (index, bound) in bounds.iter().copied().enumerate() {
                // Iterates are clipped. An absolute slack here can classify both bounds
                // as active on a narrow interval and hide a feasible descent direction.
                let (lower, upper) = bound.limits();
                let x = self.x.get(index);
                let gradient = projected.get(index);
                if (x <= lower && gradient > T::zero()) || (x >= upper && gradient < T::zero()) {
                    projected.set(index, T::zero());
                }
            }
        }
        projected
    }

    fn maximum_step(
        &self,
        direction: &Vector<T, B>,
        bounds: Option<&[ScalarBound<T>]>,
    ) -> Option<T> {
        let bounds = bounds?;
        let mut maximum = T::infinity();
        for (index, bound) in bounds.iter().copied().enumerate() {
            let direction_i = direction.get(index);
            let candidate = match bound {
                ScalarBound::Lower(lower) if direction_i < T::zero() => {
                    Some((lower - self.x.get(index)) / direction_i)
                }
                ScalarBound::Upper(upper) if direction_i > T::zero() => {
                    Some((upper - self.x.get(index)) / direction_i)
                }
                ScalarBound::Both(lower, _) if direction_i < T::zero() => {
                    Some((lower - self.x.get(index)) / direction_i)
                }
                ScalarBound::Both(_, upper) if direction_i > T::zero() => {
                    Some((upper - self.x.get(index)) / direction_i)
                }
                _ => None,
            };
            if let Some(candidate) = candidate {
                if candidate < maximum {
                    maximum = candidate;
                }
            }
        }
        if maximum.is_finite() {
            Some(maximum)
        } else {
            None
        }
    }
}

impl<T, B, L, P, U, E>
    Terminator<LBFGSB<T, B, L>, P, GradientStatus<T, B>, U, E, LBFGSBConfig<T, L, B>>
    for LBFGSBFTerminator<T>
where
    T: RealScalar,
    B: LinearAlgebra<T> + LinearSolve<T> + SymmetricEigen<T>,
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
        algorithm: &mut LBFGSB<T, B, L>,
        _problem: &P,
        status: &mut GradientStatus<T, B>,
        _args: &U,
        _config: &LBFGSBConfig<T, L, B>,
    ) -> ControlFlow<()> {
        if (algorithm.f_previous - algorithm.fx).abs() < self.eps_abs {
            status
                .set_message()
                .succeed_with_message("F_EVAL CONVERGED");
            ControlFlow::Break(())
        } else {
            algorithm.f_previous = algorithm.fx;
            ControlFlow::Continue(())
        }
    }
}

impl<T, B, L, P, U, E>
    Terminator<LBFGSB<T, B, L>, P, GradientStatus<T, B>, U, E, LBFGSBConfig<T, L, B>>
    for LBFGSBGTerminator<T>
where
    T: RealScalar,
    B: LinearAlgebra<T> + LinearSolve<T> + SymmetricEigen<T>,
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
        algorithm: &mut LBFGSB<T, B, L>,
        _problem: &P,
        status: &mut GradientStatus<T, B>,
        _args: &U,
        _config: &LBFGSBConfig<T, L, B>,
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

impl<T, B, L, P, U, E>
    Terminator<LBFGSB<T, B, L>, P, GradientStatus<T, B>, U, E, LBFGSBConfig<T, L, B>>
    for LBFGSBInfNormGTerminator<T>
where
    T: RealScalar,
    B: LinearAlgebra<T> + LinearSolve<T> + SymmetricEigen<T>,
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
        algorithm: &mut LBFGSB<T, B, L>,
        _problem: &P,
        status: &mut GradientStatus<T, B>,
        _args: &U,
        config: &LBFGSBConfig<T, L, B>,
    ) -> ControlFlow<()> {
        let projected = algorithm.projected_gradient(config.bounds.as_deref());
        if !projected.all_finite() {
            return ControlFlow::Continue(());
        }
        let mut norm = T::zero();
        for index in 0..projected.len() {
            let value = projected.get(index).abs();
            if value > norm {
                norm = value;
            }
        }
        if norm < self.eps_abs {
            status
                .set_message()
                .succeed_with_message("PROJECTED GRADIENT WITHIN TOLERANCE");
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

impl<T, B, L, P, U, E> Algorithm<P, GradientStatus<T, B>, U, E> for LBFGSB<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T> + LinearSolve<T> + SymmetricEigen<T>,
    P: Gradient<T, B, U, E>,
    L: for<'a> LineSearch<T, B, TransformedProblem<'a, P, T, B>, U, E>
        + Clone
        + Default
        + Send
        + Sync,
{
    type Summary = MinimizationSummary<T, B>;
    type Config = LBFGSBConfig<T, L, B>;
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
        let position = transformed.initial_position(init).and_then(|position| {
            if let Some(bounds) = &config.bounds {
                check_dimension("native bounds", bounds.len(), position.len())?;
            }
            Ok(position)
        });
        self.x = match position {
            Ok(position) => Self::clip(position, config.bounds.as_deref()),
            Err(error) => {
                status.reject_initial_geometry(init, error);
                return Ok(());
            }
        };
        (self.fx, self.gradient) = transformed.evaluate_with_gradient(&self.x, args)?;
        self.f_previous = T::infinity();
        self.reset_history();
        self.line_search = config.line_search.clone();
        status.evals.record_fg();
        status.initialize(transformed.to_external(&self.x), self.fx);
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
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let bounds = config.bounds.as_deref();
        let unconstrained = Self::is_unconstrained(bounds);
        let (
            direction,
            LineSearchOutput {
                alpha,
                fx,
                gradient,
            },
        ) = loop {
            let direction = if unconstrained {
                self.unconstrained_direction()
            } else {
                // History can originate from an unconstrained checkpoint or a previous configuration.
                if self.m_system.is_none() && !self.s_history.is_empty() {
                    self.update_compact_matrices();
                }
                self.bound_constrained_direction(bounds)
            };
            let maximum_step =
                self.maximum_step(&direction, bounds)
                    .map_or(config.max_step, |bounded| {
                        if bounded < config.max_step {
                            bounded
                        } else {
                            config.max_step
                        }
                    });
            match self.line_search.search_from(
                LineSearchStart {
                    x: &self.x,
                    fx: self.fx,
                    gradient: &self.gradient,
                },
                &direction,
                Some(maximum_step),
                &transformed,
                args,
                &mut status.evals,
            ) {
                Ok(Ok(output)) => break (direction, output),
                // Retry once, with an identity Hessian model at the current iterate.
                Ok(Err(_)) if !self.s_history.is_empty() => self.reset_history(),
                Ok(Err(_)) => {
                    let projected = self.projected_gradient(bounds);
                    if (0..projected.len()).all(|index| projected.get(index) == T::zero()) {
                        status
                            .message
                            .succeed_with_message("PROJECTED GRADIENT WITHIN TOLERANCE");
                    } else {
                        status.message.fail_with_message("LINE SEARCH FAILED");
                        status.message.set_stop_reason(StopReason::NumericalFailure);
                    }
                    return Ok(());
                }
                Err(error) => {
                    let Some(limit) = problem.exhausted_evaluation_limit(&error) else {
                        return Err(error);
                    };
                    status.message.stop_at_evaluation_limit(limit);
                    return Ok(());
                }
            }
        };
        let next_x = Self::clip(self.x.add_scaled(&direction, alpha), bounds);
        let s = next_x.sub(&self.x);
        let y = gradient.sub(&self.gradient);
        let sy = s.dot(&y);
        let yy = y.dot(&y);
        if sy > T::epsilon() * yy {
            let discarded_oldest = self.s_history.len() == config.history_size.max(1);
            if discarded_oldest {
                self.s_history.remove(0);
                self.y_history.remove(0);
            }
            self.s_history.push(s);
            self.y_history.push(y);
            self.theta = yy / sy;
            if unconstrained {
                self.history_products = None;
                self.w_matrix = Matrix::zeros(self.x.len(), 0);
                self.m_system = None;
            } else {
                if let Some(products) = &mut self.history_products {
                    **products =
                        products.with_newest(&self.s_history, &self.y_history, discarded_oldest);
                }
                self.update_compact_matrices();
            }
        }
        self.x = next_x;
        self.fx = fx;
        self.gradient = gradient;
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
        if config.error_mode == LBFGSBErrorMode::ExactHessian
            && status.message.stop_reason() != Some(StopReason::Checkpoint)
        {
            status.estimate_uncertainty(
                || {
                    let transformed = TransformedProblem::new(problem, config.transform.as_deref());
                    let external = transformed.to_external(&self.x);
                    problem
                        .gradient_with_hessian(&external, args)
                        .map(|(_, hessian)| hessian)
                },
                |error| problem.exhausted_evaluation_limit(error),
            );
        }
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
        let mut summary = status.to_summary(
            init,
            config.parameter_names.as_deref(),
            None,
            status.uncertainty.clone(),
        );
        summary.bounds = config.bounds.clone();
        Ok(summary)
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn default_callbacks() -> Callbacks<Self, P, GradientStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty()
            .with_terminator(LBFGSBGTerminator::default())
            .with_terminator(LBFGSBInfNormGTerminator::default())
    }
}

impl<T, B, L, P, U, E> CheckpointableAlgorithm<P, GradientStatus<T, B>, U, E> for LBFGSB<T, B, L>
where
    T: RealScalar,
    B: LinearAlgebra<T> + LinearSolve<T> + SymmetricEigen<T>,
    P: Gradient<T, B, U, E>,
    L: for<'a> LineSearch<T, B, TransformedProblem<'a, P, T, B>, U, E>
        + Clone
        + Default
        + Send
        + Sync,
{
    type Checkpoint = LBFGSBCheckpoint<T, B>;

    fn checkpoint(&self, status: &GradientStatus<T, B>, next_step: usize) -> Self::Checkpoint {
        LBFGSBCheckpoint {
            x: self.x.clone(),
            fx: self.fx,
            f_previous: self.f_previous,
            gradient: self.gradient.clone(),
            s_history: self.s_history.clone(),
            y_history: self.y_history.clone(),
            theta: self.theta,
            status: status.clone(),
            next_step,
        }
    }

    fn restore(
        &mut self,
        checkpoint: &Self::Checkpoint,
        config: &Self::Config,
    ) -> GaneshResult<(GradientStatus<T, B>, usize)> {
        checkpoint.validate(config)?;
        self.x = checkpoint.x.clone();
        self.fx = checkpoint.fx;
        self.f_previous = checkpoint.f_previous;
        self.gradient = checkpoint.gradient.clone();
        self.s_history = checkpoint.s_history.clone();
        self.y_history = checkpoint.y_history.clone();
        self.history_products = None;
        self.theta = checkpoint.theta;
        if self.s_history.is_empty() || Self::is_unconstrained(config.bounds.as_deref()) {
            self.w_matrix = Matrix::zeros(self.x.len(), 0);
            self.m_system = None;
        } else {
            self.update_compact_matrices();
        }
        self.line_search = config.line_search.clone();
        let mut status = checkpoint.status.clone();
        if status.message.stop_reason() == Some(StopReason::EvaluationLimit) {
            status.message.clear_run_stop();
        }
        Ok((status, checkpoint.next_step))
    }
}

#[cfg(test)]
mod gram_tests {
    use super::*;

    fn growing_and_rolling_products<T: RealScalar, B: LinearAlgebra<T>>(tolerance: T) {
        for limit in [1, 3, 10] {
            let mut s: Vec<Vector<T, B>> = Vec::new();
            let mut y: Vec<Vector<T, B>> = Vec::new();
            let mut products = HistoryProducts::from_history(&s, &y);
            for pair in 0..2 * limit + 4 {
                let discarded = s.len() == limit;
                if discarded {
                    s.remove(0);
                    y.remove(0);
                }
                let next = Vector::from_vec(
                    (0..7)
                        .map(|i| T::literal(((pair + 1) as f64 * (i + 2) as f64 * 0.43).sin()))
                        .collect(),
                );
                y.push(Vector::from_vec(
                    (0..7)
                        .map(|i| next.get(i) * T::literal((i + 1) as f64))
                        .collect(),
                ));
                s.push(next);
                products = products.with_newest(&s, &y, discarded);
                assert_eq!(products.sty.rows(), s.len());
                let rebuilt = HistoryProducts::from_history(&s, &y);
                assert_eq!(products.sty, rebuilt.sty);
                assert_eq!(products.sts, rebuilt.sts);

                // Independent reference: the dense products used before this cache.
                let mut dense_s = Matrix::<T, B>::zeros(7, s.len());
                let mut dense_y = Matrix::<T, B>::zeros(7, s.len());
                for column in 0..s.len() {
                    for row in 0..7 {
                        dense_s.set(row, column, s[column].get(row));
                        dense_y.set(row, column, y[column].get(row));
                    }
                }
                let reference_sy = dense_s.transpose().mul_mat(&dense_y);
                let reference_ss = dense_s.transpose().mul_mat(&dense_s);
                for (actual, expected) in
                    [(&products.sty, reference_sy), (&products.sts, reference_ss)]
                {
                    for row in 0..s.len() {
                        for column in 0..s.len() {
                            let value = expected.get(row, column);
                            assert!(
                                (actual.get(row, column) - value).abs()
                                    < tolerance * (T::one() + value.abs())
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn incremental_products_match_dense_products_through_growth_and_eviction() {
        growing_and_rolling_products::<f64, NalgebraProvider>(1e-12);
        growing_and_rolling_products::<f32, NalgebraProvider>(1e-5);
    }

    #[cfg(feature = "backend-ndarray")]
    #[test]
    fn ndarray_incremental_products_match_dense_products() {
        growing_and_rolling_products::<f64, crate::core::NdArrayProvider>(1e-12);
        growing_and_rolling_products::<f32, crate::core::NdArrayProvider>(1e-5);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{CostFunction, LineSearchResult, StatusType};
    use crate::{Bounds, ScaleTransform};
    use std::convert::Infallible;

    struct ShiftedQuadratic;

    #[derive(Clone, Default)]
    struct RejectQuasiNewtonStep {
        accept_retry: bool,
        directions: Vec<f64>,
    }

    impl<P: Gradient> LineSearch<f64, NalgebraProvider, P> for RejectQuasiNewtonStep {
        fn search_from(
            &mut self,
            start: LineSearchStart<'_, f64>,
            direction: &Vector,
            _: Option<f64>,
            problem: &P,
            args: &(),
            evals: &mut crate::core::EvalCounts,
        ) -> Result<LineSearchResult<f64, NalgebraProvider>, Infallible> {
            self.directions.push(direction.get(0));
            let alpha = if start.x.get(0) == 1.0 {
                0.25
            } else if self.accept_retry && direction.get(0) == 2.0 {
                0.5
            } else {
                return Ok(Err(LineSearchOutput {
                    alpha: 0.0,
                    fx: start.fx,
                    gradient: start.gradient.clone(),
                }));
            };
            let (fx, gradient) =
                problem.evaluate_with_gradient(&start.x.add_scaled(direction, alpha), args)?;
            evals.record_fg();
            Ok(Ok(LineSearchOutput {
                alpha,
                fx,
                gradient,
            }))
        }
    }

    #[test]
    fn rejected_quasi_newton_step_retries_without_history() {
        let mut algorithm = LBFGSB::default();
        let config = LBFGSBConfig::<f64>::default()
            .with_line_search(RejectQuasiNewtonStep {
                accept_retry: true,
                ..Default::default()
            })
            .with_error_mode(LBFGSBErrorMode::Skip);
        let fit = algorithm
            .process(
                &ShiftedQuadratic,
                &(),
                [1.0, 0.0],
                config,
                Callbacks::empty().with_terminator(LBFGSBFTerminator::new(2.0).unwrap()),
            )
            .unwrap();
        assert_eq!(fit.x.get(0), 3.0);
        assert!(fit.message.success());
        assert_eq!(fit.message.text(), Some("F_EVAL CONVERGED"));
        assert_eq!(algorithm.line_search.directions, [4.0, 1.0, 2.0]);
    }

    #[test]
    fn exhausted_line_search_reports_failure_at_the_last_accepted_point() {
        let mut algorithm = LBFGSB::default();
        let config = LBFGSBConfig::<f64>::default()
            .with_line_search(RejectQuasiNewtonStep::default())
            .with_error_mode(LBFGSBErrorMode::Skip);
        let fit = algorithm
            .process_with_default_callbacks(&ShiftedQuadratic, &(), [1.0, 0.0], config)
            .unwrap();
        assert_eq!(fit.message.text(), Some("LINE SEARCH FAILED"));
        assert_eq!(
            fit.message.stop_reason(),
            Some(StopReason::NumericalFailure)
        );
        assert!(matches!(fit.message.status_type, StatusType::Failed));
        assert_eq!(fit.x.get(0), 2.0);
        assert_eq!(fit.fx, 1.0);
        assert_eq!(algorithm.line_search.directions, [4.0, 1.0, 2.0]);
    }

    #[test]
    fn resumed_runs_honor_line_search_failure() {
        let problem = ShiftedQuadratic;
        let init = Vector::from_vec(vec![1.0, 0.0]);
        let make_config = || {
            LBFGSBConfig::<f64>::default()
                .with_line_search(RejectQuasiNewtonStep::default())
                .with_error_mode(LBFGSBErrorMode::Skip)
        };
        let config = make_config();
        let mut algorithm = LBFGSB::default();
        let mut status = GradientStatus::default();
        algorithm
            .initialize(&problem, &mut status, &(), &init, &config)
            .unwrap();
        algorithm
            .step(0, &problem, &mut status, &(), &config)
            .unwrap();
        let before_failure =
            CheckpointableAlgorithm::<ShiftedQuadratic, _>::checkpoint(&algorithm, &status, 1);
        algorithm
            .step(1, &problem, &mut status, &(), &config)
            .unwrap();
        let after_failure =
            CheckpointableAlgorithm::<ShiftedQuadratic, _>::checkpoint(&algorithm, &status, 2);

        for (checkpoint, directions) in [
            (&before_failure, &[1.0, 2.0][..]),
            (&after_failure, &[][..]),
        ] {
            let fit = algorithm
                .process_from_checkpoint(
                    &problem,
                    &(),
                    init.clone(),
                    make_config(),
                    checkpoint,
                    Callbacks::empty().with_terminator(crate::core::MaxSteps(3)),
                )
                .unwrap();
            assert!(matches!(fit.message.status_type, StatusType::Failed));
            assert_eq!(fit.x.get(0), 2.0);
            assert_eq!(algorithm.line_search.directions, directions);
        }
    }

    #[test]
    fn default_stopping_does_not_mistake_a_small_decrease_for_stationarity() {
        struct Bowl(f64);
        impl CostFunction for Bowl {
            fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
                let dx = x.get(0) - 1.0;
                let dy = x.get(1) - 3.0;
                Ok(1e10_f64.mul_add(dy * dy, dx.mul_add(dx, self.0)))
            }
        }
        impl Gradient for Bowl {}
        for offset in [-1e6, 0.0] {
            let fit = LBFGSB::<f64>::default()
                .process_default(&Bowl(offset), &(), [0.0, 0.0])
                .unwrap();
            assert!(fit.message.success(), "{}", fit.message);
            assert!((fit.x.get(0) - 1.0).abs() < 1e-5, "{:?}", fit.x);
            assert!((fit.x.get(1) - 3.0).abs() < 1e-10);
        }
    }

    #[test]
    fn stationary_start_converges_even_when_there_is_no_descent_step() {
        let fit = LBFGSB::<f64>::default()
            .process_with_default_callbacks(
                &ShiftedQuadratic,
                &(),
                [2.0, 0.0],
                LBFGSBConfig::default()
                    .with_bounds([(0.0, 2.0), (-1.0, 1.0)])
                    .unwrap()
                    .with_error_mode(LBFGSBErrorMode::Skip),
            )
            .unwrap();
        assert!(fit.message.success());
        assert_eq!(fit.x.get(0), 2.0);
        assert_eq!(fit.evals.f(), 1);
    }

    impl<T, B> CostFunction<T, B> for ShiftedQuadratic
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        fn evaluate(&self, x: &Vector<T, B>, _: &()) -> Result<T, Infallible> {
            Ok((x.get(0) - T::literal(3.0)).powi(2) + x.get(1).powi(2))
        }
    }

    impl<T, B> Gradient<T, B> for ShiftedQuadratic
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        fn gradient(&self, x: &Vector<T, B>, _: &()) -> Result<Vector<T, B>, Infallible> {
            Ok(Vector::from_vec(vec![
                T::literal(2.0) * (x.get(0) - T::literal(3.0)),
                T::literal(2.0) * x.get(1),
            ]))
        }

        fn hessian(&self, _x: &Vector<T, B>, _: &()) -> Result<Matrix<T, B>, Infallible> {
            Ok(Matrix::identity(2).scale(T::literal(2.0)))
        }
    }

    #[test]
    fn lbfgsb_reports_the_same_external_covariance_after_scaling() {
        let unscaled = LBFGSB::<f64>::default()
            .process_default(&ShiftedQuadratic, &(), [1.0, 0.0])
            .unwrap();
        let scaled = LBFGSB::<f64>::default()
            .process_with_default_callbacks(
                &ShiftedQuadratic,
                &(),
                [1.0, 0.0],
                LBFGSBConfig::default()
                    .with_transform(ScaleTransform::from_parameter_scales([10.0, 0.5]).unwrap())
                    .unwrap(),
            )
            .unwrap();

        assert!(unscaled.message.success() && scaled.message.success());
        assert!(scaled.x.sub(&unscaled.x).norm() < 1e-10);
        let covariance = unscaled.covariance().unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let expected = if row == col { 0.5 } else { 0.0 };
                assert!((covariance.get(row, col) - expected).abs() <= f64::EPSILON);
            }
        }
        assert_eq!(scaled.covariance(), unscaled.covariance());
        assert_eq!(scaled.standard_errors(), unscaled.standard_errors());
        assert_eq!(scaled.evals.h(), 1);
    }

    #[test]
    fn lbfgsb_reports_projected_initial_position_on_immediate_convergence() {
        for (scale, bounds, initial, expected) in [
            (1.0, (4.0, 6.0), 0.5, 4.0),
            (1.0, (0.8, 1.2), 2.0, 1.2),
            (2.0, (2.0, 3.0), 0.5, 4.0),
            (2.0, (0.4, 0.6), 2.0, 1.2),
        ] {
            let mut config = LBFGSBConfig::<f64>::default()
                .with_bounds([bounds, (-1.0, 1.0)])
                .unwrap()
                .with_parameter_names(["x", "y"])
                .with_error_mode(LBFGSBErrorMode::Skip);
            if scale != 1.0 {
                config = config
                    .with_transform(ScaleTransform::from_parameter_scales([scale, 4.0]).unwrap())
                    .unwrap();
            }
            let result = LBFGSB::<f64>::default()
                .process(
                    &ShiftedQuadratic,
                    &(),
                    Vector::from_vec(vec![initial, 0.0]),
                    config,
                    LBFGSB::<f64>::default_callbacks(),
                )
                .unwrap();

            assert_eq!(result.x0.to_vec(), vec![initial, 0.0]);
            assert_eq!(result.x.to_vec(), vec![expected, 0.0]);
            assert_eq!(result.parameter_names.unwrap(), ["x", "y"]);
            assert_eq!(
                result.bounds.unwrap(),
                [
                    ScalarBound::Both(bounds.0, bounds.1),
                    ScalarBound::Both(-1.0, 1.0)
                ]
            );
            assert_eq!(
                result.fx,
                ShiftedQuadratic.evaluate(&result.x, &()).unwrap()
            );
            assert_eq!(result.evals.f(), 1);
            assert_eq!(result.evals.g(), 1);
        }
    }

    #[test]
    fn lbfgsb_does_not_project_away_descent_across_a_narrow_box() {
        const WIDTH: f64 = 1e-9;
        struct Narrow;
        impl CostFunction for Narrow {
            fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
                Ok((x.get(0) / WIDTH - 0.75).powi(2))
            }
        }
        impl Gradient for Narrow {
            fn gradient(&self, x: &Vector, _: &()) -> Result<Vector, Infallible> {
                Ok(Vector::from_vec(vec![
                    2.0 * (x.get(0) / WIDTH - 0.75) / WIDTH,
                ]))
            }
        }
        let config = LBFGSBConfig::<f64>::default()
            .with_bounds([(0.0, WIDTH)])
            .unwrap()
            .with_error_mode(LBFGSBErrorMode::Skip);
        let fit = LBFGSB::<f64>::default()
            .process_with_default_callbacks(&Narrow, &(), [0.0], config)
            .unwrap();
        assert!(fit.message.success(), "{}", fit.message);
        assert!(
            fit.fx < 1e-14,
            "x = {:?}, f = {}, {}",
            fit.x,
            fit.fx,
            fit.message
        );
    }

    #[test]
    fn lbfgsb_converges_with_a_stationary_unbounded_coordinate() {
        let config = LBFGSBConfig::<f64>::default()
            .with_bounds([(f64::NEG_INFINITY, 1.1), (f64::NEG_INFINITY, f64::INFINITY)])
            .unwrap()
            .with_error_mode(LBFGSBErrorMode::Skip);
        let result = LBFGSB::<f64>::default()
            .process(
                &ShiftedQuadratic,
                &(),
                Vector::from_vec(vec![1.0, 0.0]),
                config,
                Callbacks::empty()
                    .with_terminator(LBFGSBInfNormGTerminator::new(1e-10).unwrap())
                    .with_terminator(crate::core::MaxSteps(5)),
            )
            .unwrap();
        assert!(
            result
                .message
                .to_string()
                .contains("PROJECTED GRADIENT WITHIN TOLERANCE"),
            "{}",
            result.message
        );
        assert!((result.x.get(0) - 1.1).abs() < 1e-14);
        assert_eq!(result.x.get(1), 0.0);
        assert!((result.fx - 3.61).abs() < 1e-12);
        assert_eq!((result.evals.f(), result.evals.g()), (2, 2));
    }

    #[test]
    fn lbfgsb_respects_native_f32_bounds() {
        let config = LBFGSBConfig::<f32>::default()
            .with_bounds([(0.0_f32, 2.0), (-1.0, 1.0)])
            .unwrap();
        let mut algorithm = LBFGSB::<f32>::default();
        let result = algorithm
            .process(
                &ShiftedQuadratic,
                &(),
                Vector::from_vec(vec![0.5, 0.5]),
                config,
                LBFGSB::<f32>::default_callbacks(),
            )
            .unwrap();
        assert!((result.x.get(0) - 2.0).abs() < 1e-4);
        assert_eq!(result.bounds.as_ref().map(Vec::len), Some(2));
        assert!(result.to_string().contains("Bounds"));
        assert!(
            result.x.get(1).abs() < 5e-4,
            "x={:?}, fx={}",
            result.x,
            result.fx
        );
    }

    #[cfg(feature = "backend-ndarray")]
    #[test]
    fn lbfgsb_ndarray_uses_cached_products_with_native_bounds() {
        use crate::core::NdArrayProvider;
        type Optimizer = LBFGSB<f64, NdArrayProvider>;
        let mut algorithm = Optimizer::default();
        let result = algorithm.process(
            &ShiftedQuadratic,
            &(),
            Vector::from_vec(vec![0.5, 0.5]),
            LBFGSBConfig::<f64, StrongWolfeLineSearch<f64, NdArrayProvider>, NdArrayProvider>::default()
                .with_bounds([(0.0, 2.0), (-1.0, 1.0)]).unwrap()
                .with_error_mode(LBFGSBErrorMode::Skip),
            Optimizer::default_callbacks(),
        ).unwrap();
        assert!((result.x.get(0) - 2.0).abs() < 1e-6);
        assert!(result.x.get(1).abs() < 1e-6);
        assert!(algorithm.history_products.is_some());
    }

    #[test]
    fn lbfgsb_does_not_rewrite_native_bounds_for_transform() {
        let transform =
            ScaleTransform::<f64, NalgebraProvider>::from_parameter_scales([2.0, 4.0]).unwrap();
        let config = LBFGSBConfig::<f64>::default()
            .with_bounds([(0.0, 2.0), (-1.0, 1.0)])
            .unwrap()
            .with_transform(transform)
            .unwrap();
        let result = LBFGSB::<f64>::default()
            .process(
                &ShiftedQuadratic,
                &(),
                Vector::from_vec(vec![0.5, 0.5]),
                config,
                LBFGSB::<f64>::default_callbacks(),
            )
            .unwrap();

        assert!(
            (result.x.get(0) - 3.0).abs() < 1e-6,
            "x={:?}, fx={}",
            result.x,
            result.fx
        );
        assert!(result.x.get(1).abs() < 1e-6);
        assert_eq!(result.x0.to_vec(), vec![0.5, 0.5]);
        assert_eq!(result.bounds.as_ref().map(Vec::len), Some(2));
    }

    #[test]
    fn lbfgsb_accepts_explicit_bounds_transform() {
        let transform = Bounds::<f64, NalgebraProvider>::new([(0.0, 2.0), (-1.0, 1.0)]).unwrap();
        let config = LBFGSBConfig::<f64>::default()
            .with_transform(transform)
            .unwrap();

        assert!(config.bounds.is_none());
        assert_eq!(
            config
                .transform
                .as_deref()
                .and_then(Transform::parameter_bounds)
                .map(<[_]>::len),
            Some(2)
        );
    }

    #[test]
    fn lbfgsb_skip_error_mode_avoids_hessian_evaluation() {
        let config = LBFGSBConfig::<f64>::default().with_error_mode(LBFGSBErrorMode::Skip);
        let result = LBFGSB::<f64>::default()
            .process(
                &ShiftedQuadratic,
                &(),
                Vector::from_vec(vec![0.5, 0.5]),
                config,
                LBFGSB::<f64>::default_callbacks(),
            )
            .unwrap();
        assert_eq!(result.evals.h(), 0);
        assert!(matches!(
            result.uncertainty,
            crate::core::Uncertainty::NotRequested
        ));
    }

    #[test]
    fn lbfgsb_checkpoint_restores_generic_state() {
        let config = LBFGSBConfig::<f64>::default();
        let init = Vector::from_vec(vec![0.5, 0.5]);
        let mut algorithm = LBFGSB::<f64>::default();
        let mut status = GradientStatus::default();
        algorithm
            .initialize(&ShiftedQuadratic, &mut status, &(), &init, &config)
            .unwrap();
        algorithm
            .step(0, &ShiftedQuadratic, &mut status, &(), &config)
            .unwrap();
        type Checkpointable = LBFGSB<f64>;
        let checkpoint = <Checkpointable as CheckpointableAlgorithm<
            ShiftedQuadratic,
            GradientStatus<f64>,
            (),
            Infallible,
        >>::checkpoint(&algorithm, &status, 1);

        let mut restored = LBFGSB::<f64>::default();
        let (restored_status, next_step) = <Checkpointable as CheckpointableAlgorithm<
            ShiftedQuadratic,
            GradientStatus<f64>,
            (),
            Infallible,
        >>::restore(&mut restored, &checkpoint, &config)
        .unwrap();
        assert_eq!(next_step, 1);
        assert_eq!(restored.x.to_vec(), algorithm.x.to_vec());
        assert_eq!(restored.gradient.to_vec(), algorithm.gradient.to_vec());
        assert_eq!(restored_status.evals, status.evals);
    }
}

#[cfg(test)]
mod unconstrained_tests {
    use super::*;
    use crate::test_functions::Rosenbrock;
    use crate::traits::CostFunction;
    use std::convert::Infallible;

    fn history_fixture(count: usize) -> LBFGSB<f64> {
        let mut algorithm = LBFGSB::<f64> {
            x: Vector::zeros(4),
            gradient: Vector::from_vec(vec![0.7, -1.3, 0.2, 2.0]),
            theta: 2.5,
            ..LBFGSB::default()
        };
        for pair in 0..count {
            let s: Vector = Vector::from_vec(
                (0..4)
                    .map(|i| {
                        ((pair + 1) as f64 * (i + 2) as f64 * 0.43).sin() + 0.2 / (i + 1) as f64
                    })
                    .collect(),
            );
            let y = Vector::from_vec(
                (0..4)
                    .map(|i| s.get(i) * ((i + 1) as f64).powi(2))
                    .collect(),
            );
            algorithm.theta = y.dot(&y) / s.dot(&y);
            algorithm.s_history.push(s);
            algorithm.y_history.push(y);
        }
        algorithm
    }

    #[derive(Debug)]
    struct FreshLu(Matrix);

    impl LuSolver<f64, NalgebraProvider> for FreshLu {
        fn solve(&self, rhs: &nalgebra::DVector<f64>) -> Option<nalgebra::DVector<f64>> {
            self.0
                .lu_solve(&Vector::from_storage(rhs.clone()))
                .map(Vector::into_storage)
        }

        fn solve_matrix(&self, rhs: &nalgebra::DMatrix<f64>) -> Option<nalgebra::DMatrix<f64>> {
            self.0
                .lu_solve_matrix(&Matrix::from_storage(rhs.clone()))
                .map(Matrix::into_storage)
        }
    }

    fn fresh_compact_solver(algorithm: &LBFGSB) -> Arc<dyn LuSolver<f64, NalgebraProvider>> {
        // Construct the reference system directly from pairwise dots, independently
        // of the production matrix products. FreshLu factors it on every solve.
        let m = algorithm.s_history.len();
        let mut system = Matrix::zeros(2 * m, 2 * m);
        for i in 0..m {
            system.set(i, i, -algorithm.s_history[i].dot(&algorithm.y_history[i]));
            for j in 0..m {
                if i > j {
                    let sy = algorithm.s_history[i].dot(&algorithm.y_history[j]);
                    system.set(m + i, j, sy);
                    system.set(j, m + i, sy);
                }
                system.set(
                    m + i,
                    m + j,
                    algorithm.theta * algorithm.s_history[i].dot(&algorithm.s_history[j]),
                );
            }
        }
        Arc::new(FreshLu(system))
    }

    #[test]
    fn compact_solver_reuses_factors_for_vector_and_matrix_rhs() {
        for count in [1, 3, 7] {
            let mut algorithm = history_fixture(count);
            algorithm.update_compact_matrices();
            let cached = algorithm.m_system.clone().unwrap();
            let reference = fresh_compact_solver(&algorithm);
            for scale in [0.0, 1.0, -2.5] {
                let rhs =
                    Vector::from_vec((0..2 * count).map(|i| scale * (i as f64 + 0.3)).collect());
                let actual = algorithm.m_dot_vec(&rhs);
                let expected: Vector =
                    Vector::from_storage(reference.solve(rhs.as_storage()).unwrap());
                assert!(actual.sub(&expected).norm() < 1e-8 * (1.0 + expected.norm()));
                let rhs = Matrix::identity(2 * count).scale(scale);
                let actual = algorithm.m_dot_mat(&rhs);
                let expected: Matrix =
                    Matrix::from_storage(reference.solve_matrix(rhs.as_storage()).unwrap());
                for row in 0..2 * count {
                    for col in 0..2 * count {
                        assert!(
                            (actual.get(row, col) - expected.get(row, col)).abs()
                                < 1e-8 * (1.0 + expected.get(row, col).abs())
                        );
                    }
                }
                assert!(Arc::ptr_eq(algorithm.m_system.as_ref().unwrap(), &cached));
            }
            algorithm.theta *= 1.7;
            let original_grams = algorithm.history_products.clone().unwrap();
            algorithm.update_compact_matrices();
            let current_grams = algorithm.history_products.as_ref().unwrap();
            assert_eq!(current_grams.sty, original_grams.sty);
            assert_eq!(current_grams.sts, original_grams.sts);
            assert!(!Arc::ptr_eq(algorithm.m_system.as_ref().unwrap(), &cached));
            let rhs = Vector::from_vec(vec![1.0; 2 * count]);
            let expected: Vector = Vector::from_storage(
                fresh_compact_solver(&algorithm)
                    .solve(rhs.as_storage())
                    .unwrap(),
            );
            assert!(
                algorithm.m_dot_vec(&rhs).sub(&expected).norm() < 1e-8 * (1.0 + expected.norm())
            );
        }
    }

    #[test]
    fn singular_compact_solver_preserves_zero_fallback() {
        let mut algorithm = history_fixture(1);
        algorithm.y_history[0] = Vector::zeros(4);
        algorithm.update_compact_matrices();
        let cached = algorithm.m_system.clone().unwrap();
        for _ in 0..3 {
            assert_eq!(
                algorithm.m_dot_vec(&Vector::from_vec(vec![1.0; 2])),
                Vector::zeros(2)
            );
            assert_eq!(
                algorithm.m_dot_mat(&Matrix::identity(2)),
                Matrix::zeros(2, 2)
            );
            assert!(Arc::ptr_eq(algorithm.m_system.as_ref().unwrap(), &cached));
        }
    }

    #[test]
    fn cached_bounded_steps_match_fresh_factorizations_after_history_eviction() {
        let config = LBFGSBConfig::default()
            .with_memory_limit(3)
            .unwrap()
            .with_bounds([(-5.0, 5.0); 2])
            .unwrap();
        let (mut cached, mut status) = initialized_rosenbrock(&config);
        let mut fresh = cached.clone();
        let mut fresh_status = status.clone();
        let shared = cached.m_system.clone().unwrap();
        assert!(Arc::ptr_eq(fresh.m_system.as_ref().unwrap(), &shared));
        let mut saw_eviction = false;
        for step in 1..20 {
            if !fresh.s_history.is_empty() {
                fresh.m_system = Some(fresh_compact_solver(&fresh));
            }
            let old = cached.m_system.clone();
            cached
                .step(step, &Rosenbrock { n: 2 }, &mut status, &(), &config)
                .unwrap();
            fresh
                .step(step, &Rosenbrock { n: 2 }, &mut fresh_status, &(), &config)
                .unwrap();
            assert!(cached.x.sub(&fresh.x).norm() < 1e-10);
            assert!((cached.fx - fresh.fx).abs() < 1e-10);
            assert_eq!(status.evals, fresh_status.evals);
            if cached.s_history.len() == 3 {
                saw_eviction = true;
                assert!(!Arc::ptr_eq(
                    cached.m_system.as_ref().unwrap(),
                    old.as_ref().unwrap()
                ));
            }
        }
        assert!(saw_eviction);
    }

    #[test]
    fn rejected_search_and_reinitialization_discard_cached_factors() {
        #[derive(Clone, Default)]
        struct RejectSearch;

        impl<P: Gradient> LineSearch<f64, NalgebraProvider, P> for RejectSearch {
            fn search_from(
                &mut self,
                start: LineSearchStart<'_, f64, NalgebraProvider>,
                _: &Vector,
                _: Option<f64>,
                _: &P,
                _: &(),
                _: &mut crate::core::EvalCounts,
            ) -> Result<crate::traits::LineSearchResult<f64, NalgebraProvider>, Infallible>
            {
                Ok(Err(LineSearchOutput {
                    alpha: 0.0,
                    fx: start.fx,
                    gradient: start.gradient.clone(),
                }))
            }
        }

        let config = LBFGSBConfig::default()
            .with_bounds([(-5.0, 5.0); 2])
            .unwrap();
        let (fixture, mut status) = initialized_rosenbrock(&config);
        let mut algorithm = LBFGSB::<f64, NalgebraProvider, RejectSearch> {
            x: fixture.x,
            fx: fixture.fx,
            gradient: fixture.gradient,
            s_history: fixture.s_history,
            y_history: fixture.y_history,
            theta: fixture.theta,
            ..LBFGSB::default()
        };
        algorithm.update_compact_matrices();
        let rejected_config = LBFGSBConfig::<f64>::default()
            .with_bounds([(-5.0, 5.0); 2])
            .unwrap()
            .with_line_search(RejectSearch);
        algorithm
            .step(1, &Rosenbrock { n: 2 }, &mut status, &(), &rejected_config)
            .unwrap();
        assert!(algorithm.s_history.is_empty());
        assert!(algorithm.m_system.is_none());
        assert!(algorithm.history_products.is_none());

        let (mut algorithm, mut status) = initialized_rosenbrock(&config);
        assert!(algorithm.m_system.is_some());
        algorithm
            .initialize(
                &Rosenbrock { n: 2 },
                &mut status,
                &(),
                &Vector::from_vec(vec![1.5, 2.0]),
                &config,
            )
            .unwrap();
        assert!(algorithm.s_history.is_empty());
        assert!(algorithm.m_system.is_none());
        assert!(algorithm.history_products.is_none());
    }

    #[test]
    fn bounded_checkpoint_rebuilds_factors_and_resumes_identically() {
        let config = LBFGSBConfig::default()
            .with_memory_limit(3)
            .unwrap()
            .with_bounds([(-5.0, 5.0); 2])
            .unwrap();
        let (mut original, mut status) = initialized_rosenbrock(&config);
        for step in 1..7 {
            original
                .step(step, &Rosenbrock { n: 2 }, &mut status, &(), &config)
                .unwrap();
        }
        let checkpoint = <LBFGSB as CheckpointableAlgorithm<
            Rosenbrock,
            GradientStatus,
            (),
            Infallible,
        >>::checkpoint(&original, &status, 7);
        let mut restored = LBFGSB::default();
        let (mut restored_status, next_step) = <LBFGSB as CheckpointableAlgorithm<
            Rosenbrock,
            GradientStatus,
            (),
            Infallible,
        >>::restore(
            &mut restored, &checkpoint, &config
        )
        .unwrap();
        assert!(!Arc::ptr_eq(
            original.m_system.as_ref().unwrap(),
            restored.m_system.as_ref().unwrap()
        ));
        for step in next_step..next_step + 5 {
            original
                .step(step, &Rosenbrock { n: 2 }, &mut status, &(), &config)
                .unwrap();
            restored
                .step(
                    step,
                    &Rosenbrock { n: 2 },
                    &mut restored_status,
                    &(),
                    &config,
                )
                .unwrap();
            assert_eq!(original.x, restored.x);
            assert_eq!(original.gradient, restored.gradient);
            assert_eq!(original.fx, restored.fx);
            assert_eq!(status.evals, restored_status.evals);
        }
    }

    // Independent dense rank-two inverse-BFGS updates, rather than another two-loop recursion.
    fn dense_direction(algorithm: &LBFGSB<f64>) -> Vector {
        let n = algorithm.gradient.len();
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0 / algorithm.theta;
        }
        for (s, y) in algorithm.s_history.iter().zip(&algorithm.y_history) {
            let sy = s.dot(y);
            let hy: Vec<f64> = (0..n)
                .map(|row| (0..n).map(|col| h[row * n + col] * y.get(col)).sum())
                .collect();
            let yhy: f64 = (0..n).map(|i| y.get(i) * hy[i]).sum();
            for row in 0..n {
                for col in 0..n {
                    h[row * n + col] += (1.0 + yhy / sy) * s.get(row) * s.get(col) / sy
                        - s.get(row).mul_add(hy[col], hy[row] * s.get(col)) / sy;
                }
            }
        }
        Vector::from_vec(
            (0..n)
                .map(|row| {
                    -(0..n)
                        .map(|col| h[row * n + col] * algorithm.gradient.get(col))
                        .sum::<f64>()
                })
                .collect(),
        )
    }

    #[test]
    fn two_loop_matches_dense_inverse_bfgs() {
        for count in [0, 1, 3, 7] {
            let algorithm = history_fixture(count);
            let expected = dense_direction(&algorithm);
            let actual = algorithm.unconstrained_direction();
            assert!(
                actual.sub(&expected).norm() < 1e-11 * (1.0 + expected.norm()),
                "history={count}"
            );
            assert!(actual.dot(&algorithm.gradient) < 0.0);
        }
    }

    #[test]
    fn two_loop_matches_the_compact_model() {
        for count in [1, 3] {
            let mut algorithm = history_fixture(count);
            algorithm.update_compact_matrices();
            let expected = algorithm.bound_constrained_direction(None);
            assert!(
                algorithm.unconstrained_direction().sub(&expected).norm()
                    < 1e-10 * (1.0 + expected.norm())
            );
        }
    }

    #[test]
    fn zero_gradient_produces_a_finite_zero_direction() {
        for count in [0, 3] {
            let mut algorithm = history_fixture(count);
            algorithm.gradient = Vector::zeros(4);
            assert_eq!(algorithm.unconstrained_direction(), Vector::zeros(4));
        }
    }

    #[test]
    fn two_loop_supports_native_f32() {
        let reference = history_fixture(3);
        let expected = dense_direction(&reference);
        let algorithm = LBFGSB::<f32> {
            x: Vector::zeros(4),
            gradient: Vector::from_vec(
                reference
                    .gradient
                    .to_vec()
                    .into_iter()
                    .map(|x| x as f32)
                    .collect(),
            ),
            theta: reference.theta as f32,
            s_history: reference
                .s_history
                .iter()
                .map(|s| Vector::from_vec(s.to_vec().into_iter().map(|x| x as f32).collect()))
                .collect(),
            y_history: reference
                .y_history
                .iter()
                .map(|y| Vector::from_vec(y.to_vec().into_iter().map(|x| x as f32).collect()))
                .collect(),
            ..LBFGSB::default()
        };
        let actual = algorithm.unconstrained_direction();
        for i in 0..4 {
            assert!((f64::from(actual.get(i)) - expected.get(i)).abs() < 2e-6);
        }
    }

    #[test]
    fn only_entirely_unbounded_native_limits_select_the_fast_path() {
        assert!(LBFGSB::<f64>::is_unconstrained(None));
        assert!(LBFGSB::<f64>::is_unconstrained(Some(
            &[ScalarBound::Unbounded; 3]
        )));
        for bound in [
            ScalarBound::Lower(0.0),
            ScalarBound::Upper(1.0),
            ScalarBound::Both(-1.0, 1.0),
        ] {
            assert!(!LBFGSB::<f64>::is_unconstrained(Some(&[
                ScalarBound::Unbounded,
                bound
            ])));
        }
    }

    fn initialized_rosenbrock(config: &LBFGSBConfig) -> (LBFGSB, GradientStatus) {
        let mut algorithm = LBFGSB::<f64>::default();
        let mut status = GradientStatus::default();
        algorithm
            .initialize(
                &Rosenbrock { n: 2 },
                &mut status,
                &(),
                &Vector::from_vec(vec![2.0, 2.0]),
                config,
            )
            .unwrap();
        algorithm
            .step(0, &Rosenbrock { n: 2 }, &mut status, &(), config)
            .unwrap();
        assert!(!algorithm.s_history.is_empty());
        (algorithm, status)
    }

    #[test]
    fn unconstrained_steps_do_not_build_compact_matrices() {
        for config in [
            LBFGSBConfig::default(),
            LBFGSBConfig::default()
                .with_bounds([(f64::NEG_INFINITY, f64::INFINITY); 2])
                .unwrap(),
        ] {
            let (algorithm, _) = initialized_rosenbrock(&config);
            assert!(algorithm.m_system.is_none());
            assert!(algorithm.history_products.is_none());
            assert_eq!(algorithm.w_matrix.cols(), 0);
        }
    }

    #[test]
    fn adding_native_bounds_rebuilds_the_compact_model() {
        let (mut algorithm, mut status) = initialized_rosenbrock(&LBFGSBConfig::default());
        let mut reference = algorithm.clone();
        reference.update_compact_matrices();
        let mut reference_status = status.clone();
        let bounded = LBFGSBConfig::default()
            .with_bounds([(-5.0, 5.0); 2])
            .unwrap();
        algorithm
            .step(1, &Rosenbrock { n: 2 }, &mut status, &(), &bounded)
            .unwrap();
        reference
            .step(
                1,
                &Rosenbrock { n: 2 },
                &mut reference_status,
                &(),
                &bounded,
            )
            .unwrap();
        assert_eq!(algorithm.x, reference.x);
        assert_eq!(algorithm.gradient, reference.gradient);
        assert_eq!(algorithm.fx, reference.fx);
        assert!(algorithm.m_system.is_some());
    }

    #[test]
    fn removing_native_bounds_invalidates_old_compact_matrices() {
        let bounded = LBFGSBConfig::default()
            .with_bounds([(-5.0, 5.0); 2])
            .unwrap();
        let (mut algorithm, mut status) = initialized_rosenbrock(&bounded);
        assert!(algorithm.m_system.is_some());
        algorithm
            .step(
                1,
                &Rosenbrock { n: 2 },
                &mut status,
                &(),
                &LBFGSBConfig::default(),
            )
            .unwrap();
        assert!(algorithm.m_system.is_none());
        assert!(algorithm.history_products.is_none());
        assert_eq!(algorithm.w_matrix.cols(), 0);
        assert!(!algorithm.s_history.is_empty());
    }

    #[test]
    fn checkpoints_restore_and_resume_both_paths() {
        let unbounded = LBFGSBConfig::default();
        let (mut algorithm, mut status) = initialized_rosenbrock(&unbounded);
        let checkpoint = <LBFGSB as CheckpointableAlgorithm<
            Rosenbrock,
            GradientStatus,
            (),
            Infallible,
        >>::checkpoint(&algorithm, &status, 1);
        let mut restored = LBFGSB::default();
        let (mut restored_status, next_step) = <LBFGSB as CheckpointableAlgorithm<
            Rosenbrock,
            GradientStatus,
            (),
            Infallible,
        >>::restore(
            &mut restored, &checkpoint, &unbounded
        )
        .unwrap();
        assert_eq!(next_step, 1);
        assert!(restored.m_system.is_none());
        assert!(restored.history_products.is_none());
        assert_eq!(restored.w_matrix.cols(), 0);
        algorithm
            .step(1, &Rosenbrock { n: 2 }, &mut status, &(), &unbounded)
            .unwrap();
        restored
            .step(
                1,
                &Rosenbrock { n: 2 },
                &mut restored_status,
                &(),
                &unbounded,
            )
            .unwrap();
        assert_eq!(algorithm.x, restored.x);
        assert_eq!(algorithm.fx, restored.fx);
        assert_eq!(algorithm.gradient, restored.gradient);
        assert_eq!(status.evals, restored_status.evals);

        let bounded = LBFGSBConfig::default()
            .with_bounds([(-5.0, 5.0); 2])
            .unwrap();
        <LBFGSB as CheckpointableAlgorithm<Rosenbrock, GradientStatus, (), Infallible>>::restore(
            &mut restored,
            &checkpoint,
            &bounded,
        )
        .unwrap();
        assert!(restored.m_system.is_some());
        assert_eq!(restored.w_matrix.cols(), 2 * checkpoint.s_history.len());
    }

    struct MixedBoundQuadratic;

    impl CostFunction for MixedBoundQuadratic {
        fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            Ok([
                0.5 * (x.get(0) - 0.5).powi(2),
                2.0 * (x.get(1) + 2.0).powi(2),
                4.5 * (x.get(2) - 3.0).powi(2),
            ]
            .into_iter()
            .sum())
        }
    }

    impl Gradient for MixedBoundQuadratic {
        fn gradient(&self, x: &Vector, _: &()) -> Result<Vector, Infallible> {
            Ok(Vector::from_vec(vec![
                x.get(0) - 0.5,
                4.0 * (x.get(1) + 2.0),
                9.0 * (x.get(2) - 3.0),
            ]))
        }
    }

    #[test]
    fn mixed_native_bounds_keep_the_constrained_solution() {
        let mut algorithm = LBFGSB::<f64>::default();
        let result = algorithm
            .process(
                &MixedBoundQuadratic,
                &(),
                Vector::from_vec(vec![1.0, 1.0, 0.0]),
                LBFGSBConfig::default()
                    .with_error_mode(LBFGSBErrorMode::Skip)
                    .with_bounds([
                        (f64::NEG_INFINITY, f64::INFINITY),
                        (0.0, f64::INFINITY),
                        (f64::NEG_INFINITY, 2.0),
                    ])
                    .unwrap(),
                LBFGSB::<f64>::default_callbacks(),
            )
            .unwrap();
        assert!((result.x.get(0) - 0.5).abs() < 1e-5);
        assert_eq!(result.x.get(1), 0.0);
        assert_eq!(result.x.get(2), 2.0);
        assert!((result.fx - 12.5).abs() < 1e-10);
        assert!(algorithm.m_system.is_some());
    }
}

#[cfg(test)]
mod breakpoint_tests {
    use super::*;

    fn ordered_breakpoints<T: RealScalar>() {
        let mut cases = vec![vec![], vec![T::one()], vec![T::one(); 33]];
        for n in [2, 3, 16, 65, 512] {
            let values: Vec<T> = (0..n)
                .map(|i| T::literal(((i * 977) % n) as f64 / 7.0))
                .collect();
            cases.push(values.clone());
            cases.push(values.into_iter().rev().collect());
        }
        cases.push(vec![
            T::infinity(),
            T::zero(),
            -T::one(),
            T::literal(f64::NAN),
            T::one(),
            T::infinity(),
            T::one(),
            T::epsilon(),
        ]);
        for values in cases {
            let mut expected: Vec<_> = (0..values.len())
                .filter(|&i| values[i] > T::zero())
                .collect();
            expected.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
            let mut actual = BreakpointOrder::new(&values);
            for index in expected {
                assert_eq!(actual.next(), Some(index));
            }
            assert_eq!(actual.next(), None);
            assert_eq!(actual.next(), None);
        }
    }

    #[test]
    fn deferred_breakpoints_match_stable_sort() {
        ordered_breakpoints::<f64>();
        ordered_breakpoints::<f32>();
    }

    // Independent reference: explicitly form a dense BFGS Hessian and minimize
    // its quadratic along each segment of the projected steepest-descent path.
    fn dense_cauchy<T: RealScalar, B: LinearAlgebra<T> + LinearSolve<T>>(
        algorithm: &LBFGSB<T, B, StrongWolfeLineSearch<T, B>>,
        bounds: &[ScalarBound<T>],
    ) -> Vector<T, B> {
        let n = algorithm.x.len();
        let mut h = Matrix::<T, B>::identity(n).scale(algorithm.theta);
        for (s, y) in algorithm.s_history.iter().zip(&algorithm.y_history) {
            let hs = h.mul_vec(s);
            let shs = s.dot(&hs);
            let sy = s.dot(y);
            for i in 0..n {
                for j in 0..n {
                    h.set(
                        i,
                        j,
                        h.get(i, j) + y.get(i) * y.get(j) / sy - hs.get(i) * hs.get(j) / shs,
                    );
                }
            }
        }
        let times: Vec<_> = bounds
            .iter()
            .enumerate()
            .map(|(i, &bound)| {
                let (lo, hi) = bound.limits();
                let g = algorithm.gradient.get(i);
                if g > T::zero() {
                    (algorithm.x.get(i) - lo) / g
                } else if g < T::zero() {
                    (algorithm.x.get(i) - hi) / g
                } else {
                    T::infinity()
                }
            })
            .collect();
        let mut endpoints: Vec<_> = times.iter().copied().filter(|&t| t > T::zero()).collect();
        endpoints.sort_by(|a, b| a.partial_cmp(b).unwrap());
        endpoints.dedup();
        endpoints.push(T::infinity());
        let point = |t: T| {
            Vector::<T, B>::from_vec(
                bounds
                    .iter()
                    .enumerate()
                    .map(|(i, &bound)| {
                        let (lo, hi) = bound.limits();
                        let value = algorithm.x.get(i) - t * algorithm.gradient.get(i);
                        if value < lo {
                            lo
                        } else if value > hi {
                            hi
                        } else {
                            value
                        }
                    })
                    .collect(),
            )
        };
        let mut t = T::zero();
        for end in endpoints {
            let x = point(t);
            let d = Vector::<T, B>::from_vec(
                times
                    .iter()
                    .enumerate()
                    .map(|(i, &time)| {
                        if time > t {
                            -algorithm.gradient.get(i)
                        } else {
                            T::zero()
                        }
                    })
                    .collect(),
            );
            if d.dot(&d) == T::zero() {
                return x;
            }
            let slope = d.dot(&algorithm.gradient.add(&h.mul_vec(&x.sub(&algorithm.x))));
            let curvature = d.dot(&h.mul_vec(&d));
            let delta = if slope >= T::zero() {
                T::zero()
            } else {
                -slope / curvature
            };
            if delta < end - t {
                return point(t + delta);
            }
            t = end;
        }
        unreachable!("positive-definite model has a finite path minimum")
    }

    fn cauchy_matches_dense<T: RealScalar, B: LinearAlgebra<T> + LinearSolve<T>>(tolerance: T) {
        for pairs in [0, 1, 3, 7] {
            let scales: &[f64] = &[0.0001, 0.02, 0.2, 2.0, 1e6];
            for &scale in scales {
                let mut algorithm = LBFGSB::<T, B, StrongWolfeLineSearch<T, B>> {
                    x: Vector::zeros(7),
                    gradient: Vector::from_vec(
                        [0.0, 1.0, -1.0, 0.2, -3.0, 2.0, -0.5]
                            .map(T::literal)
                            .to_vec(),
                    ),
                    theta: T::literal(2.5),
                    ..Default::default()
                };
                for pair in 0..pairs {
                    let s = Vector::<T, B>::from_vec(
                        (0..7)
                            .map(|i| T::literal(((pair + 1) as f64 * (i + 2) as f64 * 0.43).sin()))
                            .collect(),
                    );
                    let y = Vector::from_vec(
                        (0..7)
                            .map(|i| s.get(i) * T::literal((i + 1) as f64))
                            .collect(),
                    );
                    algorithm.theta = y.dot(&y) / s.dot(&y);
                    algorithm.s_history.push(s);
                    algorithm.y_history.push(y);
                }
                if pairs == 0 {
                    algorithm.w_matrix = Matrix::zeros(7, 0);
                } else {
                    algorithm.update_compact_matrices();
                }
                let bounds: Vec<_> = (0..7)
                    .map(|i| {
                        // Include ties, an initially fixed coordinate, and one-sided/unbounded limits.
                        let distance = T::literal(scale) * algorithm.gradient.get(i).abs();
                        match i {
                            0 => ScalarBound::Both(T::zero(), T::zero()),
                            3 => ScalarBound::Unbounded,
                            4 => ScalarBound::Upper(distance),
                            5 => ScalarBound::Lower(-distance),
                            _ => ScalarBound::Both(-distance, distance),
                        }
                    })
                    .collect();
                let expected = dense_cauchy(&algorithm, &bounds);
                let (actual, c, free) = algorithm.generalized_cauchy_point(Some(&bounds));
                assert!(
                    actual.sub(&expected).norm() < tolerance * (T::one() + expected.norm()),
                    "pairs={pairs}, scale={scale}: {actual:?} vs {expected:?}"
                );
                let expected_c = algorithm
                    .w_matrix
                    .transpose()
                    .mul_vec(&expected.sub(&algorithm.x));
                assert!(c.sub(&expected_c).norm() < tolerance * (T::one() + expected_c.norm()));
                let expected_free: Vec<_> = bounds
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &bound)| {
                        let (lo, hi) = bound.limits();
                        (actual.get(i) > lo && actual.get(i) < hi).then_some(i)
                    })
                    .collect();
                assert_eq!(free, expected_free);
            }
        }
    }

    #[test]
    fn cauchy_point_matches_dense_projected_quadratic() {
        cauchy_matches_dense::<f64, NalgebraProvider>(1e-10);
        cauchy_matches_dense::<f32, NalgebraProvider>(1e-4);
    }

    #[cfg(feature = "backend-ndarray")]
    #[test]
    fn ndarray_cauchy_point_matches_dense_projected_quadratic() {
        cauchy_matches_dense::<f64, crate::core::NdArrayProvider>(1e-10);
        cauchy_matches_dense::<f32, crate::core::NdArrayProvider>(1e-4);
    }
}

#[cfg(test)]
mod curvature_regression_tests {
    use super::*;
    #[test]
    fn cauchy_curvature_after_crossing_one_bound() {
        let mut algorithm = LBFGSB::<f64> {
            x: Vector::zeros(2),
            gradient: Vector::from_vec(vec![1.0, 1.0]),
            theta: 5.0 / 3.0,
            s_history: vec![Vector::from_vec(vec![1.0, 1.0])],
            y_history: vec![Vector::from_vec(vec![1.0, 2.0])],
            ..Default::default()
        };
        algorithm.update_compact_matrices();
        // The dense Hessian is [[7/6, -1/6], [-1/6, 13/6]].
        // With x0 fixed at -.1, its path minimum has x1 = -61/130.
        let (x, _, _) = algorithm
            .generalized_cauchy_point(Some(&[ScalarBound::Lower(-0.1), ScalarBound::Unbounded]));
        assert!((x.get(0) + 0.1).abs() < 1e-14);
        assert!((x.get(1) + 61.0 / 130.0).abs() < 1e-14, "actual={x:?}");
    }

    #[test]
    fn cauchy_processes_simultaneous_bounds_before_minimizing() {
        // These two pairs with theta=1 give B=diag(1,10,1).
        let mut algorithm = LBFGSB::<f64> {
            x: Vector::zeros(3),
            gradient: Vector::from_vec(vec![1.0, 1.0, 1.0]),
            theta: 1.0,
            s_history: vec![
                Vector::from_vec(vec![0.0, 1.0, 0.0]),
                Vector::from_vec(vec![0.0, 0.0, 1.0]),
            ],
            y_history: vec![
                Vector::from_vec(vec![0.0, 10.0, 0.0]),
                Vector::from_vec(vec![0.0, 0.0, 1.0]),
            ],
            ..Default::default()
        };
        algorithm.update_compact_matrices();
        let bounds = [
            ScalarBound::Lower(-0.2),
            ScalarBound::Lower(-0.2),
            ScalarBound::Unbounded,
        ];
        let (x, c, free) = algorithm.generalized_cauchy_point(Some(&bounds));
        // Both bounds are reached at t=.2. The intermediate slope after fixing
        // only coordinate 0 is positive, but the actual right-hand slope is -.8.
        let expected = Vector::from_vec(vec![-0.2, -0.2, -1.0]);
        assert!(x.sub(&expected).norm() < 1e-13, "actual={x:?}");
        assert!(
            c.sub(&algorithm.w_matrix.transpose().mul_vec(&expected))
                .norm()
                < 1e-13
        );
        assert_eq!(free, vec![2]);
    }

    #[test]
    fn cauchy_point_stays_finite_when_no_coordinates_are_moving() {
        for (gradient, expected, expected_free) in [
            (vec![1.0, 0.0], vec![-0.1, 0.0], vec![1]),
            (vec![0.0, 0.0], vec![0.0, 0.0], vec![0, 1]),
        ] {
            let algorithm = LBFGSB::<f64> {
                x: Vector::zeros(2),
                gradient: Vector::from_vec(gradient),
                w_matrix: Matrix::zeros(2, 0),
                ..Default::default()
            };
            let (x, c, free) = algorithm.generalized_cauchy_point(Some(&[
                ScalarBound::Lower(-0.1),
                ScalarBound::Unbounded,
            ]));
            assert_eq!(x, Vector::from_vec(expected));
            assert_eq!(c.len(), 0);
            assert_eq!(free, expected_free);
        }
    }
}
