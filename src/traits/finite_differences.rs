//! Numerical derivatives for objectives defined on an external-coordinate box.

use super::{Bounds, GradientHessian, ScalarBound, ValueGradientHessian};
use crate::core::{LinearAlgebra, Matrix, NalgebraProvider, RealScalar, Vector};
use crate::error::GaneshResult;
use crate::traits::{CostFunction, Gradient};
use std::borrow::Cow;

/// Failure while evaluating an objective or differentiating it inside a box.
#[derive(Debug, thiserror::Error)]
pub enum FiniteDifferenceError<E> {
    /// The objective callback failed.
    #[error("objective evaluation failed: {0}")]
    Evaluation(E),
    /// The evaluation point has a different dimension than the box.
    #[error("finite differences expected {expected} coordinates, got {actual}")]
    Dimension {
        /// Number of bounds.
        expected: usize,
        /// Number of coordinates in the evaluation point.
        actual: usize,
    },
    /// A coordinate is nonfinite or outside its box.
    #[error("coordinate {index} is nonfinite or outside its finite-difference bounds")]
    InvalidCoordinate {
        /// Zero-based coordinate index.
        index: usize,
    },
    /// A coordinate has no distinct, finite probe inside its box.
    #[error("no representable finite-difference probe for coordinate {index}")]
    NoFeasibleProbe {
        /// Zero-based coordinate index.
        index: usize,
    },
}

/// Adapt a value-only objective to feasible numerical gradients and Hessians.
///
/// The box is expressed in the coordinates received by the objective. Configure
/// the solver's constraints separately. The adapter checks evaluation points and
/// uses one-sided differences when a centered stencil would leave the box.
///
/// ```
/// use ganesh::{
///     algorithms::gradient::{LBFGSBConfig, LBFGSB},
///     traits::{Algorithm, BoundedFiniteDifferences, CostFunction},
///     Vector,
/// };
/// use std::convert::Infallible;
///
/// struct Quadratic;
/// impl CostFunction for Quadratic {
///     fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
///         Ok((x.get(0) + 0.5).powi(2))
///     }
/// }
///
/// let bounds = [(0.0, 1.0)];
/// let objective = BoundedFiniteDifferences::new(&Quadratic, bounds)?;
/// let config = LBFGSBConfig::default().with_bounds(bounds)?;
/// let fit = LBFGSB::<f64>::default()
///     .process_with_default_callbacks(&objective, &(), [0.0], config)?;
/// assert_eq!(fit.x.get(0), 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct BoundedFiniteDifferences<'a, P, T = f64, B = NalgebraProvider>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    problem: &'a P,
    bounds: Bounds<T, B>,
}

impl<'a, P, T, B> BoundedFiniteDifferences<'a, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Borrow an objective and configure one lower/upper pair per coordinate.
    ///
    /// # Errors
    /// Returns a configuration error for an empty box or invalid endpoints.
    pub fn new(problem: &'a P, bounds: impl IntoIterator<Item = (T, T)>) -> GaneshResult<Self> {
        Ok(Self {
            problem,
            bounds: Bounds::new(bounds)?,
        })
    }

    fn validate<E>(&self, x: &Vector<T, B>) -> Result<(), FiniteDifferenceError<E>> {
        let bounds = self.bounds.bounds();
        if x.len() != bounds.len() {
            return Err(FiniteDifferenceError::Dimension {
                expected: bounds.len(),
                actual: x.len(),
            });
        }
        for (index, &bound) in bounds.iter().enumerate() {
            let coordinate = x.get(index);
            let (lower, upper) = bound.limits();
            if !coordinate.is_finite() || coordinate < lower || coordinate > upper {
                return Err(FiniteDifferenceError::InvalidCoordinate { index });
            }
        }
        Ok(())
    }

    fn numerical_gradient<U, E>(
        &self,
        x: &Vector<T, B>,
        args: &U,
        mut base: Option<T>,
    ) -> Result<Vector<T, B>, FiniteDifferenceError<E>>
    where
        P: CostFunction<T, B, U, E>,
    {
        let mut work = x.clone();
        let mut gradient = Vector::zeros(x.len());
        for (index, &bound) in self.bounds.bounds().iter().enumerate() {
            let center = x.get(index);
            let stencil = Stencil::new(center, bound)
                .ok_or(FiniteDifferenceError::NoFeasibleProbe { index })?;
            let values = stencil.sample(&mut base, |probe| {
                work.set(index, probe);
                self.problem
                    .evaluate(&work, args)
                    .map_err(FiniteDifferenceError::Evaluation)
            })?;
            work.set(index, center);
            gradient.set(index, values.derivative(|value| *value));
        }
        Ok(gradient)
    }

    fn numerical_hessian<U, E>(
        &self,
        x: &Vector<T, B>,
        args: &U,
        gradient: Option<&Vector<T, B>>,
    ) -> Result<Matrix<T, B>, FiniteDifferenceError<E>>
    where
        P: CostFunction<T, B, U, E>,
    {
        let n = x.len();
        let mut work = x.clone();
        let mut hessian = Matrix::zeros(n, n);
        let mut base = gradient.map(Cow::Borrowed);
        for (column, &bound) in self.bounds.bounds().iter().enumerate() {
            let center = x.get(column);
            let stencil = Stencil::new(center, bound)
                .ok_or(FiniteDifferenceError::NoFeasibleProbe { index: column })?;
            let values = stencil.sample(&mut base, |probe| {
                work.set(column, probe);
                self.numerical_gradient(&work, args, None).map(Cow::Owned)
            })?;
            work.set(column, center);
            for row in 0..n {
                hessian.set(row, column, values.derivative(|gradient| gradient.get(row)));
            }
        }
        super::numeric_problem::symmetrize_hessian(&mut hessian);
        Ok(hessian)
    }
}

impl<P, T, B, U, E> CostFunction<T, B, U, FiniteDifferenceError<E>>
    for BoundedFiniteDifferences<'_, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E>,
{
    fn evaluate(&self, x: &Vector<T, B>, args: &U) -> Result<T, FiniteDifferenceError<E>> {
        self.validate(x)?;
        self.problem
            .evaluate(x, args)
            .map_err(FiniteDifferenceError::Evaluation)
    }

    fn is_recoverable_trial_error(&self, error: &FiniteDifferenceError<E>) -> bool {
        match error {
            FiniteDifferenceError::Evaluation(error) => {
                self.problem.is_recoverable_trial_error(error)
            }
            FiniteDifferenceError::InvalidCoordinate { .. } => true,
            _ => false,
        }
    }
}

impl<P, T, B, U, E> Gradient<T, B, U, FiniteDifferenceError<E>>
    for BoundedFiniteDifferences<'_, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E>,
{
    fn gradient(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> Result<Vector<T, B>, FiniteDifferenceError<E>> {
        self.validate(x)?;
        self.numerical_gradient(x, args, None)
    }

    fn hessian(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> Result<Matrix<T, B>, FiniteDifferenceError<E>> {
        self.validate(x)?;
        self.numerical_hessian(x, args, None)
    }

    fn evaluate_with_gradient(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> Result<(T, Vector<T, B>), FiniteDifferenceError<E>> {
        let value = self.evaluate(x, args)?;
        Ok((value, self.numerical_gradient(x, args, Some(value))?))
    }

    fn gradient_with_hessian(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> Result<GradientHessian<T, B>, FiniteDifferenceError<E>> {
        let gradient = self.gradient(x, args)?;
        let hessian = self.numerical_hessian(x, args, Some(&gradient))?;
        Ok((gradient, hessian))
    }

    fn evaluate_with_gradient_and_hessian(
        &self,
        x: &Vector<T, B>,
        args: &U,
    ) -> Result<ValueGradientHessian<T, B>, FiniteDifferenceError<E>> {
        let (value, gradient) = self.evaluate_with_gradient(x, args)?;
        let hessian = self.numerical_hessian(x, args, Some(&gradient))?;
        Ok((value, gradient, hessian))
    }
}

#[derive(Clone, Copy)]
enum Stencil<T> {
    Centered { left: T, right: T },
    OneSided { center: T, near: T, far: Option<T> },
}

enum Samples<'a, T, V> {
    Centered {
        span: T,
        left: V,
        right: V,
    },
    OneSided {
        center: T,
        base: &'a V,
        near: (T, V),
        far: Option<(T, V)>,
    },
}

impl<T: RealScalar> Stencil<T> {
    fn new(x: T, bound: ScalarBound<T>) -> Option<Self> {
        let (lower, upper) = bound.limits();
        let step = T::epsilon().cbrt() * (x.abs() + T::one());
        let two = T::literal(2.0);
        let (left, right) = (x - step, x + step);
        if left.is_finite()
            && right.is_finite()
            && lower <= left
            && left < x
            && x < right
            && right <= upper
        {
            return Some(Self::Centered { left, right });
        }
        let left = Self::endpoint(x, -two * step, lower);
        let right = Self::endpoint(x, two * step, upper);
        let far = match (left, right) {
            (Some(left), Some(right)) if x - left > right - x => left,
            (_, Some(right)) => right,
            (Some(left), None) => left,
            (None, None) => return None,
        };
        let mid = x + (far - x) / two;
        let (near, far) = if mid == x || mid == far {
            (far, None)
        } else {
            (mid, Some(far))
        };
        Some(Self::OneSided {
            center: x,
            near,
            far,
        })
    }

    fn endpoint(x: T, mut delta: T, limit: T) -> Option<T> {
        while delta.is_finite() && delta != T::zero() {
            let probe = x + delta;
            let clipped =
                if (delta < T::zero() && probe < limit) || (delta > T::zero() && probe > limit) {
                    limit
                } else {
                    probe
                };
            if clipped.is_finite() {
                return (clipped != x).then_some(clipped);
            }
            delta = delta / T::literal(2.0);
        }
        None
    }

    fn sample<'a, V, E>(
        self,
        base: &'a mut Option<V>,
        mut evaluate: impl FnMut(T) -> Result<V, E>,
    ) -> Result<Samples<'a, T, V>, E> {
        match self {
            Self::Centered { left, right } => Ok(Samples::Centered {
                span: right - left,
                left: evaluate(left)?,
                right: evaluate(right)?,
            }),
            Self::OneSided { center, near, far } => {
                let base = match base {
                    Some(value) => value,
                    slot => slot.insert(evaluate(center)?),
                };
                Ok(Samples::OneSided {
                    center,
                    base,
                    near: (near, evaluate(near)?),
                    far: far.map(|point| Ok((point, evaluate(point)?))).transpose()?,
                })
            }
        }
    }
}

impl<T: RealScalar, V> Samples<'_, T, V> {
    fn derivative(&self, component: impl Fn(&V) -> T) -> T {
        match self {
            Self::Centered { span, left, right } => (component(right) - component(left)) / *span,
            Self::OneSided {
                center,
                base,
                near: (near, value),
                far,
            } => {
                let base = component(base);
                let near_distance = *near - *center;
                let near_slope = (component(value) - base) / near_distance;
                far.as_ref().map_or(near_slope, |(point, value)| {
                    let far_slope = (component(value) - base) / (*point - *center);
                    // Extrapolate the two secants to zero distance.
                    (near_distance / (*point - *near)).mul_add(near_slope - far_slope, near_slope)
                })
            }
        }
    }
}
