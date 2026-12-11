//! Scalar- and linear-algebra-generic parameter transforms.

use crate::core::{LinearAlgebra, Matrix, NalgebraProvider, RealScalar, Vector};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::{CostFunction, Gradient, GradientHessian, LogDensity, ValueGradientHessian};
use serde::Serialize;
use std::marker::PhantomData;

pub(crate) fn check_dimension(geometry: &str, actual: usize, expected: usize) -> GaneshResult<()> {
    if actual != expected {
        return Err(GaneshError::ConfigError(format!(
            "expected {expected} coordinates for {geometry}, received {actual}"
        )));
    }
    Ok(())
}

pub(crate) fn check_checkpoint_transform<T: RealScalar, B: LinearAlgebra<T>>(
    transform: Option<&dyn Transform<T, B>>,
    internal: &Vector<T, B>,
    saved_external_dimension: usize,
) -> GaneshResult<()> {
    let external_dimension = transform.map_or_else(
        || Ok(internal.len()),
        |transform| {
            transform
                .try_to_external(internal)
                .map(|external| external.len())
        },
    )?;
    check_dimension(
        "checkpoint external coordinates",
        external_dimension,
        saved_external_dimension,
    )
}

pub(crate) fn check_checkpoint_position<T: RealScalar, B: LinearAlgebra<T>>(
    transform: Option<&dyn Transform<T, B>>,
    internal: &Vector<T, B>,
    saved_external: &Vector<T, B>,
    parameter_names: Option<&[String]>,
) -> GaneshResult<()> {
    let matches_position = if let Some(transform) = transform {
        transform.try_to_external(internal)? == *saved_external
    } else {
        internal == saved_external
    };
    if !matches_position {
        return Err(GaneshError::ConfigError(
            "checkpoint coordinate mapping does not match the saved position".into(),
        ));
    }
    if let Some(names) = parameter_names {
        check_dimension(
            "checkpoint parameter names",
            names.len(),
            saved_external.len(),
        )?;
    }
    Ok(())
}

/// The mapped coordinates and any derivative work prepared for one evaluation point.
pub enum TransformEvaluation<'a, T: RealScalar, B: LinearAlgebra<T>> {
    /// External coordinates, with derivatives supplied by the original transform.
    Mapped(Vector<T, B>),
    /// External coordinates and derivative data supplied by a point-specific implementation.
    Prepared(Box<dyn PreparedTransform<T, B> + 'a>),
}

/// Derivative data for a single pair of internal and external coordinates.
///
/// A transform can keep expensive intermediates here for the duration of one objective call.
/// The Jacobian and curvature can be computed lazily so an evaluation that returns an error
/// or requires only first derivatives need only compute the data it uses.
pub trait PreparedTransform<T: RealScalar, B: LinearAlgebra<T>> {
    /// External coordinates at the prepared point.
    fn external(&self) -> &Vector<T, B>;

    /// The external-by-internal Jacobian at the prepared point.
    fn jacobian(&self) -> &Matrix<T, B>;

    /// Pull a gradient back, optionally without constructing the full Jacobian.
    fn pullback_gradient(&self, gradient: &Vector<T, B>) -> Vector<T, B> {
        self.jacobian().transpose_mul_vec(gradient)
    }

    /// Add the weighted sum of external component Hessians to an internal-space Hessian.
    fn add_weighted_component_hessians(&self, weights: &Vector<T, B>, hessian: &mut Matrix<T, B>);
}

pub(super) fn pullback_hessian_with_jacobian<T: RealScalar, B: LinearAlgebra<T>>(
    jacobian: &Matrix<T, B>,
    external_hessian: &Matrix<T, B>,
) -> Matrix<T, B> {
    jacobian
        .transpose()
        .mul_mat(external_hessian)
        .mul_mat(jacobian)
}

fn add_component_hessians<T: RealScalar, B: LinearAlgebra<T>>(
    weights: &Vector<T, B>,
    hessian: &mut Matrix<T, B>,
    component_hessian: impl Fn(usize) -> Matrix<T, B>,
) {
    for component in 0..weights.len() {
        let contribution = component_hessian(component).scale(weights.get(component));
        *hessian = &*hessian + &contribution;
    }
}

fn pullback_coordinate_hessian<T: RealScalar, B: LinearAlgebra<T>>(
    derivatives: &[(T, T)],
    gradient: &Vector<T, B>,
    hessian: &Matrix<T, B>,
) -> Option<Matrix<T, B>> {
    let dimension = derivatives.len();
    assert_eq!((hessian.rows(), hessian.cols()), (dimension, dimension));
    if gradient.len() != dimension
        || !gradient.all_finite()
        || derivatives
            .iter()
            .any(|(first, second)| !first.is_finite() || !second.is_finite())
    {
        return None;
    }
    let mut result = Matrix::zeros(dimension, dimension);
    for (column, &(right, second)) in derivatives.iter().enumerate() {
        for (row, &(left, _)) in derivatives.iter().enumerate() {
            let entry = left * hessian.get(row, column) * right;
            if !entry.is_finite() {
                // Let dense multiplication propagate nonfinite terms through the usual path.
                return None;
            }
            result.set(row, column, entry);
        }
        result.set(
            column,
            column,
            result.get(column, column) + gradient.get(column) * second,
        );
    }
    Some(result)
}

/// A differentiable coordinate transform used by linear-algebra-generic algorithms.
///
/// Transformed solvers work in internal coordinates, then convert to external coordinates for
/// user callbacks and results. You can compose maps in application order with [`Self::then`]
/// and use [`Self::to_internal`] or [`Self::try_to_external`] for checked conversions.
pub trait Transform<T, B>: Send + Sync
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Apply this transform first and `outer` second.
    fn then<X>(self, outer: X) -> TransformChain<Self, X>
    where
        Self: Sized,
        X: Transform<T, B>,
    {
        TransformChain::new(self, outer)
    }

    /// Return user-facing parameter bounds when this transform represents bounds.
    fn parameter_bounds(&self) -> Option<&[ScalarBound<T>]> {
        None
    }

    /// Convert internal coordinates to user-facing external coordinates.
    ///
    /// Solvers use this method on internal points after initialization. Call
    /// [`Self::try_to_external`] to validate a point supplied by a caller.
    ///
    /// # Panics
    /// Implementations may panic for incompatible dimensions.
    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B>;

    /// Convert external coordinates to internal coordinates with geometry checks.
    ///
    /// # Errors
    /// Returns an error if the transform cannot invert the supplied point. The default
    /// implementation returns a configuration error for transforms without an inverse.
    fn to_internal(&self, _external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        Err(GaneshError::ConfigError(
            "this transform does not provide an inverse".into(),
        ))
    }

    /// Convert internal coordinates to external coordinates with geometry checks.
    ///
    /// Custom transforms with dimensional restrictions should override this method.
    ///
    /// # Errors
    /// Returns an error for dimensions or values rejected by the transform.
    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        Ok(self.to_external(internal))
    }

    /// Jacobian of `to_external` at `internal`.
    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B>;

    /// First and second derivatives for transforms that act independently on each coordinate.
    ///
    /// Return one `(first, second)` pair per internal coordinate, in order, when the
    /// external vector has the same dimension and its coordinate `i` depends only on
    /// internal coordinate `i`. The default uses the dense Jacobian and component Hessians.
    fn coordinate_derivatives(&self, _internal: &Vector<T, B>) -> Option<Vec<(T, T)>> {
        None
    }

    /// Map a point for an objective call that may also request derivatives.
    ///
    /// The default uses the transform's usual mapping and pullbacks. An override can return
    /// [`TransformEvaluation::Prepared`] to supply derivatives from the same intermediates.
    fn prepare<'a>(&'a self, internal: &'a Vector<T, B>) -> TransformEvaluation<'a, T, B> {
        TransformEvaluation::Mapped(self.to_external(internal))
    }

    /// Log absolute determinant of the internal-to-external Jacobian for sampling.
    ///
    /// Implement this for a one-to-one, same-dimensional map between sampling
    /// and external density coordinates. Return a finite log determinant on the
    /// chart, `Some(-∞)` outside its internal domain, or `None` for unsupported
    /// transforms. Compute the determinant in log space to avoid underflow or overflow.
    fn log_abs_det_jacobian(&self, _internal: &Vector<T, B>) -> Option<T> {
        None
    }

    /// Hessian of external component `component` at `internal`.
    fn to_external_component_hessian(
        &self,
        component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B>;

    /// Pull an external-space gradient back to internal coordinates.
    fn pullback_gradient(
        &self,
        internal: &Vector<T, B>,
        external_gradient: &Vector<T, B>,
    ) -> Vector<T, B> {
        if let Some(derivatives) = self.coordinate_derivatives(internal) {
            assert_eq!(derivatives.len(), external_gradient.len());
            if external_gradient.all_finite()
                && derivatives.iter().all(|(first, _)| first.is_finite())
            {
                return Vector::from_vec(
                    derivatives
                        .iter()
                        .enumerate()
                        .map(|(index, &(first, _))| first * external_gradient.get(index))
                        .collect(),
                );
            }
        }
        self.to_external_jacobian(internal)
            .transpose()
            .mul_vec(external_gradient)
    }

    /// Pull an external-space Hessian back to internal coordinates.
    fn pullback_hessian(
        &self,
        internal: &Vector<T, B>,
        external_gradient: &Vector<T, B>,
        external_hessian: &Matrix<T, B>,
    ) -> Matrix<T, B> {
        if let Some(derivatives) = self.coordinate_derivatives(internal) {
            if let Some(hessian) =
                pullback_coordinate_hessian(&derivatives, external_gradient, external_hessian)
            {
                return hessian;
            }
        }
        let jacobian = self.to_external_jacobian(internal);
        let mut hessian = pullback_hessian_with_jacobian(&jacobian, external_hessian);
        self.add_weighted_component_hessians(internal, external_gradient, &mut hessian);
        hessian
    }

    /// Add the weighted sum of external component Hessians to an internal-space Hessian.
    ///
    /// The default computes each component separately. You can override this method when
    /// the sum is cheaper to compute directly.
    fn add_weighted_component_hessians(
        &self,
        internal: &Vector<T, B>,
        weights: &Vector<T, B>,
        hessian: &mut Matrix<T, B>,
    ) {
        add_component_hessians(weights, hessian, |component| {
            self.to_external_component_hessian(component, internal)
        });
    }
}

impl<T, B> Transform<T, B> for Box<dyn Transform<T, B>>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn parameter_bounds(&self) -> Option<&[ScalarBound<T>]> {
        (**self).parameter_bounds()
    }

    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        (**self).to_external(internal)
    }

    fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        (**self).to_internal(external)
    }

    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        (**self).try_to_external(internal)
    }

    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B> {
        (**self).to_external_jacobian(internal)
    }

    fn coordinate_derivatives(&self, internal: &Vector<T, B>) -> Option<Vec<(T, T)>> {
        (**self).coordinate_derivatives(internal)
    }

    fn prepare<'a>(&'a self, internal: &'a Vector<T, B>) -> TransformEvaluation<'a, T, B> {
        (**self).prepare(internal)
    }

    fn log_abs_det_jacobian(&self, internal: &Vector<T, B>) -> Option<T> {
        (**self).log_abs_det_jacobian(internal)
    }

    fn to_external_component_hessian(
        &self,
        component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        (**self).to_external_component_hessian(component, internal)
    }

    fn add_weighted_component_hessians(
        &self,
        internal: &Vector<T, B>,
        weights: &Vector<T, B>,
        hessian: &mut Matrix<T, B>,
    ) {
        (**self).add_weighted_component_hessians(internal, weights, hessian);
    }
}

/// Composition of two coordinate transforms that share an intermediate coordinate space.
#[derive(Clone, Debug)]
pub struct TransformChain<Inner, Outer> {
    inner: Inner,
    outer: Outer,
}

impl<Inner, Outer> TransformChain<Inner, Outer> {
    /// Construct a chain that applies `inner` first and `outer` second.
    pub const fn new(inner: Inner, outer: Outer) -> Self {
        Self { inner, outer }
    }

    /// Return the transform applied first.
    pub const fn inner(&self) -> &Inner {
        &self.inner
    }

    /// Return the transform applied second.
    pub const fn outer(&self) -> &Outer {
        &self.outer
    }
}

impl<T, B, Inner, Outer> Transform<T, B> for TransformChain<Inner, Outer>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    Inner: Transform<T, B>,
    Outer: Transform<T, B>,
{
    fn parameter_bounds(&self) -> Option<&[ScalarBound<T>]> {
        self.outer.parameter_bounds()
    }

    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        self.outer.to_external(&self.inner.to_external(internal))
    }

    fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        let intermediate = self.outer.to_internal(external)?;
        self.inner.to_internal(&intermediate)
    }

    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        let intermediate = self.inner.try_to_external(internal)?;
        self.outer.try_to_external(&intermediate)
    }

    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B> {
        let intermediate = self.inner.to_external(internal);
        self.outer
            .to_external_jacobian(&intermediate)
            .mul_mat(&self.inner.to_external_jacobian(internal))
    }

    fn coordinate_derivatives(&self, internal: &Vector<T, B>) -> Option<Vec<(T, T)>> {
        let mut inner = self.inner.coordinate_derivatives(internal)?;
        let intermediate = self.inner.to_external(internal);
        let outer = self.outer.coordinate_derivatives(&intermediate)?;
        assert_eq!(inner.len(), outer.len());
        for ((inner_first, inner_second), (outer_first, outer_second)) in
            inner.iter_mut().zip(outer)
        {
            *inner_second =
                *inner_first * outer_second * *inner_first + outer_first * *inner_second;
            *inner_first = outer_first * *inner_first;
        }
        Some(inner)
    }

    fn log_abs_det_jacobian(&self, internal: &Vector<T, B>) -> Option<T> {
        let inner = self.inner.log_abs_det_jacobian(internal)?;
        if inner == -T::infinity() {
            return Some(inner);
        }
        let outer = self
            .outer
            .log_abs_det_jacobian(&self.inner.to_external(internal))?;
        if outer == -T::infinity() {
            Some(outer)
        } else {
            Some(inner + outer)
        }
    }

    fn to_external_component_hessian(
        &self,
        component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        let intermediate = self.inner.to_external(internal);
        let inner_jacobian = self.inner.to_external_jacobian(internal);
        let outer_jacobian = self.outer.to_external_jacobian(&intermediate);
        let mut hessian = inner_jacobian
            .transpose()
            .mul_mat(
                &self
                    .outer
                    .to_external_component_hessian(component, &intermediate),
            )
            .mul_mat(&inner_jacobian);
        for intermediate_component in 0..intermediate.len() {
            hessian = &hessian
                + &self
                    .inner
                    .to_external_component_hessian(intermediate_component, internal)
                    .scale(outer_jacobian.get(component, intermediate_component));
        }
        hessian
    }
}

/// Identity coordinate transform.
#[derive(Clone, Copy, Debug, Default)]
pub struct IdentityTransform;

impl<T, B> Transform<T, B> for IdentityTransform
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        internal.clone()
    }

    fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        Ok(external.clone())
    }

    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B> {
        Matrix::identity(internal.len())
    }

    fn log_abs_det_jacobian(&self, _internal: &Vector<T, B>) -> Option<T> {
        Some(T::zero())
    }

    fn to_external_component_hessian(
        &self,
        _component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        Matrix::zeros(internal.len(), internal.len())
    }
}

/// Component-wise periodic coordinate transform for optimization.
///
/// Periodic coordinates are represented internally on the real line and canonically wrapped into
/// half-open external intervals. For an interval [a, b), the map is
///
/// ~~~math
/// x_\text{ext} = a + ((x_\text{int} - a) \bmod (b - a)).
/// ~~~
///
/// The Jacobian is the identity and the component Hessians are zero away from the seam. The
/// objective's values and derivatives must agree across the seam. The repeated lift creates
/// an improper internal target for MCMC, so ensemble samplers reject this transform.
#[derive(Clone, Debug)]
pub struct PeriodicTransform<T = f64, B = NalgebraProvider>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    intervals: Vec<Option<(T, T)>>,
    _provider: PhantomData<B>,
}

impl<T, B> PeriodicTransform<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Construct from one optional periodic interval per coordinate.
    ///
    /// `None` leaves a coordinate unchanged. Periodic intervals are canonicalized to
    /// `[lower, upper)`.
    ///
    /// # Errors
    /// Returns a configuration error for an empty list, no periodic coordinates, non-finite
    /// endpoints, or intervals whose endpoints are not ordered.
    pub fn new<I>(intervals: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = Option<(T, T)>>,
    {
        let intervals = intervals.into_iter().collect::<Vec<_>>();
        if intervals.is_empty() {
            return Err(GaneshError::ConfigError(
                "periodic intervals must contain at least one parameter".to_string(),
            ));
        }
        if intervals.iter().all(Option::is_none) {
            return Err(GaneshError::ConfigError(
                "periodic intervals must contain at least one periodic parameter".to_string(),
            ));
        }
        if intervals
            .iter()
            .flatten()
            .any(|(lower, upper)| !lower.is_finite() || !upper.is_finite() || lower >= upper)
        {
            return Err(GaneshError::ConfigError(
                "periodic interval endpoints must be finite and ordered".to_string(),
            ));
        }
        Ok(Self {
            intervals,
            _provider: PhantomData,
        })
    }

    /// Return the optional periodic interval for each coordinate.
    pub fn intervals(&self) -> &[Option<(T, T)>] {
        &self.intervals
    }

    fn canonicalize(&self, values: &Vector<T, B>) -> Vector<T, B> {
        assert_eq!(
            values.len(),
            self.intervals.len(),
            "periodic transform dimension mismatch"
        );
        Vector::from_vec(
            self.intervals
                .iter()
                .copied()
                .enumerate()
                .map(|(index, interval)| {
                    let value = values.get(index);
                    interval.map_or(value, |(lower, upper)| {
                        lower + (value - lower).rem_euclid(upper - lower)
                    })
                })
                .collect(),
        )
    }
}

impl<T, B> Transform<T, B> for PeriodicTransform<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        self.canonicalize(internal)
    }

    fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension("periodic transform", external.len(), self.intervals.len())?;
        Ok(self.canonicalize(external))
    }

    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension("periodic transform", internal.len(), self.intervals.len())?;
        Ok(self.to_external(internal))
    }

    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B> {
        assert_eq!(
            internal.len(),
            self.intervals.len(),
            "periodic transform dimension mismatch"
        );
        Matrix::identity(internal.len())
    }

    fn to_external_component_hessian(
        &self,
        _component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        assert_eq!(
            internal.len(),
            self.intervals.len(),
            "periodic transform dimension mismatch"
        );
        Matrix::zeros(internal.len(), internal.len())
    }
}

/// Generic diagonal scaling transform.
#[derive(Clone, Debug)]
pub struct ScaleTransform<T = f64, B = NalgebraProvider>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    multipliers: Vector<T, B>,
    bounds: Option<ScaledBounds<T>>,
    _provider: PhantomData<B>,
}

#[derive(Clone, Debug)]
struct ScaledBounds<T> {
    external: Vec<(T, T)>,
    internal: Vec<(T, T)>,
}

/// One scalar-valued parameter bound.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub enum ScalarBound<T: RealScalar> {
    /// No finite limits.
    Unbounded,
    /// Finite lower limit.
    Lower(T),
    /// Finite upper limit.
    Upper(T),
    /// Finite lower and upper limits.
    Both(T, T),
}

impl<T: RealScalar> ScalarBound<T> {
    /// Construct a bound from possibly-infinite endpoints.
    ///
    /// # Errors
    /// Returns a configuration error for NaNs or reversed finite bounds.
    pub fn new(lower: T, upper: T) -> GaneshResult<Self> {
        if lower.is_nan() || upper.is_nan() || lower >= upper {
            return Err(GaneshError::ConfigError(
                "bounds must be ordered and must not contain NaN".to_string(),
            ));
        }
        Ok(match (lower.is_finite(), upper.is_finite()) {
            (false, false) => Self::Unbounded,
            (true, false) => Self::Lower(lower),
            (false, true) => Self::Upper(upper),
            (true, true) => Self::Both(lower, upper),
        })
    }

    pub(crate) fn for_minimization(lower: T, upper: T) -> GaneshResult<Self> {
        if lower == upper && lower.is_finite() {
            Ok(Self::Both(lower, upper))
        } else {
            Self::new(lower, upper)
        }
    }

    pub(crate) fn limits(self) -> (T, T) {
        match self {
            Self::Unbounded => (-T::infinity(), T::infinity()),
            Self::Lower(lower) => (lower, T::infinity()),
            Self::Upper(upper) => (-T::infinity(), upper),
            Self::Both(lower, upper) => (lower, upper),
        }
    }
}

/// Smooth linear-algebra-generic box-bounds transform.
///
/// The transform maps unbounded internal coordinates to external coordinates with finite lower
/// bounds, upper bounds, or both. For an internal coordinate z and external coordinate x,
/// the maps are
///
/// ~~~math
/// x =
/// \begin{cases}
/// \ell + \sqrt{1+z^2} + z & \text{lower bound } \ell,\\
/// h - \sqrt{1+z^2} + z & \text{upper bound } h,\\
/// c + w z / \sqrt{1+z^2} & \text{both bounds, } c=(\ell+h)/2,\ w=(h-\ell)/2.
/// \end{cases}
/// ~~~
///
/// The transform supplies first and second derivatives and a log absolute Jacobian determinant
/// for sampling. [L-BFGS-B](crate::algorithms::gradient::LBFGSB) can enforce bounds directly
/// with [its native box configuration](crate::algorithms::gradient::LBFGSBConfig::with_bounds).
#[derive(Clone, Debug)]
pub struct Bounds<T = f64, B = NalgebraProvider>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    bounds: Vec<ScalarBound<T>>,
    _provider: PhantomData<B>,
}

impl<T, B> Bounds<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Construct bounds from lower/upper endpoint pairs.
    ///
    /// # Errors
    /// Returns a configuration error when a bound is invalid or the collection is empty.
    pub fn new<I>(bounds: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = (T, T)>,
    {
        let bounds = bounds
            .into_iter()
            .map(|(lower, upper)| ScalarBound::new(lower, upper))
            .collect::<GaneshResult<Vec<_>>>()?;
        if bounds.is_empty() {
            return Err(GaneshError::ConfigError(
                "bounds must contain at least one parameter".to_string(),
            ));
        }
        Ok(Self {
            bounds,
            _provider: PhantomData,
        })
    }

    /// Build an optimizer transform, allowing a closed singleton to fix a coordinate.
    ///
    /// # Errors
    /// Returns a configuration error for invalid bounds or an empty box.
    pub fn for_minimization<I>(bounds: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = (T, T)>,
    {
        let bounds = bounds
            .into_iter()
            .map(|(lo, hi)| ScalarBound::for_minimization(lo, hi))
            .collect::<GaneshResult<Vec<_>>>()?;
        if bounds.is_empty() {
            return Err(GaneshError::ConfigError(
                "bounds must contain at least one parameter".into(),
            ));
        }
        Ok(Self {
            bounds,
            _provider: PhantomData,
        })
    }

    /// Return the parameter bounds.
    pub fn bounds(&self) -> &[ScalarBound<T>] {
        &self.bounds
    }

    fn scaled_root(internal: T) -> (T, T) {
        let magnitude = internal.abs();
        let scale = if magnitude > T::one() {
            magnitude
        } else {
            T::one()
        };
        let unit = internal / scale;
        let reciprocal = T::one() / scale;
        (scale, unit.mul_add(unit, reciprocal * reciprocal).sqrt())
    }

    fn half_width(lower: T, upper: T) -> T {
        let width = upper - lower;
        let two = T::literal(2.0);
        if width.is_finite() {
            width / two
        } else {
            upper / two - lower / two
        }
    }

    fn center(lower: T, upper: T) -> T {
        let sum = lower + upper;
        let two = T::literal(2.0);
        if sum.is_finite() {
            sum / two
        } else {
            lower / two + upper / two
        }
    }

    fn lower_bounded_component(lower: T, internal: T) -> T {
        let one = T::one();
        if internal.abs() <= one {
            // Keep z separate from the constant so it survives when lower is near -1.
            let square = internal * internal;
            let root = (one + square).sqrt();
            return (lower + one) + internal + square / (root + one);
        }
        let (scale, root) = Self::scaled_root(internal);
        // The scale is |z| here. Rationalize sqrt(1 + z²) - |z|.
        let correction = (one / scale) / (root + one);
        if internal < T::zero() {
            lower + correction
        } else {
            internal.mul_add(T::literal(2.0), lower) + correction
        }
    }

    fn external_component(bound: ScalarBound<T>, internal: T) -> T {
        match bound {
            ScalarBound::Unbounded => internal,
            ScalarBound::Lower(lower) => Self::lower_bounded_component(lower, internal),
            ScalarBound::Upper(upper) => -Self::lower_bounded_component(-upper, -internal),
            ScalarBound::Both(lower, upper) => {
                let (scale, root) = Self::scaled_root(internal);
                if lower == upper {
                    return lower;
                }
                let value = Self::center(lower, upper)
                    + Self::half_width(lower, upper) * ((internal / scale) / root);
                if value < lower {
                    lower
                } else if value > upper {
                    upper
                } else {
                    value
                }
            }
        }
    }

    fn internal_component(bound: ScalarBound<T>, external: T) -> T {
        let two = T::literal(2.0);
        match bound {
            ScalarBound::Unbounded => external,
            ScalarBound::Lower(lower) => {
                let distance = external - lower;
                (distance - T::one() / distance) / two
            }
            ScalarBound::Upper(upper) => {
                let distance = upper - external;
                (T::one() / distance - distance) / two
            }
            ScalarBound::Both(lower, upper) if lower == upper => T::zero(),
            ScalarBound::Both(lower, upper) => {
                let center = Self::center(lower, upper);
                let width = Self::half_width(lower, upper);
                let mut unit = (external - center) / width;
                let margin = T::epsilon().sqrt();
                let limit = T::one() - margin;
                if unit > limit {
                    unit = limit;
                } else if unit < -limit {
                    unit = -limit;
                }
                unit / (T::one() - unit * unit).sqrt()
            }
        }
    }

    fn log_first_derivative(bound: ScalarBound<T>, internal: T) -> T {
        if matches!(bound, ScalarBound::Unbounded) {
            return T::zero();
        }
        let (scale, root) = Self::scaled_root(internal);
        let log_root = scale.ln() + root.ln();
        let ratio = (internal / scale) / root;
        let one_sided = |ratio: T| {
            if ratio < T::zero() {
                // 1 + ratio = 1 / ((1 + z²) * (1 - ratio)).
                -T::literal(2.0) * log_root - (T::one() - ratio).ln()
            } else {
                (T::one() + ratio).ln()
            }
        };
        match bound {
            ScalarBound::Unbounded => T::zero(),
            ScalarBound::Lower(_) => one_sided(ratio),
            ScalarBound::Upper(_) => one_sided(-ratio),
            ScalarBound::Both(lower, upper) => {
                let width = upper - lower;
                let log_half_width = if width.is_finite() {
                    width.ln() - T::literal(2.0_f64.ln())
                } else {
                    Self::half_width(lower, upper).ln()
                };
                log_half_width - T::literal(3.0) * log_root
            }
        }
    }

    fn first_derivative(bound: ScalarBound<T>, internal: T) -> T {
        let base = internal * internal + T::one();
        let root = base.sqrt();
        match bound {
            ScalarBound::Unbounded => T::one(),
            ScalarBound::Lower(_) => T::one() + internal / root,
            ScalarBound::Upper(_) => T::one() - internal / root,
            ScalarBound::Both(lower, upper) if lower == upper => T::zero(),
            ScalarBound::Both(lower, upper) => {
                let width = Self::half_width(lower, upper);
                width / (base * root)
            }
        }
    }

    fn second_derivative(bound: ScalarBound<T>, internal: T) -> T {
        let base = internal * internal + T::one();
        let denominator = base * base.sqrt();
        match bound {
            ScalarBound::Unbounded => T::zero(),
            ScalarBound::Lower(_) => T::one() / denominator,
            ScalarBound::Upper(_) => -T::one() / denominator,
            ScalarBound::Both(lower, upper) if lower == upper => T::zero(),
            ScalarBound::Both(lower, upper) => {
                let width = Self::half_width(lower, upper);
                -T::literal(3.0) * width * internal / (denominator * base)
            }
        }
    }
}

impl<T, B> Transform<T, B> for Bounds<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn parameter_bounds(&self) -> Option<&[ScalarBound<T>]> {
        Some(&self.bounds)
    }

    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        assert_eq!(
            internal.len(),
            self.bounds.len(),
            "bounds dimension mismatch"
        );
        Vector::from_vec(
            self.bounds
                .iter()
                .copied()
                .enumerate()
                .map(|(index, bound)| Self::external_component(bound, internal.get(index)))
                .collect(),
        )
    }

    fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension("bounds transform", external.len(), self.bounds.len())?;
        Ok(Vector::from_vec(
            self.bounds
                .iter()
                .copied()
                .enumerate()
                .map(|(index, bound)| Self::internal_component(bound, external.get(index)))
                .collect(),
        ))
    }

    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension("bounds transform", internal.len(), self.bounds.len())?;
        Ok(self.to_external(internal))
    }

    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B> {
        let mut jacobian = Matrix::zeros(internal.len(), internal.len());
        for (index, bound) in self.bounds.iter().copied().enumerate() {
            jacobian.set(
                index,
                index,
                Self::first_derivative(bound, internal.get(index)),
            );
        }
        jacobian
    }

    fn coordinate_derivatives(&self, internal: &Vector<T, B>) -> Option<Vec<(T, T)>> {
        (internal.len() == self.bounds.len()).then(|| {
            self.bounds
                .iter()
                .copied()
                .enumerate()
                .map(|(index, bound)| {
                    let coordinate = internal.get(index);
                    (
                        Self::first_derivative(bound, coordinate),
                        Self::second_derivative(bound, coordinate),
                    )
                })
                .collect()
        })
    }

    fn log_abs_det_jacobian(&self, internal: &Vector<T, B>) -> Option<T> {
        if internal.len() != self.bounds.len() {
            return None;
        }
        Some(
            self.bounds
                .iter()
                .copied()
                .enumerate()
                .fold(T::zero(), |sum, (index, bound)| {
                    sum + Self::log_first_derivative(bound, internal.get(index))
                }),
        )
    }

    fn to_external_component_hessian(
        &self,
        component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        let mut hessian = Matrix::zeros(internal.len(), internal.len());
        hessian.set(
            component,
            component,
            Self::second_derivative(self.bounds[component], internal.get(component)),
        );
        hessian
    }
}

impl<T, B> ScaleTransform<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Construct from external-to-internal multipliers.
    ///
    /// # Errors
    /// Returns a configuration error for empty, zero, or non-finite multipliers.
    pub fn from_multipliers<I>(multipliers: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = T>,
    {
        let multipliers = multipliers.into_iter().collect::<Vec<_>>();
        if multipliers.is_empty()
            || multipliers
                .iter()
                .any(|value| !value.is_finite() || *value == T::zero())
        {
            return Err(GaneshError::ConfigError(
                "scale multipliers must be nonempty, finite, and nonzero".to_string(),
            ));
        }
        Ok(Self {
            multipliers: Vector::from_vec(multipliers),
            bounds: None,
            _provider: PhantomData,
        })
    }

    /// Construct from characteristic external parameter scales.
    ///
    /// # Errors
    /// Returns a configuration error for invalid scales.
    pub fn from_parameter_scales<I>(scales: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = T>,
    {
        Self::from_multipliers(scales.into_iter().map(|scale| T::one() / scale))
    }

    /// Preserve closed external endpoints during conversion from scaled coordinates.
    ///
    /// Supply one pair per coordinate, with infinite endpoints for absent bounds.
    /// Use [`Self::internal_bounds`] when configuring an algorithm with native
    /// bounds. This conversion preserves feasibility of internally feasible
    /// points. The algorithm is responsible for keeping its steps in bounds.
    ///
    /// # Errors
    /// Returns a configuration error for a dimension mismatch, unordered
    /// bounds, or finite endpoints that overflow or collapse after scaling.
    pub fn with_external_bounds<I>(mut self, bounds: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = (T, T)>,
    {
        let external: Vec<_> = bounds.into_iter().collect();
        if external.len() != self.multipliers.len() {
            return Err(GaneshError::ConfigError(
                "scale bounds must match the number of multipliers".into(),
            ));
        }
        let mut internal = Vec::with_capacity(external.len());
        for (index, &(lower, upper)) in external.iter().enumerate() {
            ScalarBound::new(lower, upper)?;
            let multiplier = self.multipliers.get(index);
            let scaled_lower = lower * multiplier;
            let scaled_upper = upper * multiplier;
            if (lower.is_finite() && !scaled_lower.is_finite())
                || (upper.is_finite() && !scaled_upper.is_finite())
            {
                return Err(GaneshError::ConfigError(
                    "finite scale bounds must remain finite after scaling".into(),
                ));
            }
            let scaled = if multiplier > T::zero() {
                (scaled_lower, scaled_upper)
            } else {
                (scaled_upper, scaled_lower)
            };
            ScalarBound::new(scaled.0, scaled.1)?;
            internal.push(scaled);
        }
        self.bounds = Some(ScaledBounds { external, internal });
        Ok(self)
    }

    /// Return the ordered bounds in optimizer coordinates, when configured.
    pub fn internal_bounds(&self) -> Option<&[(T, T)]> {
        self.bounds
            .as_ref()
            .map(|bounds| bounds.internal.as_slice())
    }

    /// Return external-to-internal multipliers.
    pub const fn multipliers(&self) -> &Vector<T, B> {
        &self.multipliers
    }

    fn external_component(&self, index: usize, internal: T) -> T {
        let multiplier = self.multipliers.get(index);
        let external = internal / multiplier;
        let Some(bounds) = &self.bounds else {
            return external;
        };
        let (first, last) = bounds.internal[index];
        if !internal.is_finite() || internal < first || internal > last {
            return external;
        }
        let (lower, upper) = bounds.external[index];
        let (scaled_lower, scaled_upper) = if multiplier > T::zero() {
            (first, last)
        } else {
            (last, first)
        };
        if internal == scaled_lower {
            return lower;
        }
        if internal == scaled_upper {
            return upper;
        }
        if external < lower {
            lower
        } else if external > upper {
            upper
        } else {
            external
        }
    }
}

impl<T, B> Transform<T, B> for ScaleTransform<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        Vector::from_vec(
            (0..internal.len())
                .map(|index| self.external_component(index, internal.get(index)))
                .collect(),
        )
    }

    fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension("scale transform", external.len(), self.multipliers.len())?;
        Ok(Vector::from_vec(
            (0..external.len())
                .map(|index| external.get(index) * self.multipliers.get(index))
                .collect(),
        ))
    }

    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension("scale transform", internal.len(), self.multipliers.len())?;
        Ok(self.to_external(internal))
    }

    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B> {
        let mut jacobian = Matrix::zeros(internal.len(), internal.len());
        for index in 0..internal.len() {
            jacobian.set(index, index, T::one() / self.multipliers.get(index));
        }
        jacobian
    }

    fn coordinate_derivatives(&self, internal: &Vector<T, B>) -> Option<Vec<(T, T)>> {
        (internal.len() == self.multipliers.len()).then(|| {
            (0..internal.len())
                .map(|index| (T::one() / self.multipliers.get(index), T::zero()))
                .collect()
        })
    }

    fn log_abs_det_jacobian(&self, internal: &Vector<T, B>) -> Option<T> {
        if internal.len() != self.multipliers.len() {
            return None;
        }
        Some((0..internal.len()).fold(T::zero(), |sum, index| {
            sum - self.multipliers.get(index).abs().ln()
        }))
    }

    fn to_external_component_hessian(
        &self,
        _component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        Matrix::zeros(internal.len(), internal.len())
    }

    fn add_weighted_component_hessians(
        &self,
        internal: &Vector<T, B>,
        weights: &Vector<T, B>,
        hessian: &mut Matrix<T, B>,
    ) {
        // Linear scaling has no curvature. Keep the component calculation for
        // nonfinite weights so invalid derivatives retain their usual propagation.
        if !weights.all_finite() {
            add_component_hessians(weights, hessian, |component| {
                self.to_external_component_hessian(component, internal)
            });
        }
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> TransformEvaluation<'_, T, B> {
    /// External coordinates at this evaluation point.
    pub fn external(&self) -> &Vector<T, B> {
        match self {
            Self::Mapped(external) => external,
            Self::Prepared(point) => point.external(),
        }
    }

    fn pullback_gradient(
        &self,
        transform: &dyn Transform<T, B>,
        internal: &Vector<T, B>,
        gradient: &Vector<T, B>,
    ) -> Vector<T, B> {
        match self {
            Self::Mapped(_) => transform.pullback_gradient(internal, gradient),
            Self::Prepared(point) => point.pullback_gradient(gradient),
        }
    }

    fn pullback_hessian(
        &self,
        transform: &dyn Transform<T, B>,
        internal: &Vector<T, B>,
        gradient: &Vector<T, B>,
        hessian: &Matrix<T, B>,
    ) -> Matrix<T, B> {
        match self {
            Self::Mapped(_) => transform.pullback_hessian(internal, gradient, hessian),
            Self::Prepared(point) => {
                let mut pulled_back = pullback_hessian_with_jacobian(point.jacobian(), hessian);
                point.add_weighted_component_hessians(gradient, &mut pulled_back);
                pulled_back
            }
        }
    }

    fn pullback_derivatives(
        &self,
        transform: &dyn Transform<T, B>,
        internal: &Vector<T, B>,
        gradient: &Vector<T, B>,
        hessian: &Matrix<T, B>,
    ) -> GradientHessian<T, B> {
        let Self::Prepared(point) = self else {
            let hessian = transform.pullback_hessian(internal, gradient, hessian);
            return (transform.pullback_gradient(internal, gradient), hessian);
        };
        let jacobian = point.jacobian();
        let mut pulled_back = pullback_hessian_with_jacobian(jacobian, hessian);
        point.add_weighted_component_hessians(gradient, &mut pulled_back);
        (jacobian.transpose_mul_vec(gradient), pulled_back)
    }
}

/// Objective adapter that presents external-space functions in internal coordinates.
///
/// Density callbacks supply densities with respect to external coordinates.
/// The [`LogDensity`] implementation returns NaN for an unsupported transform.
/// Use [`Self::try_log_density`] to handle that case explicitly.
pub struct TransformedProblem<'a, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    problem: &'a P,
    transform: Option<&'a dyn Transform<T, B>>,
}

impl<'a, P, T, B> TransformedProblem<'a, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Construct an adapter around a problem and optional transform.
    pub const fn new(problem: &'a P, transform: Option<&'a dyn Transform<T, B>>) -> Self {
        Self { problem, transform }
    }

    /// Convert external coordinates to internal coordinates with the transform's geometry checks.
    ///
    /// # Errors
    /// Propagates any error from the transform's inverse.
    pub fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        self.transform.map_or_else(
            || Ok(external.clone()),
            |transform| transform.to_internal(external),
        )
    }

    pub(crate) fn initial_position(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        if external.is_empty() {
            return Err(GaneshError::ConfigError(
                "the initial point must have at least one coordinate".into(),
            ));
        }
        let internal = self.to_internal(external)?;
        if internal.is_empty() {
            return Err(GaneshError::ConfigError(
                "the transformed initial point must have at least one coordinate".into(),
            ));
        }
        Ok(internal)
    }

    /// Convert internal coordinates to external coordinates.
    pub fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        self.transform.map_or_else(
            || internal.clone(),
            |transform| transform.to_external(internal),
        )
    }

    /// Evaluate the density in internal coordinates when the transform supports it.
    ///
    /// The problem supplies a density with respect to external coordinates. This
    /// method adds the log absolute Jacobian determinant and returns `Ok(None)`
    /// if the transform cannot define a sampling density.
    ///
    /// # Errors
    /// Returns the error from the problem's density callback.
    pub fn try_log_density<U, E>(&self, internal: &Vector<T, B>, args: &U) -> Result<Option<T>, E>
    where
        P: LogDensity<T, B, U, E>,
    {
        let Some(transform) = self.transform else {
            return self.problem.log_density(internal, args).map(Some);
        };
        let Some(log_jacobian) = transform.log_abs_det_jacobian(internal) else {
            return Ok(None);
        };
        if log_jacobian == -T::infinity() {
            return Ok(Some(log_jacobian));
        }
        let external = transform.to_external(internal);
        Ok(Some(
            self.problem.log_density(&external, args)? + log_jacobian,
        ))
    }
}

impl<P, T, B, U, E> CostFunction<T, B, U, E> for TransformedProblem<'_, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E>,
{
    fn evaluate(&self, internal: &Vector<T, B>, args: &U) -> Result<T, E> {
        self.transform.map_or_else(
            || self.problem.evaluate(internal, args),
            |transform| {
                self.problem
                    .evaluate(&transform.to_external(internal), args)
            },
        )
    }

    fn is_recoverable_trial_error(&self, error: &E) -> bool {
        self.problem.is_recoverable_trial_error(error)
    }

    fn exhausted_evaluation_limit(&self, error: &E) -> Option<usize> {
        self.problem.exhausted_evaluation_limit(error)
    }
}

impl<P, T, B, U, E> Gradient<T, B, U, E> for TransformedProblem<'_, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: Gradient<T, B, U, E>,
{
    fn evaluate_with_gradient(
        &self,
        internal: &Vector<T, B>,
        args: &U,
    ) -> Result<(T, Vector<T, B>), E> {
        if let Some(transform) = self.transform {
            let point = transform.prepare(internal);
            let (fx, gradient) = self
                .problem
                .evaluate_with_gradient(point.external(), args)?;
            Ok((fx, point.pullback_gradient(transform, internal, &gradient)))
        } else {
            self.problem.evaluate_with_gradient(internal, args)
        }
    }

    fn gradient(&self, internal: &Vector<T, B>, args: &U) -> Result<Vector<T, B>, E> {
        let Some(transform) = self.transform else {
            return self.problem.gradient(internal, args);
        };
        let point = transform.prepare(internal);
        let gradient = self.problem.gradient(point.external(), args)?;
        Ok(point.pullback_gradient(transform, internal, &gradient))
    }

    fn hessian(&self, internal: &Vector<T, B>, args: &U) -> Result<Matrix<T, B>, E> {
        let Some(transform) = self.transform else {
            return self
                .problem
                .gradient_with_hessian(internal, args)
                .map(|(_, hessian)| hessian);
        };
        let point = transform.prepare(internal);
        let (gradient, hessian) = self.problem.gradient_with_hessian(point.external(), args)?;
        Ok(point.pullback_hessian(transform, internal, &gradient, &hessian))
    }

    fn gradient_with_hessian(
        &self,
        internal: &Vector<T, B>,
        args: &U,
    ) -> Result<GradientHessian<T, B>, E> {
        let Some(transform) = self.transform else {
            return self.problem.gradient_with_hessian(internal, args);
        };
        let point = transform.prepare(internal);
        let (gradient, hessian) = self.problem.gradient_with_hessian(point.external(), args)?;
        Ok(point.pullback_derivatives(transform, internal, &gradient, &hessian))
    }

    fn evaluate_with_gradient_and_hessian(
        &self,
        internal: &Vector<T, B>,
        args: &U,
    ) -> Result<ValueGradientHessian<T, B>, E> {
        let Some(transform) = self.transform else {
            return self
                .problem
                .evaluate_with_gradient_and_hessian(internal, args);
        };
        let point = transform.prepare(internal);
        let (value, gradient, hessian) = self
            .problem
            .evaluate_with_gradient_and_hessian(point.external(), args)?;
        let (gradient, hessian) =
            point.pullback_derivatives(transform, internal, &gradient, &hessian);
        Ok((value, gradient, hessian))
    }
}

impl<P, T, B, U, E> LogDensity<T, B, U, E> for TransformedProblem<'_, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: LogDensity<T, B, U, E>,
{
    fn log_density(&self, internal: &Vector<T, B>, args: &U) -> Result<T, E> {
        Ok(self
            .try_log_density(internal, args)?
            .unwrap_or_else(|| T::literal(f64::NAN)))
    }

    fn exhausted_log_density_limit(&self, error: &E) -> Option<usize> {
        self.problem.exhausted_log_density_limit(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::NalgebraProvider;
    use std::cell::{Cell, OnceCell};
    use std::convert::Infallible;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    struct FlatLogDensity;

    impl<T: RealScalar, B: LinearAlgebra<T>> LogDensity<T, B> for FlatLogDensity {
        fn log_density(&self, _: &Vector<T, B>, _: &()) -> Result<T, Infallible> {
            Ok(T::zero())
        }
    }

    #[test]
    fn bounded_density_includes_the_change_of_variables() {
        let bounds = Bounds::<f64>::new([(-1.0, 1.0)]).unwrap();
        let problem = TransformedProblem::new(&FlatLogDensity, Some(&bounds));
        let internal = [2.0].into();
        let actual = problem.log_density(&internal, &()).unwrap();
        let expected = -1.5 * 5.0_f64.ln();
        assert!((actual - expected).abs() < 1e-14, "{actual} != {expected}");
    }

    #[test]
    fn one_sided_bounds_preserve_small_coordinates_near_zero() {
        let bounds = Bounds::<f64>::new([(-1.0, f64::INFINITY), (f64::NEG_INFINITY, 1.0)]).unwrap();
        for offset in [-1e-17, 1e-17] {
            let internal = [offset, -offset].into();
            assert_eq!(bounds.to_external(&internal), internal);
        }
        let bounds = Bounds::<f32>::new([(-1.0, f32::INFINITY), (f32::NEG_INFINITY, 1.0)]).unwrap();
        let internal = [1e-9, -1e-9].into();
        assert_eq!(bounds.to_external(&internal), internal);
    }

    #[test]
    fn one_sided_bounds_keep_the_correction_when_larger_terms_cancel() {
        let offset = f64::EPSILON / 2.0;
        let bounds = Bounds::<f64>::new([(-1.0 + offset, f64::INFINITY)]).unwrap();
        let internal = [-offset].into();
        assert_eq!(bounds.to_external(&internal).get(0), offset * offset / 2.0);

        let bounds =
            Bounds::<f64>::new([(-1e308, f64::INFINITY), (f64::NEG_INFINITY, 1e308)]).unwrap();
        let internal = [1e308, -1e308].into();
        assert_eq!(bounds.to_external(&internal), internal);
    }

    #[test]
    fn bounded_log_jacobian_and_mapping_stay_finite_in_the_tails() {
        let bounds =
            Bounds::<f64>::new([(0.0, f64::INFINITY), (f64::NEG_INFINITY, 0.0), (-1.0, 1.0)])
                .unwrap();
        let magnitude = 1e200;
        let internal = [-magnitude, magnitude, magnitude].into();
        let external = bounds.to_external(&internal);
        assert_eq!(external, [5e-201, -5e-201, 1.0].into());
        let expected = (-7.0_f64).mul_add(magnitude.ln(), -2.0 * 2.0_f64.ln());
        assert!((bounds.log_abs_det_jacobian(&internal).unwrap() - expected).abs() < 1e-12);

        let bounds = Bounds::<f32>::new([(0.0, f32::INFINITY), (-1.0, 1.0)]).unwrap();
        let magnitude = 1e20_f32;
        let internal = [-magnitude, magnitude].into();
        assert_eq!(bounds.to_external(&internal), [5e-21, 1.0].into());
        let expected = (-5.0_f32).mul_add(magnitude.ln(), -2.0_f32.ln());
        assert!((bounds.log_abs_det_jacobian(&internal).unwrap() - expected).abs() < 1e-4);
    }

    #[test]
    fn boxed_transform_chain_adds_log_jacobians_at_each_stage() {
        let inner: Box<dyn Transform<f64, NalgebraProvider>> =
            Box::new(ScaleTransform::from_multipliers([-2.0]).unwrap());
        let outer: Box<dyn Transform<f64, NalgebraProvider>> =
            Box::new(Bounds::new([(-1.0, 1.0)]).unwrap());
        let chain = inner.then(outer);
        let internal = [4.0].into();
        let problem = TransformedProblem::new(&FlatLogDensity, Some(&chain));
        let expected = (-1.5_f64).mul_add(5.0_f64.ln(), -2.0_f64.ln());
        assert!((problem.log_density(&internal, &()).unwrap() - expected).abs() < 1e-14);
    }

    #[test]
    fn periodic_and_dimension_changing_transforms_have_no_sampling_density() {
        let periodic = PeriodicTransform::<f64>::new([Some((-1.0, 1.0))]).unwrap();
        let chain = IdentityTransform.then(periodic);
        let internal = [0.25].into();
        for transform in [
            &chain as &dyn Transform<f64, NalgebraProvider>,
            &ParabolicEmbedding,
        ] {
            let problem = TransformedProblem::new(&FlatLogDensity, Some(transform));
            assert_eq!(problem.try_log_density(&internal, &()).unwrap(), None);
            assert!(problem.log_density(&internal, &()).unwrap().is_nan());
        }
    }

    struct Quadratic;

    impl CostFunction for Quadratic {
        fn evaluate(&self, x: &Vector<f64>, _: &()) -> Result<f64, Infallible> {
            Ok(x.dot(x))
        }
    }

    impl Gradient for Quadratic {
        fn gradient(&self, x: &Vector<f64>, _: &()) -> Result<Vector<f64>, Infallible> {
            Ok(x.scale(2.0))
        }

        fn hessian(&self, x: &Vector<f64>, _: &()) -> Result<Matrix<f64>, Infallible> {
            Ok(Matrix::identity(x.len()).scale(2.0))
        }
    }

    #[derive(Default)]
    struct FusedQuadratic {
        gradient_hessian_calls: Cell<usize>,
        value_gradient_hessian_calls: Cell<usize>,
    }

    impl CostFunction for FusedQuadratic {
        fn evaluate(&self, x: &Vector<f64>, args: &()) -> Result<f64, Infallible> {
            Quadratic.evaluate(x, args)
        }
    }

    impl Gradient for FusedQuadratic {
        fn gradient(&self, x: &Vector<f64>, args: &()) -> Result<Vector<f64>, Infallible> {
            Quadratic.gradient(x, args)
        }

        fn hessian(&self, x: &Vector<f64>, args: &()) -> Result<Matrix<f64>, Infallible> {
            Quadratic.hessian(x, args)
        }

        fn gradient_with_hessian(
            &self,
            x: &Vector<f64>,
            args: &(),
        ) -> Result<crate::traits::GradientHessian<f64, NalgebraProvider>, Infallible> {
            self.gradient_hessian_calls
                .set(self.gradient_hessian_calls.get() + 1);
            Quadratic.gradient_with_hessian(x, args)
        }

        fn evaluate_with_gradient_and_hessian(
            &self,
            x: &Vector<f64>,
            args: &(),
        ) -> Result<crate::traits::ValueGradientHessian<f64, NalgebraProvider>, Infallible>
        {
            self.value_gradient_hessian_calls
                .set(self.value_gradient_hessian_calls.get() + 1);
            Quadratic.evaluate_with_gradient_and_hessian(x, args)
        }
    }

    struct ParabolicEmbedding;

    impl Transform<f64, NalgebraProvider> for ParabolicEmbedding {
        fn to_external(&self, internal: &Vector<f64>) -> Vector<f64> {
            let x = internal.get(0);
            [x, x * x].into()
        }

        fn to_internal(&self, external: &Vector<f64>) -> GaneshResult<Vector<f64>> {
            Ok([external.get(0)].into())
        }

        fn to_external_jacobian(&self, internal: &Vector<f64>) -> Matrix<f64> {
            Matrix::from_vec(2, 1, vec![1.0, 2.0 * internal.get(0)])
        }

        fn to_external_component_hessian(&self, component: usize, _: &Vector<f64>) -> Matrix<f64> {
            Matrix::from_vec(1, 1, vec![if component == 1 { 2.0 } else { 0.0 }])
        }
    }

    #[test]
    fn chained_hessian_includes_each_intermediate_coordinate() {
        let scale = ScaleTransform::from_parameter_scales([1.0, 3.0]).unwrap();
        let chain = ParabolicEmbedding.then(scale);
        let hessian = chain.to_external_component_hessian(1, &[1.0].into());
        assert_eq!(hessian.get(0, 0), 6.0);
    }

    fn check_coordinate_pullbacks<T: RealScalar, B: LinearAlgebra<T>>() {
        let t = T::literal;
        let bounds = Bounds::<T, B>::new([
            (t(-3.0), t(4.0)),
            (t(-2.0), T::infinity()),
            (-T::infinity(), t(5.0)),
            (-T::infinity(), T::infinity()),
        ])
        .unwrap();
        let scale =
            ScaleTransform::<T, B>::from_multipliers([t(-0.5), t(3.0), t(1.0), t(0.25)]).unwrap();
        let chain = scale.clone().then(bounds.clone()).then(scale.clone());
        let boxed: Box<dyn Transform<T, B>> = Box::new(chain);
        let internal = [t(0.4), t(-0.7), t(1.2), t(0.2)].into();
        let external_gradient = [t(-1.0), t(2.0), t(0.1), t(4.0)].into();
        let external_hessian = Matrix::from_vec(
            4,
            4,
            (1..=16).map(|value| t(f64::from(value) / 10.0)).collect(),
        );
        let close = |actual: T, expected: T| {
            let tolerance = t(32.0) * T::epsilon() * (T::one() + expected.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "{actual} != {expected}"
            );
        };

        for transform in [&bounds as &dyn Transform<T, B>, &scale, &boxed] {
            assert!(transform.coordinate_derivatives(&internal).is_some());
            let jacobian = transform.to_external_jacobian(&internal);
            let expected_gradient = jacobian.transpose().mul_vec(&external_gradient);
            let mut expected_hessian = pullback_hessian_with_jacobian(&jacobian, &external_hessian);
            add_component_hessians(&external_gradient, &mut expected_hessian, |index| {
                transform.to_external_component_hessian(index, &internal)
            });
            let gradient = transform.pullback_gradient(&internal, &external_gradient);
            let hessian =
                transform.pullback_hessian(&internal, &external_gradient, &external_hessian);
            for row in 0..internal.len() {
                close(gradient.get(row), expected_gradient.get(row));
                for column in 0..internal.len() {
                    close(hessian.get(row, column), expected_hessian.get(row, column));
                }
            }
        }
    }

    #[test]
    fn coordinate_pullbacks_agree_with_dense_derivatives() {
        check_coordinate_pullbacks::<f32, NalgebraProvider>();
        check_coordinate_pullbacks::<f64, NalgebraProvider>();
        #[cfg(feature = "backend-ndarray")]
        {
            check_coordinate_pullbacks::<f32, crate::NdArrayProvider>();
            check_coordinate_pullbacks::<f64, crate::NdArrayProvider>();
        }
    }

    #[test]
    fn coordinate_pullback_preserves_dense_nonfinite_propagation() {
        let transform = ScaleTransform::<f64>::from_parameter_scales([2.0, 3.0]).unwrap();
        let internal = [0.0, 0.0].into();
        let gradient = [f64::NAN, 1.0].into();
        let result = transform.pullback_gradient(&internal, &gradient);
        assert!(result.get(0).is_nan() && result.get(1).is_nan());
        let result = transform.pullback_hessian(&internal, &gradient, &Matrix::identity(2));
        assert!(result.get(0, 0).is_nan() && result.get(1, 1).is_nan());

        let external_hessian = Matrix::from_vec(2, 2, vec![f64::NAN, 0.0, 0.0, 1.0]);
        let result = transform.pullback_hessian(&internal, &Vector::zeros(2), &external_hessian);
        assert!(result.get(0, 0).is_nan() && result.get(1, 1).is_nan());
    }

    #[test]
    fn transformed_problem_forwards_fused_second_order_evaluations() {
        let embedding = ParabolicEmbedding;
        let input = [2.0].into();
        for (transform, expected) in [
            (None, (4.0, 4.0, 2.0)),
            (
                Some(&embedding as &dyn Transform<f64, NalgebraProvider>),
                (20.0, 36.0, 50.0),
            ),
        ] {
            let problem = FusedQuadratic::default();
            let wrapped = TransformedProblem::new(&problem, transform);
            let (value, gradient, hessian) = wrapped
                .evaluate_with_gradient_and_hessian(&input, &())
                .unwrap();
            assert_eq!((value, gradient.get(0), hessian.get(0, 0)), expected);
            assert_eq!(problem.value_gradient_hessian_calls.get(), 1);
            assert_eq!(problem.gradient_hessian_calls.get(), 0);

            let (gradient, hessian) = wrapped.gradient_with_hessian(&input, &()).unwrap();
            assert_eq!(
                (gradient.get(0), hessian.get(0, 0)),
                (expected.1, expected.2)
            );
            assert_eq!(problem.gradient_hessian_calls.get(), 1);
            assert_eq!(problem.value_gradient_hessian_calls.get(), 1);
        }
    }

    #[derive(Default)]
    struct CountedEmbedding {
        preparations: AtomicUsize,
        jacobians: AtomicUsize,
        weighted_curvatures: AtomicUsize,
    }

    impl Transform<f64, NalgebraProvider> for CountedEmbedding {
        fn to_external(&self, internal: &Vector) -> Vector {
            ParabolicEmbedding.to_external(internal)
        }

        fn to_internal(&self, external: &Vector) -> GaneshResult<Vector> {
            ParabolicEmbedding.to_internal(external)
        }

        fn to_external_jacobian(&self, internal: &Vector) -> Matrix {
            ParabolicEmbedding.to_external_jacobian(internal)
        }

        fn to_external_component_hessian(&self, component: usize, internal: &Vector) -> Matrix {
            ParabolicEmbedding.to_external_component_hessian(component, internal)
        }

        fn prepare<'a>(
            &'a self,
            internal: &'a Vector,
        ) -> TransformEvaluation<'a, f64, NalgebraProvider> {
            self.preparations.fetch_add(1, Relaxed);
            TransformEvaluation::Prepared(Box::new(PreparedEmbedding {
                external: self.to_external(internal),
                jacobian: OnceCell::new(),
                transform: self,
            }))
        }
    }

    struct PreparedEmbedding<'a> {
        external: Vector,
        jacobian: OnceCell<Matrix>,
        transform: &'a CountedEmbedding,
    }

    impl PreparedTransform<f64, NalgebraProvider> for PreparedEmbedding<'_> {
        fn external(&self) -> &Vector {
            &self.external
        }

        fn jacobian(&self) -> &Matrix {
            self.jacobian.get_or_init(|| {
                self.transform.jacobians.fetch_add(1, Relaxed);
                ParabolicEmbedding.to_external_jacobian(&self.external)
            })
        }

        fn add_weighted_component_hessians(&self, weights: &Vector, hessian: &mut Matrix) {
            self.transform.weighted_curvatures.fetch_add(1, Relaxed);
            hessian.set(0, 0, 2.0_f64.mul_add(weights.get(1), hessian.get(0, 0)));
        }
    }

    #[test]
    fn prepared_transforms_share_derivatives_within_each_fused_call() {
        let transform = CountedEmbedding::default();
        let objective = FusedQuadratic::default();
        let wrapped = TransformedProblem::new(&objective, Some(&transform));
        let input = [2.0].into();
        assert_eq!(wrapped.evaluate(&input, &()).unwrap(), 20.0);
        assert_eq!(transform.preparations.load(Relaxed), 0);

        let (value, gradient, hessian) = wrapped
            .evaluate_with_gradient_and_hessian(&input, &())
            .unwrap();
        assert_eq!(
            (value, gradient.get(0), hessian.get(0, 0)),
            (20.0, 36.0, 50.0)
        );
        let (gradient, hessian) = wrapped.gradient_with_hessian(&[3.0].into(), &()).unwrap();
        assert_eq!((gradient.get(0), hessian.get(0, 0)), (114.0, 110.0));

        assert_eq!(objective.value_gradient_hessian_calls.get(), 1);
        assert_eq!(objective.gradient_hessian_calls.get(), 1);
        assert_eq!(transform.preparations.load(Relaxed), 2);
        assert_eq!(transform.jacobians.load(Relaxed), 2);
        assert_eq!(transform.weighted_curvatures.load(Relaxed), 2);
    }

    struct CircularObjective {
        target: f64,
    }

    impl CostFunction for CircularObjective {
        fn evaluate(&self, x: &Vector<f64>, _: &()) -> Result<f64, Infallible> {
            Ok(1.0 - (x.get(0) - self.target).cos())
        }
    }

    impl Gradient for CircularObjective {
        fn gradient(&self, x: &Vector<f64>, _: &()) -> Result<Vector<f64>, Infallible> {
            Ok(Vector::from_vec(vec![(x.get(0) - self.target).sin()]))
        }

        fn hessian(&self, x: &Vector<f64>, _: &()) -> Result<Matrix<f64>, Infallible> {
            Ok(Matrix::from_vec(1, 1, vec![(x.get(0) - self.target).cos()]))
        }
    }

    #[test]
    fn identity_transform_preserves_derivatives() {
        let transform = IdentityTransform;
        let problem =
            TransformedProblem::<_, f64, NalgebraProvider>::new(&Quadratic, Some(&transform));
        let x = Vector::from_vec(vec![1.0, 2.0]);
        assert_eq!(problem.evaluate(&x, &()).unwrap(), 5.0);
        assert_eq!(problem.gradient(&x, &()).unwrap().to_vec(), vec![2.0, 4.0]);
        assert_eq!(problem.hessian(&x, &()).unwrap().get(0, 0), 2.0);
    }

    #[test]
    fn value_evaluation_without_a_transform_borrows_the_input() {
        let input: Vector = [1.0, 2.0].into();
        let objective = crate::traits::Objective::new(|x: &Vector, _: &()| {
            assert!(std::ptr::eq(x, &input));
            x.dot(x)
        });
        let problem = TransformedProblem::new(&objective, None);
        assert_eq!(problem.evaluate(&input, &()).unwrap(), 5.0);
    }

    #[test]
    fn scale_curvature_propagates_nonfinite_weights() {
        let scale = ScaleTransform::from_parameter_scales([2.0]).unwrap();
        let point: Vector = [1.0].into();
        let hessian = Matrix::identity(1);
        assert_eq!(
            scale
                .pullback_hessian(&point, &[3.0].into(), &hessian)
                .get(0, 0),
            4.0
        );
        assert!(scale
            .pullback_hessian(&point, &[f64::INFINITY].into(), &hessian)
            .get(0, 0)
            .is_nan());
    }

    #[test]
    fn scale_transform_round_trips() {
        let transform =
            ScaleTransform::<f32, NalgebraProvider>::from_parameter_scales([2.0, 0.5]).unwrap();
        let external = Vector::from_vec(vec![4.0, 3.0]);
        let internal = transform.to_internal(&external).unwrap();
        assert_eq!(internal.to_vec(), vec![2.0, 6.0]);
        assert_eq!(transform.to_external(&internal), external);
    }

    #[test]
    fn scaled_closed_bounds_preserve_exact_external_values() {
        let scale = 0.00197;
        let lower = 1e-12_f64;
        let upper = 2e-12;
        let plain = ScaleTransform::<f64>::from_parameter_scales([scale, -scale, scale]).unwrap();
        let transform = plain
            .clone()
            .with_external_bounds([
                (lower, f64::INFINITY),
                (lower, upper),
                (f64::NEG_INFINITY, -lower),
            ])
            .unwrap();
        let bounds = transform.internal_bounds().unwrap();
        let external = Vector::from_vec(vec![lower, lower, -lower]);
        let internal = transform.to_internal(&external).unwrap();
        assert_eq!(internal.to_vec(), [bounds[0].0, bounds[1].1, bounds[2].1]);
        assert_eq!(
            plain.to_external(&internal).get(0).to_bits(),
            lower.to_bits() - 1
        );
        assert_eq!(transform.to_external(&internal), external);
        let problem = TransformedProblem::new(&Quadratic, Some(&transform));
        assert_eq!(
            problem.evaluate(&internal, &()).unwrap(),
            Quadratic.evaluate(&external, &()).unwrap()
        );

        let other_edge = Vector::from_vec(vec![bounds[0].0, bounds[1].0, bounds[2].1]);
        assert_eq!(transform.to_external(&other_edge).get(1), upper);

        let outside = transform
            .to_internal(&[lower / 2.0, lower / 2.0, -lower / 2.0].into())
            .unwrap();
        let converted = transform.to_external(&outside);
        assert_eq!(converted, plain.to_external(&outside));
        assert!(converted.get(0) < lower);
        assert!(converted.get(1) < lower);
        assert!(converted.get(2) > -lower);
    }

    #[test]
    fn scaled_bounds_validate_the_internal_interval() {
        let transform = ScaleTransform::<f64>::from_multipliers([2.0]).unwrap();
        assert!(transform.clone().with_external_bounds([]).is_err());
        assert!(transform.with_external_bounds([(0.0, f64::MAX)]).is_err());

        let transform = ScaleTransform::<f32>::from_multipliers([f32::MIN_POSITIVE]).unwrap();
        assert!(transform
            .with_external_bounds([(0.0, f32::from_bits(1))])
            .is_err());
    }

    #[test]
    fn bounds_transform_round_trips_all_bound_kinds() {
        let bounds = Bounds::<f64, NalgebraProvider>::new([
            (-1.0, 2.0),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 3.0),
            (f64::NEG_INFINITY, f64::INFINITY),
        ])
        .unwrap();
        let external = Vector::from_vec(vec![0.25, 1.5, 1.0, -2.0]);
        let internal = bounds.to_internal(&external).unwrap();
        let roundtrip = bounds.to_external(&internal);
        for index in 0..external.len() {
            assert!((roundtrip.get(index) - external.get(index)).abs() < 1e-12);
        }
    }

    #[test]
    fn periodic_transform_wraps_mixed_coordinates() {
        let transform = PeriodicTransform::<f64>::new([
            Some((-std::f64::consts::PI, std::f64::consts::PI)),
            None,
            Some((0.0, 360.0)),
        ])
        .unwrap();
        let values = Vector::from_vec(vec![3.0 * std::f64::consts::PI, -4.5, -1080.0 + 15.0]);
        let wrapped = transform.to_external(&values);
        assert!((wrapped.get(0) + std::f64::consts::PI).abs() < 1e-12);
        assert_eq!(wrapped.get(1), -4.5);
        assert_eq!(wrapped.get(2), 15.0);
        assert_eq!(transform.to_internal(&wrapped).unwrap(), wrapped);
        assert_eq!(transform.to_external_jacobian(&values), Matrix::identity(3));
        assert_eq!(
            transform.to_external_component_hessian(0, &values),
            Matrix::zeros(3, 3)
        );
    }

    #[test]
    fn periodic_transform_uses_half_open_intervals_for_f32() {
        let transform = PeriodicTransform::<f32>::new([Some((-2.0, 3.0))]).unwrap();
        let lower = Vector::from_vec(vec![-2.0]);
        let upper = Vector::from_vec(vec![3.0]);
        assert_eq!(transform.to_external(&lower).get(0), -2.0);
        assert_eq!(transform.to_external(&upper).get(0), -2.0);
        assert_eq!(
            transform
                .to_external(&Vector::from_vec(vec![5_000_001.0]))
                .get(0),
            1.0
        );
    }

    #[test]
    fn periodic_transform_rejects_invalid_configurations() {
        assert!(PeriodicTransform::<f64>::new([]).is_err());
        assert!(PeriodicTransform::<f64>::new([None]).is_err());
        assert!(PeriodicTransform::<f64>::new([Some((0.0, 0.0))]).is_err());
        assert!(PeriodicTransform::<f64>::new([Some((1.0, -1.0))]).is_err());
        assert!(PeriodicTransform::<f64>::new([Some((0.0, f64::INFINITY))]).is_err());
    }

    #[test]
    fn periodic_objective_preserves_gradient_and_hessian_across_seam() {
        let transform =
            PeriodicTransform::<f64>::new([Some((-std::f64::consts::PI, std::f64::consts::PI))])
                .unwrap();
        let objective = CircularObjective {
            target: -std::f64::consts::PI + 0.2,
        };
        let transformed =
            TransformedProblem::<_, f64, NalgebraProvider>::new(&objective, Some(&transform));
        let seam = Vector::from_vec(vec![std::f64::consts::PI]);
        let epsilon = 1e-4;
        let plus = Vector::from_vec(vec![std::f64::consts::PI + epsilon]);
        let minus = Vector::from_vec(vec![std::f64::consts::PI - epsilon]);
        let center_value = transformed.evaluate(&seam, &()).unwrap();
        let plus_value = transformed.evaluate(&plus, &()).unwrap();
        let minus_value = transformed.evaluate(&minus, &()).unwrap();
        let numerical_gradient = (plus_value - minus_value) / (2.0 * epsilon);
        let numerical_hessian =
            (2.0f64.mul_add(-center_value, plus_value) + minus_value) / (epsilon * epsilon);
        assert!(
            (transformed.gradient(&seam, &()).unwrap().get(0) - numerical_gradient).abs() < 1e-8
        );
        assert!(
            (transformed.hessian(&seam, &()).unwrap().get(0, 0) - numerical_hessian).abs() < 1e-7
        );
    }

    #[test]
    fn transform_chain_matches_numerical_derivatives() {
        let inner = ScaleTransform::<f64>::from_parameter_scales([2.0, 0.5]).unwrap();
        let outer = Bounds::<f64>::new([(-1.0, 3.0), (f64::NEG_INFINITY, f64::INFINITY)]).unwrap();
        let chain = inner.then(outer);
        let x = Vector::from_vec(vec![0.35, -0.8]);
        let external = chain.to_external(&x);
        let roundtrip = chain.to_internal(&external).unwrap();
        for index in 0..x.len() {
            assert!((roundtrip.get(index) - x.get(index)).abs() < 1e-12);
        }
        assert_eq!(chain.parameter_bounds(), chain.outer().parameter_bounds());

        let epsilon = 1e-5;
        let jacobian = chain.to_external_jacobian(&x);
        for row in 0..2 {
            for col in 0..2 {
                let mut plus = x.clone();
                let mut minus = x.clone();
                plus.set(col, plus.get(col) + epsilon);
                minus.set(col, minus.get(col) - epsilon);
                let numerical = (chain.to_external(&plus).get(row)
                    - chain.to_external(&minus).get(row))
                    / (2.0 * epsilon);
                assert!((jacobian.get(row, col) - numerical).abs() < 1e-7);
            }
        }

        for component in 0..2 {
            let hessian = chain.to_external_component_hessian(component, &x);
            for row in 0..2 {
                for col in 0..2 {
                    let mut plus = x.clone();
                    let mut minus = x.clone();
                    plus.set(col, plus.get(col) + epsilon);
                    minus.set(col, minus.get(col) - epsilon);
                    let numerical = (chain.to_external_jacobian(&plus).get(component, row)
                        - chain.to_external_jacobian(&minus).get(component, row))
                        / (2.0 * epsilon);
                    assert!((hessian.get(row, col) - numerical).abs() < 1e-6);
                }
            }
        }

        let transformed =
            TransformedProblem::<_, f64, NalgebraProvider>::new(&Quadratic, Some(&chain));
        let gradient = transformed.gradient(&x, &()).unwrap();
        let hessian = transformed.hessian(&x, &()).unwrap();
        for row in 0..2 {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus.set(row, plus.get(row) + epsilon);
            minus.set(row, minus.get(row) - epsilon);
            let numerical_gradient = (transformed.evaluate(&plus, &()).unwrap()
                - transformed.evaluate(&minus, &()).unwrap())
                / (2.0 * epsilon);
            assert!((gradient.get(row) - numerical_gradient).abs() < 1e-7);

            let plus_gradient = transformed.gradient(&plus, &()).unwrap();
            let minus_gradient = transformed.gradient(&minus, &()).unwrap();
            for col in 0..2 {
                let numerical_hessian =
                    (plus_gradient.get(col) - minus_gradient.get(col)) / (2.0 * epsilon);
                assert!((hessian.get(col, row) - numerical_hessian).abs() < 1e-6);
            }
        }
    }
}
