//! Affine parameter maps and projected objectives.

use super::{
    transform::{check_dimension, pullback_hessian_with_jacobian},
    CostFunction, Gradient, GradientHessian, Transform, ValueGradientHessian,
};
use crate::{
    error::{GaneshError, GaneshResult},
    LinearAlgebra, Matrix, NalgebraProvider, RealScalar, Vector,
};
use std::{fmt, sync::Arc};

type AffineInverse<T, B> = dyn Fn(&Vector<T, B>) -> GaneshResult<Vector<T, B>> + Send + Sync;

/// A checked affine map `x = b + A y` from internal to external parameters.
///
/// Each row of `A` describes an external parameter in terms of the internal coordinates.
/// Zero rows give fixed parameters, and rows that use a common internal coordinate can tie
/// parameters together. The matrix can be rectangular or rank deficient.
///
/// You can include the map in a [`Transform`] chain. To initialize from its external
/// coordinates, supply a reverse mapping with [`Self::with_inverse`].
#[derive(Clone)]
pub struct AffineMap<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    linear: Matrix<T, B>,
    offset: Vector<T, B>,
    inverse: Option<Arc<AffineInverse<T, B>>>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> fmt::Debug for AffineMap<T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AffineMap")
            .field("linear", &self.linear)
            .field("offset", &self.offset)
            .field("has_inverse", &self.inverse.is_some())
            .finish()
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> AffineMap<T, B> {
    /// Construct a map from a matrix and one offset per external parameter.
    ///
    /// # Errors
    /// Returns a configuration error if the matrix has an empty dimension, the offset has
    /// the wrong length, or a coefficient or offset is nonfinite.
    pub fn new(linear: Matrix<T, B>, offset: impl Into<Vector<T, B>>) -> GaneshResult<Self> {
        let offset = offset.into();
        if linear.rows() == 0 || linear.cols() == 0 {
            return Err(GaneshError::ConfigError(
                "an affine map needs at least one internal and one external coordinate".into(),
            ));
        }
        check_dimension("an affine offset", offset.len(), linear.rows())?;
        if !offset.all_finite()
            || (0..linear.rows())
                .any(|row| (0..linear.cols()).any(|col| !linear.get(row, col).is_finite()))
        {
            return Err(GaneshError::ConfigError(
                "affine coefficients and offsets must be finite".into(),
            ));
        }
        Ok(Self {
            linear,
            offset,
            inverse: None,
        })
    }

    /// Supply a reverse mapping for a starting point in the map's external coordinates.
    ///
    /// The callback can recover a unique input or choose one of several inputs with the same
    /// output. When the map is part of a chain, the preceding transform checks that it can
    /// initialize from the chosen input. This choice only affects initialization.
    ///
    /// ```
    /// use ganesh::{
    ///     algorithms::gradient::{LBFGSBConfig, LBFGSBErrorMode, LBFGSB},
    ///     traits::{AffineMap, Algorithm, NormalizedCholesky, Transform, ValueGradientObjective},
    ///     Matrix, Vector,
    /// };
    ///
    /// let chart = NormalizedCholesky::symmetric_with_trace(&[2], 1.0)?;
    /// let readout = AffineMap::new(Matrix::from_vec(1, 3, vec![0.0, 1.0, 0.0]), [0.1])?
    ///     .with_inverse(|x| Ok([0.5, x.get(0) - 0.1, 0.5].into()));
    /// let objective = ValueGradientObjective::new(|x: &Vector, _: &()| {
    ///     let residual = x.get(0) - 0.18;
    ///     (residual * residual, [2.0 * residual].into())
    /// });
    /// let config = LBFGSBConfig::<f64>::default()
    ///     .with_transform(chart.then(readout))?
    ///     .with_error_mode(LBFGSBErrorMode::Skip);
    /// let fit = LBFGSB::default().process_with_default_callbacks(&objective, &(), [0.10], config)?;
    /// assert!((fit.x.get(0) - 0.18).abs() < 1e-5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_inverse<F>(mut self, inverse: F) -> Self
    where
        F: Fn(&Vector<T, B>) -> GaneshResult<Vector<T, B>> + Send + Sync + 'static,
    {
        self.inverse = Some(Arc::new(inverse));
        self
    }

    /// The number of input coordinates to the map.
    pub fn internal_dimension(&self) -> usize {
        self.linear.cols()
    }

    /// The number of output coordinates from the map.
    pub fn external_dimension(&self) -> usize {
        self.linear.rows()
    }

    /// Compute the external point `b + A y`.
    ///
    /// # Errors
    /// Returns a configuration error for an incompatible internal dimension.
    pub fn to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension("an affine map", internal.len(), self.internal_dimension())?;
        Ok(self.map_point(internal))
    }

    /// Recover internal coordinates using the supplied reverse mapping.
    ///
    /// # Errors
    /// Returns an error if the inverse is unavailable, if the callback fails, or if either
    /// point has incompatible dimensions or nonfinite coordinates. The forward map must
    /// reproduce the requested point within floating-point roundoff.
    pub fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        let inverse = self.inverse.as_ref().ok_or_else(|| {
            GaneshError::ConfigError("this affine map does not provide an inverse".into())
        })?;
        check_dimension(
            "an affine inverse",
            external.len(),
            self.external_dimension(),
        )?;
        if !external.all_finite() {
            return Err(GaneshError::ConfigError(
                "affine inverse input coordinates must be finite".into(),
            ));
        }

        let internal = inverse(external)?;
        check_dimension(
            "an affine inverse result",
            internal.len(),
            self.internal_dimension(),
        )?;
        if !internal.all_finite() {
            return Err(GaneshError::ConfigError(
                "affine inverse result coordinates must be finite".into(),
            ));
        }
        let mapped = self.map_point(&internal);
        if !mapped.all_finite() {
            return Err(GaneshError::NumericalError(
                "affine inverse result maps to nonfinite coordinates".into(),
            ));
        }

        let roundoff = T::literal(32.0) * T::epsilon();
        for row in 0..mapped.len() {
            // Compare on the scale of the affine terms, including terms that cancel.
            let tolerance = (0..internal.len())
                .fold(roundoff * self.offset.get(row).abs(), |tol, col| {
                    tol + roundoff * (self.linear.get(row, col) * internal.get(col)).abs()
                });
            if !tolerance.is_finite() || (mapped.get(row) - external.get(row)).abs() > tolerance {
                return Err(GaneshError::ConfigError(format!(
                    "affine inverse result does not reproduce external coordinate {row}"
                )));
            }
        }
        Ok(internal)
    }

    fn map_point(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        let mut external = self.linear.mul_vec(internal);
        external.add_scaled_mut(&self.offset, T::one());
        external
    }

    /// Convert the external gradient `g` to the internal gradient `Aᵀ g`.
    ///
    /// # Errors
    /// Returns a configuration error for an incompatible gradient length.
    pub fn pullback_gradient(&self, gradient: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension(
            "an external gradient",
            gradient.len(),
            self.external_dimension(),
        )?;
        Ok(self.linear.transpose_mul_vec(gradient))
    }

    /// Convert the external Hessian `H` to the internal Hessian `Aᵀ H A`.
    ///
    /// # Errors
    /// Returns a configuration error unless the Hessian is square with one row per external
    /// coordinate.
    pub fn pullback_hessian(&self, hessian: &Matrix<T, B>) -> GaneshResult<Matrix<T, B>> {
        let dimension = self.external_dimension();
        check_dimension("external Hessian rows", hessian.rows(), dimension)?;
        check_dimension("external Hessian columns", hessian.cols(), dimension)?;
        Ok(pullback_hessian_with_jacobian(&self.linear, hessian))
    }

    /// Wrap an external-coordinate objective so it can be minimized in internal coordinates.
    ///
    /// You can pass the adapter to any compatible [`crate::traits::Algorithm`] with an internal
    /// starting point. The result and its uncertainty are expressed in internal coordinates.
    /// You can recover the external point with [`Self::to_external`].
    ///
    /// ```
    /// use ganesh::{
    ///     algorithms::gradient::ConjugateGradient,
    ///     traits::{AffineMap, Algorithm, ValueGradientObjective},
    ///     Matrix, Vector,
    /// };
    ///
    /// let tie = AffineMap::new(Matrix::from_vec(2, 1, vec![1.0, 1.0]), [0.0, 1.0])?;
    /// let objective = ValueGradientObjective::new(|x: &Vector, _: &()| (x.dot(x), x.scale(2.0)));
    /// let fit = ConjugateGradient::<f64>::default()
    ///     .process_default(&tie.project(&objective), &(), [0.0])?;
    /// let external = tie.to_external(&fit.x)?;
    /// assert!((external.get(0) + 0.5).abs() < 1e-5);
    /// assert!((external.get(1) - 0.5).abs() < 1e-5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// If the input to the affine map is constrained by a nonlinear chart, you can use the
    /// chart as the solver's transform. Pass a starting point in the chart's external
    /// coordinates. The fit and its uncertainty use those coordinates, and you can apply
    /// the affine map to `fit.x` to recover the objective's coordinates.
    ///
    /// To initialize and report in the affine map's output coordinates, compose the chart
    /// with this map and supply a reverse mapping with [`Self::with_inverse`].
    pub const fn project<'a, P: ?Sized>(&'a self, problem: &'a P) -> AffineObjective<'a, P, T, B> {
        AffineObjective { map: self, problem }
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Transform<T, B> for AffineMap<T, B> {
    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        self.map_point(internal)
    }

    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        Self::to_external(self, internal)
    }

    fn to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        Self::to_internal(self, external)
    }

    fn to_external_jacobian(&self, _internal: &Vector<T, B>) -> Matrix<T, B> {
        self.linear.clone()
    }

    fn to_external_component_hessian(
        &self,
        _component: usize,
        _internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        Matrix::zeros(self.internal_dimension(), self.internal_dimension())
    }

    fn pullback_gradient(&self, _internal: &Vector<T, B>, gradient: &Vector<T, B>) -> Vector<T, B> {
        self.linear.transpose_mul_vec(gradient)
    }

    fn pullback_hessian(
        &self,
        _internal: &Vector<T, B>,
        _gradient: &Vector<T, B>,
        hessian: &Matrix<T, B>,
    ) -> Matrix<T, B> {
        pullback_hessian_with_jacobian(&self.linear, hessian)
    }

    fn add_weighted_component_hessians(
        &self,
        _internal: &Vector<T, B>,
        _weights: &Vector<T, B>,
        _hessian: &mut Matrix<T, B>,
    ) {
    }
}

/// An objective viewed through an [`AffineMap`].
///
/// The adapter forwards fused derivative callbacks and keeps the original callback error in
/// [`GaneshError::Evaluation`]. Incompatible coordinate or derivative dimensions return
/// [`GaneshError::ConfigError`].
pub struct AffineObjective<
    'a,
    P: ?Sized,
    T: RealScalar = f64,
    B: LinearAlgebra<T> = NalgebraProvider,
> {
    map: &'a AffineMap<T, B>,
    problem: &'a P,
}

impl<P: ?Sized, T: RealScalar, B: LinearAlgebra<T>> AffineObjective<'_, P, T, B> {
    fn external_point<E>(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>, E> {
        self.map
            .to_external(internal)
            .map_err(GaneshError::with_evaluation_error)
    }

    fn pullback_derivatives<E>(
        &self,
        gradient: &Vector<T, B>,
        hessian: &Matrix<T, B>,
    ) -> GaneshResult<GradientHessian<T, B>, E> {
        let gradient = self
            .map
            .pullback_gradient(gradient)
            .map_err(GaneshError::with_evaluation_error)?;
        let hessian = self
            .map
            .pullback_hessian(hessian)
            .map_err(GaneshError::with_evaluation_error)?;
        Ok((gradient, hessian))
    }
}

impl<P, T, B, U, E> CostFunction<T, B, U, GaneshError<E>> for AffineObjective<'_, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E> + ?Sized,
{
    fn evaluate(&self, internal: &Vector<T, B>, args: &U) -> GaneshResult<T, E> {
        self.problem
            .evaluate(&self.external_point(internal)?, args)
            .map_err(GaneshError::Evaluation)
    }

    fn is_recoverable_trial_error(&self, error: &GaneshError<E>) -> bool {
        matches!(error, GaneshError::Evaluation(source) if self.problem.is_recoverable_trial_error(source))
    }

    fn exhausted_evaluation_limit(&self, error: &GaneshError<E>) -> Option<usize> {
        error.exhausted_evaluation_limit(|source| self.problem.exhausted_evaluation_limit(source))
    }
}

impl<P, T, B, U, E> Gradient<T, B, U, GaneshError<E>> for AffineObjective<'_, P, T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: Gradient<T, B, U, E> + ?Sized,
{
    fn gradient(&self, internal: &Vector<T, B>, args: &U) -> GaneshResult<Vector<T, B>, E> {
        let gradient = self
            .problem
            .gradient(&self.external_point(internal)?, args)
            .map_err(GaneshError::Evaluation)?;
        self.map
            .pullback_gradient(&gradient)
            .map_err(GaneshError::with_evaluation_error)
    }

    fn hessian(&self, internal: &Vector<T, B>, args: &U) -> GaneshResult<Matrix<T, B>, E> {
        let hessian = self
            .problem
            .hessian(&self.external_point(internal)?, args)
            .map_err(GaneshError::Evaluation)?;
        self.map
            .pullback_hessian(&hessian)
            .map_err(GaneshError::with_evaluation_error)
    }

    fn evaluate_with_gradient(
        &self,
        internal: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<(T, Vector<T, B>), E> {
        let (value, gradient) = self
            .problem
            .evaluate_with_gradient(&self.external_point(internal)?, args)
            .map_err(GaneshError::Evaluation)?;
        let gradient = self
            .map
            .pullback_gradient(&gradient)
            .map_err(GaneshError::with_evaluation_error)?;
        Ok((value, gradient))
    }

    fn gradient_with_hessian(
        &self,
        internal: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<GradientHessian<T, B>, E> {
        let (gradient, hessian) = self
            .problem
            .gradient_with_hessian(&self.external_point(internal)?, args)
            .map_err(GaneshError::Evaluation)?;
        self.pullback_derivatives(&gradient, &hessian)
    }

    fn evaluate_with_gradient_and_hessian(
        &self,
        internal: &Vector<T, B>,
        args: &U,
    ) -> GaneshResult<ValueGradientHessian<T, B>, E> {
        let (value, gradient, hessian) = self
            .problem
            .evaluate_with_gradient_and_hessian(&self.external_point(internal)?, args)
            .map_err(GaneshError::Evaluation)?;
        let (gradient, hessian) = self.pullback_derivatives(&gradient, &hessian)?;
        Ok((value, gradient, hessian))
    }
}
