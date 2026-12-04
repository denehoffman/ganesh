//! Forward-only affine parameter maps and projected objectives.

use super::{
    transform::check_dimension, CostFunction, Gradient, GradientHessian, ValueGradientHessian,
};
use crate::{
    error::{GaneshError, GaneshResult},
    LinearAlgebra, Matrix, NalgebraProvider, RealScalar, Vector,
};

/// A checked affine map `x = b + A y` from internal to external parameters.
///
/// Each row of `A` describes an external parameter in terms of the internal coordinates.
/// Zero rows give fixed parameters, and rows that use a common internal coordinate can tie
/// parameters together. The matrix can be rectangular or rank deficient.
#[derive(Clone, Debug)]
pub struct AffineMap<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    linear: Matrix<T, B>,
    offset: Vector<T, B>,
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
        Ok(Self { linear, offset })
    }

    /// The number of internal solver coordinates.
    pub fn internal_dimension(&self) -> usize {
        self.linear.cols()
    }

    /// The number of external objective coordinates.
    pub fn external_dimension(&self) -> usize {
        self.linear.rows()
    }

    /// Compute the external point `b + A y`.
    ///
    /// # Errors
    /// Returns a configuration error for an incompatible internal dimension.
    pub fn to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension("an affine map", internal.len(), self.internal_dimension())?;
        let mut external = self.linear.mul_vec(internal);
        external.add_scaled_mut(&self.offset, T::one());
        Ok(external)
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
        Ok(self
            .linear
            .transpose()
            .mul_mat(hessian)
            .mul_mat(&self.linear))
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
    pub const fn project<'a, P: ?Sized>(&'a self, problem: &'a P) -> AffineObjective<'a, P, T, B> {
        AffineObjective { map: self, problem }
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
