//! Positive-definite and positive-semidefinite matrix transforms with optional trace constraints.

use super::{transform::check_dimension, PreparedTransform, Transform, TransformEvaluation};
use crate::{
    core::linalg::PackedSelfAdjoint,
    error::{GaneshError, GaneshResult},
    LinearAlgebra, Matrix, RealScalar, SymmetricEigen, Vector,
};
use std::cell::OnceCell;

/// Coordinates for symmetric or Hermitian positive matrices.
///
/// The transform maps a lower triangular factor `L` to `L L†` when the trace is
/// free, or to `trace * L L† / ‖L‖²` when you supply a trace. The norm is the
/// Frobenius norm, and a supplied trace applies to all blocks together. Coordinates
/// pack the lower triangle of each block in row order. A Hermitian off-diagonal
/// entry contributes its real part followed by its imaginary part.
///
/// For positive-definite matrices the internal diagonal coordinates are
/// logarithms. With a fixed trace, the last diagonal is fixed at one to remove
/// the redundant scale. For semidefinite matrices, a free trace uses the packed
/// factor entries directly, and a fixed trace uses stereographic coordinates
/// on the unit sphere of packed factors. Both let diagonal entries reach zero.
/// The free-trace positive-definite chart supplies a log-Jacobian for sampling.
/// You can use a matrix in packed external coordinates as the starting
/// point of a solver. The callback and fit result use those same coordinates.
/// An [`AffineMap`](super::AffineMap) around the callback can select or combine
/// entries without changing the matrix passed to the transform.
///
/// The positive-definite chart approaches singular matrices in the limit. The
/// semidefinite chart can represent them at finite coordinates. At a singular
/// factor, directions that increase rank can have zero first derivative. A
/// gradient-based solver can therefore stop at a singular seed even when a
/// higher-rank matrix would improve the objective. You can inspect the smallest
/// eigenvalue with [`Self::minimum_eigenvalue`] and validate a seed with
/// [`Transform::try_to_internal`].
///
/// ```
/// use ganesh::{
///     algorithms::gradient::lbfgsb::{LBFGSBConfig, LBFGSBErrorMode, LBFGSB},
///     traits::{Algorithm, NormalizedCholesky, ValueGradientObjective},
///     Vector,
/// };
///
/// let chart = NormalizedCholesky::symmetric_with_trace(&[2], 1.0)?;
/// // The packed order is [M00, M10, M11]. This objective only observes M10.
/// let objective = ValueGradientObjective::new(|matrix: &Vector, _: &()| {
///     let residual = matrix.get(1) - 0.2;
///     (residual * residual, [0.0, 2.0 * residual, 0.0].into())
/// });
/// let config = LBFGSBConfig::<f64>::default()
///     .with_transform(chart.clone())?
///     .with_error_mode(LBFGSBErrorMode::Skip);
/// let fit = LBFGSB::default()
///     .process_with_default_callbacks(&objective, &(), [0.5, 0.0, 0.5], config)?;
/// assert!(fit.message.success());
/// assert!((fit.x.get(1) - 0.2).abs() < 1e-5);
/// assert!(chart.minimum_eigenvalue(&fit.x)? > 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct NormalizedCholesky<T: RealScalar = f64> {
    layout: PackedSelfAdjoint,
    semidefinite: bool,
    trace: Option<T>,
}

impl<T: RealScalar> NormalizedCholesky<T> {
    /// Fit positive-definite symmetric blocks with a free trace.
    ///
    /// # Errors
    /// Returns a configuration error for invalid block orders.
    pub fn symmetric(orders: &[usize]) -> GaneshResult<Self> {
        Self::new(orders, None, false, false)
    }

    /// Fit positive-definite symmetric blocks with a fixed total trace.
    ///
    /// # Errors
    /// Returns a configuration error for empty or zero orders, a geometry
    /// with no free coordinates, or a nonpositive or nonfinite trace.
    pub fn symmetric_with_trace(orders: &[usize], trace: T) -> GaneshResult<Self> {
        Self::new(orders, Some(trace), false, false)
    }

    /// Fit positive-definite Hermitian blocks with a free trace.
    ///
    /// # Errors
    /// Returns a configuration error for invalid block orders.
    pub fn hermitian(orders: &[usize]) -> GaneshResult<Self> {
        Self::new(orders, None, true, false)
    }

    /// Fit positive-definite Hermitian blocks with a fixed total trace.
    ///
    /// # Errors
    /// Returns a configuration error for empty or zero orders, a geometry
    /// with no free coordinates, or a nonpositive or nonfinite trace.
    pub fn hermitian_with_trace(orders: &[usize], trace: T) -> GaneshResult<Self> {
        Self::new(orders, Some(trace), true, false)
    }

    /// Fit positive-semidefinite symmetric blocks with a free trace.
    ///
    /// # Errors
    /// Returns a configuration error for invalid block orders.
    pub fn symmetric_semidefinite(orders: &[usize]) -> GaneshResult<Self> {
        Self::new(orders, None, false, true)
    }

    /// Fit positive-semidefinite symmetric blocks with a fixed total trace.
    ///
    /// # Errors
    /// Returns a configuration error for invalid block orders or trace.
    pub fn symmetric_semidefinite_with_trace(orders: &[usize], trace: T) -> GaneshResult<Self> {
        Self::new(orders, Some(trace), false, true)
    }

    /// Fit positive-semidefinite Hermitian blocks with a free trace.
    ///
    /// # Errors
    /// Returns a configuration error for invalid block orders.
    pub fn hermitian_semidefinite(orders: &[usize]) -> GaneshResult<Self> {
        Self::new(orders, None, true, true)
    }

    /// Fit positive-semidefinite Hermitian blocks with a fixed total trace.
    ///
    /// # Errors
    /// Returns a configuration error for invalid block orders or trace.
    pub fn hermitian_semidefinite_with_trace(orders: &[usize], trace: T) -> GaneshResult<Self> {
        Self::new(orders, Some(trace), true, true)
    }

    fn new(
        orders: &[usize],
        trace: Option<T>,
        hermitian: bool,
        semidefinite: bool,
    ) -> GaneshResult<Self> {
        if trace.is_some_and(|trace| !trace.is_finite() || trace <= T::zero()) {
            return Err(GaneshError::ConfigError(
                "a normalized Cholesky trace must be finite and positive".into(),
            ));
        }
        if orders.is_empty() || orders.contains(&0) || (trace.is_some() && orders == [1]) {
            return Err(GaneshError::ConfigError(
                "a normalized Cholesky transform needs positive block orders and a free coordinate"
                    .into(),
            ));
        }

        Ok(Self {
            layout: PackedSelfAdjoint::new(orders, hermitian)?,
            semidefinite,
            trace,
        })
    }

    /// The number of packed matrix entries supplied to the objective.
    pub const fn external_dimension(&self) -> usize {
        self.layout.entries.len()
    }

    /// The number of free coordinates in the triangular factor.
    pub const fn internal_dimension(&self) -> usize {
        self.external_dimension() - self.trace.is_some() as usize
    }

    fn check_matrix<B: LinearAlgebra<T>>(&self, matrix: &Vector<T, B>) -> GaneshResult<()> {
        check_dimension(
            "a packed Cholesky matrix",
            matrix.len(),
            self.external_dimension(),
        )?;
        if !matrix.all_finite() {
            return Err(GaneshError::ConfigError(
                "packed Cholesky matrix entries must be finite".into(),
            ));
        }
        let Some(trace) = self.trace else {
            return Ok(());
        };
        let mut trace_ratio = T::zero();
        let mut diagonal_count = 0;
        for (i, entry) in self.layout.entries.iter().enumerate() {
            if entry.diagonal() {
                trace_ratio = trace_ratio + matrix.get(i) / trace;
                diagonal_count += 1;
            }
        }
        let tolerance = T::literal(8.0 * diagonal_count as f64) * T::epsilon();
        if !trace_ratio.is_finite() || (trace_ratio - T::one()).abs() > tolerance {
            return Err(GaneshError::ConfigError(format!(
                "the packed matrix must have trace {trace}",
            )));
        }
        Ok(())
    }

    /// Return the smallest eigenvalue across the blocks, in matrix units.
    ///
    /// # Errors
    /// Returns a configuration error for an invalid packed matrix or a
    /// numerical error if the backend cannot compute finite eigenvalues.
    pub fn minimum_eigenvalue<B: SymmetricEigen<T>>(
        &self,
        matrix: &Vector<T, B>,
    ) -> GaneshResult<T> {
        self.check_matrix(matrix)?;
        let unit = self.trace.unwrap_or_else(T::one);
        let mut minimum = T::infinity();
        for &(offset, order) in &self.layout.blocks {
            let block = self.layout.unpack_block(offset, order, matrix, unit);
            let eigenvalues = block.hermitian_eigenvalues().ok_or_else(|| {
                GaneshError::NumericalError("Cholesky block eigendecomposition failed".into())
            })?;
            for value in eigenvalues.to_vec() {
                let value = value * unit;
                if !value.is_finite() {
                    return Err(GaneshError::NumericalError(
                        "nonfinite Cholesky eigenvalue".into(),
                    ));
                }
                if value < minimum {
                    minimum = value;
                }
            }
        }
        Ok(minimum)
    }

    fn definite_factor<B: LinearAlgebra<T>>(&self, internal: &Vector<T, B>) -> (Vec<T>, T) {
        let mut log_scale = T::zero();
        let mut largest_off_diagonal = T::zero();
        for (i, entry) in self.layout.entries[..internal.len()].iter().enumerate() {
            let value = internal.get(i);
            if entry.diagonal() {
                if value > log_scale {
                    log_scale = value;
                }
            } else {
                let magnitude = value.abs();
                if magnitude > largest_off_diagonal {
                    largest_off_diagonal = magnitude;
                }
            }
        }
        if largest_off_diagonal > T::one() {
            let off_diagonal_log = largest_off_diagonal.ln();
            if off_diagonal_log > log_scale {
                log_scale = off_diagonal_log;
            }
        }
        // A common scale cancels from the normalized Gram matrix. Hold it
        // fixed when differentiating this point, since the cancellation is exact.
        let scale = (-log_scale).exp();
        let extreme = scale < T::epsilon();
        let mut factor = Vec::with_capacity(self.external_dimension());
        for (i, entry) in self.layout.entries[..internal.len()].iter().enumerate() {
            let value = internal.get(i);
            let scaled = if entry.diagonal() {
                (value - log_scale).exp()
            } else if extreme {
                let magnitude = (value.abs().ln() - log_scale).exp();
                if value < T::zero() {
                    -magnitude
                } else {
                    magnitude
                }
            } else {
                value * scale
            };
            factor.push(scaled);
        }
        factor.push(scale);
        (factor, scale)
    }

    fn semidefinite_factor<B: LinearAlgebra<T>>(&self, internal: &Vector<T, B>) -> (Vec<T>, T) {
        // Normalizing [z, (1 - zᵀz)/2] gives inverse stereographic projection.
        // Divide by the square of the largest entry before accumulating zᵀz.
        let largest = (0..internal.len()).fold(T::one(), |largest, i| {
            let magnitude = internal.get(i).abs();
            if magnitude > largest {
                magnitude
            } else {
                largest
            }
        });
        let inverse = T::one() / largest;
        let scale = inverse * inverse;
        let mut factor = Vec::with_capacity(self.external_dimension());
        let mut squared_scaled_norm = T::zero();
        for i in 0..internal.len() {
            let scaled = internal.get(i) * inverse;
            squared_scaled_norm = scaled.mul_add(scaled, squared_scaled_norm);
            factor.push(scaled * inverse);
        }
        factor.push(T::literal(0.5) * (scale - squared_scaled_norm));
        (factor, scale)
    }

    fn factor<B: LinearAlgebra<T>>(&self, internal: &Vector<T, B>) -> (Vec<T>, T) {
        assert_eq!(internal.len(), self.internal_dimension());
        if self.trace.is_none() {
            let mut factor = internal.to_vec();
            if !self.semidefinite {
                for (i, _) in self.layout.diagonal_indices() {
                    factor[i] = factor[i].exp();
                }
            }
            (factor, T::one())
        } else if self.semidefinite {
            self.semidefinite_factor(internal)
        } else {
            self.definite_factor(internal)
        }
    }

    fn normalized_gram(&self, factor: &[T]) -> (Vec<T>, T) {
        let squared_norm = factor
            .iter()
            .fold(T::zero(), |sum, &value| value.mul_add(value, sum));
        // The scaling in both charts keeps the squared norm away from zero.
        let inverse_norm = T::one() / squared_norm;
        let mut normalized = self.layout.gram(factor);
        for value in &mut normalized {
            *value = *value * inverse_norm;
        }
        (normalized, inverse_norm)
    }

    fn point<B: LinearAlgebra<T>>(&self, internal: &Vector<T, B>) -> GramPoint<'_, T, B> {
        let (factor, scale) = self.factor(internal);
        let (normalized, inverse_norm, external) = self.trace.map_or_else(
            || (None, T::one(), self.layout.gram(&factor)),
            |trace| {
                let (normalized, inverse_norm) = self.normalized_gram(&factor);
                let external = normalized.iter().map(|&value| value * trace).collect();
                (Some(normalized), inverse_norm, external)
            },
        );
        GramPoint {
            chart: self,
            factor,
            scale,
            inverse_norm,
            normalized,
            external: Vector::from_vec(external),
            jacobian: OnceCell::new(),
        }
    }
}

struct GramPoint<'a, T: RealScalar, B: LinearAlgebra<T>> {
    chart: &'a NormalizedCholesky<T>,
    factor: Vec<T>,
    scale: T,
    inverse_norm: T,
    normalized: Option<Vec<T>>,
    external: Vector<T, B>,
    jacobian: OnceCell<Matrix<T, B>>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> GramPoint<'_, T, B> {
    fn first(&self, i: usize) -> T {
        if !self.chart.semidefinite && self.chart.layout.entries[i].diagonal() {
            self.factor[i]
        } else {
            self.scale
        }
    }

    fn pivot_first(&self, i: usize) -> T {
        if self.chart.semidefinite && self.chart.trace.is_some() {
            -self.factor[i]
        } else {
            T::zero()
        }
    }

    fn norm_derivative(&self, i: usize) -> T {
        let pivot = self.factor[self.chart.internal_dimension()];
        T::literal(2.0) * self.factor[i].mul_add(self.first(i), pivot * self.pivot_first(i))
    }

    // With n = ‖L‖², write a weighted readout as Q = N/n. At this point its
    // derivative is d(N - Qn)/n, holding the value Q fixed in the numerator.
    fn weighted_products(&self, weights: &Vector<T, B>, mut add: impl FnMut(usize, usize, T)) {
        assert_eq!(weights.len(), self.external.len());
        let value = self.normalized.as_ref().map_or_else(T::zero, |normalized| {
            normalized
                .iter()
                .enumerate()
                .fold(T::zero(), |sum, (i, &value)| {
                    weights.get(i).mul_add(value, sum)
                })
        });
        for (i, &entry) in self.chart.layout.entries.iter().enumerate() {
            let mut weight = weights.get(i);
            if entry.diagonal() {
                weight = weight - value;
            }
            if weight != T::zero() {
                self.chart.layout.gram_terms(i, |left, right, sign: T| {
                    add(left, right, sign * weight);
                });
            }
        }
    }

    fn weighted_gradient(&self, weights: &Vector<T, B>) -> (Vec<T>, T) {
        let dimension = self.chart.internal_dimension();
        let mut gradient = vec![T::zero(); self.external.len()];
        self.weighted_products(weights, |left, right, weight| {
            gradient[left] = weight.mul_add(self.factor[right], gradient[left]);
            gradient[right] = weight.mul_add(self.factor[left], gradient[right]);
        });
        let pivot = gradient
            .get(dimension)
            .map_or_else(T::zero, |&value| value * self.inverse_norm);
        gradient.truncate(dimension);
        for (i, value) in gradient.iter_mut().enumerate() {
            *value = (*value * self.first(i)) * self.inverse_norm + pivot * self.pivot_first(i);
        }
        (gradient, pivot)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> PreparedTransform<T, B> for GramPoint<'_, T, B> {
    fn external(&self) -> &Vector<T, B> {
        &self.external
    }

    fn jacobian(&self) -> &Matrix<T, B> {
        self.jacobian.get_or_init(|| {
            let dimension = self.chart.internal_dimension();
            let mut jacobian = Matrix::zeros(self.external.len(), dimension);
            for i in 0..self.external.len() {
                if let Some(normalized) = &self.normalized {
                    for j in 0..dimension {
                        jacobian.set(
                            i,
                            j,
                            -normalized[i] * (self.norm_derivative(j) * self.inverse_norm),
                        );
                    }
                }
                let mut pivot_derivative = T::zero();
                self.chart.layout.gram_terms(i, |left, right, sign: T| {
                    if left < dimension {
                        let value =
                            sign * self.factor[right] * self.first(left) * self.inverse_norm;
                        jacobian.set(i, left, jacobian.get(i, left) + value);
                    }
                    if right < dimension {
                        let value =
                            sign * self.factor[left] * self.first(right) * self.inverse_norm;
                        jacobian.set(i, right, jacobian.get(i, right) + value);
                    } else {
                        // The final diagonal factor enters only in its square.
                        pivot_derivative = T::literal(2.0) * self.factor[right] * self.inverse_norm;
                    }
                });
                if self.chart.semidefinite && pivot_derivative != T::zero() {
                    for j in 0..dimension {
                        jacobian.set(
                            i,
                            j,
                            pivot_derivative.mul_add(self.pivot_first(j), jacobian.get(i, j)),
                        );
                    }
                }
            }
            if let Some(trace) = self.chart.trace {
                jacobian.scale(trace)
            } else {
                jacobian
            }
        })
    }

    fn pullback_gradient(&self, gradient: &Vector<T, B>) -> Vector<T, B> {
        let (mut values, _) = self.weighted_gradient(gradient);
        if let Some(trace) = self.chart.trace {
            for value in &mut values {
                *value = *value * trace;
            }
        }
        Vector::from_vec(values)
    }

    fn add_weighted_component_hessians(&self, weights: &Vector<T, B>, hessian: &mut Matrix<T, B>) {
        let dimension = self.chart.internal_dimension();
        let (gradient, pivot_gradient) = self.weighted_gradient(weights);
        let trace = self.chart.trace.unwrap_or_else(T::one);
        let mut pivot_curvature = T::zero();
        self.weighted_products(weights, |left, right, weight| {
            if right == dimension {
                pivot_curvature = T::literal(2.0) * weight * self.inverse_norm;
            } else {
                let curvature =
                    (weight * self.first(left) * self.first(right) * self.inverse_norm) * trace;
                hessian.set(left, right, hessian.get(left, right) + curvature);
                hessian.set(right, left, hessian.get(right, left) + curvature);
            }
        });
        if self.chart.trace.is_some() {
            let norm_gradient: Vec<_> = (0..dimension)
                .map(|i| self.norm_derivative(i) * self.inverse_norm)
                .collect();
            for row in 0..dimension {
                for col in 0..dimension {
                    let correction =
                        gradient[row] * norm_gradient[col] + gradient[col] * norm_gradient[row];
                    let pivot = pivot_curvature * self.pivot_first(row) * self.pivot_first(col);
                    hessian.set(
                        row,
                        col,
                        hessian.get(row, col) + (pivot - correction) * trace,
                    );
                }
            }
        }
        for (row, &gradient) in gradient.iter().enumerate() {
            let factor_curvature = if self.chart.semidefinite && self.chart.trace.is_some() {
                -pivot_gradient * self.scale
            } else if !self.chart.semidefinite && self.chart.layout.entries[row].diagonal() {
                // The exponential factor's first and second derivatives are equal.
                gradient
            } else {
                continue;
            };
            hessian.set(
                row,
                row,
                factor_curvature.mul_add(trace, hessian.get(row, row)),
            );
        }
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Transform<T, B> for NormalizedCholesky<T> {
    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        let (factor, _) = self.factor(internal);
        self.trace.map_or_else(
            || Vector::from_vec(self.layout.gram(&factor)),
            |trace| {
                let (mut external, _) = self.normalized_gram(&factor);
                for value in &mut external {
                    *value = *value * trace;
                }
                Vector::from_vec(external)
            },
        )
    }

    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        check_dimension(
            "a Cholesky factor",
            internal.len(),
            self.internal_dimension(),
        )?;
        if !internal.all_finite() {
            return Err(GaneshError::ConfigError(
                "Cholesky factor coordinates must be finite".into(),
            ));
        }
        let external = self.to_external(internal);
        if !external.all_finite() {
            return Err(GaneshError::NumericalError(
                "nonfinite Cholesky matrix entries".into(),
            ));
        }
        Ok(external)
    }

    fn to_internal(&self, external: &Vector<T, B>) -> Vector<T, B> {
        self.try_to_internal(external)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    fn try_to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        self.check_matrix(external)?;
        let unit = self.trace.unwrap_or_else(T::one);
        let mut factor = Vec::with_capacity(self.external_dimension());
        for &(offset, order) in &self.layout.blocks {
            let block = self.layout.unpack_block(offset, order, external, unit);
            let lower = if self.semidefinite {
                block.semidefinite_cholesky_lower()
            } else {
                block.cholesky_lower()
            }
            .ok_or_else(|| {
                GaneshError::ConfigError(
                    if self.semidefinite {
                        "a normalized Cholesky seed must be numerically positive semidefinite"
                    } else {
                        "a normalized Cholesky seed must be numerically positive definite"
                    }
                    .into(),
                )
            })?;
            self.layout.append_lower(offset, order, &lower, &mut factor);
        }
        if self.trace.is_none() {
            if !self.semidefinite {
                for (i, _) in self.layout.diagonal_indices() {
                    factor[i] = factor[i].ln();
                }
            }
            return Ok(Vector::from_vec(factor));
        }
        let pivot = factor[self.internal_dimension()];
        if self.semidefinite {
            // The lower factor has a nonnegative pivot, so this inverse
            // never uses the excluded pole of the stereographic chart.
            let norm = factor
                .iter()
                .fold(T::zero(), |sum, &value| value.mul_add(value, sum))
                .sqrt();
            if !norm.is_finite() || norm == T::zero() {
                return Err(GaneshError::NumericalError(
                    "invalid semidefinite factor norm".into(),
                ));
            }
            factor.truncate(self.internal_dimension());
            for value in &mut factor {
                *value = *value / (norm + pivot);
            }
            return Ok(Vector::from_vec(factor));
        }
        factor.truncate(self.internal_dimension());
        let log_pivot = pivot.ln();
        for (i, value) in factor.iter_mut().enumerate() {
            *value = if self.layout.entries[i].diagonal() {
                value.ln() - log_pivot
            } else {
                *value / pivot
            };
            if !value.is_finite() {
                return Err(GaneshError::NumericalError(
                    "nonfinite inverse Cholesky coordinates".into(),
                ));
            }
        }
        Ok(Vector::from_vec(factor))
    }

    fn prepare<'a>(&'a self, internal: &'a Vector<T, B>) -> TransformEvaluation<'a, T, B> {
        TransformEvaluation::Prepared(Box::new(self.point(internal)))
    }

    fn log_abs_det_jacobian(&self, internal: &Vector<T, B>) -> Option<T> {
        if self.trace.is_some() || self.semidefinite {
            return None;
        }
        if internal.len() != self.internal_dimension() || !internal.all_finite() {
            return Some(-T::infinity());
        }
        // In row-packed order, the Jacobian is triangular. Each real lane
        // below column j contributes L_jj, and the log diagonal contributes 2 L_jj².
        let ln_two = T::literal(std::f64::consts::LN_2);
        Some(
            self.layout
                .diagonal_indices()
                .fold(T::zero(), |sum, (j, lanes_below)| {
                    T::literal(2.0 + lanes_below as f64).mul_add(internal.get(j), sum + ln_two)
                }),
        )
    }

    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B> {
        self.point(internal).jacobian().clone()
    }

    fn pullback_gradient(&self, internal: &Vector<T, B>, gradient: &Vector<T, B>) -> Vector<T, B> {
        self.point(internal).pullback_gradient(gradient)
    }

    fn to_external_component_hessian(
        &self,
        component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        let mut weights = Vector::zeros(self.external_dimension());
        weights.set(component, T::one());
        let mut hessian = Matrix::zeros(internal.len(), internal.len());
        self.add_weighted_component_hessians(internal, &weights, &mut hessian);
        hessian
    }

    fn add_weighted_component_hessians(
        &self,
        internal: &Vector<T, B>,
        weights: &Vector<T, B>,
        hessian: &mut Matrix<T, B>,
    ) {
        self.point(internal)
            .add_weighted_component_hessians(weights, hessian);
    }
}
