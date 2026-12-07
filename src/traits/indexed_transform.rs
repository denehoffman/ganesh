//! Apply a transform to selected coordinates within a larger parameter vector.

use super::{transform::check_dimension, Transform};
use crate::{
    error::{GaneshError, GaneshResult},
    LinearAlgebra, Matrix, RealScalar, Vector,
};

/// Apply a transform to selected positions and pass the remaining coordinates through.
///
/// The order of the indices is the order in which the wrapped transform sees
/// its input and returns its output. For a dimension-changing transform,
/// [`Self::with_layout`] specifies indices on each side. The unselected positions
/// are paired in ascending order across the two sides.
///
/// ```
/// use ganesh::traits::{IndexedTransform, NormalizedCholesky};
///
/// // Parameters 0 and 1 are the means. The covariance occupies positions 2 to 4.
/// let covariance = NormalizedCholesky::<f64>::symmetric(&[2])?;
/// let mixed = IndexedTransform::new(2..5, covariance)?;
/// # Ok::<(), ganesh::error::GaneshError>(())
/// ```
#[derive(Clone, Debug)]
pub struct IndexedTransform<X> {
    transform: X,
    internal: Indices,
    external: Indices,
}

#[derive(Clone, Debug)]
struct Indices {
    ordered: Vec<usize>,
    sorted: Vec<usize>,
}

impl Indices {
    fn new(indices: impl IntoIterator<Item = usize>) -> GaneshResult<Self> {
        let ordered: Vec<_> = indices.into_iter().collect();
        let mut sorted = ordered.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(GaneshError::ConfigError(
                "transform indices must be distinct".into(),
            ));
        }
        Ok(Self { ordered, sorted })
    }

    const fn len(&self) -> usize {
        self.ordered.len()
    }

    fn check(&self, dimension: usize) -> GaneshResult<()> {
        if let Some(&index) = self.sorted.last() {
            if index >= dimension {
                return Err(GaneshError::ConfigError(format!(
                    "transform index {index} is outside the vector of length {dimension}",
                )));
            }
        }
        Ok(())
    }

    fn mapped_dimension(&self, dimension: usize, output: &Self) -> GaneshResult<usize> {
        self.check(dimension)?;
        let mapped = (dimension - self.len())
            .checked_add(output.len())
            .ok_or_else(|| {
                GaneshError::ConfigError("indexed transform dimension overflow".into())
            })?;
        output.check(mapped)?;
        Ok(mapped)
    }

    fn remaining(&self, dimension: usize) -> impl Iterator<Item = usize> + '_ {
        let mut selected = self.sorted.iter().copied().peekable();
        (0..dimension).filter(move |i| selected.next_if_eq(i).is_none())
    }

    fn gather<T: RealScalar, B: LinearAlgebra<T>>(&self, point: &Vector<T, B>) -> Vector<T, B> {
        Vector::from_vec(self.ordered.iter().map(|&i| point.get(i)).collect())
    }

    fn map<T: RealScalar, B: LinearAlgebra<T>>(
        &self,
        input: &Vector<T, B>,
        output: &Self,
        transform: impl FnOnce(&Vector<T, B>) -> GaneshResult<Vector<T, B>>,
    ) -> GaneshResult<Vector<T, B>> {
        let dimension = self.mapped_dimension(input.len(), output)?;
        let part = transform(&self.gather(input))?;
        check_dimension("the selected transform output", part.len(), output.len())?;
        let mut result = Vector::zeros(dimension);
        for (from, to) in self.remaining(input.len()).zip(output.remaining(dimension)) {
            result.set(to, input.get(from));
        }
        for (i, &to) in output.ordered.iter().enumerate() {
            result.set(to, part.get(i));
        }
        Ok(result)
    }

    fn write_block<T: RealScalar, B: LinearAlgebra<T>>(
        &self,
        columns: &Self,
        inner: &Matrix<T, B>,
        mut write: impl FnMut(usize, usize, T),
    ) {
        assert_eq!((inner.rows(), inner.cols()), (self.len(), columns.len()));
        for (row, &out_row) in self.ordered.iter().enumerate() {
            for (col, &out_col) in columns.ordered.iter().enumerate() {
                write(out_row, out_col, inner.get(row, col));
            }
        }
    }
}

impl<X> IndexedTransform<X> {
    /// Apply a dimension-preserving transform at the same positions on both sides.
    ///
    /// # Errors
    /// Returns a configuration error if an index appears more than once.
    pub fn new(indices: impl IntoIterator<Item = usize>, transform: X) -> GaneshResult<Self> {
        let internal = Indices::new(indices)?;
        Ok(Self {
            transform,
            external: internal.clone(),
            internal,
        })
    }

    /// Specify different positions on the internal and external sides.
    ///
    /// Each list must have the length expected by the corresponding side of
    /// the transform. Checked conversions validate the lists against the actual
    /// vector and the transform's output.
    ///
    /// # Errors
    /// Returns a configuration error if an index repeats within either list.
    pub fn with_layout(
        internal: impl IntoIterator<Item = usize>,
        external: impl IntoIterator<Item = usize>,
        transform: X,
    ) -> GaneshResult<Self> {
        Ok(Self {
            transform,
            internal: Indices::new(internal)?,
            external: Indices::new(external)?,
        })
    }
}

impl<X, T, B> Transform<T, B> for IndexedTransform<X>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    X: Transform<T, B>,
{
    fn to_external(&self, internal: &Vector<T, B>) -> Vector<T, B> {
        self.internal
            .map(internal, &self.external, |part| {
                Ok(self.transform.to_external(part))
            })
            .unwrap_or_else(|error| panic!("{error}"))
    }

    fn to_internal(&self, external: &Vector<T, B>) -> Vector<T, B> {
        self.external
            .map(external, &self.internal, |part| {
                Ok(self.transform.to_internal(part))
            })
            .unwrap_or_else(|error| panic!("{error}"))
    }

    fn try_to_external(&self, internal: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        self.internal.map(internal, &self.external, |part| {
            self.transform.try_to_external(part)
        })
    }

    fn try_to_internal(&self, external: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        self.external.map(external, &self.internal, |part| {
            self.transform.try_to_internal(part)
        })
    }

    fn to_external_jacobian(&self, internal: &Vector<T, B>) -> Matrix<T, B> {
        let rows = self
            .internal
            .mapped_dimension(internal.len(), &self.external)
            .unwrap_or_else(|error| panic!("{error}"));
        let part = self
            .transform
            .to_external_jacobian(&self.internal.gather(internal));
        let mut jacobian = Matrix::zeros(rows, internal.len());
        for (col, row) in self
            .internal
            .remaining(internal.len())
            .zip(self.external.remaining(rows))
        {
            jacobian.set(row, col, T::one());
        }
        self.external
            .write_block(&self.internal, &part, |row, col, value| {
                jacobian.set(row, col, value)
            });
        jacobian
    }

    fn coordinate_derivatives(&self, internal: &Vector<T, B>) -> Option<Vec<(T, T)>> {
        if self.internal.ordered != self.external.ordered {
            return None;
        }
        self.internal.check(internal.len()).ok()?;
        let part = self
            .transform
            .coordinate_derivatives(&self.internal.gather(internal))?;
        assert_eq!(part.len(), self.internal.len());
        let mut derivatives = vec![(T::one(), T::zero()); internal.len()];
        for (&i, derivative) in self.internal.ordered.iter().zip(part) {
            derivatives[i] = derivative;
        }
        Some(derivatives)
    }

    fn log_abs_det_jacobian(&self, internal: &Vector<T, B>) -> Option<T> {
        let external_len = self
            .internal
            .mapped_dimension(internal.len(), &self.external)
            .ok()?;
        if external_len != internal.len() {
            return None;
        }
        let value = self
            .transform
            .log_abs_det_jacobian(&self.internal.gather(internal))?;
        if self
            .internal
            .remaining(internal.len())
            .all(|i| internal.get(i).is_finite())
        {
            Some(value)
        } else {
            Some(-T::infinity())
        }
    }

    fn to_external_component_hessian(
        &self,
        component: usize,
        internal: &Vector<T, B>,
    ) -> Matrix<T, B> {
        let external_len = self
            .internal
            .mapped_dimension(internal.len(), &self.external)
            .unwrap_or_else(|error| panic!("{error}"));
        assert!(component < external_len);
        let mut hessian = Matrix::zeros(internal.len(), internal.len());
        if let Some(i) = self.external.ordered.iter().position(|&k| k == component) {
            let part = self
                .transform
                .to_external_component_hessian(i, &self.internal.gather(internal));
            self.internal
                .write_block(&self.internal, &part, |row, col, value| {
                    hessian.set(row, col, value)
                });
        }
        hessian
    }

    fn pullback_gradient(&self, internal: &Vector<T, B>, gradient: &Vector<T, B>) -> Vector<T, B> {
        let external_len = self
            .internal
            .mapped_dimension(internal.len(), &self.external)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(gradient.len(), external_len);
        self.external
            .map(gradient, &self.internal, |part| {
                Ok(self
                    .transform
                    .pullback_gradient(&self.internal.gather(internal), part))
            })
            .unwrap_or_else(|error| panic!("{error}"))
    }

    fn add_weighted_component_hessians(
        &self,
        internal: &Vector<T, B>,
        weights: &Vector<T, B>,
        hessian: &mut Matrix<T, B>,
    ) {
        let external_len = self
            .internal
            .mapped_dimension(internal.len(), &self.external)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(weights.len(), external_len);
        let part = self.internal.gather(internal);
        let mut curvature = Matrix::zeros(part.len(), part.len());
        self.transform.add_weighted_component_hessians(
            &part,
            &self.external.gather(weights),
            &mut curvature,
        );
        self.internal
            .write_block(&self.internal, &curvature, |row, col, value| {
                hessian.set(row, col, hessian.get(row, col) + value);
            });
    }
}
