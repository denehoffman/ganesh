use super::{LinearAlgebra, Matrix, NalgebraProvider, RealScalar, SymmetricEigen, Vector};
use crate::error::{GaneshError, GaneshResult};

/// A dense complex matrix stored in the selected backend's real matrix buffers.
///
/// A real matrix needs only its real buffer. Complex operations use the same
/// provider as the rest of the fit.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexMatrix<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    real: Matrix<T, B>,
    imaginary: Option<Matrix<T, B>>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> ComplexMatrix<T, B> {
    /// Construct a complex matrix with a zero imaginary part.
    pub const fn from_real(real: Matrix<T, B>) -> Self {
        Self {
            real,
            imaginary: None,
        }
    }

    /// Construct a matrix from matching real and imaginary buffers.
    ///
    /// # Errors
    /// Returns a configuration error if the shapes differ.
    pub fn from_parts(real: Matrix<T, B>, imaginary: Matrix<T, B>) -> GaneshResult<Self> {
        if (real.rows(), real.cols()) != (imaginary.rows(), imaginary.cols()) {
            return Err(GaneshError::ConfigError(
                "complex matrix parts must have matching shapes".into(),
            ));
        }
        Ok(Self {
            real,
            imaginary: Some(imaginary),
        })
    }

    fn zeros(rows: usize, cols: usize, complex: bool) -> Self {
        Self {
            real: Matrix::zeros(rows, cols),
            imaginary: complex.then(|| Matrix::zeros(rows, cols)),
        }
    }

    /// The real part of the matrix.
    pub const fn real(&self) -> &Matrix<T, B> {
        &self.real
    }

    /// The imaginary buffer, when the matrix has one.
    pub const fn imaginary(&self) -> Option<&Matrix<T, B>> {
        self.imaginary.as_ref()
    }

    fn get(&self, row: usize, col: usize) -> (T, T) {
        (
            self.real.get(row, col),
            self.imaginary
                .as_ref()
                .map_or_else(T::zero, |part| part.get(row, col)),
        )
    }

    pub(super) fn hermitian_entry(&self, row: usize, col: usize) -> (T, T) {
        if row < col {
            let (real, imaginary) = self.get(col, row);
            (real, -imaginary)
        } else {
            self.get(row, col)
        }
    }

    pub(super) fn from_complex_lower(
        order: usize,
        mut get: impl FnMut(usize, usize) -> (T, T),
    ) -> Self {
        let mut result = Self::zeros(order, order, true);
        for row in 0..order {
            for col in 0..=row {
                let (real, imaginary) = get(row, col);
                result.set(row, col, real, imaginary);
            }
        }
        result
    }

    fn set(&mut self, row: usize, col: usize, real: T, imaginary: T) {
        self.real.set(row, col, real);
        if let Some(part) = &mut self.imaginary {
            part.set(row, col, imaginary);
        }
    }

    /// The conjugate transpose of this matrix.
    pub fn adjoint(&self) -> Self {
        Self {
            real: self.real.transpose(),
            imaginary: self
                .imaginary
                .as_ref()
                .map(|part| part.transpose().scale(-T::one())),
        }
    }

    /// Multiply two matrices using the provider's real matrix products.
    ///
    /// # Panics
    /// Panics if the number of columns on the left differs from the number of rows on the right.
    pub fn mul_mat(&self, rhs: &Self) -> Self {
        let mut real = self.real.mul_mat(&rhs.real);
        let imaginary = match (&self.imaginary, &rhs.imaginary) {
            (None, None) => None,
            (Some(left), None) => Some(left.mul_mat(&rhs.real)),
            (None, Some(right)) => Some(self.real.mul_mat(right)),
            (Some(left), Some(right)) => {
                real = real - left.mul_mat(right);
                Some(left.mul_mat(&rhs.real) + self.real.mul_mat(right))
            }
        };
        Self { real, imaginary }
    }

    /// Form `self * self†`.
    pub fn gram(&self) -> Self {
        let mut gram = self.mul_mat(&self.adjoint());
        if let Some(imaginary) = &mut gram.imaginary {
            for i in 0..imaginary.rows() {
                imaginary.set(i, i, T::zero());
            }
        }
        gram
    }

    // Each complex entry becomes [a -b; b a]. The interleaved ordering
    // preserves lower triangular factors with real diagonals.
    fn real_embedding(&self) -> Option<Matrix<T, B>> {
        self.valid_lower_triangle().then_some(())?;
        let dimension = self.real.rows().checked_mul(2)?;
        dimension.checked_mul(dimension)?;
        Some(Matrix::from_vec(
            dimension,
            dimension,
            (0..dimension)
                .flat_map(|row| {
                    (0..dimension).map(move |col| {
                        let (re, im) = self.hermitian_entry(row / 2, col / 2);
                        match (row % 2, col % 2) {
                            (0, 1) => -im,
                            (1, 0) => im,
                            _ => re,
                        }
                    })
                })
                .collect(),
        ))
    }

    pub(super) fn embedded_cholesky_lower(&self) -> Option<Self> {
        let embedded = self.real_embedding()?;
        let lower = Matrix::<T, B>::from_storage(B::cholesky_lower(embedded.as_storage())?);
        Some(Self::from_complex_lower(self.real.rows(), |row, col| {
            let imaginary = if row == col {
                T::zero()
            } else {
                lower.get(2 * row + 1, 2 * col)
            };
            (lower.get(2 * row, 2 * col), imaginary)
        }))
    }

    /// Compute the lower Cholesky factor of a numerically positive-definite matrix.
    /// The lower triangle supplies the Hermitian input. Returns `None` on failure.
    pub fn cholesky_lower(&self) -> Option<Self> {
        if !self.valid_lower_triangle() {
            return None;
        }
        let factor = if self.imaginary.is_some() {
            B::hermitian_cholesky_lower(self)?
        } else {
            Self::from_real(Matrix::from_storage(B::cholesky_lower(
                self.real.as_storage(),
            )?))
        };
        for i in 0..self.real.rows() {
            let diagonal = factor.real.get(i, i);
            let input_diagonal = self.real.get(i, i);
            if diagonal <= T::zero()
                || !diagonal.is_finite()
                || diagonal / input_diagonal.sqrt() <= pivot_tolerance::<T>(i).sqrt()
            {
                return None;
            }
        }
        Some(factor)
    }

    /// Factor a Hermitian positive-semidefinite matrix, allowing zero pivots.
    /// The lower triangle supplies the input. Pivots within rounding error of
    /// zero can be truncated. Returns `None` if the matrix is numerically indefinite.
    pub fn semidefinite_cholesky_lower(&self) -> Option<Self> {
        B::semidefinite_cholesky_lower(self)
    }

    pub(super) fn valid_lower_triangle(&self) -> bool {
        self.real.rows() != 0
            && self.real.rows() == self.real.cols()
            && (0..self.real.rows()).all(|row| {
                (0..=row).all(|col| {
                    let (re, im) = self.get(row, col);
                    re.is_finite() && im.is_finite() && (row != col || im == T::zero())
                })
            })
    }

    pub(super) fn factor_lower(&self, semidefinite: bool) -> Option<Self> {
        self.valid_lower_triangle().then_some(())?;
        let order = self.real.rows();
        let mut lower = Self::zeros(order, order, self.imaginary.is_some());
        for row in 0..order {
            for col in 0..=row {
                let (mut real, mut imaginary) = self.get(row, col);
                let mut scale = real.abs() + imaginary.abs();
                for k in 0..col {
                    let (a, b) = lower.get(row, k);
                    let (c, d) = lower.get(col, k);
                    real = (-b).mul_add(d, (-a).mul_add(c, real));
                    imaginary = a.mul_add(d, (-b).mul_add(c, imaginary));
                    scale = scale + (a.abs() + b.abs()) * (c.abs() + d.abs());
                }
                if !real.is_finite() || !imaginary.is_finite() || !scale.is_finite() {
                    return None;
                }
                let tolerance = pivot_tolerance::<T>(col) * scale;
                let (re, im) = if row == col {
                    if real > tolerance {
                        (real.sqrt(), T::zero())
                    } else if semidefinite && real >= -tolerance {
                        (T::zero(), T::zero())
                    } else {
                        return None;
                    }
                } else {
                    let pivot = lower.real.get(col, col);
                    if pivot > T::zero() {
                        (real / pivot, imaginary / pivot)
                    } else if real.abs() <= tolerance && imaginary.abs() <= tolerance {
                        (T::zero(), T::zero())
                    } else {
                        return None;
                    }
                };
                if !re.is_finite() || !im.is_finite() {
                    return None;
                }
                lower.set(row, col, re, im);
            }
        }
        Some(lower)
    }
}

fn pivot_tolerance<T: RealScalar>(column: usize) -> T {
    T::literal(4.0 * column as f64) * T::epsilon()
}

impl<T: RealScalar, B: SymmetricEigen<T>> ComplexMatrix<T, B> {
    /// Compute the eigenvalues of a Hermitian matrix using its lower triangle.
    /// Returns `None` if the input or decomposition is invalid.
    pub fn hermitian_eigenvalues(&self) -> Option<Vector<T, B>> {
        if !self.valid_lower_triangle() {
            return None;
        }
        let eigenvalues = if self.imaginary.is_none() {
            B::symmetric_eigenvalues(self.real.as_storage())?
        } else {
            B::hermitian_eigenvalues(self)?
        };
        (B::vector_len(&eigenvalues) == self.real.rows() && B::vec_all_finite(&eigenvalues))
            .then(|| Vector::from_storage(eigenvalues))
    }

    pub(super) fn embedded_eigenvalues(&self) -> Option<B::VectorStorage> {
        let embedded = self.real_embedding()?;
        // The real representation repeats each eigenvalue twice. Sort before
        // pairing because providers need not use a common eigenvalue ordering.
        let mut values = B::vector_to_vec(&B::symmetric_eigenvalues(embedded.as_storage())?);
        if values.len() != embedded.rows() || values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        values.sort_unstable_by(T::total_cmp);
        Some(B::vector_from_vec(
            values
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    let half = T::literal(0.5);
                    half * pair[0] + half * pair[1]
                })
                .collect(),
        ))
    }

    pub(crate) fn spectral_block(&self) -> Option<SpectralBlock<T, B>> {
        let complex = self.imaginary.is_some();
        let embedding = if complex {
            Some(self.real_embedding()?)
        } else {
            None
        };
        let matrix = embedding.as_ref().unwrap_or(&self.real);
        let (values, vectors) = matrix.symmetric_eigen()?;
        (values.len() == matrix.rows()
            && (vectors.rows(), vectors.cols()) == (matrix.rows(), matrix.cols())
            && values.all_finite())
        .then_some(SpectralBlock {
            values,
            vectors,
            complex,
        })
    }
}

/// An orthogonal spectral decomposition of a real symmetric block or its Hermitian real lift.
pub struct SpectralBlock<T: RealScalar, B: LinearAlgebra<T>> {
    pub(crate) values: Vector<T, B>,
    vectors: Matrix<T, B>,
    complex: bool,
}

impl<T: RealScalar, B: LinearAlgebra<T>> SpectralBlock<T, B> {
    /// Reconstruct a block from new eigenvalues. For a complex block the input
    /// describes half the real embedding, so its trace equals the complex trace.
    pub(crate) fn reconstruct(self, weights: impl Iterator<Item = T>) -> ComplexMatrix<T, B> {
        let mut weighted = self.vectors.clone();
        for (col, value) in weights.enumerate() {
            for row in 0..weighted.rows() {
                weighted.set(row, col, weighted.get(row, col) * value);
            }
        }
        let real = weighted.mul_mat(&self.vectors.transpose());
        if !self.complex {
            return ComplexMatrix::from_real(real);
        }
        // Average with the conjugate copy in the real embedding before unpacking.
        // This preserves positivity even when roundoff splits paired eigenvalues.
        ComplexMatrix::from_complex_lower(real.rows() / 2, |row, col| {
            let (row, col) = (2 * row, 2 * col);
            (
                real.get(row, col) + real.get(row + 1, col + 1),
                if row == col {
                    T::zero()
                } else {
                    real.get(row + 1, col) - real.get(row, col + 1)
                },
            )
        })
    }
}

pub(super) fn cholesky_lower<T: RealScalar, B: LinearAlgebra<T>>(
    matrix: &B::MatrixStorage,
) -> Option<B::MatrixStorage> {
    let matrix = ComplexMatrix::<T, B>::from_real(Matrix::from_storage(matrix.clone()));
    matrix
        .factor_lower(false)
        .map(|factor| factor.real.into_storage())
}

#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub(crate) offset: usize,
    pub(crate) row: usize,
    pub(crate) col: usize,
    pub(crate) imaginary: bool,
}

impl Entry {
    pub(crate) const fn diagonal(self) -> bool {
        self.row == self.col
    }
}

/// Row-packed lower triangles. Complex off-diagonals use real and imaginary lanes.
#[derive(Clone, Debug)]
pub struct PackedSelfAdjoint {
    pub(crate) entries: Vec<Entry>,
    pub(crate) blocks: Vec<(usize, usize)>,
    complex: bool,
}

impl PackedSelfAdjoint {
    pub(crate) fn new(orders: &[usize], complex: bool) -> GaneshResult<Self> {
        let mut entries = Vec::new();
        let mut blocks = Vec::with_capacity(orders.len());
        let size_error = || GaneshError::ConfigError("matrix block geometry is too large".into());
        for &order in orders {
            let columns = order
                .checked_add(usize::from(!complex))
                .ok_or_else(size_error)?;
            let end = order.checked_mul(columns).ok_or_else(size_error)?;
            let size = if complex { end } else { end / 2 };
            entries.try_reserve(size).map_err(|_| size_error())?;
            let offset = entries.len();
            blocks.push((offset, order));
            for row in 0..order {
                for col in 0..=row {
                    let entry = Entry {
                        offset,
                        row,
                        col,
                        imaginary: false,
                    };
                    entries.push(entry);
                    if complex && row != col {
                        entries.push(Entry {
                            imaginary: true,
                            ..entry
                        });
                    }
                }
            }
        }
        Ok(Self {
            entries,
            blocks,
            complex,
        })
    }

    pub(crate) const fn is_complex(&self) -> bool {
        self.complex
    }

    const fn index(&self, offset: usize, row: usize, col: usize) -> usize {
        offset
            + if self.complex {
                row * row + 2 * col
            } else {
                row * (row + 1) / 2 + col
            }
    }

    pub(crate) const fn end(&self, offset: usize, order: usize) -> usize {
        self.index(offset, order - 1, order - 1) + 1
    }

    pub(crate) fn diagonal_indices(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let lanes = if self.complex { 2 } else { 1 };
        self.blocks.iter().flat_map(move |&(offset, order)| {
            (0..order).map(move |col| (self.index(offset, col, col), lanes * (order - col - 1)))
        })
    }

    pub(crate) fn unpack_block<T: RealScalar, B: LinearAlgebra<T>>(
        &self,
        offset: usize,
        order: usize,
        entries: &Vector<T, B>,
        unit: T,
    ) -> ComplexMatrix<T, B> {
        let mut block = ComplexMatrix::zeros(order, order, self.complex);
        for row in 0..order {
            for col in 0..=row {
                let i = self.index(offset, row, col);
                let real = entries.get(i) / unit;
                let imaginary = if self.complex && row != col {
                    entries.get(i + 1) / unit
                } else {
                    T::zero()
                };
                block.set(row, col, real, imaginary);
                block.set(col, row, real, -imaginary);
            }
        }
        block
    }

    pub(crate) fn append_lower<T: RealScalar, B: LinearAlgebra<T>>(
        &self,
        offset: usize,
        order: usize,
        block: &ComplexMatrix<T, B>,
        factor: &mut Vec<T>,
    ) {
        for entry in &self.entries[offset..self.end(offset, order)] {
            let (real, imaginary) = block.get(entry.row, entry.col);
            factor.push(if entry.imaginary { imaginary } else { real });
        }
    }

    // Sparse bilinear terms of a packed lower triangular Gram product.
    pub(crate) fn gram_terms<T: RealScalar>(
        &self,
        index: usize,
        mut add: impl FnMut(usize, usize, T),
    ) {
        let entry = self.entries[index];
        let left = self.index(entry.offset, entry.row, 0);
        let right = self.index(entry.offset, entry.col, 0);
        let one = T::one();
        if !self.complex {
            for k in 0..=entry.col {
                add(left + k, right + k, one);
            }
        } else {
            let diagonal = 2 * entry.col;
            // Each earlier column has two lanes. The final column pairs
            // with a real diagonal entry in the right row.
            if entry.imaginary {
                for k in (0..diagonal).step_by(2) {
                    add(left + k + 1, right + k, one);
                    add(left + k, right + k + 1, -one);
                }
                add(left + diagonal + 1, right + diagonal, one);
            } else {
                for k in (0..diagonal).step_by(2) {
                    add(left + k, right + k, one);
                    add(left + k + 1, right + k + 1, one);
                }
                add(left + diagonal, right + diagonal, one);
            }
        }
    }

    pub(crate) fn gram<T: RealScalar>(&self, factor: &[T]) -> Vec<T> {
        (0..self.entries.len())
            .map(|i| {
                let mut sum = T::zero();
                self.gram_terms(i, |left, right, sign: T| {
                    sum = (sign * factor[left]).mul_add(factor[right], sum);
                });
                sum
            })
            .collect()
    }
}
