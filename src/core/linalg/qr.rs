use super::{LinearAlgebra, Matrix, RealScalar, Vector};
use crate::error::{GaneshError, GaneshResult};

/// Capability for solving dense least-squares systems and inspecting pivoted QR factors.
///
/// Providers may opt in with an empty implementation to use the generic Householder routines.
/// The operations consume their inputs so providers can reuse their storage.
pub trait QrLeastSquares<T: RealScalar>: LinearAlgebra<T> {
    /// Solve a full-column-rank least-squares system by QR. The matrix must have at least as many
    /// rows as columns and the right-hand side must have one entry per row.
    /// Returns `None` on a dimension mismatch or if a finite triangular solution cannot be computed.
    fn qr_least_squares(
        matrix: Self::MatrixStorage,
        rhs: Self::VectorStorage,
    ) -> Option<Self::VectorStorage> {
        let mut matrix = Matrix::<T, Self>::from_storage(matrix);
        let mut rhs = Vector::<T, Self>::from_storage(rhs);
        let (rows, cols) = (matrix.rows(), matrix.cols());
        if rows < cols || rows != rhs.len() {
            return None;
        }
        householder(&mut matrix, Some(&mut rhs), false, None);
        back_substitute(&matrix, &rhs).map(Vector::into_storage)
    }

    /// Return the first `min(rows, cols)` diagonal entries of the column-pivoted QR factor.
    fn pivoted_qr_diagonal(matrix: Self::MatrixStorage) -> Self::VectorStorage {
        let mut matrix = Matrix::<T, Self>::from_storage(matrix);
        householder(&mut matrix, None, true, None);
        Self::vector_from_vec(
            (0..matrix.rows().min(matrix.cols()))
                .map(|i| matrix.get(i, i))
                .collect(),
        )
    }
}

fn back_substitute<T: RealScalar, B: LinearAlgebra<T>>(
    matrix: &Matrix<T, B>,
    rhs: &Vector<T, B>,
) -> Option<Vector<T, B>> {
    let cols = matrix.cols();
    let mut solution = Vector::zeros(cols);
    for row in (0..cols).rev() {
        let mut value = rhs.get(row);
        for col in row + 1..cols {
            value = (-matrix.get(row, col)).mul_add(solution.get(col), value);
        }
        let value = value / matrix.get(row, row);
        if !value.is_finite() {
            return None;
        }
        solution.set(row, value);
    }
    Some(solution)
}

struct SavedReflectors<'a, T> {
    permutation: &'a mut [usize],
    heads: &'a mut [T],
}

fn householder<T: RealScalar, B: LinearAlgebra<T>>(
    matrix: &mut Matrix<T, B>,
    mut rhs: Option<&mut Vector<T, B>>,
    pivot: bool,
    mut saved: Option<SavedReflectors<'_, T>>,
) {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    for k in 0..rows.min(cols) {
        let norm_at = |col| {
            (k..rows)
                .map(|row| matrix.get(row, col))
                .fold(T::zero(), T::hypot)
        };
        let mut best = k;
        let mut norm = norm_at(k);
        if pivot {
            for col in k + 1..cols {
                let candidate = norm_at(col);
                if candidate > norm {
                    best = col;
                    norm = candidate;
                }
            }
        }
        if best != k {
            for row in 0..rows {
                let entry = matrix.get(row, k);
                matrix.set(row, k, matrix.get(row, best));
                matrix.set(row, best, entry);
            }
            if let Some(saved) = saved.as_mut() {
                saved.permutation.swap(k, best);
            }
        }
        if norm == T::zero() {
            continue;
        }
        // Use the current column as scratch space for a scaled reflector. Its first
        // entry has the same sign as the original, so constructing it avoids cancellation.
        let first = matrix.get(k, k) / norm;
        let sign = if first < T::zero() {
            -T::one()
        } else {
            T::one()
        };
        let head = first + sign;
        if let Some(saved) = saved.as_mut() {
            saved.heads[k] = head;
        }
        matrix.set(k, k, head);
        for row in k + 1..rows {
            matrix.set(row, k, matrix.get(row, k) / norm);
        }
        let denominator = head.abs();
        for col in k + 1..cols {
            let dot = (k..rows).fold(T::zero(), |sum, row| {
                matrix.get(row, k).mul_add(matrix.get(row, col), sum)
            });
            let scale = -dot / denominator;
            for row in k..rows {
                matrix.set(
                    row,
                    col,
                    scale.mul_add(matrix.get(row, k), matrix.get(row, col)),
                );
            }
        }
        if let Some(rhs) = rhs.as_deref_mut() {
            reflect_vector(matrix, rhs, k, head);
        }
        matrix.set(k, k, -sign * norm);
    }
}

fn reflect_vector<T: RealScalar, B: LinearAlgebra<T>>(
    matrix: &Matrix<T, B>,
    rhs: &mut Vector<T, B>,
    column: usize,
    head: T,
) {
    let first = head.mul_add(rhs.get(column), T::zero());
    let dot = (column + 1..matrix.rows()).fold(first, |sum, row| {
        matrix.get(row, column).mul_add(rhs.get(row), sum)
    });
    let scale = -dot / head.abs();
    rhs.set(column, scale.mul_add(head, rhs.get(column)));
    for row in column + 1..matrix.rows() {
        rhs.set(row, scale.mul_add(matrix.get(row, column), rhs.get(row)));
    }
}

/// Full-column-rank factorization of a column-scaled basis.
pub struct PivotedQr<T: RealScalar, B: LinearAlgebra<T>> {
    matrix: Matrix<T, B>,
    permutation: Vec<usize>,
    heads: Vec<T>,
    scales: Vec<T>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> PivotedQr<T, B> {
    pub(crate) fn factor(mut matrix: Matrix<T, B>, rhs: &mut Vector<T, B>) -> GaneshResult<Self> {
        let (rows, columns) = (matrix.rows(), matrix.cols());
        debug_assert!(columns > 0 && columns <= rows && rhs.len() == rows);
        let mut scales = Vec::with_capacity(columns);
        for col in 0..columns {
            let mut scale = T::zero();
            for row in 0..rows {
                let entry = matrix.get(row, col).abs();
                if !entry.is_finite() {
                    return Err(GaneshError::NumericalError(
                        "nonfinite variable projection basis".into(),
                    ));
                }
                if entry > scale {
                    scale = entry;
                }
            }
            if scale > T::zero() {
                for row in 0..rows {
                    matrix.set(row, col, matrix.get(row, col) / scale);
                }
            }
            scales.push(scale);
        }
        let mut permutation: Vec<_> = (0..columns).collect();
        let mut heads = vec![T::zero(); columns];
        householder(
            &mut matrix,
            Some(rhs),
            true,
            Some(SavedReflectors {
                permutation: &mut permutation,
                heads: &mut heads,
            }),
        );
        let tolerance = T::epsilon() * T::literal(rows as f64) * matrix.get(0, 0).abs();
        let rank = (0..columns)
            .filter(|&i| matrix.get(i, i).abs() > tolerance)
            .count();
        if rank < columns {
            return Err(GaneshError::RankDeficientLinearModel { rank, columns });
        }
        Ok(Self {
            matrix,
            permutation,
            heads,
            scales,
        })
    }

    pub(crate) fn coefficients(&self, transformed_rhs: &Vector<T, B>) -> Option<Vector<T, B>> {
        let solution = back_substitute(&self.matrix, transformed_rhs)?;
        let mut coefficients = Vector::zeros(solution.len());
        for (i, &original) in self.permutation.iter().enumerate() {
            coefficients.set(original, solution.get(i) / self.scales[original]);
        }
        coefficients.all_finite().then_some(coefficients)
    }

    pub(crate) fn residual(&self, mut transformed_rhs: Vector<T, B>) -> Vector<T, B> {
        for row in 0..transformed_rhs.len() {
            let value = if row < self.heads.len() {
                T::zero()
            } else {
                -transformed_rhs.get(row)
            };
            transformed_rhs.set(row, value);
        }
        self.apply_q(&mut transformed_rhs);
        transformed_rhs
    }

    pub(crate) fn residual_derivative(
        &self,
        coefficients: &Vector<T, B>,
        residual: &Vector<T, B>,
        derivative: &Matrix<T, B>,
    ) -> Vector<T, B> {
        let mut column = derivative.mul_vec(coefficients);
        for (k, &head) in self.heads.iter().enumerate() {
            reflect_vector(&self.matrix, &mut column, k, head);
        }
        // Q coordinates keep the orthogonal component of (dA)c in the tail.
        // The head solves R^T z = -P^T D^(-1) (dA)^T r, where D scales the basis.
        let correction = derivative.transpose_mul_vec(residual);
        for (k, &original) in self.permutation.iter().enumerate() {
            let mut value = -correction.get(original) / self.scales[original];
            for j in 0..k {
                value = (-self.matrix.get(j, k)).mul_add(column.get(j), value);
            }
            column.set(k, value / self.matrix.get(k, k));
        }
        self.apply_q(&mut column);
        column
    }

    fn apply_q(&self, vector: &mut Vector<T, B>) {
        for (k, &head) in self.heads.iter().enumerate().rev() {
            reflect_vector(&self.matrix, vector, k, head);
        }
    }
}
