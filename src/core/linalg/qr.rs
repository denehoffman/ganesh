use super::{LinearAlgebra, Matrix, NalgebraProvider, RealScalar, Vector};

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
        householder(&mut matrix, Some(&mut rhs), false);
        let mut solution = Vector::<T, Self>::zeros(cols);
        for row in (0..cols).rev() {
            let mut value = rhs.get(row);
            for col in row + 1..cols {
                value = (-matrix.get(row, col)).mul_add(solution.get(col), value);
            }
            value = value / matrix.get(row, row);
            if !value.is_finite() {
                return None;
            }
            solution.set(row, value);
        }
        Some(solution.into_storage())
    }

    /// Return the first `min(rows, cols)` diagonal entries of the column-pivoted QR factor.
    fn pivoted_qr_diagonal(matrix: Self::MatrixStorage) -> Self::VectorStorage {
        let mut matrix = Matrix::<T, Self>::from_storage(matrix);
        householder(&mut matrix, None, true);
        Self::vector_from_vec(
            (0..matrix.rows().min(matrix.cols()))
                .map(|i| matrix.get(i, i))
                .collect(),
        )
    }
}

impl<T: RealScalar + nalgebra::RealField> QrLeastSquares<T> for NalgebraProvider {
    fn qr_least_squares(
        matrix: Self::MatrixStorage,
        mut rhs: Self::VectorStorage,
    ) -> Option<Self::VectorStorage> {
        let (rows, cols) = matrix.shape();
        if rows < cols || rows != rhs.len() {
            return None;
        }
        let qr = matrix.qr();
        qr.q_tr_mul(&mut rhs);
        qr.r()
            .solve_upper_triangular(&rhs.rows(0, cols))
            .filter(Self::vec_all_finite)
    }

    fn pivoted_qr_diagonal(matrix: Self::MatrixStorage) -> Self::VectorStorage {
        let upper = matrix.col_piv_qr().r();
        Self::vector_from_vec(
            (0..upper.nrows().min(upper.ncols()))
                .map(|i| upper[(i, i)])
                .collect(),
        )
    }
}

#[cfg(feature = "backend-ndarray")]
impl<T> QrLeastSquares<T> for super::NdArrayProvider
where
    Self: LinearAlgebra<T>,
    T: RealScalar,
{
}

fn householder<T: RealScalar, B: LinearAlgebra<T>>(
    matrix: &mut Matrix<T, B>,
    mut rhs: Option<&mut Vector<T, B>>,
    pivot: bool,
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
        matrix.set(k, k, first + sign);
        for row in k + 1..rows {
            matrix.set(row, k, matrix.get(row, k) / norm);
        }
        let denominator = T::one() + first.abs();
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
            let dot = (k..rows).fold(T::zero(), |sum, row| {
                matrix.get(row, k).mul_add(rhs.get(row), sum)
            });
            let scale = -dot / denominator;
            for row in k..rows {
                rhs.set(row, scale.mul_add(matrix.get(row, k), rhs.get(row)));
            }
        }
        matrix.set(k, k, -sign * norm);
    }
}
