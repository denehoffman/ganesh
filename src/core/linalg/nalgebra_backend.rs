use super::{
    ComplexMatrix, Determinant, LinearAlgebra, LinearSolve, LuSolver, PseudoInverse,
    QrLeastSquares, RealScalar, SymmetricEigen,
};
use nalgebra::{Complex, DMatrix, DVector, LU};
use std::sync::Arc;

/// Nalgebra dynamic vector/matrix provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NalgebraProvider;

fn hermitian<T: RealScalar + nalgebra::RealField>(
    matrix: &ComplexMatrix<T, NalgebraProvider>,
) -> Option<DMatrix<Complex<T>>> {
    matrix.valid_lower_triangle().then_some(())?;
    Some(DMatrix::from_fn(
        matrix.real().rows(),
        matrix.real().cols(),
        |row, col| {
            let (real, imaginary) = matrix.hermitian_entry(row, col);
            Complex::new(real, imaginary)
        },
    ))
}

impl<T: RealScalar + nalgebra::RealField> LinearAlgebra<T> for NalgebraProvider {
    type VectorStorage = DVector<T>;
    type MatrixStorage = DMatrix<T>;

    #[inline]
    fn vector_zeros(len: usize) -> Self::VectorStorage {
        DVector::from_element(len, <T as RealScalar>::zero())
    }

    #[inline]
    fn vector_from_vec(values: Vec<T>) -> Self::VectorStorage {
        DVector::from_vec(values)
    }

    #[inline]
    fn vector_len(value: &Self::VectorStorage) -> usize {
        value.len()
    }

    #[inline]
    fn vector_get(value: &Self::VectorStorage, index: usize) -> T {
        value[index]
    }

    #[inline]
    fn vector_set(value: &mut Self::VectorStorage, index: usize, entry: T) {
        value[index] = entry;
    }

    #[inline]
    fn vector_to_vec(value: &Self::VectorStorage) -> Vec<T> {
        value.iter().copied().collect()
    }

    #[inline]
    fn vector_as_slice(value: &Self::VectorStorage) -> Option<&[T]> {
        Some(value.as_slice())
    }

    #[inline]
    fn vec_add(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> Self::VectorStorage {
        lhs + rhs
    }

    #[inline]
    fn vec_sub(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> Self::VectorStorage {
        lhs - rhs
    }

    #[inline]
    fn vec_neg(value: &Self::VectorStorage) -> Self::VectorStorage {
        -value
    }

    #[inline]
    fn vec_scale(value: &Self::VectorStorage, alpha: T) -> Self::VectorStorage {
        value * alpha
    }

    #[inline]
    fn vec_add_scaled(
        lhs: &Self::VectorStorage,
        rhs: &Self::VectorStorage,
        alpha: T,
    ) -> Self::VectorStorage {
        let mut result = lhs.clone();
        result.axpy(alpha, rhs, <T as RealScalar>::one());
        result
    }

    #[inline]
    fn vec_add_scaled_mut(lhs: &mut Self::VectorStorage, rhs: &Self::VectorStorage, alpha: T) {
        lhs.axpy(alpha, rhs, <T as RealScalar>::one());
    }

    #[inline]
    fn vec_scale_mut(value: &mut Self::VectorStorage, alpha: T) {
        value.scale_mut(alpha);
    }

    #[inline]
    fn vec_dot(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> T {
        lhs.dot(rhs)
    }

    #[inline]
    fn vec_norm(value: &Self::VectorStorage) -> T {
        value.norm()
    }

    #[inline]
    fn vec_all_finite(value: &Self::VectorStorage) -> bool {
        value.iter().all(|entry| entry.is_finite())
    }

    fn matrix_zeros(rows: usize, cols: usize) -> Self::MatrixStorage {
        DMatrix::from_element(rows, cols, <T as RealScalar>::zero())
    }

    fn matrix_identity(n: usize) -> Self::MatrixStorage {
        DMatrix::identity(n, n)
    }

    fn matrix_from_vec(rows: usize, cols: usize, values: Vec<T>) -> Self::MatrixStorage {
        DMatrix::from_row_slice(rows, cols, &values)
    }

    fn matrix_rows(value: &Self::MatrixStorage) -> usize {
        value.nrows()
    }

    fn matrix_cols(value: &Self::MatrixStorage) -> usize {
        value.ncols()
    }

    fn matrix_get(value: &Self::MatrixStorage, row: usize, col: usize) -> T {
        value[(row, col)]
    }

    fn matrix_set(value: &mut Self::MatrixStorage, row: usize, col: usize, entry: T) {
        value[(row, col)] = entry;
    }

    fn mat_add(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage {
        lhs + rhs
    }

    fn mat_sub(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage {
        lhs - rhs
    }

    fn mat_scale(value: &Self::MatrixStorage, alpha: T) -> Self::MatrixStorage {
        value * alpha
    }

    fn mat_transpose(value: &Self::MatrixStorage) -> Self::MatrixStorage {
        value.transpose()
    }

    fn mat_mul(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage {
        lhs * rhs
    }

    fn cholesky_lower(matrix: &Self::MatrixStorage) -> Option<Self::MatrixStorage> {
        matrix.is_square().then_some(())?;
        matrix.clone().cholesky().map(nalgebra::Cholesky::unpack)
    }

    fn hermitian_cholesky_lower(matrix: &ComplexMatrix<T, Self>) -> Option<ComplexMatrix<T, Self>> {
        let lower = hermitian(matrix)?.cholesky()?.unpack();
        Some(ComplexMatrix::from_complex_lower(
            lower.nrows(),
            |row, col| {
                let entry = lower[(row, col)];
                (entry.re, entry.im)
            },
        ))
    }

    fn mat_vec(matrix: &Self::MatrixStorage, vector: &Self::VectorStorage) -> Self::VectorStorage {
        matrix * vector
    }

    fn mat_transpose_vec(
        matrix: &Self::MatrixStorage,
        vector: &Self::VectorStorage,
    ) -> Self::VectorStorage {
        matrix.tr_mul(vector)
    }
}

impl<T: RealScalar + nalgebra::RealField> LuSolver<T, NalgebraProvider>
    for LU<T, nalgebra::Dyn, nalgebra::Dyn>
{
    fn solve(&self, rhs: &DVector<T>) -> Option<DVector<T>> {
        self.solve(rhs)
    }

    fn solve_matrix(&self, rhs: &DMatrix<T>) -> Option<DMatrix<T>> {
        self.solve(rhs)
    }
}

impl<T: RealScalar + nalgebra::RealField> LinearSolve<T> for NalgebraProvider {
    fn lu_factorize(matrix: &Self::MatrixStorage) -> Arc<dyn LuSolver<T, Self>> {
        Arc::new(LU::new(matrix.clone()))
    }

    fn lu_solve(
        matrix: &Self::MatrixStorage,
        rhs: &Self::VectorStorage,
    ) -> Option<Self::VectorStorage> {
        LU::new(matrix.clone()).solve(rhs)
    }

    fn lu_solve_matrix(
        matrix: &Self::MatrixStorage,
        rhs: &Self::MatrixStorage,
    ) -> Option<Self::MatrixStorage> {
        LU::new(matrix.clone()).solve(rhs)
    }

    fn lu_inverse(matrix: &Self::MatrixStorage) -> Option<Self::MatrixStorage> {
        LU::new(matrix.clone()).try_inverse()
    }
}

impl<T: RealScalar + nalgebra::RealField> PseudoInverse<T> for NalgebraProvider {
    fn pseudo_inverse(matrix: &Self::MatrixStorage, epsilon: T) -> Option<Self::MatrixStorage> {
        matrix.clone().pseudo_inverse(epsilon).ok()
    }
}

impl<T: RealScalar + nalgebra::RealField> Determinant<T> for NalgebraProvider {
    fn determinant(matrix: &Self::MatrixStorage) -> Option<T> {
        matrix.is_square().then(|| matrix.clone().determinant())
    }
}

impl<T: RealScalar + nalgebra::RealField> SymmetricEigen<T> for NalgebraProvider {
    fn symmetric_eigen(
        matrix: &Self::MatrixStorage,
    ) -> Option<(Self::VectorStorage, Self::MatrixStorage)> {
        if !matrix.is_square() {
            return None;
        }
        let decomposition = nalgebra::linalg::SymmetricEigen::new(matrix.clone());
        Some((decomposition.eigenvalues, decomposition.eigenvectors))
    }

    fn symmetric_eigenvalues(matrix: &Self::MatrixStorage) -> Option<Self::VectorStorage> {
        matrix.is_square().then(|| matrix.symmetric_eigenvalues())
    }

    fn hermitian_eigenvalues(matrix: &ComplexMatrix<T, Self>) -> Option<Self::VectorStorage> {
        Some(hermitian(matrix)?.symmetric_eigenvalues())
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

#[cfg(test)]
mod tests {
    use super::NalgebraProvider;
    use crate::Matrix;

    #[test]
    fn nalgebra_pseudo_inverse_contract() {
        let singular = Matrix::<f64, NalgebraProvider>::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]);
        let Some(pseudo_inverse) = singular.pseudo_inverse(f64::EPSILON.cbrt()) else {
            panic!("pseudoinverse");
        };
        assert_eq!(pseudo_inverse.rows(), 2);
        assert_eq!(pseudo_inverse.cols(), 2);
    }
}
