use super::{
    Determinant, LinearAlgebra, LinearSolve, LuSolver, PseudoInverse, QrLeastSquares, RealScalar,
    SymmetricEigen,
};
use ndarray::{Array1, Array2};
use ndarray_linalg::{
    Cholesky, Determinant as NdDeterminant, EigValsh, Eigh, Factorize, Inverse, LUFactorized,
    Lapack, Solve, UPLO,
};
use std::{
    fmt::{self, Debug},
    sync::Arc,
};

/// Ndarray `Array1`/`Array2` provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NdArrayProvider;

impl<T> LinearAlgebra<T> for NdArrayProvider
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    type VectorStorage = Array1<T>;
    type MatrixStorage = Array2<T>;

    fn vector_zeros(len: usize) -> Self::VectorStorage {
        Array1::zeros(len)
    }

    fn vector_from_vec(values: Vec<T>) -> Self::VectorStorage {
        Array1::from_vec(values)
    }

    fn vector_len(value: &Self::VectorStorage) -> usize {
        value.len()
    }

    fn vector_get(value: &Self::VectorStorage, index: usize) -> T {
        value[index]
    }

    fn vector_set(value: &mut Self::VectorStorage, index: usize, entry: T) {
        value[index] = entry;
    }

    fn vector_to_vec(value: &Self::VectorStorage) -> Vec<T> {
        value.iter().copied().collect()
    }

    #[inline]
    fn vector_as_slice(value: &Self::VectorStorage) -> Option<&[T]> {
        value.as_slice()
    }

    fn vec_add(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> Self::VectorStorage {
        lhs + rhs
    }

    fn vec_sub(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> Self::VectorStorage {
        lhs - rhs
    }

    fn vec_neg(value: &Self::VectorStorage) -> Self::VectorStorage {
        value.mapv(|entry| -entry)
    }

    fn vec_scale(value: &Self::VectorStorage, alpha: T) -> Self::VectorStorage {
        value.mapv(|entry| entry * alpha)
    }

    fn vec_add_scaled_mut(lhs: &mut Self::VectorStorage, rhs: &Self::VectorStorage, alpha: T) {
        ndarray::Zip::from(lhs)
            .and(rhs)
            .for_each(|entry, &other| *entry += other * alpha);
    }

    fn vec_scale_mut(value: &mut Self::VectorStorage, alpha: T) {
        value.mapv_inplace(|entry| entry * alpha);
    }

    fn vec_dot(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> T {
        lhs.dot(rhs)
    }

    fn vec_norm(value: &Self::VectorStorage) -> T {
        RealScalar::sqrt(value.dot(value))
    }

    fn vec_all_finite(value: &Self::VectorStorage) -> bool {
        value.iter().all(|entry| entry.is_finite())
    }

    fn matrix_zeros(rows: usize, cols: usize) -> Self::MatrixStorage {
        Array2::zeros((rows, cols))
    }

    fn matrix_identity(n: usize) -> Self::MatrixStorage {
        Array2::eye(n)
    }

    fn matrix_from_vec(rows: usize, cols: usize, values: Vec<T>) -> Self::MatrixStorage {
        assert_eq!(
            values.len(),
            rows.saturating_mul(cols),
            "matrix dimensions must match the number of row-major values"
        );
        let mut matrix = Array2::zeros((rows, cols));
        for (entry, value) in matrix.iter_mut().zip(values) {
            *entry = value;
        }
        matrix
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
        value.mapv(|entry| entry * alpha)
    }

    fn mat_transpose(value: &Self::MatrixStorage) -> Self::MatrixStorage {
        value.t().to_owned()
    }

    fn mat_mul(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage {
        lhs.dot(rhs)
    }

    fn cholesky_lower(matrix: &Self::MatrixStorage) -> Option<Self::MatrixStorage> {
        matrix.cholesky(UPLO::Lower).ok()
    }

    fn mat_vec(matrix: &Self::MatrixStorage, vector: &Self::VectorStorage) -> Self::VectorStorage {
        matrix.dot(vector)
    }

    fn mat_transpose_vec(
        matrix: &Self::MatrixStorage,
        vector: &Self::VectorStorage,
    ) -> Self::VectorStorage {
        matrix.t().dot(vector)
    }
}

struct NdArrayLuSolver<T: RealScalar>(Option<LUFactorized<ndarray::OwnedRepr<T>>>);

impl<T: RealScalar> Debug for NdArrayLuSolver<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NdArrayLuSolver")
            .field("factorized", &self.0.is_some())
            .finish_non_exhaustive()
    }
}

impl<T> LuSolver<T, NdArrayProvider> for NdArrayLuSolver<T>
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    fn solve(&self, rhs: &Array1<T>) -> Option<Array1<T>> {
        self.0.as_ref()?.solve(rhs).ok()
    }

    fn solve_matrix(&self, rhs: &Array2<T>) -> Option<Array2<T>> {
        let factorization = self.0.as_ref()?;
        let mut solved = NdArrayProvider::matrix_zeros(rhs.nrows(), rhs.ncols());
        for (mut output, input) in solved.columns_mut().into_iter().zip(rhs.columns()) {
            output.assign(&factorization.solve(&input.to_owned()).ok()?);
        }
        Some(solved)
    }
}

impl<T> LinearSolve<T> for NdArrayProvider
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    fn lu_factorize(matrix: &Self::MatrixStorage) -> Arc<dyn LuSolver<T, Self>> {
        Arc::new(NdArrayLuSolver(matrix.factorize().ok()))
    }

    fn lu_solve(
        matrix: &Self::MatrixStorage,
        rhs: &Self::VectorStorage,
    ) -> Option<Self::VectorStorage> {
        matrix.solve(rhs).ok()
    }

    fn lu_solve_matrix(
        matrix: &Self::MatrixStorage,
        rhs: &Self::MatrixStorage,
    ) -> Option<Self::MatrixStorage> {
        let mut solved = Self::matrix_zeros(matrix.ncols(), rhs.ncols());
        for col in 0..rhs.ncols() {
            let rhs_col = rhs.column(col).to_owned();
            let x_col = matrix.solve(&rhs_col).ok()?;
            solved.column_mut(col).assign(&x_col);
        }
        Some(solved)
    }

    fn lu_inverse(matrix: &Self::MatrixStorage) -> Option<Self::MatrixStorage> {
        matrix.inv().ok()
    }
}

impl<T> PseudoInverse<T> for NdArrayProvider
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    fn pseudo_inverse(_matrix: &Self::MatrixStorage, _epsilon: T) -> Option<Self::MatrixStorage> {
        None
    }
}

impl<T> Determinant<T> for NdArrayProvider
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    fn determinant(matrix: &Self::MatrixStorage) -> Option<T> {
        matrix.det().ok()
    }
}

impl<T> SymmetricEigen<T> for NdArrayProvider
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    fn symmetric_eigen(
        matrix: &Self::MatrixStorage,
    ) -> Option<(Self::VectorStorage, Self::MatrixStorage)> {
        matrix.clone().eigh(UPLO::Lower).ok()
    }

    fn symmetric_eigenvalues(matrix: &Self::MatrixStorage) -> Option<Self::VectorStorage> {
        matrix.eigvalsh(UPLO::Lower).ok()
    }
}

impl<T> QrLeastSquares<T> for NdArrayProvider
where
    Self: LinearAlgebra<T>,
    T: RealScalar,
{
}
