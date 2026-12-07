use super::{
    ComplexMatrix, Determinant, LinearAlgebra, LinearSolve, LuSolver, PseudoInverse,
    QrLeastSquares, RealScalar, SymmetricEigen,
};
use faer::{
    complex::Complex,
    dyn_stack::{MemBuffer, MemStack},
    linalg::{
        solvers::{DenseSolveCore, PartialPivLu, Solve, SolveLstsq},
        svd::{pseudoinverse_from_svd_scratch, pseudoinverse_from_svd_with_tolerance},
    },
    traits::RealField,
    Col, Mat, Scale, Side,
};
use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};
use std::sync::Arc;

/// Dense backend with native [`faer`] storage and kernels.
///
/// This provider is available with the `backend-faer` feature. It supports `f32` and
/// `f64` and implements the capabilities used by ganesh's generic Rust algorithms.
///
/// ```
/// use ganesh::{
///     algorithms::gradient::LBFGSB,
///     test_functions::Rosenbrock,
///     traits::Algorithm,
///     FaerProvider,
/// };
///
/// let fit = LBFGSB::<f64, FaerProvider>::default()
///     .process_default(&Rosenbrock { n: 2 }, &(), [-1.2, 1.0])?;
/// assert!(fit.fx < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaerProvider;

fn hermitian<T: RealScalar + RealField>(
    matrix: &ComplexMatrix<T, FaerProvider>,
) -> Option<Mat<Complex<T>>> {
    matrix.valid_lower_triangle().then_some(())?;
    Some(Mat::from_fn(
        matrix.real().rows(),
        matrix.real().cols(),
        |row, col| {
            let (real, imaginary) = matrix.hermitian_entry(row, col);
            Complex::new(real, imaginary)
        },
    ))
}

/// Native faer column storage with Serde support for checkpoints and summaries.
#[derive(Clone, Debug, PartialEq)]
pub struct FaerVectorStorage<T>(pub Col<T>);

impl<T: Serialize> Serialize for FaerVectorStorage<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter())
    }
}

impl<'de, T: Copy + Deserialize<'de>> Deserialize<'de> for FaerVectorStorage<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let entries = Vec::<T>::deserialize(deserializer)?;
        Ok(Self(Col::from_fn(entries.len(), |i| entries[i])))
    }
}

/// Native faer matrix storage with Serde support for checkpoints and summaries.
#[derive(Clone, Debug, PartialEq)]
pub struct FaerMatrixStorage<T>(pub Mat<T>);

struct ColumnMajorEntries<'a, T>(&'a Mat<T>);

impl<T: Serialize> Serialize for ColumnMajorEntries<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let matrix = self.0.as_ref();
        serializer.collect_seq((0..matrix.ncols()).flat_map(|col| matrix.col(col).iter()))
    }
}

impl<T: Serialize> Serialize for FaerMatrixStorage<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (self.0.nrows(), self.0.ncols(), ColumnMajorEntries(&self.0)).serialize(serializer)
    }
}

impl<'de, T: Copy + Deserialize<'de>> Deserialize<'de> for FaerMatrixStorage<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (rows, cols, entries) = <(usize, usize, Vec<T>)>::deserialize(deserializer)?;
        if rows.checked_mul(cols) != Some(entries.len()) {
            return Err(D::Error::custom(
                "faer matrix shape does not match the entries",
            ));
        }
        let mut matrix = Mat::new();
        matrix.try_reserve(rows, cols).map_err(|error| {
            D::Error::custom(format_args!("could not allocate faer matrix: {error:?}"))
        })?;
        matrix.resize_with(rows, cols, |row, col| entries[col * rows + row]);
        Ok(Self(matrix))
    }
}

impl<T: RealScalar + RealField> LinearAlgebra<T> for FaerProvider {
    type VectorStorage = FaerVectorStorage<T>;
    type MatrixStorage = FaerMatrixStorage<T>;

    fn vector_zeros(len: usize) -> Self::VectorStorage {
        FaerVectorStorage(Col::zeros(len))
    }

    fn vector_from_vec(values: Vec<T>) -> Self::VectorStorage {
        FaerVectorStorage(Col::from_fn(values.len(), |i| values[i]))
    }

    fn vector_len(value: &Self::VectorStorage) -> usize {
        value.0.nrows()
    }

    fn vector_get(value: &Self::VectorStorage, index: usize) -> T {
        value.0[index]
    }

    fn vector_set(value: &mut Self::VectorStorage, index: usize, entry: T) {
        value.0[index] = entry;
    }

    fn vector_to_vec(value: &Self::VectorStorage) -> Vec<T> {
        value.0.iter().copied().collect()
    }

    fn vector_as_slice(value: &Self::VectorStorage) -> Option<&[T]> {
        value
            .0
            .as_ref()
            .try_as_col_major()
            .map(|col| col.as_slice())
    }

    fn vec_add(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> Self::VectorStorage {
        FaerVectorStorage(&lhs.0 + &rhs.0)
    }

    fn vec_sub(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> Self::VectorStorage {
        FaerVectorStorage(&lhs.0 - &rhs.0)
    }

    fn vec_neg(value: &Self::VectorStorage) -> Self::VectorStorage {
        FaerVectorStorage(-&value.0)
    }

    fn vec_scale(value: &Self::VectorStorage, alpha: T) -> Self::VectorStorage {
        FaerVectorStorage(Scale(alpha) * &value.0)
    }

    fn vec_add_scaled(
        lhs: &Self::VectorStorage,
        rhs: &Self::VectorStorage,
        alpha: T,
    ) -> Self::VectorStorage {
        assert_eq!(lhs.0.nrows(), rhs.0.nrows());
        FaerVectorStorage(Col::from_fn(lhs.0.nrows(), |i| {
            rhs.0[i].mul_add(alpha, lhs.0[i])
        }))
    }

    fn vec_add_scaled_mut(lhs: &mut Self::VectorStorage, rhs: &Self::VectorStorage, alpha: T) {
        assert_eq!(lhs.0.nrows(), rhs.0.nrows());
        for (lhs, &rhs) in lhs.0.iter_mut().zip(rhs.0.iter()) {
            *lhs = rhs.mul_add(alpha, *lhs);
        }
    }

    fn vec_scale_mut(value: &mut Self::VectorStorage, alpha: T) {
        for entry in value.0.iter_mut() {
            *entry *= alpha;
        }
    }

    fn vec_dot(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> T {
        lhs.0.transpose() * &rhs.0
    }

    fn vec_norm(value: &Self::VectorStorage) -> T {
        value.0.norm_l2()
    }

    fn vec_all_finite(value: &Self::VectorStorage) -> bool {
        value.0.is_all_finite()
    }

    fn matrix_zeros(rows: usize, cols: usize) -> Self::MatrixStorage {
        FaerMatrixStorage(Mat::zeros(rows, cols))
    }

    fn matrix_identity(n: usize) -> Self::MatrixStorage {
        FaerMatrixStorage(Mat::identity(n, n))
    }

    fn matrix_from_vec(rows: usize, cols: usize, values: Vec<T>) -> Self::MatrixStorage {
        assert_eq!(rows.checked_mul(cols), Some(values.len()));
        FaerMatrixStorage(Mat::from_fn(rows, cols, |i, j| values[i * cols + j]))
    }

    fn matrix_rows(value: &Self::MatrixStorage) -> usize {
        value.0.nrows()
    }

    fn matrix_cols(value: &Self::MatrixStorage) -> usize {
        value.0.ncols()
    }

    fn matrix_get(value: &Self::MatrixStorage, row: usize, col: usize) -> T {
        value.0[(row, col)]
    }

    fn matrix_set(value: &mut Self::MatrixStorage, row: usize, col: usize, entry: T) {
        value.0[(row, col)] = entry;
    }

    fn mat_add(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage {
        FaerMatrixStorage(&lhs.0 + &rhs.0)
    }

    fn mat_sub(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage {
        FaerMatrixStorage(&lhs.0 - &rhs.0)
    }

    fn mat_scale(value: &Self::MatrixStorage, alpha: T) -> Self::MatrixStorage {
        FaerMatrixStorage(Scale(alpha) * &value.0)
    }

    fn mat_transpose(value: &Self::MatrixStorage) -> Self::MatrixStorage {
        FaerMatrixStorage(value.0.transpose().to_owned())
    }

    fn mat_mul(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage {
        FaerMatrixStorage(&lhs.0 * &rhs.0)
    }

    fn cholesky_lower(matrix: &Self::MatrixStorage) -> Option<Self::MatrixStorage> {
        let matrix = &matrix.0;
        if matrix.nrows() != matrix.ncols() || !matrix.is_all_finite() {
            return None;
        }
        Some(FaerMatrixStorage(
            matrix.llt(Side::Lower).ok()?.L().to_owned(),
        ))
    }

    fn hermitian_cholesky_lower(matrix: &ComplexMatrix<T, Self>) -> Option<ComplexMatrix<T, Self>> {
        let decomposition = hermitian(matrix)?.llt(Side::Lower).ok()?;
        let lower = decomposition.L();
        Some(ComplexMatrix::from_complex_lower(
            lower.nrows(),
            |row, col| {
                let entry = lower[(row, col)];
                (entry.re, entry.im)
            },
        ))
    }

    fn mat_vec(matrix: &Self::MatrixStorage, vector: &Self::VectorStorage) -> Self::VectorStorage {
        FaerVectorStorage(&matrix.0 * &vector.0)
    }

    fn mat_transpose_vec(
        matrix: &Self::MatrixStorage,
        vector: &Self::VectorStorage,
    ) -> Self::VectorStorage {
        FaerVectorStorage(matrix.0.transpose() * &vector.0)
    }
}

#[derive(Debug)]
struct FaerLu<T>(Option<PartialPivLu<T>>);

impl<T: RealScalar + RealField> FaerLu<T> {
    fn new(matrix: &Mat<T>) -> Self {
        if matrix.nrows() != matrix.ncols() || !matrix.is_all_finite() {
            return Self(None);
        }
        let lu = matrix.partial_piv_lu();
        let valid = lu
            .U()
            .diagonal()
            .column_vector()
            .iter()
            .all(|&entry| entry != <T as RealScalar>::zero() && entry.is_finite());
        Self(valid.then_some(lu))
    }
}

impl<T: RealScalar + RealField> LuSolver<T, FaerProvider> for FaerLu<T> {
    fn solve(&self, rhs: &FaerVectorStorage<T>) -> Option<FaerVectorStorage<T>> {
        let lu = self.0.as_ref()?;
        if rhs.0.nrows() != lu.U().nrows() {
            return None;
        }
        let result = lu.solve(rhs.0.as_ref());
        result.is_all_finite().then_some(FaerVectorStorage(result))
    }

    fn solve_matrix(&self, rhs: &FaerMatrixStorage<T>) -> Option<FaerMatrixStorage<T>> {
        let lu = self.0.as_ref()?;
        if rhs.0.nrows() != lu.U().nrows() {
            return None;
        }
        let result = lu.solve(rhs.0.as_ref());
        result.is_all_finite().then_some(FaerMatrixStorage(result))
    }
}

impl<T: RealScalar + RealField> LinearSolve<T> for FaerProvider {
    fn lu_factorize(matrix: &Self::MatrixStorage) -> Arc<dyn LuSolver<T, Self>> {
        Arc::new(FaerLu::new(&matrix.0))
    }

    fn lu_solve(
        matrix: &Self::MatrixStorage,
        rhs: &Self::VectorStorage,
    ) -> Option<Self::VectorStorage> {
        FaerLu::new(&matrix.0).solve(rhs)
    }

    fn lu_solve_matrix(
        matrix: &Self::MatrixStorage,
        rhs: &Self::MatrixStorage,
    ) -> Option<Self::MatrixStorage> {
        FaerLu::new(&matrix.0).solve_matrix(rhs)
    }

    fn lu_inverse(matrix: &Self::MatrixStorage) -> Option<Self::MatrixStorage> {
        let result = FaerLu::new(&matrix.0).0?.inverse();
        result.is_all_finite().then_some(FaerMatrixStorage(result))
    }
}

impl<T: RealScalar + RealField> PseudoInverse<T> for FaerProvider {
    fn pseudo_inverse(matrix: &Self::MatrixStorage, epsilon: T) -> Option<Self::MatrixStorage> {
        let zero = <T as RealScalar>::zero();
        if epsilon < zero || !epsilon.is_finite() || !matrix.0.is_all_finite() {
            return None;
        }
        let (rows, cols) = matrix.0.shape();
        let decomposition = matrix.0.thin_svd().ok()?;
        let mut inverse = Mat::zeros(cols, rows);
        let parallelism = faer::get_global_parallelism();
        let mut scratch =
            MemBuffer::new(pseudoinverse_from_svd_scratch::<T>(rows, cols, parallelism));
        pseudoinverse_from_svd_with_tolerance::<T>(
            inverse.as_mut(),
            decomposition.S(),
            decomposition.U(),
            decomposition.V(),
            epsilon,
            zero,
            parallelism,
            MemStack::new(&mut scratch),
        );
        inverse
            .is_all_finite()
            .then_some(FaerMatrixStorage(inverse))
    }
}

impl<T: RealScalar + RealField> Determinant<T> for FaerProvider {
    fn determinant(matrix: &Self::MatrixStorage) -> Option<T> {
        (matrix.0.nrows() == matrix.0.ncols() && matrix.0.is_all_finite())
            .then(|| matrix.0.determinant())
    }
}

impl<T: RealScalar + RealField> SymmetricEigen<T> for FaerProvider {
    fn symmetric_eigen(
        matrix: &Self::MatrixStorage,
    ) -> Option<(Self::VectorStorage, Self::MatrixStorage)> {
        if matrix.0.nrows() != matrix.0.ncols() || !matrix.0.is_all_finite() {
            return None;
        }
        let decomposition = matrix.0.self_adjoint_eigen(Side::Lower).ok()?;
        Some((
            FaerVectorStorage(decomposition.S().column_vector().to_owned()),
            FaerMatrixStorage(decomposition.U().to_owned()),
        ))
    }

    fn symmetric_eigenvalues(matrix: &Self::MatrixStorage) -> Option<Self::VectorStorage> {
        let matrix = &matrix.0;
        if matrix.nrows() != matrix.ncols() || !matrix.is_all_finite() {
            return None;
        }
        matrix
            .self_adjoint_eigenvalues(Side::Lower)
            .ok()
            .map(Self::vector_from_vec)
    }

    fn hermitian_eigenvalues(matrix: &ComplexMatrix<T, Self>) -> Option<Self::VectorStorage> {
        hermitian(matrix)?
            .self_adjoint_eigenvalues(Side::Lower)
            .ok()
            .map(Self::vector_from_vec)
    }
}

impl<T: RealScalar + RealField> QrLeastSquares<T> for FaerProvider {
    fn qr_least_squares(
        matrix: Self::MatrixStorage,
        mut rhs: Self::VectorStorage,
    ) -> Option<Self::VectorStorage> {
        let (rows, cols) = matrix.0.shape();
        if rows < cols || rows != rhs.0.nrows() || !matrix.0.is_all_finite() {
            return None;
        }
        matrix.0.qr().solve_lstsq_in_place(rhs.0.as_mut());
        rhs.0.truncate(cols);
        rhs.0.is_all_finite().then_some(rhs)
    }

    fn pivoted_qr_diagonal(matrix: Self::MatrixStorage) -> Self::VectorStorage {
        let decomposition = matrix.0.col_piv_qr();
        FaerVectorStorage(decomposition.R().diagonal().column_vector().to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::FaerProvider;
    use crate::{Matrix, RealScalar, Vector};

    fn check_decompositions<T: RealScalar>(tolerance: T)
    where
        FaerProvider: super::PseudoInverse<T> + super::SymmetricEigen<T>,
    {
        let matrix = Matrix::<T, FaerProvider>::from_vec(
            2,
            3,
            [1.0, 2.0, 3.0, 2.0, 4.0, 6.0].map(T::literal).into(),
        );
        let inverse = matrix.pseudo_inverse(tolerance).unwrap();
        assert_eq!((inverse.rows(), inverse.cols()), (3, 2));
        for row in 0..3 {
            for col in 0..2 {
                let expected = matrix.get(col, row) / T::literal(70.0);
                assert!((inverse.get(row, col) - expected).abs() < tolerance);
            }
        }
        assert!(matrix.pseudo_inverse(-tolerance).is_none());

        let symmetric =
            Matrix::<T, FaerProvider>::from_vec(2, 2, [2.0, 1.0, 1.0, 2.0].map(T::literal).into());
        let (values, vectors) = symmetric.symmetric_eigen().unwrap();
        for col in 0..2 {
            let vector: Vector<T, FaerProvider> = [vectors.get(0, col), vectors.get(1, col)].into();
            let residual = &symmetric * &vector - &vector * values.get(col);
            assert!(residual.norm() < tolerance);
            assert!((vector.norm() - T::one()).abs() < tolerance);
        }
        assert!(matrix.symmetric_eigen().is_none());
    }

    #[test]
    fn faer_decompositions_support_both_precisions() {
        check_decompositions::<f32>(1e-5);
        check_decompositions::<f64>(1e-12);
    }

    #[test]
    fn faer_storage_serializes_with_shape_and_column_order() {
        for (rows, cols, values) in [(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), (0, 3, vec![])] {
            let matrix = Matrix::<f64, FaerProvider>::from_vec(rows, cols, values);
            let json = serde_json::to_string(&matrix).unwrap();
            let decoded = serde_json::from_str::<Matrix<f64, FaerProvider>>(&json).unwrap();
            assert_eq!(decoded, matrix);
            assert_eq!((decoded.rows(), decoded.cols()), (rows, cols));
        }
        assert!(serde_json::from_str::<Matrix<f64, FaerProvider>>("[2, 3, [1.0]]").is_err());
        let invalid_capacity = format!("[{}, 0, []]", usize::MAX);
        assert!(serde_json::from_str::<Matrix<f64, FaerProvider>>(&invalid_capacity).is_err());
    }
}
