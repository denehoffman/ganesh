use faer::{linalg::solvers::SolveLstsq, MatMut, MatRef};
use ganesh::{LinearAlgebra, NalgebraProvider, QrLeastSquares};
use nalgebra::{DMatrix, DVector};

/// Bench-only provider that changes the QR kernels while preserving ganesh's nalgebra storage.
#[derive(Debug, Clone)]
pub struct FaerQr;

macro_rules! delegate_storage_operations {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
        $(
            fn $name($($arg: $ty),*) $(-> $ret)? {
                <NalgebraProvider as LinearAlgebra<f64>>::$name($($arg),*)
            }
        )*
    };
}

impl LinearAlgebra<f64> for FaerQr {
    type VectorStorage = DVector<f64>;
    type MatrixStorage = DMatrix<f64>;

    delegate_storage_operations! {
        fn vector_zeros(len: usize) -> DVector<f64>;
        fn vector_from_vec(values: Vec<f64>) -> DVector<f64>;
        fn vector_len(value: &DVector<f64>) -> usize;
        fn vector_get(value: &DVector<f64>, index: usize) -> f64;
        fn vector_set(value: &mut DVector<f64>, index: usize, entry: f64);
        fn vector_to_vec(value: &DVector<f64>) -> Vec<f64>;
        fn vector_as_slice(value: &DVector<f64>) -> Option<&[f64]>;
        fn vec_add(lhs: &DVector<f64>, rhs: &DVector<f64>) -> DVector<f64>;
        fn vec_sub(lhs: &DVector<f64>, rhs: &DVector<f64>) -> DVector<f64>;
        fn vec_neg(value: &DVector<f64>) -> DVector<f64>;
        fn vec_scale(value: &DVector<f64>, alpha: f64) -> DVector<f64>;
        fn vec_add_scaled(lhs: &DVector<f64>, rhs: &DVector<f64>, alpha: f64) -> DVector<f64>;
        fn vec_add_scaled_mut(lhs: &mut DVector<f64>, rhs: &DVector<f64>, alpha: f64);
        fn vec_scale_mut(value: &mut DVector<f64>, alpha: f64);
        fn vec_dot(lhs: &DVector<f64>, rhs: &DVector<f64>) -> f64;
        fn vec_norm(value: &DVector<f64>) -> f64;
        fn vec_all_finite(value: &DVector<f64>) -> bool;
        fn matrix_zeros(rows: usize, cols: usize) -> DMatrix<f64>;
        fn matrix_identity(n: usize) -> DMatrix<f64>;
        fn matrix_from_vec(rows: usize, cols: usize, values: Vec<f64>) -> DMatrix<f64>;
        fn matrix_rows(value: &DMatrix<f64>) -> usize;
        fn matrix_cols(value: &DMatrix<f64>) -> usize;
        fn matrix_get(value: &DMatrix<f64>, row: usize, col: usize) -> f64;
        fn matrix_set(value: &mut DMatrix<f64>, row: usize, col: usize, entry: f64);
        fn mat_add(lhs: &DMatrix<f64>, rhs: &DMatrix<f64>) -> DMatrix<f64>;
        fn mat_sub(lhs: &DMatrix<f64>, rhs: &DMatrix<f64>) -> DMatrix<f64>;
        fn mat_scale(value: &DMatrix<f64>, alpha: f64) -> DMatrix<f64>;
        fn mat_transpose(value: &DMatrix<f64>) -> DMatrix<f64>;
        fn mat_mul(lhs: &DMatrix<f64>, rhs: &DMatrix<f64>) -> DMatrix<f64>;
        fn mat_vec(matrix: &DMatrix<f64>, vector: &DVector<f64>) -> DVector<f64>;
        fn mat_transpose_vec(matrix: &DMatrix<f64>, vector: &DVector<f64>) -> DVector<f64>;
    }
}

pub fn matrix_view(matrix: &DMatrix<f64>) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(matrix.as_slice(), matrix.nrows(), matrix.ncols())
}

impl QrLeastSquares<f64> for FaerQr {
    fn qr_least_squares(matrix: DMatrix<f64>, mut rhs: DVector<f64>) -> Option<DVector<f64>> {
        let (rows, cols) = matrix.shape();
        if rows < cols || rows != rhs.len() {
            return None;
        }
        let factor = matrix_view(&matrix).qr();
        factor.solve_lstsq_in_place(MatMut::from_column_major_slice_mut(
            rhs.as_mut_slice(),
            rows,
            1,
        ));
        rhs.resize_vertically_mut(cols, 0.0);
        Self::vec_all_finite(&rhs).then_some(rhs)
    }

    fn pivoted_qr_diagonal(matrix: DMatrix<f64>) -> DVector<f64> {
        let factor = matrix_view(&matrix).col_piv_qr();
        let r = factor.R();
        DVector::from_iterator(
            r.nrows().min(r.ncols()),
            (0..r.nrows().min(r.ncols())).map(|i| r[(i, i)]),
        )
    }
}
