//! Linear algebra provider wrappers and implementations.

use crate::core::RealScalar;
use nalgebra::{DMatrix, DVector, LU};
#[cfg(feature = "backend-ndarray")]
use ndarray::{Array1, Array2};
#[cfg(feature = "backend-ndarray")]
use ndarray_linalg::{
    Determinant as NdDeterminant, Eigh, Factorize, Inverse, LUFactorized, Lapack, Solve, UPLO,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt::{self, Debug};
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::Arc;

mod qr;
pub use qr::QrLeastSquares;

/// Linear algebra provider and operation surface for dense vector and matrix storage.
pub trait LinearAlgebra<T: RealScalar>: Clone + Debug + Send + Sync + 'static {
    /// Owned vector storage used by this provider.
    type VectorStorage: Clone + Debug + PartialEq + Send + Sync + 'static;
    /// Owned matrix storage used by this provider.
    type MatrixStorage: Clone + Debug + PartialEq + Send + Sync + 'static;

    /// Create a zero vector.
    fn vector_zeros(len: usize) -> Self::VectorStorage;
    /// Create a vector from owned values.
    fn vector_from_vec(values: Vec<T>) -> Self::VectorStorage;
    /// Return vector length.
    fn vector_len(value: &Self::VectorStorage) -> usize;
    /// Get one vector element.
    fn vector_get(value: &Self::VectorStorage, index: usize) -> T;
    /// Set one vector element.
    fn vector_set(value: &mut Self::VectorStorage, index: usize, entry: T);
    /// Return vector entries as owned values.
    fn vector_to_vec(value: &Self::VectorStorage) -> Vec<T>;
    /// Borrow contiguous vector entries when supported by the provider.
    fn vector_as_slice(value: &Self::VectorStorage) -> Option<&[T]> {
        let _ = value;
        None
    }

    /// Vector addition.
    fn vec_add(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> Self::VectorStorage;
    /// Vector subtraction.
    fn vec_sub(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> Self::VectorStorage;
    /// Vector negation.
    fn vec_neg(value: &Self::VectorStorage) -> Self::VectorStorage;
    /// Vector scaling.
    fn vec_scale(value: &Self::VectorStorage, alpha: T) -> Self::VectorStorage;
    /// Fused allocation of `lhs + alpha * rhs` when supported by the provider.
    fn vec_add_scaled(
        lhs: &Self::VectorStorage,
        rhs: &Self::VectorStorage,
        alpha: T,
    ) -> Self::VectorStorage {
        Self::vec_add(lhs, &Self::vec_scale(rhs, alpha))
    }
    /// Replace `lhs` with `lhs + alpha * rhs`.
    ///
    /// The default preserves the provider's allocating operation. Override to
    /// reuse storage without changing existing providers' required methods.
    fn vec_add_scaled_mut(lhs: &mut Self::VectorStorage, rhs: &Self::VectorStorage, alpha: T) {
        *lhs = Self::vec_add_scaled(lhs, rhs, alpha);
    }
    /// Scale a vector, reusing its storage when supported by the provider.
    fn vec_scale_mut(value: &mut Self::VectorStorage, alpha: T) {
        *value = Self::vec_scale(value, alpha);
    }
    /// Dot product.
    fn vec_dot(lhs: &Self::VectorStorage, rhs: &Self::VectorStorage) -> T;
    /// Euclidean norm.
    fn vec_norm(value: &Self::VectorStorage) -> T;
    /// Return `true` when all vector entries are finite.
    fn vec_all_finite(value: &Self::VectorStorage) -> bool;

    /// Create a zero matrix.
    fn matrix_zeros(rows: usize, cols: usize) -> Self::MatrixStorage;
    /// Create an identity matrix.
    fn matrix_identity(n: usize) -> Self::MatrixStorage;
    /// Create a matrix from row-major values.
    fn matrix_from_vec(rows: usize, cols: usize, values: Vec<T>) -> Self::MatrixStorage;
    /// Return row count.
    fn matrix_rows(value: &Self::MatrixStorage) -> usize;
    /// Return column count.
    fn matrix_cols(value: &Self::MatrixStorage) -> usize;
    /// Get one matrix element.
    fn matrix_get(value: &Self::MatrixStorage, row: usize, col: usize) -> T;
    /// Set one matrix element.
    fn matrix_set(value: &mut Self::MatrixStorage, row: usize, col: usize, entry: T);

    /// Matrix addition.
    fn mat_add(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage;
    /// Matrix subtraction.
    fn mat_sub(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage;
    /// Matrix scaling.
    fn mat_scale(value: &Self::MatrixStorage, alpha: T) -> Self::MatrixStorage;
    /// Matrix transpose.
    fn mat_transpose(value: &Self::MatrixStorage) -> Self::MatrixStorage;
    /// Matrix-matrix product.
    fn mat_mul(lhs: &Self::MatrixStorage, rhs: &Self::MatrixStorage) -> Self::MatrixStorage;
    /// Matrix-vector product.
    fn mat_vec(matrix: &Self::MatrixStorage, vector: &Self::VectorStorage) -> Self::VectorStorage;
    /// Multiply the transpose by a vector, without an owned transpose when supported.
    fn mat_transpose_vec(
        matrix: &Self::MatrixStorage,
        vector: &Self::VectorStorage,
    ) -> Self::VectorStorage {
        Self::mat_vec(&Self::mat_transpose(matrix), vector)
    }
}

/// An immutable solver for repeated right-hand sides of one owned linear system.
///
/// Providers may retain a factorization here. Solves must not modify the system,
/// so a prepared solver can be shared by cloned algorithms.
pub trait LuSolver<T: RealScalar, B: LinearAlgebra<T>>: Debug + Send + Sync {
    /// Solve for one vector right-hand side, returning `None` for a singular system.
    fn solve(&self, rhs: &B::VectorStorage) -> Option<B::VectorStorage>;
    /// Solve for matrix right-hand sides, returning `None` for a singular system.
    fn solve_matrix(&self, rhs: &B::MatrixStorage) -> Option<B::MatrixStorage>;
}

/// Capability for solving dense linear systems and computing inverses.
pub trait LinearSolve<T: RealScalar>: LinearAlgebra<T> {
    /// Prepare an owned solver for repeated LU-style solves of this matrix.
    ///
    /// The default preserves existing providers by retaining a matrix copy and
    /// delegating each solve to `lu_solve` or `lu_solve_matrix`. Providers can
    /// override this method to factor the matrix once and reuse the factors.
    /// A singular matrix must produce a solver whose solve methods return `None`.
    fn lu_factorize(matrix: &Self::MatrixStorage) -> Arc<dyn LuSolver<T, Self>> {
        Arc::new(UnfactoredSystem::<T, Self> {
            matrix: matrix.clone(),
        })
    }

    /// Solve `matrix * x = rhs` using an LU-style solve.
    fn lu_solve(
        matrix: &Self::MatrixStorage,
        rhs: &Self::VectorStorage,
    ) -> Option<Self::VectorStorage>;
    /// Solve `matrix * x = rhs` for matrix right-hand sides using an LU-style solve.
    fn lu_solve_matrix(
        matrix: &Self::MatrixStorage,
        rhs: &Self::MatrixStorage,
    ) -> Option<Self::MatrixStorage>;
    /// Compute the inverse using an LU-style operation.
    fn lu_inverse(matrix: &Self::MatrixStorage) -> Option<Self::MatrixStorage>;
}

#[derive(Debug)]
struct UnfactoredSystem<T: RealScalar, B: LinearSolve<T>> {
    matrix: B::MatrixStorage,
}

impl<T: RealScalar, B: LinearSolve<T>> LuSolver<T, B> for UnfactoredSystem<T, B> {
    fn solve(&self, rhs: &B::VectorStorage) -> Option<B::VectorStorage> {
        B::lu_solve(&self.matrix, rhs)
    }

    fn solve_matrix(&self, rhs: &B::MatrixStorage) -> Option<B::MatrixStorage> {
        B::lu_solve_matrix(&self.matrix, rhs)
    }
}

/// Capability for computing a matrix pseudoinverse.
pub trait PseudoInverse<T: RealScalar>: LinearAlgebra<T> {
    /// Compute the pseudoinverse.
    fn pseudo_inverse(matrix: &Self::MatrixStorage, epsilon: T) -> Option<Self::MatrixStorage>;
}

/// Capability for computing a determinant.
pub trait Determinant<T: RealScalar>: LinearAlgebra<T> {
    /// Compute the determinant.
    fn determinant(matrix: &Self::MatrixStorage) -> Option<T>;
}

/// Capability for symmetric eigendecomposition.
pub trait SymmetricEigen<T: RealScalar>: LinearAlgebra<T> {
    /// Return eigenvalues and column-oriented eigenvectors of a symmetric matrix.
    fn symmetric_eigen(
        matrix: &Self::MatrixStorage,
    ) -> Option<(Self::VectorStorage, Self::MatrixStorage)>;
}

/// Scalar wrapper for future public APIs that want a crate-owned scalar type.
#[repr(transparent)]
pub struct Scalar<T: RealScalar>(pub T);

impl<T: RealScalar> Clone for Scalar<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: RealScalar> Copy for Scalar<T> {}

impl<T: RealScalar> Debug for Scalar<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Debug::fmt(&self.0, f)
    }
}

impl<T: RealScalar> PartialEq for Scalar<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T: RealScalar> Add for Scalar<T> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl<T: RealScalar> Sub for Scalar<T> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl<T: RealScalar> Mul for Scalar<T> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

impl<T: RealScalar> Div for Scalar<T> {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        Self(self.0 / rhs.0)
    }
}

impl<T: RealScalar> Neg for Scalar<T> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}

/// Owned dense vector wrapper parameterized by scalar and provider.
pub struct Vector<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    storage: B::VectorStorage,
    _marker: PhantomData<(T, B)>,
}

impl<T, B> Serialize for Vector<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    B::VectorStorage: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.storage.serialize(serializer)
    }
}

impl<'de, T, B> Deserialize<'de> for Vector<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    B::VectorStorage: Deserialize<'de>,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        B::VectorStorage::deserialize(deserializer).map(Self::from_storage)
    }
}

impl<T, B> From<Vec<T>> for Vector<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn from(values: Vec<T>) -> Self {
        Self::from_vec(values)
    }
}

impl<T, B> From<&[T]> for Vector<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn from(values: &[T]) -> Self {
        Self::from_vec(values.to_vec())
    }
}

impl<T, B, const N: usize> From<[T; N]> for Vector<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn from(values: [T; N]) -> Self {
        Self::from_vec(Vec::from(values))
    }
}

impl<T, B, const N: usize> From<&[T; N]> for Vector<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn from(values: &[T; N]) -> Self {
        Self::from_vec(values.to_vec())
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Vector<T, B> {
    /// Wrap provider vector storage.
    #[inline]
    pub const fn from_storage(storage: B::VectorStorage) -> Self {
        Self {
            storage,
            _marker: PhantomData,
        }
    }

    /// Consume the wrapper and return provider vector storage.
    #[inline]
    pub fn into_storage(self) -> B::VectorStorage {
        self.storage
    }

    /// Borrow provider vector storage.
    #[inline]
    pub const fn as_storage(&self) -> &B::VectorStorage {
        &self.storage
    }

    /// Mutably borrow provider vector storage.
    #[inline]
    pub const fn as_storage_mut(&mut self) -> &mut B::VectorStorage {
        &mut self.storage
    }

    /// Create a zero vector.
    #[inline]
    pub fn zeros(len: usize) -> Self {
        Self::from_storage(B::vector_zeros(len))
    }

    /// Create a vector from owned values.
    #[inline]
    pub fn from_vec(values: Vec<T>) -> Self {
        Self::from_storage(B::vector_from_vec(values))
    }

    /// Return vector length.
    #[inline]
    pub fn len(&self) -> usize {
        B::vector_len(&self.storage)
    }

    /// Return `true` when the vector has no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get one element.
    #[inline]
    pub fn get(&self, index: usize) -> T {
        B::vector_get(&self.storage, index)
    }

    /// Set one element.
    #[inline]
    pub fn set(&mut self, index: usize, entry: T) {
        B::vector_set(&mut self.storage, index, entry);
    }

    /// Return entries as owned values.
    #[inline]
    pub fn to_vec(&self) -> Vec<T> {
        B::vector_to_vec(&self.storage)
    }

    /// Borrow contiguous entries when supported by the selected provider.
    #[inline]
    pub fn as_slice(&self) -> Option<&[T]> {
        B::vector_as_slice(&self.storage)
    }

    /// Dot product.
    #[inline]
    pub fn dot(&self, rhs: &Self) -> T {
        B::vec_dot(&self.storage, &rhs.storage)
    }

    /// Euclidean norm.
    #[inline]
    pub fn norm(&self) -> T {
        B::vec_norm(&self.storage)
    }

    /// Return `self * alpha`.
    #[inline]
    pub fn scale(&self, alpha: T) -> Self {
        Self::from_storage(B::vec_scale(&self.storage, alpha))
    }

    /// Scale this vector, reusing storage when supported by the provider.
    #[inline]
    pub fn scale_mut(&mut self, alpha: T) {
        B::vec_scale_mut(&mut self.storage, alpha);
    }

    /// Return `self + rhs`.
    #[inline]
    pub fn add(&self, rhs: &Self) -> Self {
        self + rhs
    }

    /// Return `self - rhs`.
    #[inline]
    pub fn sub(&self, rhs: &Self) -> Self {
        self - rhs
    }

    /// Return `-self`.
    #[inline]
    pub fn neg(&self) -> Self {
        -self
    }

    /// Return `self + rhs * alpha`.
    #[inline]
    pub fn add_scaled(&self, rhs: &Self, alpha: T) -> Self {
        Self::from_storage(B::vec_add_scaled(&self.storage, &rhs.storage, alpha))
    }

    /// Add `rhs * alpha` to this vector, reusing storage when supported.
    #[inline]
    pub fn add_scaled_mut(&mut self, rhs: &Self, alpha: T) {
        B::vec_add_scaled_mut(&mut self.storage, &rhs.storage, alpha);
    }

    /// Return `true` when all entries are finite.
    #[inline]
    pub fn all_finite(&self) -> bool {
        B::vec_all_finite(&self.storage)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Clone for Vector<T, B> {
    fn clone(&self) -> Self {
        Self::from_storage(self.storage.clone())
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Debug for Vector<T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.storage.fmt(f)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> PartialEq for Vector<T, B> {
    fn eq(&self, other: &Self) -> bool {
        self.storage == other.storage
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Add<&Vector<T, B>> for &Vector<T, B> {
    type Output = Vector<T, B>;

    fn add(self, rhs: &Vector<T, B>) -> Self::Output {
        Vector::from_storage(B::vec_add(&self.storage, &rhs.storage))
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Add<&Self> for Vector<T, B> {
    type Output = Self;

    fn add(self, rhs: &Self) -> Self::Output {
        &self + rhs
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Add<Vector<T, B>> for &Vector<T, B> {
    type Output = Vector<T, B>;

    fn add(self, rhs: Vector<T, B>) -> Self::Output {
        self + &rhs
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Add for Vector<T, B> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Sub<&Vector<T, B>> for &Vector<T, B> {
    type Output = Vector<T, B>;

    fn sub(self, rhs: &Vector<T, B>) -> Self::Output {
        Vector::from_storage(B::vec_sub(&self.storage, &rhs.storage))
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Sub<&Self> for Vector<T, B> {
    type Output = Self;

    fn sub(self, rhs: &Self) -> Self::Output {
        &self - rhs
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Sub<Vector<T, B>> for &Vector<T, B> {
    type Output = Vector<T, B>;

    fn sub(self, rhs: Vector<T, B>) -> Self::Output {
        self - &rhs
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Sub for Vector<T, B> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Neg for &Vector<T, B> {
    type Output = Vector<T, B>;

    fn neg(self) -> Self::Output {
        Vector::from_storage(B::vec_neg(&self.storage))
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Neg for Vector<T, B> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        -&self
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Mul<T> for &Vector<T, B> {
    type Output = Vector<T, B>;

    fn mul(self, rhs: T) -> Self::Output {
        self.scale(rhs)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Mul<T> for Vector<T, B> {
    type Output = Self;

    fn mul(self, rhs: T) -> Self::Output {
        self.scale(rhs)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Div<T> for &Vector<T, B> {
    type Output = Vector<T, B>;

    fn div(self, rhs: T) -> Self::Output {
        self.scale(T::one() / rhs)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Div<T> for Vector<T, B> {
    type Output = Self;

    fn div(self, rhs: T) -> Self::Output {
        self.scale(T::one() / rhs)
    }
}

/// Owned dense matrix wrapper parameterized by scalar and provider.
pub struct Matrix<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    storage: B::MatrixStorage,
    _marker: PhantomData<(T, B)>,
}

impl<T, B> Serialize for Matrix<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    B::MatrixStorage: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.storage.serialize(serializer)
    }
}

impl<'de, T, B> Deserialize<'de> for Matrix<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    B::MatrixStorage: Deserialize<'de>,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        B::MatrixStorage::deserialize(deserializer).map(Self::from_storage)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Matrix<T, B> {
    /// Wrap provider matrix storage.
    pub const fn from_storage(storage: B::MatrixStorage) -> Self {
        Self {
            storage,
            _marker: PhantomData,
        }
    }

    /// Consume the wrapper and return provider matrix storage.
    pub fn into_storage(self) -> B::MatrixStorage {
        self.storage
    }

    /// Borrow provider matrix storage.
    pub const fn as_storage(&self) -> &B::MatrixStorage {
        &self.storage
    }

    /// Mutably borrow provider matrix storage.
    pub const fn as_storage_mut(&mut self) -> &mut B::MatrixStorage {
        &mut self.storage
    }

    /// Create a zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::from_storage(B::matrix_zeros(rows, cols))
    }

    /// Create an identity matrix.
    pub fn identity(n: usize) -> Self {
        Self::from_storage(B::matrix_identity(n))
    }

    /// Create a matrix from row-major values.
    pub fn from_vec(rows: usize, cols: usize, values: Vec<T>) -> Self {
        Self::from_storage(B::matrix_from_vec(rows, cols, values))
    }

    /// Return row count.
    pub fn rows(&self) -> usize {
        B::matrix_rows(&self.storage)
    }

    /// Return column count.
    pub fn cols(&self) -> usize {
        B::matrix_cols(&self.storage)
    }

    /// Get one element.
    pub fn get(&self, row: usize, col: usize) -> T {
        B::matrix_get(&self.storage, row, col)
    }

    /// Set one element.
    pub fn set(&mut self, row: usize, col: usize, entry: T) {
        B::matrix_set(&mut self.storage, row, col, entry);
    }

    /// Return `self * alpha`.
    pub fn scale(&self, alpha: T) -> Self {
        Self::from_storage(B::mat_scale(&self.storage, alpha))
    }

    /// Return the transpose.
    pub fn transpose(&self) -> Self {
        Self::from_storage(B::mat_transpose(&self.storage))
    }

    /// Matrix-vector product.
    pub fn mul_vec(&self, rhs: &Vector<T, B>) -> Vector<T, B> {
        Vector::from_storage(B::mat_vec(&self.storage, &rhs.storage))
    }

    /// Multiply the transpose by a vector, avoiding an owned transpose when supported.
    pub fn transpose_mul_vec(&self, rhs: &Vector<T, B>) -> Vector<T, B> {
        Vector::from_storage(B::mat_transpose_vec(&self.storage, &rhs.storage))
    }

    /// Matrix-matrix product.
    pub fn mul_mat(&self, rhs: &Self) -> Self {
        Self::from_storage(B::mat_mul(&self.storage, &rhs.storage))
    }
}

impl<T, B> Matrix<T, B>
where
    T: RealScalar,
    B: LinearSolve<T>,
{
    /// Solve `self * x = rhs` using an LU-style solve.
    pub fn lu_solve(&self, rhs: &Vector<T, B>) -> Option<Vector<T, B>> {
        B::lu_solve(&self.storage, &rhs.storage).map(Vector::from_storage)
    }

    /// Solve `self * x = rhs` with a matrix right-hand side using an LU-style solve.
    pub fn lu_solve_matrix(&self, rhs: &Self) -> Option<Self> {
        B::lu_solve_matrix(&self.storage, &rhs.storage).map(Self::from_storage)
    }

    /// Compute the inverse using an LU-style operation.
    pub fn lu_inverse(&self) -> Option<Self> {
        B::lu_inverse(&self.storage).map(Self::from_storage)
    }
}

impl<T, B> Matrix<T, B>
where
    T: RealScalar,
    B: SymmetricEigen<T>,
{
    /// Compute eigenvalues and column-oriented eigenvectors of a symmetric matrix.
    pub fn symmetric_eigen(&self) -> Option<(Vector<T, B>, Self)> {
        B::symmetric_eigen(&self.storage)
            .map(|(values, vectors)| (Vector::from_storage(values), Self::from_storage(vectors)))
    }
}

impl<T, B> Matrix<T, B>
where
    T: RealScalar,
    B: PseudoInverse<T>,
{
    /// Compute the pseudoinverse.
    pub fn pseudo_inverse(&self, epsilon: T) -> Option<Self> {
        B::pseudo_inverse(&self.storage, epsilon).map(Self::from_storage)
    }
}

impl<T, B> Matrix<T, B>
where
    T: RealScalar,
    B: Determinant<T>,
{
    /// Compute the determinant.
    pub fn determinant(&self) -> Option<T> {
        B::determinant(&self.storage)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Clone for Matrix<T, B> {
    fn clone(&self) -> Self {
        Self::from_storage(self.storage.clone())
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Debug for Matrix<T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.storage.fmt(f)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> PartialEq for Matrix<T, B> {
    fn eq(&self, other: &Self) -> bool {
        self.storage == other.storage
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Add<&Matrix<T, B>> for &Matrix<T, B> {
    type Output = Matrix<T, B>;

    fn add(self, rhs: &Matrix<T, B>) -> Self::Output {
        Matrix::from_storage(B::mat_add(&self.storage, &rhs.storage))
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Add for Matrix<T, B> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Sub<&Matrix<T, B>> for &Matrix<T, B> {
    type Output = Matrix<T, B>;

    fn sub(self, rhs: &Matrix<T, B>) -> Self::Output {
        Matrix::from_storage(B::mat_sub(&self.storage, &rhs.storage))
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Sub for Matrix<T, B> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Mul<T> for &Matrix<T, B> {
    type Output = Matrix<T, B>;

    fn mul(self, rhs: T) -> Self::Output {
        self.scale(rhs)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Mul<T> for Matrix<T, B> {
    type Output = Self;

    fn mul(self, rhs: T) -> Self::Output {
        self.scale(rhs)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Div<T> for &Matrix<T, B> {
    type Output = Matrix<T, B>;

    fn div(self, rhs: T) -> Self::Output {
        self.scale(T::one() / rhs)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Div<T> for Matrix<T, B> {
    type Output = Self;

    fn div(self, rhs: T) -> Self::Output {
        self.scale(T::one() / rhs)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Mul<&Vector<T, B>> for &Matrix<T, B> {
    type Output = Vector<T, B>;

    fn mul(self, rhs: &Vector<T, B>) -> Self::Output {
        self.mul_vec(rhs)
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>> Mul<&Matrix<T, B>> for &Matrix<T, B> {
    type Output = Matrix<T, B>;

    fn mul(self, rhs: &Matrix<T, B>) -> Self::Output {
        self.mul_mat(rhs)
    }
}

/// Nalgebra dynamic vector/matrix provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NalgebraProvider;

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
}

/// Ndarray `Array1`/`Array2` provider.
#[cfg(feature = "backend-ndarray")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NdArrayProvider;

#[cfg(feature = "backend-ndarray")]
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

#[cfg(feature = "backend-ndarray")]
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

#[cfg(feature = "backend-ndarray")]
struct NdArrayLuSolver<T: RealScalar>(Option<LUFactorized<ndarray::OwnedRepr<T>>>);

#[cfg(feature = "backend-ndarray")]
impl<T: RealScalar> Debug for NdArrayLuSolver<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NdArrayLuSolver")
            .field("factorized", &self.0.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "backend-ndarray")]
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

#[cfg(feature = "backend-ndarray")]
impl<T> PseudoInverse<T> for NdArrayProvider
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    fn pseudo_inverse(_matrix: &Self::MatrixStorage, _epsilon: T) -> Option<Self::MatrixStorage> {
        None
    }
}

#[cfg(feature = "backend-ndarray")]
impl<T> Determinant<T> for NdArrayProvider
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    fn determinant(matrix: &Self::MatrixStorage) -> Option<T> {
        matrix.det().ok()
    }
}

#[cfg(feature = "backend-ndarray")]
impl<T> SymmetricEigen<T> for NdArrayProvider
where
    T: RealScalar + Lapack<Real = T> + ndarray::ScalarOperand,
{
    fn symmetric_eigen(
        matrix: &Self::MatrixStorage,
    ) -> Option<(Self::VectorStorage, Self::MatrixStorage)> {
        matrix.clone().eigh(UPLO::Lower).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn vector_contract<B>()
    where
        B: LinearAlgebra<f64>,
    {
        let a = Vector::<f64, B>::from_vec(vec![1.0, 2.0, 3.0]);
        let b = Vector::<f64, B>::from_vec(vec![4.0, 5.0, 6.0]);

        assert_eq!(a.len(), 3);
        assert_eq!(a.dot(&b), 32.0);
        assert_relative_eq!(a.norm(), 14.0_f64.sqrt());
        assert_eq!((&a * 2.0).to_vec(), vec![2.0, 4.0, 6.0]);
        assert_eq!((&a + &b).to_vec(), vec![5.0, 7.0, 9.0]);
        assert_eq!((&b - &a).to_vec(), vec![3.0, 3.0, 3.0]);
        assert_eq!((-&a).to_vec(), vec![-1.0, -2.0, -3.0]);
    }

    fn matrix_contract<B>()
    where
        B: LinearAlgebra<f64> + LinearSolve<f64> + Determinant<f64>,
    {
        let mut matrix = Matrix::<f64, B>::identity(2);
        matrix.set(0, 1, 2.0);
        matrix.set(1, 0, 3.0);

        let x = Vector::<f64, B>::from_vec(vec![5.0, 7.0]);
        assert_eq!(matrix.mul_vec(&x).to_vec(), vec![19.0, 22.0]);
        assert_eq!(matrix.transpose().get(0, 1), 3.0);

        let a = Matrix::<f64, B>::from_vec(2, 2, vec![3.0, 2.0, 1.0, 2.0]);
        let rhs = Vector::<f64, B>::from_vec(vec![5.0, 5.0]);
        let Some(solved) = a.lu_solve(&rhs) else {
            panic!("matrix should solve");
        };
        assert_relative_eq!(solved.get(0), 0.0, epsilon = 1e-12);
        assert_relative_eq!(solved.get(1), 2.5);

        let Some(inverse) = a.lu_solve_matrix(&Matrix::identity(2)) else {
            panic!("matrix RHS should solve");
        };
        assert_relative_eq!(inverse.get(0, 0), 0.5);
        assert_relative_eq!(inverse.get(0, 1), -0.5);
        assert_relative_eq!(inverse.get(1, 0), -0.25);
        assert_relative_eq!(inverse.get(1, 1), 0.75);

        let Some(inverse) = a.lu_inverse() else {
            panic!("matrix should invert");
        };
        assert_relative_eq!(inverse.get(0, 0), 0.5);
        assert_relative_eq!(inverse.get(0, 1), -0.5);
        assert_relative_eq!(inverse.get(1, 0), -0.25);
        assert_relative_eq!(inverse.get(1, 1), 0.75);

        let Some(determinant) = a.determinant() else {
            panic!("matrix should have determinant");
        };
        assert_relative_eq!(determinant, 4.0);
    }

    fn nalgebra_pseudo_inverse_contract() {
        let singular = Matrix::<f64, NalgebraProvider>::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]);
        let Some(pseudo_inverse) = singular.pseudo_inverse(f64::EPSILON.cbrt()) else {
            panic!("pseudoinverse");
        };
        assert_eq!(pseudo_inverse.rows(), 2);
        assert_eq!(pseudo_inverse.cols(), 2);
    }

    fn scratch_operations_contract<T: RealScalar, B: LinearAlgebra<T>>(tolerance: T) {
        for n in [0, 1, 7, 64, 512] {
            let initial = Vector::<T, B>::from_vec(
                (0..n)
                    .map(|i| T::literal((i as f64 * 0.31).sin()))
                    .collect(),
            );
            let rhs = Vector::<T, B>::from_vec(
                (0..n)
                    .map(|i| T::literal((i as f64 * 0.17).cos()))
                    .collect(),
            );
            for alpha in [-2.0, 0.0, 0.3, 1.0].map(T::literal) {
                let mut actual = initial.clone();
                let allocation = actual.as_slice().unwrap().as_ptr();
                let expected = actual.add_scaled(&rhs, alpha);
                actual.add_scaled_mut(&rhs, alpha);
                assert_eq!(actual, expected);
                assert_eq!(actual.as_slice().unwrap().as_ptr(), allocation);
                let expected = actual.scale(alpha);
                actual.scale_mut(alpha);
                assert_eq!(actual, expected);
                assert_eq!(actual.as_slice().unwrap().as_ptr(), allocation);
            }
        }
        for (rows, cols) in [(0, 0), (0, 3), (3, 0), (2, 7), (7, 2), (16, 9)] {
            let matrix = Matrix::<T, B>::from_vec(
                rows,
                cols,
                (0..rows * cols)
                    .map(|i| T::literal((i as f64 * 0.37).sin()))
                    .collect(),
            );
            let vector = Vector::<T, B>::from_vec(
                (0..rows)
                    .map(|i| T::literal((i as f64 * 0.29).cos()))
                    .collect(),
            );
            let expected = matrix.transpose().mul_vec(&vector);
            let actual = matrix.transpose_mul_vec(&vector);
            assert_eq!(actual.len(), cols);
            assert!(actual.sub(&expected).norm() <= tolerance * (T::one() + expected.norm()));
        }
    }

    #[test]
    fn nalgebra_scratch_operations_preserve_results_and_vector_storage() {
        scratch_operations_contract::<f64, NalgebraProvider>(1e-12);
        scratch_operations_contract::<f32, NalgebraProvider>(1e-5);
    }

    #[cfg(feature = "backend-ndarray")]
    #[test]
    fn ndarray_scratch_operations_preserve_results_and_vector_storage() {
        scratch_operations_contract::<f64, NdArrayProvider>(1e-12);
        scratch_operations_contract::<f32, NdArrayProvider>(1e-5);
    }

    #[test]
    fn nalgebra_provider_satisfies_contracts() {
        vector_contract::<NalgebraProvider>();
        matrix_contract::<NalgebraProvider>();
        nalgebra_pseudo_inverse_contract();
    }

    fn prepared_solver_contract<T, B>(tolerance: T)
    where
        T: RealScalar,
        B: LinearSolve<T>,
    {
        // Indefinite, nonsymmetric, and requiring a row pivot.
        let mut matrix = Matrix::<T, B>::from_vec(
            3,
            3,
            [0.0, 2.0, 1.0, 3.0, -1.0, 2.0, 1.0, 1.0, -2.0]
                .into_iter()
                .map(T::literal)
                .collect(),
        );
        let original = matrix.clone();
        let solver = B::lu_factorize(matrix.as_storage());
        // Preparing owns its system; caller mutation cannot invalidate the factors.
        matrix.set(0, 0, T::literal(99.0));
        for scale in [1.0, -3.0, 0.0] {
            let expected = Vector::<T, B>::from_vec(
                [2.0, -1.0, 0.5]
                    .into_iter()
                    .map(|x| T::literal(x * scale))
                    .collect(),
            );
            let rhs = original.mul_vec(&expected);
            let actual = Vector::<T, B>::from_storage(solver.solve(rhs.as_storage()).unwrap());
            assert!(actual.sub(&expected).norm() < tolerance);
        }
        let rhs = Matrix::<T, B>::from_vec(
            3,
            2,
            [1.0, 3.0, -2.0, 0.5, 0.0, -1.0]
                .into_iter()
                .map(T::literal)
                .collect(),
        );
        let actual = Matrix::from_storage(solver.solve_matrix(rhs.as_storage()).unwrap());
        let residual = &original.mul_mat(&actual) - &rhs;
        for row in 0..3 {
            for col in 0..2 {
                assert!(residual.get(row, col).abs() < tolerance);
            }
        }
        let clone = solver.clone();
        assert!(Arc::ptr_eq(&solver, &clone));
        let singular = Matrix::<T, B>::zeros(2, 2);
        let failed = B::lu_factorize(singular.as_storage());
        for _ in 0..3 {
            assert!(failed
                .solve(Vector::<T, B>::zeros(2).as_storage())
                .is_none());
            assert!(failed.solve_matrix(singular.as_storage()).is_none());
        }
    }

    #[test]
    fn nalgebra_prepared_solver_reuses_owned_factors() {
        prepared_solver_contract::<f64, NalgebraProvider>(1e-12);
        prepared_solver_contract::<f32, NalgebraProvider>(1e-5);
    }

    #[test]
    fn vector_converts_from_owned_and_borrowed_collections() {
        let owned: Vector = vec![1.0, 2.0, 3.0].into();
        let array: Vector = [4.0, 5.0, 6.0].into();
        let borrowed_slice: Vector = (&[7.0, 8.0][..]).into();
        let borrowed_array: Vector = (&[9.0, 10.0]).into();

        assert_eq!(owned.to_vec(), vec![1.0, 2.0, 3.0]);
        assert_eq!(array.to_vec(), vec![4.0, 5.0, 6.0]);
        assert_eq!(borrowed_slice.to_vec(), vec![7.0, 8.0]);
        assert_eq!(borrowed_array.to_vec(), vec![9.0, 10.0]);
    }

    #[cfg(feature = "backend-ndarray")]
    #[test]
    fn ndarray_provider_satisfies_contracts() {
        vector_contract::<NdArrayProvider>();
        matrix_contract::<NdArrayProvider>();
    }

    #[cfg(feature = "backend-ndarray")]
    #[test]
    fn ndarray_prepared_solver_reuses_owned_factors() {
        prepared_solver_contract::<f64, NdArrayProvider>(1e-12);
        prepared_solver_contract::<f32, NdArrayProvider>(1e-5);
    }
}
