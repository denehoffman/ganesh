//! Euclidean projections onto closed convex sets.

use crate::{
    core::{
        linalg::{PackedSelfAdjoint, SpectralBlock},
        utils::require_positive_finite,
    },
    error::{GaneshError, GaneshResult},
    ComplexMatrix, LinearAlgebra, NalgebraProvider, RealScalar, SymmetricEigen, Vector,
};

/// A nearest-point projection onto a nonempty closed convex set.
///
/// The result must use the same coordinates and dimension as the input. A
/// projected-gradient solver relies on the projection minimizing Euclidean
/// distance and on the segment between two feasible points being feasible.
pub trait Projection<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider>:
    Send + Sync
{
    /// Find the feasible point nearest `point` in Euclidean distance.
    ///
    /// # Errors
    /// Returns a [`GaneshError`] if the input is invalid or projection fails.
    fn project(&self, point: &Vector<T, B>) -> GaneshResult<Vector<T, B>>;
}

impl<T, B, F> Projection<T, B> for F
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    F: Fn(&Vector<T, B>) -> GaneshResult<Vector<T, B>> + Send + Sync,
{
    fn project(&self, point: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        self(point)
    }
}

pub(crate) fn project_checked<T: RealScalar, B: LinearAlgebra<T>>(
    projection: &(impl Projection<T, B> + ?Sized),
    point: &Vector<T, B>,
) -> GaneshResult<Vector<T, B>> {
    if !point.all_finite() {
        return Err(GaneshError::NumericalError(
            "nonfinite input to the projection".into(),
        ));
    }
    let projected = projection.project(point)?;
    super::transform::check_dimension("projected coordinates", projected.len(), point.len())?;
    if !projected.all_finite() {
        return Err(GaneshError::NumericalError(
            "projection returned nonfinite coordinates".into(),
        ));
    }
    Ok(projected)
}

/// Approximate a projection onto the intersection of two convex sets using Dykstra's algorithm.
///
/// The two projections share one Euclidean coordinate system. The returned point comes
/// from the second projection and is within the configured absolute tolerance of the
/// first set. The iterate change must also fall below that tolerance. An exhausted
/// iteration limit reports a numerical error and supplies no infeasibility certificate.
///
/// # References
///
/// - [Boyle and Dykstra (1986)](https://doi.org/10.1007/978-1-4613-9940-7_3) — Projection onto an intersection of closed convex sets.
#[derive(Clone, Debug)]
pub struct IntersectionProjection<A, C, T: RealScalar = f64> {
    first: A,
    second: C,
    tolerance: T,
    max_iterations: usize,
}

impl<A, C, T: RealScalar> IntersectionProjection<A, C, T> {
    /// Set up Dykstra's algorithm with an absolute tolerance and an iteration limit.
    ///
    /// # Errors
    /// Returns a configuration error for an invalid tolerance or a zero iteration limit.
    pub fn new(first: A, second: C, tolerance: T, max_iterations: usize) -> GaneshResult<Self> {
        require_positive_finite(tolerance, "intersection projection tolerance")?;
        if max_iterations == 0 {
            return Err(GaneshError::ConfigError(
                "intersection projection needs a positive iteration limit".into(),
            ));
        }
        Ok(Self {
            first,
            second,
            tolerance,
            max_iterations,
        })
    }
}

impl<A, C, T, B> Projection<T, B> for IntersectionProjection<A, C, T>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    A: Projection<T, B>,
    C: Projection<T, B>,
{
    fn project(&self, point: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        let mut current = point.clone();
        let mut first_correction = Vector::zeros(point.len());
        let mut second_correction = Vector::zeros(point.len());
        for _ in 0..self.max_iterations {
            let first_input = &current + &first_correction;
            let first = project_checked(&self.first, &first_input)?;
            first_correction = first_input.sub(&first);
            let second_input = &first + &second_correction;
            let second = project_checked(&self.second, &second_input)?;
            if second.sub(&first).norm() <= self.tolerance
                && second.sub(&current).norm() <= self.tolerance
            {
                return Ok(second);
            }
            second_correction = second_input.sub(&second);
            current = second;
        }
        Err(GaneshError::NumericalError(format!(
            "intersection projection did not converge in {} iterations",
            self.max_iterations,
        )))
    }
}

/// Project positive-semidefinite blocks with a shared trace in Frobenius norm.
///
/// Coordinates pack each block's lower triangle in row order. Hermitian
/// off-diagonals use real and imaginary parts in that order. Every off-diagonal
/// coordinate includes a factor of `sqrt(2)`, so Euclidean distances in the
/// packed vector equal Frobenius distances between matrices. You can use
/// [`Self::pack`] and [`Self::unpack`] to convert between these representations.
///
/// Projection keeps the eigenvectors and jointly projects the eigenvalues of
/// all blocks onto the nonnegative simplex with the given total trace.
#[derive(Clone, Debug)]
pub struct FixedTracePsd<T: RealScalar = f64> {
    layout: PackedSelfAdjoint,
    trace: T,
}

impl<T: RealScalar> FixedTracePsd<T> {
    /// Construct a projection for real symmetric blocks.
    ///
    /// # Errors
    /// Returns a configuration error for invalid block orders or a negative or nonfinite trace.
    pub fn symmetric(orders: &[usize], trace: T) -> GaneshResult<Self> {
        Self::new(orders, trace, false)
    }

    /// Construct a projection for Hermitian blocks.
    ///
    /// # Errors
    /// Returns a configuration error for invalid block orders or a negative or nonfinite trace.
    pub fn hermitian(orders: &[usize], trace: T) -> GaneshResult<Self> {
        Self::new(orders, trace, true)
    }

    fn new(orders: &[usize], trace: T, complex: bool) -> GaneshResult<Self> {
        if orders.is_empty() || orders.contains(&0) || !trace.is_finite() || trace < T::zero() {
            return Err(GaneshError::ConfigError(
                "a PSD projection needs positive block orders and a finite nonnegative trace"
                    .into(),
            ));
        }
        Ok(Self {
            layout: PackedSelfAdjoint::new(orders, complex)?,
            trace,
        })
    }

    /// Number of real coordinates in the packed blocks.
    pub const fn dimension(&self) -> usize {
        self.layout.entries.len()
    }

    /// Convert the lower triangles of matrix blocks to Frobenius coordinates.
    ///
    /// # Errors
    /// Returns a configuration error for incompatible blocks or nonfinite packed entries.
    pub fn pack<B: LinearAlgebra<T>>(
        &self,
        blocks: &[ComplexMatrix<T, B>],
    ) -> GaneshResult<Vector<T, B>> {
        super::transform::check_dimension(
            "PSD matrix blocks",
            blocks.len(),
            self.layout.blocks.len(),
        )?;
        let mut entries = Vec::with_capacity(self.dimension());
        for (&(offset, order), block) in self.layout.blocks.iter().zip(blocks) {
            if (block.real().rows(), block.real().cols()) != (order, order)
                || (!self.layout.is_complex() && block.imaginary().is_some())
            {
                return Err(GaneshError::ConfigError(
                    "incompatible block in PSD projection".into(),
                ));
            }
            self.layout.append_lower(offset, order, block, &mut entries);
        }
        let packed = self.scale_off_diagonal::<B>(entries, T::literal(2.0).sqrt());
        self.check_input(&packed)?;
        Ok(packed)
    }

    /// Convert Frobenius coordinates to Hermitian or real symmetric blocks.
    ///
    /// # Errors
    /// Returns a configuration error for an incompatible length or nonfinite coordinates.
    pub fn unpack<B: LinearAlgebra<T>>(
        &self,
        point: &Vector<T, B>,
    ) -> GaneshResult<Vec<ComplexMatrix<T, B>>> {
        self.check_input(point)?;
        Ok(self.unpack_scaled(point, T::one()))
    }

    fn check_input<B: LinearAlgebra<T>>(&self, point: &Vector<T, B>) -> GaneshResult<()> {
        super::transform::check_dimension("packed PSD blocks", point.len(), self.dimension())?;
        if !point.all_finite() {
            return Err(GaneshError::ConfigError(
                "packed PSD coordinates must be finite".into(),
            ));
        }
        Ok(())
    }

    fn scale_off_diagonal<B: LinearAlgebra<T>>(
        &self,
        mut entries: Vec<T>,
        scale: T,
    ) -> Vector<T, B> {
        for (value, entry) in entries.iter_mut().zip(&self.layout.entries) {
            if !entry.diagonal() {
                *value = *value * scale;
            }
        }
        Vector::from_vec(entries)
    }

    fn unpack_scaled<B: LinearAlgebra<T>>(
        &self,
        point: &Vector<T, B>,
        scale: T,
    ) -> Vec<ComplexMatrix<T, B>> {
        let entries = (0..point.len()).map(|i| point.get(i) / scale).collect();
        let packed = self.scale_off_diagonal(entries, T::one() / T::literal(2.0).sqrt());
        self.layout
            .blocks
            .iter()
            .map(|&(offset, order)| self.layout.unpack_block(offset, order, &packed, T::one()))
            .collect()
    }
}

impl<T: RealScalar, B: SymmetricEigen<T>> Projection<T, B> for FixedTracePsd<T> {
    fn project(&self, point: &Vector<T, B>) -> GaneshResult<Vector<T, B>> {
        self.check_input(point)?;
        if self.trace == T::zero() {
            return Ok(Vector::zeros(point.len()));
        }
        let scale = (0..point.len()).fold(self.trace, |largest, i| {
            let magnitude = point.get(i).abs();
            if magnitude > largest {
                magnitude
            } else {
                largest
            }
        });
        let blocks = self.unpack_scaled(point, scale);
        let spectra: Vec<SpectralBlock<T, B>> = blocks
            .iter()
            .map(|block| block.spectral_block())
            .collect::<Option<_>>()
            .ok_or_else(|| {
                GaneshError::NumericalError("PSD projection eigendecomposition failed".into())
            })?;
        let mut eigenvalues: Vec<T> = spectra
            .iter()
            .flat_map(|block| block.values.to_vec())
            .collect();
        eigenvalues.sort_unstable_by(|left, right| right.total_cmp(left));
        // The real lift duplicates each Hermitian eigenvalue. Work with half
        // that lift, giving the combined simplex the requested trace in both cases.
        let lift_scale = if self.layout.is_complex() {
            T::literal(0.5)
        } else {
            T::one()
        };
        let gap = |upper: T, lower: T| ((upper - lower) * lift_scale) * scale;
        let (floor, share) = simplex_water_level(&eigenvalues, self.trace, gap);
        let projected = spectra
            .into_iter()
            .map(|block| {
                let values = block.values.to_vec().into_iter().map(|value| {
                    if value >= floor {
                        gap(value, floor) + share
                    } else {
                        T::zero()
                    }
                });
                block.reconstruct(values)
            })
            .collect::<Vec<_>>();
        self.pack(&projected)
    }
}

// Lower a common threshold from the largest eigenvalue, consuming trace mass
// as new eigenvalues join the active set. Keeping gaps separate from the mass
// avoids subtracting almost equal large eigenvalues and thresholds.
fn simplex_water_level<T: RealScalar>(sorted: &[T], trace: T, gap: impl Fn(T, T) -> T) -> (T, T) {
    let mut floor = sorted[0];
    let mut remaining = trace;
    let mut active = T::one();
    for &next in &sorted[1..] {
        let drop = gap(floor, next);
        if drop > remaining / active {
            break;
        }
        remaining = (-active).mul_add(drop, remaining);
        floor = next;
        active = active + T::one();
    }
    let share = remaining / active;
    (floor, if share > T::zero() { share } else { T::zero() })
}
