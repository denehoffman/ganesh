//! Candidate inputs and scores for objectives evaluated in batches.

use crate::{LinearAlgebra, NalgebraProvider, RealScalar, Vector};
use std::convert::Infallible;

/// Identifies one candidate within a generation dispatched by an optimizer.
///
/// Candidate IDs are scoped to the optimizer instance that issued them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BatchCandidateId {
    /// Generation number assigned to the batch.
    pub generation: usize,
    /// Candidate position within that batch.
    pub index: usize,
}

/// A point to score, in the objective's external parameter coordinates.
#[derive(Debug)]
pub struct BatchCandidate<'a, T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Identifier to copy into the corresponding score.
    pub id: BatchCandidateId,
    /// Parameters for this evaluation.
    pub x: &'a Vector<T, B>,
}

/// One score returned by a batched objective.
#[derive(Clone, Copy, Debug)]
pub struct BatchScore<T: RealScalar = f64> {
    /// Identifier of the scored candidate.
    pub id: BatchCandidateId,
    /// Objective value. A nonfinite value makes the candidate inadmissible.
    pub fx: T,
}

/// Evaluate a batch of points using shared user data.
///
/// Return one score for every candidate, in any order. The solver matches the scores
/// by their IDs and validates the complete response before accepting any candidate.
pub trait BatchCostFunction<
    T: RealScalar = f64,
    B: LinearAlgebra<T> = NalgebraProvider,
    U = (),
    E = Infallible,
>
{
    /// Score the requested candidates.
    ///
    /// # Errors
    /// A callback error fails the entire batch.
    fn evaluate_batch(
        &self,
        candidates: &[BatchCandidate<'_, T, B>],
        args: &U,
    ) -> Result<Vec<BatchScore<T>>, E>;
}

impl<T, B, U, E, F> BatchCostFunction<T, B, U, E> for F
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    F: Fn(&[BatchCandidate<'_, T, B>], &U) -> Result<Vec<BatchScore<T>>, E>,
{
    fn evaluate_batch(
        &self,
        candidates: &[BatchCandidate<'_, T, B>],
        args: &U,
    ) -> Result<Vec<BatchScore<T>>, E> {
        self(candidates, args)
    }
}
