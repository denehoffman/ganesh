//! Candidate inputs and scores for objectives evaluated in batches.

use crate::{
    algorithms::gradient_free::GradientFreeStatus, core::MinimizationSummary, error::GaneshResult,
    LinearAlgebra, NalgebraProvider, RealScalar, Vector,
};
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

/// An owned batch of candidates in the objective's external coordinates.
///
/// The batch can be retained while its scores are in flight. Candidate IDs can
/// be paired with the results as they arrive and passed to [`AskTell::tell`].
#[derive(Debug)]
pub struct CandidateBatch<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    generation: usize,
    points: Vec<Vector<T, B>>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> CandidateBatch<T, B> {
    /// Assign candidate IDs to a batch of points in external coordinates.
    /// Use a fresh generation number for each batch issued by the same optimizer.
    pub const fn new(generation: usize, points: Vec<Vector<T, B>>) -> Self {
        Self { generation, points }
    }

    /// The candidates in proposal order.
    pub fn candidates(
        &self,
    ) -> impl ExactSizeIterator<Item = BatchCandidate<'_, T, B>> + DoubleEndedIterator {
        batch_candidates(self.generation, &self.points)
    }
}

pub(crate) fn batch_candidates<T: RealScalar, B: LinearAlgebra<T>>(
    generation: usize,
    points: &[Vector<T, B>],
) -> impl ExactSizeIterator<Item = BatchCandidate<'_, T, B>> + DoubleEndedIterator {
    points
        .iter()
        .enumerate()
        .map(move |(index, x)| BatchCandidate {
            id: BatchCandidateId { generation, index },
            x,
        })
}

/// A run whose objective evaluations are scheduled by the caller.
///
/// A session holds its initial point and configuration for the duration of the
/// run. Only one batch can be outstanding. The session reserves evaluations when
/// the batch is requested and updates the fit after a complete reply. The caller
/// decides when to stop, for example by checking the best value or the completed
/// step count. The [`Algorithm`](crate::traits::Algorithm) entry point provides
/// callback-based termination and observation.
///
/// ```
/// use ganesh::{
///     algorithms::gradient_free::BatchedDifferentialEvolution,
///     traits::{AskTell, BatchScore},
/// };
///
/// let mut solver = BatchedDifferentialEvolution::<f64>::default();
/// let mut run = solver.ask_tell([1.0, -1.0], Default::default());
/// for _ in 0..10 {
///     let Some(batch) = run.ask()? else { break };
///     // You can send these points to workers and use the IDs to collect their results.
///     let scores: Vec<_> = batch.candidates().rev().map(|candidate| BatchScore {
///         id: candidate.id,
///         fx: candidate.x.dot(candidate.x),
///     }).collect();
///     run.tell(&scores)?;
/// }
/// assert!(run.summary().unwrap().fx <= 2.0);
/// # Ok::<(), ganesh::error::GaneshError>(())
/// ```
pub trait AskTell<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Request the next batch. `None` means the run stopped. See [`Self::status`]
    /// for the reason.
    ///
    /// # Errors
    /// Returns an error if a batch is pending, an ID cannot be issued, or the budget
    /// cannot cover initialization.
    fn ask(&mut self) -> GaneshResult<Option<CandidateBatch<T, B>>>;

    /// Apply a complete set of scores, in any order.
    ///
    /// # Errors
    /// Returns an error if no batch is pending or if the scores have missing,
    /// duplicate, or unexpected candidate IDs. An invalid reply leaves the batch
    /// pending so you can correct it and send it again.
    fn tell(&mut self, scores: &[BatchScore<T>]) -> GaneshResult<()>;

    /// Discard the pending batch, returning whether there was one.
    ///
    /// The next request starts from the same search state with fresh IDs. The
    /// discarded request still counts toward evaluations and the budget.
    fn discard(&mut self) -> bool;

    /// The best fit so far, the requested evaluations, and the stop reason if available.
    fn status(&self) -> &GradientFreeStatus<T, B>;

    /// The current fit summary, available after initialization has been scored.
    fn summary(&self) -> Option<MinimizationSummary<T, B>>;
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
