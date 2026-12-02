use crate::{
    core::Callbacks,
    error::{GaneshError, GaneshResult},
    traits::{Algorithm, Status},
};
use std::convert::Infallible;

use super::algorithm::run_until_terminated;

/// A trait for algorithms which can save and restore step-boundary checkpoints.
pub trait CheckpointableAlgorithm<P, S: Status, U = (), E = Infallible>:
    Algorithm<P, S, U, E>
{
    /// The checkpoint type used to resume the algorithm.
    type Checkpoint: Clone;

    /// Create a checkpoint that resumes at `next_step`.
    fn checkpoint(&self, status: &S, next_step: usize) -> Self::Checkpoint;

    /// Restore the algorithm and status from a prior checkpoint.
    ///
    /// Use a config compatible with the original run. Algorithms may recompute derived internal
    /// state during restore.
    ///
    /// # Errors
    /// Returns a configuration error if the checkpoint cannot be restored with the supplied config.
    fn restore(
        &mut self,
        checkpoint: &Self::Checkpoint,
        config: &Self::Config,
    ) -> GaneshResult<(S, usize)>;

    /// Continue processing from a prior checkpoint.
    ///
    /// This resumes from the saved `next_step` boundary recorded in the checkpoint rather than
    /// rerunning initialization. The status invariant and terminator start checks run at
    /// that boundary before another step can execute.
    /// Use the same objective and coordinate mapping because saved values are reused.
    ///
    /// # Errors
    ///
    /// Returns an error if restore, a subsequent step, postprocessing, or summarization fails.
    /// Errors from the algorithm's problem callbacks are carried by [`GaneshError::Evaluation`].
    fn process_from_checkpoint<C>(
        &mut self,
        problem: &P,
        args: &U,
        init: Self::Init,
        config: Self::Config,
        checkpoint: &Self::Checkpoint,
        callbacks: C,
    ) -> GaneshResult<Self::Summary, E>
    where
        C: Into<Callbacks<Self, P, S, U, E, Self::Config>>,
        Self: Sized,
    {
        let (mut status, next_step) = self
            .restore(checkpoint, &config)
            .map_err(GaneshError::with_evaluation_error)?;
        let mut cbs: Callbacks<Self, P, S, U, E, Self::Config> = callbacks.into();
        let current_step = run_until_terminated(
            self,
            problem,
            args,
            &config,
            &mut status,
            &mut cbs,
            next_step,
        )
        .map_err(GaneshError::Evaluation)?;
        self.postprocessing(problem, &mut status, args, &config)
            .map_err(GaneshError::Evaluation)?;
        self.summarize(current_step, problem, &status, args, &init, &config)
            .map_err(GaneshError::Evaluation)
    }
}
