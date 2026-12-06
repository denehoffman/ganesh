use crate::error::GaneshResult;
use crate::traits::{AbortSignal, CheckpointableAlgorithm, Status, StopReason, Terminator};
use parking_lot::Mutex;
use std::{any::type_name, ops::ControlFlow, sync::Arc};

mod file;
pub use file::{CheckpointFile, DiskCheckpoint};

pub(crate) fn checkpoint_type_name<T>() -> String {
    let name = type_name::<T>();
    let mut stable_name = String::with_capacity(name.len());
    let separator = |c: char| {
        matches!(
            c,
            ' ' | '(' | ')' | '<' | '>' | ',' | '[' | ']' | ';' | '&' | '*'
        )
    };

    // Version-one checkpoints record provider paths, including inside generic line searches.
    for part in name.split_inclusive(separator) {
        let path = part.trim_end_matches(separator);
        stable_name.push_str(match path {
            "ganesh::core::linalg::nalgebra_backend::NalgebraProvider" => {
                "ganesh::core::linalg::NalgebraProvider"
            }
            "ganesh::core::linalg::ndarray_backend::NdArrayProvider" => {
                "ganesh::core::linalg::NdArrayProvider"
            }
            _ => path,
        });
        stable_name.push_str(&part[path.len()..]);
    }
    stable_name
}

/// Action taken after a checkpoint is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CheckpointAction {
    /// Save the checkpoint and continue running.
    Continue,
    /// Save the checkpoint and stop the current run.
    #[default]
    Stop,
}

/// An in-memory checkpoint sink for callbacks and signal-triggered saves.
#[derive(Clone)]
pub struct CheckpointStore<T> {
    checkpoint: Arc<Mutex<Option<T>>>,
}

impl<T> Default for CheckpointStore<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> CheckpointStore<T> {
    /// Create an empty checkpoint store.
    pub fn new() -> Self {
        Self {
            checkpoint: Arc::new(Mutex::new(None)),
        }
    }

    /// Replace the stored checkpoint.
    pub fn save(&self, checkpoint: T) {
        *self.checkpoint.lock() = Some(checkpoint);
    }

    /// Return a clone of the latest saved checkpoint, if any.
    pub fn load(&self) -> Option<T>
    where
        T: Clone,
    {
        self.checkpoint.lock().clone()
    }

    /// Return `true` if a checkpoint is currently stored.
    pub fn has_checkpoint(&self) -> bool {
        self.checkpoint.lock().is_some()
    }
}

/// A terminator which checkpoints a run when an [`AbortSignal`] is triggered.
///
/// The sink can be a closure that takes the saved algorithm state, or a [`CheckpointFile`]
/// that writes it to disk using the current run configuration. A failed disk save stops
/// the run with [`StopReason::CheckpointFailure`].
#[derive(Clone)]
pub struct CheckpointOnSignal<Sig, Sink> {
    signal: Sig,
    sink: Sink,
    action: CheckpointAction,
}

trait SaveCheckpoint<D, C> {
    fn save_checkpoint(&mut self, checkpoint: D, config: &C) -> GaneshResult<()>;
}

impl<D, C, F: FnMut(D)> SaveCheckpoint<D, C> for F {
    fn save_checkpoint(&mut self, checkpoint: D, _: &C) -> GaneshResult<()> {
        self(checkpoint);
        Ok(())
    }
}

impl<D: DiskCheckpoint<C>, C> SaveCheckpoint<D, C> for CheckpointFile {
    fn save_checkpoint(&mut self, checkpoint: D, config: &C) -> GaneshResult<()> {
        self.save(&checkpoint, config)
    }
}

impl<Sig, Sink> CheckpointOnSignal<Sig, Sink> {
    /// Create a new signal-triggered checkpoint terminator.
    pub const fn new(signal: Sig, sink: Sink) -> Self {
        Self {
            signal,
            sink,
            action: CheckpointAction::Stop,
        }
    }

    /// Set whether checkpointing should stop or continue the run.
    pub const fn with_action(mut self, action: CheckpointAction) -> Self {
        self.action = action;
        self
    }
}

impl<A, P, S, U, E, C, Sig, Sink> Terminator<A, P, S, U, E, C> for CheckpointOnSignal<Sig, Sink>
where
    A: CheckpointableAlgorithm<P, S, U, E, Config = C>,
    S: Status,
    Sig: AbortSignal + Clone,
    Sink: SaveCheckpoint<A::Checkpoint, C> + Clone + Send + Sync + 'static,
{
    fn check_for_termination(
        &mut self,
        current_step: usize,
        algorithm: &mut A,
        _problem: &P,
        status: &mut S,
        _args: &U,
        config: &C,
    ) -> ControlFlow<()> {
        if self.signal.is_aborted() {
            let checkpoint = algorithm.checkpoint(status, current_step.saturating_add(1));
            let result = self.sink.save_checkpoint(checkpoint, config);
            self.signal.reset();
            let message = status.set_message();
            if let Err(error) = result {
                message.fail_with_message(error.to_string());
                message.set_stop_reason(StopReason::CheckpointFailure);
                return ControlFlow::Break(());
            }
            message.custom("Checkpoint requested");
            if self.action == CheckpointAction::Stop {
                message.set_stop_reason(StopReason::Checkpoint);
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    }
}

/// A signal alias intended for checkpoint-triggered pause/resume workflows.
pub type AtomicCheckpointSignal = crate::core::AtomicAbortSignal;

/// A signal alias intended for checkpoint-triggered pause/resume workflows.
pub type CtrlCCheckpointSignal = crate::core::CtrlCAbortSignal;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_store_roundtrip() {
        let store = CheckpointStore::new();
        assert!(!store.has_checkpoint());
        store.save(7usize);
        assert!(store.has_checkpoint());
        assert_eq!(store.load(), Some(7));
    }
}
