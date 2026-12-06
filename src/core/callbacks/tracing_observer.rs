use crate::traits::{RunObserver, RunPhase, RunSnapshot, Status, StopReason};
use std::{num::NonZeroUsize, sync::Arc};

/// Emits structured `tracing` events from the run's borrowed status.
///
/// Events use the `ganesh::run` target. The observer emits `started` and `finished` at
/// `INFO`. With a progress interval, it also emits `progress` at `DEBUG`. Each event includes
/// the caller's `run_id`, the `phase`, `completed_steps`, `success`, and the display
/// `status`. The finish event includes the machine-readable `stop_reason` when available.
///
/// Passing the same run ID when resuming from a checkpoint lets you correlate the events.
/// Completed step counts include steps from the checkpoint. Lifecycle events follow the delivery
/// rules of [`Callbacks::with_run_observer`](super::Callbacks::with_run_observer).
///
/// ```
/// use ganesh::{
///     algorithms::gradient::{Adam, AdamConfig},
///     core::{Callbacks, MaxSteps, TracingObserver},
///     test_functions::Rosenbrock,
///     traits::Algorithm,
/// };
///
/// // Applications configure a tracing subscriber to see the events.
/// let callbacks = Callbacks::empty()
///     .with_terminator(MaxSteps(100))
///     .with_run_observer(TracingObserver::new("fit-01").with_progress_interval(10));
/// let fit = Adam::<f64>::default().process(
///     &Rosenbrock { n: 2 },
///     &(),
///     [2.0, 2.0],
///     AdamConfig::default(),
///     callbacks,
/// )?;
/// # Ok::<(), std::convert::Infallible>(())
/// ```
#[derive(Clone, Debug)]
pub struct TracingObserver {
    run_id: Arc<str>,
    progress_interval: Option<NonZeroUsize>,
}

impl TracingObserver {
    /// Create an observer for the given run ID with progress events disabled.
    pub fn new(run_id: impl Into<Arc<str>>) -> Self {
        Self {
            run_id: run_id.into(),
            progress_interval: None,
        }
    }

    /// Report progress at multiples of the interval. An interval of zero disables progress.
    pub const fn with_progress_interval(mut self, interval: usize) -> Self {
        self.progress_interval = NonZeroUsize::new(interval);
        self
    }
}

impl<S: Status> RunObserver<S> for TracingObserver {
    fn observe(&mut self, snapshot: RunSnapshot<'_, S>) {
        let RunSnapshot {
            phase,
            completed_steps,
            status,
        } = snapshot;
        match phase {
            RunPhase::Progress => {
                if self.progress_interval.is_some_and(|interval| {
                    tracing::level_enabled!(tracing::Level::DEBUG)
                        && completed_steps.is_multiple_of(interval.get())
                }) {
                    tracing::debug!(
                        target: "ganesh::run",
                        run_id = self.run_id.as_ref(),
                        phase = "progress",
                        completed_steps,
                        success = status.success(),
                        status = %status.message(),
                    );
                }
            }
            RunPhase::Started | RunPhase::Finished => {
                let phase = if phase == RunPhase::Started {
                    "started"
                } else {
                    "finished"
                };
                tracing::info!(
                    target: "ganesh::run",
                    run_id = self.run_id.as_ref(),
                    phase,
                    completed_steps,
                    success = status.success(),
                    status = %status.message(),
                    stop_reason = status.message().stop_reason().map(StopReason::as_str),
                );
            }
        }
    }
}
