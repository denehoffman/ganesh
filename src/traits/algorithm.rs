use crate::{
    core::Callbacks,
    traits::{RunPhase, Status, StopReason},
};
use std::{convert::Infallible, ops::ControlFlow};

/// A trait representing an [`Algorithm`] which can be used to solve a problem `P`.
///
/// This trait is implemented for the algorithms found in the [`algorithms`](`crate::algorithms`) module and contains
/// all the methods needed to [`process`](`Algorithm::process`) a problem.
pub trait Algorithm<P, S: Status, U = (), E = Infallible>: Send + Sync {
    /// A type which holds a summary of the algorithm's ending state.
    type Summary;
    /// The configuration struct for the algorithm.
    type Config;
    /// The initialization payload for a single run.
    type Init;

    /// Any setup work done before the main steps of the algorithm should be done here.
    ///
    /// # Errors
    ///
    /// Returns an `Err(E)` if any internal evaluation of the problem `P` fails.
    fn initialize(
        &mut self,
        problem: &P,
        status: &mut S,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<(), E>;
    /// The main "step" of an algorithm, which is repeated until termination conditions are met or
    /// the max number of steps have been taken.
    ///
    /// # Errors
    ///
    /// Returns an `Err(E)` if any internal evaluation of the problem `P` fails.
    fn step(
        &mut self,
        current_step: usize,
        problem: &P,
        status: &mut S,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E>;

    /// Check for a solver-driven stop at a valid run boundary before external callbacks.
    /// Set the status message before breaking. A successful step counts even if this check
    /// stops the run.
    fn check_termination(&self, _status: &mut S, _config: &Self::Config) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }

    /// Runs any steps needed by the [`Algorithm`] after termination or convergence. This will run
    /// regardless of whether the [`Algorithm`] converged. Implementations may record failures
    /// of optional work in the status for inclusion in the summary.
    ///
    /// # Errors
    ///
    /// Returns an `Err(E)` if the algorithm propagates a postprocessing error.
    #[allow(unused_variables)]
    fn postprocessing(
        &mut self,
        problem: &P,
        status: &mut S,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        Ok(())
    }

    /// Generates a new [`Algorithm::Summary`] from the current state of the [`Algorithm`], which can be displayed or used elsewhere.
    /// The driver's completed-step total is available on `status.message()`.
    ///
    /// # Errors
    ///
    /// Returns an `Err(E)` if any internal evaluation of the problem `P` fails.
    #[allow(unused_variables)]
    fn summarize(
        &self,
        current_step: usize,
        problem: &P,
        status: &S,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<Self::Summary, E>;

    /// Reset the algorithm to its initial state.
    fn reset(&mut self) {}

    /// Process the given problem using this [`Algorithm`].
    ///
    /// This method runs [`Algorithm::initialize`] and checks status invariants and the
    /// [`Terminator::check_on_start`](crate::traits::Terminator::check_on_start) hooks before
    /// the first step. At each valid boundary, it checks solver termination before callbacks.
    /// After termination it runs [`Algorithm::postprocessing`] and [`Algorithm::summarize`].
    ///
    /// Built-in local and population-based minimizers validate starting geometry before calling
    /// the objective, so an incompatible starting point is reported as
    /// [`StopReason::InvalidInitialization`].
    ///
    /// # Errors
    ///
    /// Propagates errors returned by initialization, steps, postprocessing, or summarization.
    fn process<I, C>(
        &mut self,
        problem: &P,
        args: &U,
        init: I,
        config: Self::Config,
        callbacks: C,
    ) -> Result<Self::Summary, E>
    where
        I: Into<Self::Init>,
        C: Into<Callbacks<Self, P, S, U, E, Self::Config>>,
        Self: Sized,
    {
        let init = init.into();
        let mut status = S::default();
        let mut cbs: Callbacks<Self, P, S, U, E, Self::Config> = callbacks.into();
        self.initialize(problem, &mut status, args, &init, &config)?;
        let current_step =
            run_and_finalize(self, problem, args, &config, &mut status, &mut cbs, 0)?;
        self.summarize(current_step, problem, &status, args, &init, &config)
    }

    /// Process the given problem using this [`Algorithm`] and the algorithm's default callbacks.
    ///
    /// Uses the same lifecycle as [`Algorithm::process`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Algorithm::process`].
    fn process_with_default_callbacks<I>(
        &mut self,
        problem: &P,
        user_data: &U,
        init: I,
        config: Self::Config,
    ) -> Result<Self::Summary, E>
    where
        I: Into<Self::Init>,
        Self: Sized,
    {
        self.process(problem, user_data, init, config, Self::default_callbacks())
    }

    /// Process the given problem using this [`Algorithm`] with default config and default callbacks.
    ///
    /// This method is similar to [`Algorithm::process`], except it uses
    /// [`Default::default`] for the algorithm configuration and
    /// [`Algorithm::default_callbacks`] for the callback set.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Algorithm::process`].
    fn process_default<I>(
        &mut self,
        problem: &P,
        user_data: &U,
        init: I,
    ) -> Result<Self::Summary, E>
    where
        I: Into<Self::Init>,
        Self: Sized,
        Self::Config: Default,
    {
        self.process(
            problem,
            user_data,
            init,
            Self::Config::default(),
            Self::default_callbacks(),
        )
    }

    /// Provides a set of reasonable default callbacks specific to this [`Algorithm`].
    fn default_callbacks() -> Callbacks<Self, P, S, U, E, Self::Config>
    where
        Self: Sized,
    {
        Callbacks::empty()
    }
}

/// Run the shared step loop and postprocess after initialization or checkpoint restore.
pub(super) fn run_and_finalize<A, P, S, U, E>(
    algorithm: &mut A,
    problem: &P,
    args: &U,
    config: &A::Config,
    status: &mut S,
    callbacks: &mut Callbacks<A, P, S, U, E, A::Config>,
    mut current_step: usize,
) -> Result<usize, E>
where
    S: Status,
    A: Algorithm<P, S, U, E>,
{
    let (fallback, completed_steps) = if status.check_invariants().is_break() {
        (StopReason::InvalidState, current_step)
    } else {
        status.set_message().clear_run_stop();
        callbacks.observe_run(RunPhase::Started, current_step, status);
        if algorithm.check_termination(status, config).is_break()
            || callbacks
                .check_initial_state(current_step, algorithm, problem, status, args, config)
                .is_break()
        {
            (StopReason::Callback, current_step)
        } else {
            loop {
                algorithm.step(current_step, problem, status, args, config)?;
                if status.check_invariants().is_break() {
                    break (StopReason::InvalidState, current_step);
                }
                let next_step = current_step.saturating_add(1);
                let stopped = algorithm.check_termination(status, config).is_break()
                    || callbacks
                        .check_for_termination(
                            current_step,
                            algorithm,
                            problem,
                            status,
                            args,
                            config,
                        )
                        .is_break();
                callbacks.observe_run(RunPhase::Progress, next_step, status);
                if stopped {
                    break (StopReason::Callback, next_step);
                }
                current_step = next_step;
            }
        }
    };
    status.set_message().record_stop(fallback);
    algorithm.postprocessing(problem, status, args, config)?;
    status.set_message().record_completed_steps(completed_steps);
    callbacks.observe_run(RunPhase::Finished, completed_steps, status);
    Ok(current_step)
}

/// Optional parameter labels shared by algorithm configurations and summaries.
pub trait SupportsParameterNames
where
    Self: Sized,
{
    /// A helper method to get the mutable internal parameter name storage.
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>>;
    /// Set the names associated with each parameter.
    fn with_parameter_names<I, S>(mut self, parameter_names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        *self.get_parameter_names_mut() = Some(
            parameter_names
                .into_iter()
                .map(|name| name.as_ref().to_string())
                .collect(),
        );
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::{AtomicAbortSignal, CheckpointOnSignal, CheckpointStore, MaxSteps},
        traits::{
            AbortSignal, CheckpointableAlgorithm, RunSnapshot, StatusMessage, StatusType,
            Terminator,
        },
    };
    use serde::{Deserialize, Serialize};
    use std::{cell::RefCell, convert::Infallible, ops::ControlFlow, rc::Rc};

    #[derive(Clone, Default, Serialize, Deserialize)]
    struct InvariantStatus {
        message: StatusMessage,
        invalid: bool,
    }

    impl Status for InvariantStatus {
        fn reset(&mut self) {
            self.message.reset();
            self.invalid = false;
        }

        fn message(&self) -> &StatusMessage {
            &self.message
        }

        fn set_message(&mut self) -> &mut StatusMessage {
            &mut self.message
        }

        fn check_invariants(&mut self) -> ControlFlow<()> {
            if self.invalid {
                self.message.fail_with_message("invariant failed");
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        }
    }

    impl crate::traits::ProgressStatus for InvariantStatus {}

    #[derive(Default)]
    struct InvariantAlgorithm {
        initializations: usize,
        steps: usize,
        finalizations: usize,
    }

    #[derive(Clone, Copy)]
    struct InvariantConfig {
        fail_after_initialize: bool,
        fail_after_step: bool,
    }

    impl Algorithm<(), InvariantStatus, (), Infallible> for InvariantAlgorithm {
        type Summary = (usize, StatusMessage);
        type Config = InvariantConfig;
        type Init = ();

        fn initialize(
            &mut self,
            _problem: &(),
            status: &mut InvariantStatus,
            _args: &(),
            _init: &Self::Init,
            config: &Self::Config,
        ) -> Result<(), Infallible> {
            self.initializations += 1;
            status.message.initialize();
            status.invalid = config.fail_after_initialize;
            Ok(())
        }

        fn step(
            &mut self,
            _current_step: usize,
            _problem: &(),
            status: &mut InvariantStatus,
            _args: &(),
            config: &Self::Config,
        ) -> Result<(), Infallible> {
            self.steps += 1;
            status.message.step();
            status.invalid = config.fail_after_step;
            Ok(())
        }

        fn postprocessing(
            &mut self,
            _problem: &(),
            _status: &mut InvariantStatus,
            _args: &(),
            _config: &Self::Config,
        ) -> Result<(), Infallible> {
            self.finalizations += 1;
            Ok(())
        }

        fn summarize(
            &self,
            _current_step: usize,
            _problem: &(),
            status: &InvariantStatus,
            _args: &(),
            _init: &Self::Init,
            _config: &Self::Config,
        ) -> Result<Self::Summary, Infallible> {
            Ok((self.steps, status.message.clone()))
        }
    }

    impl CheckpointableAlgorithm<(), InvariantStatus> for InvariantAlgorithm {
        type Checkpoint = (InvariantStatus, usize);

        fn checkpoint(&self, status: &InvariantStatus, next_step: usize) -> Self::Checkpoint {
            (status.clone(), next_step)
        }

        fn restore(
            &mut self,
            checkpoint: &Self::Checkpoint,
            _config: &Self::Config,
        ) -> crate::error::GaneshResult<(InvariantStatus, usize)> {
            Ok(checkpoint.clone())
        }
    }

    #[test]
    fn zero_step_budget_initializes_and_finalizes_without_observing_a_step() {
        let mut algorithm = InvariantAlgorithm::default();
        let config = InvariantConfig {
            fail_after_initialize: false,
            fail_after_step: false,
        };
        let events = Rc::new(RefCell::new(Vec::new()));
        let recorded = events.clone();
        let callbacks = Callbacks::empty()
            .with_run_observer(move |snapshot: RunSnapshot<'_, InvariantStatus>| {
                recorded
                    .borrow_mut()
                    .push((snapshot.phase, snapshot.completed_steps));
            })
            .with_terminator(Rc::new(RefCell::new(MaxSteps(0))));
        let (steps, message) = algorithm.process(&(), &(), (), config, callbacks).unwrap();

        assert_eq!(steps, 0);
        assert_eq!(algorithm.initializations, 1);
        assert_eq!(algorithm.finalizations, 1);
        assert_eq!(
            *events.borrow(),
            [(RunPhase::Started, 0), (RunPhase::Finished, 0)]
        );
        assert_eq!(message.text(), Some("Maximum number of steps reached (0)"));
        assert_eq!(message.stop_reason(), Some(StopReason::StepLimit));
        assert_eq!(message.completed_steps(), Some(0));
    }

    #[test]
    fn resume_counts_saved_steps_toward_the_budget() {
        let config = InvariantConfig {
            fail_after_initialize: false,
            fail_after_step: false,
        };
        for (limit, new_steps) in [(0, 0), (3, 0), (4, 0), (5, 1), (6, 2)] {
            let mut algorithm = InvariantAlgorithm::default();
            let checkpoint = algorithm.checkpoint(&InvariantStatus::default(), 4);
            let events = Rc::new(RefCell::new(Vec::new()));
            let recorded = events.clone();
            let callbacks = Callbacks::<_, _, InvariantStatus, _, _, _>::empty()
                .with_terminator(MaxSteps(limit))
                .with_run_observer(move |snapshot: RunSnapshot<'_, InvariantStatus>| {
                    if snapshot.phase == RunPhase::Finished {
                        assert_eq!(
                            snapshot.status.message.stop_reason(),
                            Some(StopReason::StepLimit)
                        );
                        assert_eq!(
                            snapshot.status.message.completed_steps(),
                            Some(snapshot.completed_steps)
                        );
                    }
                    recorded
                        .borrow_mut()
                        .push((snapshot.phase, snapshot.completed_steps));
                });
            let (steps, message) = algorithm
                .process_from_checkpoint(&(), &(), (), config, &checkpoint, callbacks)
                .unwrap();

            assert_eq!(steps, new_steps, "budget {limit}");
            assert_eq!(algorithm.initializations, 0);
            assert_eq!(algorithm.finalizations, 1);
            assert_eq!(message.stop_reason(), Some(StopReason::StepLimit));
            assert_eq!(message.completed_steps(), Some(4 + new_steps));
            let mut expected = vec![(RunPhase::Started, 4)];
            expected.extend((5..=4 + new_steps).map(|step| (RunPhase::Progress, step)));
            expected.push((RunPhase::Finished, 4 + new_steps));
            assert_eq!(*events.borrow(), expected);
            assert_eq!(
                message.text_or_empty(),
                format!("Maximum number of steps reached ({limit})")
            );
        }
    }

    #[test]
    fn cancellation_and_checkpoint_stops_are_distinct() {
        let config = InvariantConfig {
            fail_after_initialize: false,
            fail_after_step: false,
        };
        let signal = AtomicAbortSignal::new();
        let mut algorithm = InvariantAlgorithm::default();
        signal.abort();
        let (_, cancelled) = algorithm
            .process(
                &(),
                &(),
                (),
                config,
                Callbacks::empty().with_terminator(signal.clone()),
            )
            .unwrap();
        assert_eq!(cancelled.stop_reason(), Some(StopReason::Cancelled));
        assert_eq!(cancelled.completed_steps(), Some(1));
        assert!(!signal.is_aborted());

        let store = CheckpointStore::default();
        let sink = store.clone();
        signal.abort();
        let (_, checkpointed) = algorithm
            .process(
                &(),
                &(),
                (),
                config,
                Callbacks::empty()
                    .with_terminator(CheckpointOnSignal::new(signal, move |checkpoint| {
                        sink.save(checkpoint)
                    })),
            )
            .unwrap();
        assert_eq!(checkpointed.stop_reason(), Some(StopReason::Checkpoint));
        let (saved_status, next_step) = store.load().unwrap();
        assert_eq!(next_step, 1);
        assert_eq!(checkpointed.completed_steps(), Some(next_step));
        assert_eq!(saved_status.message.stop_reason(), None);
        assert_eq!(saved_status.message.completed_steps(), None);
    }

    #[test]
    fn display_text_and_previous_stop_do_not_classify_a_custom_callback() {
        #[derive(Clone)]
        struct Stop;

        impl Terminator<InvariantAlgorithm, (), InvariantStatus, (), Infallible, InvariantConfig> for Stop {
            fn check_on_start(&mut self, _: usize, _: &mut InvariantStatus) -> ControlFlow<()> {
                ControlFlow::Break(())
            }

            fn check_for_termination(
                &mut self,
                _: usize,
                _: &mut InvariantAlgorithm,
                _: &(),
                _: &mut InvariantStatus,
                _: &(),
                _: &InvariantConfig,
            ) -> ControlFlow<()> {
                ControlFlow::Break(())
            }
        }

        let config = InvariantConfig {
            fail_after_initialize: false,
            fail_after_step: false,
        };
        let mut algorithm = InvariantAlgorithm::default();
        let (_, first_stop) = algorithm
            .process(
                &(),
                &(),
                (),
                config,
                Callbacks::empty().with_terminator(MaxSteps(0)),
            )
            .unwrap();
        let checkpoint = (
            InvariantStatus {
                message: first_stop,
                invalid: false,
            },
            0,
        );
        let (steps, stopped) = algorithm
            .process_from_checkpoint(
                &(),
                &(),
                (),
                config,
                &checkpoint,
                Callbacks::empty().with_terminator(Stop),
            )
            .unwrap();
        assert_eq!(steps, 0);
        assert_eq!(stopped.text(), Some("Maximum number of steps reached (0)"));
        assert_eq!(stopped.stop_reason(), Some(StopReason::Callback));
        assert_eq!(stopped.completed_steps(), Some(0));
    }

    #[test]
    fn process_checks_status_invariants_after_initialize() {
        let mut algorithm = InvariantAlgorithm::default();
        let config = InvariantConfig {
            fail_after_initialize: true,
            fail_after_step: false,
        };

        let (steps, message) = algorithm
            .process(
                &(),
                &(),
                (),
                config,
                Callbacks::empty().with_terminator(MaxSteps(0)),
            )
            .unwrap();

        assert_eq!(steps, 0);
        assert!(matches!(message.status_type, StatusType::Failed));
        assert_eq!(message.text(), Some("invariant failed"));
        assert_eq!(message.stop_reason(), Some(StopReason::InvalidState));
        assert_eq!(message.completed_steps(), Some(0));
    }

    #[test]
    fn process_checks_status_invariants_after_step() {
        let mut algorithm = InvariantAlgorithm::default();
        let config = InvariantConfig {
            fail_after_initialize: false,
            fail_after_step: true,
        };

        let (steps, message) = algorithm
            .process(
                &(),
                &(),
                (),
                config,
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();

        assert_eq!(steps, 1);
        assert!(matches!(message.status_type, StatusType::Failed));
        assert_eq!(message.text(), Some("invariant failed"));
        assert_eq!(message.completed_steps(), Some(0));
    }
}
