use crate::traits::{
    Algorithm, Observer, ProgressStatus, RunObserver, RunPhase, RunSnapshot, Status, StopReason,
    Terminator,
};
use std::{
    fmt::{Debug, Write},
    ops::ControlFlow,
};

#[cfg(feature = "tracing")]
mod tracing_observer;
#[cfg(feature = "tracing")]
pub use tracing_observer::TracingObserver;

#[cold]
fn notify_run_observers<S>(
    observers: &mut [Box<dyn RunObserver<S>>],
    phase: RunPhase,
    completed_steps: usize,
    status: &S,
) {
    for observer in observers {
        observer.observe(RunSnapshot {
            phase,
            completed_steps,
            status,
        });
    }
}

enum CallbackLike<A, P, S, U, E, C> {
    Terminator(Box<dyn Terminator<A, P, S, U, E, C>>),
    Observer(Box<dyn Observer<A, P, S, U, E, C>>),
}
impl<A, P, S, U, E, C> Clone for CallbackLike<A, P, S, U, E, C> {
    fn clone(&self) -> Self {
        match self {
            Self::Terminator(t) => Self::Terminator(dyn_clone::clone_box(&**t)),
            Self::Observer(o) => Self::Observer(dyn_clone::clone_box(&**o)),
        }
    }
}
impl<A, P, S, U, E, C> CallbackLike<A, P, S, U, E, C>
where
    A: Algorithm<P, S, U, E, Config = C>,
    S: Status,
{
    fn callback(
        &mut self,
        current_step: usize,
        algorithm: &mut A,
        problem: &P,
        status: &mut S,
        args: &U,
        config: &C,
    ) -> ControlFlow<()> {
        match self {
            Self::Terminator(terminator) => terminator.check_for_termination(
                current_step,
                algorithm,
                problem,
                status,
                args,
                config,
            ),
            Self::Observer(observer) => {
                observer.observe(current_step, algorithm, problem, status, args, config);
                ControlFlow::Continue(())
            }
        }
    }
}

/// Termination policies and observers used by [`Algorithm::process`].
#[derive(Clone)]
pub struct Callbacks<A, P, S, U, E, C> {
    callbacks: Vec<CallbackLike<A, P, S, U, E, C>>,
    initial_terminators: Vec<CallbackLike<A, P, S, U, E, C>>,
    run_observers: Vec<Box<dyn RunObserver<S>>>,
}
impl<A, P, S, U, E, C> Callbacks<A, P, S, U, E, C>
where
    A: Algorithm<P, S, U, E, Config = C>,
    S: Status,
{
    /// Create an empty set of callbacks.
    pub const fn empty() -> Self {
        Self {
            callbacks: Vec::new(),
            initial_terminators: Vec::new(),
            run_observers: Vec::new(),
        }
    }

    /// Test a condition once on the initialized or restored algorithm, before stepping.
    ///
    /// After ordinary [`Terminator::check_on_start`] hooks, this calls
    /// [`Terminator::check_for_termination`] with the next step index. Use it
    /// for conditions defined at the initial point, such as a projected
    /// gradient tolerance on a warm start. Step counters and tests of
    /// changes between iterates require a completed step. Register a
    /// separate [`Self::with_terminator`] for checks after each step.
    pub fn with_initial_terminator<T>(mut self, terminator: T) -> Self
    where
        T: Terminator<A, P, S, U, E, C> + 'static,
    {
        self.initial_terminators
            .push(CallbackLike::Terminator(Box::new(terminator)));
        self
    }

    pub(crate) fn check_initial_state(
        &mut self,
        next_step: usize,
        algorithm: &mut A,
        problem: &P,
        status: &mut S,
        args: &U,
        config: &C,
    ) -> ControlFlow<()> {
        self.check_on_start(next_step, status)?;
        self.initial_terminators
            .iter_mut()
            .try_for_each(|callback| {
                callback.callback(next_step, algorithm, problem, status, args, config)
            })
    }

    /// Return the set of [`Callbacks`] with an additional [`Terminator`] added.
    pub fn with_terminator<T>(mut self, terminator: T) -> Self
    where
        T: Terminator<A, P, S, U, E, C> + 'static,
    {
        self.callbacks
            .push(CallbackLike::Terminator(Box::new(terminator)));
        self
    }

    /// Return the callbacks with a [`Terminator`] inserted before existing callbacks.
    pub fn with_terminator_first<T>(mut self, terminator: T) -> Self
    where
        T: Terminator<A, P, S, U, E, C> + 'static,
    {
        self.callbacks
            .insert(0, CallbackLike::Terminator(Box::new(terminator)));
        self
    }

    /// Return the set of [`Callbacks`] with an additional [`Observer`] added.
    pub fn with_observer<O>(mut self, observer: O) -> Self
    where
        O: Observer<A, P, S, U, E, C> + 'static,
    {
        self.callbacks
            .push(CallbackLike::Observer(Box::new(observer)));
        self
    }

    /// Return the callbacks with an [`Observer`] inserted before existing callbacks.
    pub fn with_observer_first<O>(mut self, observer: O) -> Self
    where
        O: Observer<A, P, S, U, E, C> + 'static,
    {
        self.callbacks
            .insert(0, CallbackLike::Observer(Box::new(observer)));
        self
    }

    /// Observe a valid start, each valid completed step, and the status after postprocessing.
    ///
    /// Progress is delivered after the step's termination checks, including when they stop
    /// the run. The final snapshot is delivered before summarization. If initialization,
    /// a step, or postprocessing returns an error, the run propagates it without a final snapshot.
    /// Run observers are called in registration order.
    pub fn with_run_observer(mut self, observer: impl RunObserver<S> + 'static) -> Self {
        self.run_observers.push(Box::new(observer));
        self
    }

    pub(crate) fn observe_run(&mut self, phase: RunPhase, completed_steps: usize, status: &S) {
        if !self.run_observers.is_empty() {
            notify_run_observers(&mut self.run_observers, phase, completed_steps, status);
        }
    }

    /// Run the terminators' start checks in order, stopping at the first break.
    pub fn check_on_start(&mut self, next_step: usize, status: &mut S) -> ControlFlow<()> {
        self.callbacks
            .iter_mut()
            .try_for_each(|callback| match callback {
                CallbackLike::Terminator(terminator) => {
                    terminator.check_on_start(next_step, status)
                }
                CallbackLike::Observer(_) => ControlFlow::Continue(()),
            })
    }

    /// Run the callbacks after a step in order, stopping at the first break.
    pub fn check_for_termination(
        &mut self,
        current_step: usize,
        algorithm: &mut A,
        problem: &P,
        status: &mut S,
        args: &U,
        config: &C,
    ) -> ControlFlow<()> {
        if self.callbacks.iter_mut().any(|callback| {
            callback
                .callback(current_step, algorithm, problem, status, args, config)
                .is_break()
        }) {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
}

/// A [`Terminator`] that limits the total number of algorithm steps, including checkpointed steps.
///
/// A limit of zero allows initialization and postprocessing without running an algorithm step.
/// These phases can evaluate the problem independently of the step limit.
#[derive(Copy, Clone)]
pub struct MaxSteps(pub usize);
impl Default for MaxSteps {
    fn default() -> Self {
        Self(4000)
    }
}
impl MaxSteps {
    fn check_completed_steps(&self, completed: usize, status: &mut impl Status) -> ControlFlow<()> {
        if completed >= self.0 {
            let message = status.set_message();
            message.custom(format!("Maximum number of steps reached ({})", self.0));
            message.set_stop_reason(StopReason::StepLimit);
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
}
impl<A, P, S, U, E, C> Terminator<A, P, S, U, E, C> for MaxSteps
where
    A: Algorithm<P, S, U, E, Config = C>,
    S: Status,
{
    fn check_on_start(&mut self, next_step: usize, status: &mut S) -> ControlFlow<()> {
        self.check_completed_steps(next_step, status)
    }

    fn check_for_termination(
        &mut self,
        current_step: usize,
        _algorithm: &mut A,
        _problem: &P,
        status: &mut S,
        _args: &U,
        _config: &C,
    ) -> ControlFlow<()> {
        self.check_completed_steps(current_step.saturating_add(1), status)
    }
}

/// Prints the full status at the start, after each completed step, and after postprocessing.
///
/// ```rust
/// use ganesh::traits::*;
/// use ganesh::algorithms::gradient_free::{NelderMead, NelderMeadConfig};
/// use ganesh::test_functions::Rosenbrock;
/// use ganesh::core::DebugObserver;
///
/// let problem = Rosenbrock { n: 2 };
/// let mut nm: NelderMead = Default::default();
/// let config = NelderMeadConfig::default();
/// let result = nm
///     .process(
///         &problem,
///         &(),
///         [2.3, 3.4],
///         config,
///         NelderMead::default_callbacks().with_run_observer(DebugObserver),
///     )
///     .unwrap();
/// assert!(result.message.success());
/// ```
#[derive(Copy, Clone)]
pub struct DebugObserver;
impl<S: Status + Debug> RunObserver<S> for DebugObserver {
    fn observe(&mut self, snapshot: RunSnapshot<'_, S>) {
        println!(
            "{:?} ({} completed steps)\n{:#?}",
            snapshot.phase, snapshot.completed_steps, snapshot.status
        );
    }
}

/// Prints a concise update at the start, every `interval` completed steps, and after postprocessing.
///
/// The step count includes steps from a restored checkpoint. Each line begins with
/// `step=<n> phase=<phase>`, followed by the status's progress fields.
#[derive(Clone)]
pub struct ProgressObserver {
    interval: usize,
    emitted_lines: usize,
    line_buffer: String,
}

impl ProgressObserver {
    /// Create a new [`ProgressObserver`] with the given reporting interval.
    pub fn new(interval: usize) -> Self {
        Self {
            interval: interval.max(1),
            emitted_lines: 0,
            line_buffer: String::new(),
        }
    }

    /// Return the configured reporting interval.
    pub const fn interval(&self) -> usize {
        self.interval
    }

    /// Return the number of progress lines emitted so far.
    pub const fn emitted_lines(&self) -> usize {
        self.emitted_lines
    }
}

impl Default for ProgressObserver {
    fn default() -> Self {
        Self::new(1)
    }
}

impl<S: ProgressStatus> RunObserver<S> for ProgressObserver {
    fn observe(&mut self, snapshot: RunSnapshot<'_, S>) {
        if snapshot.phase == RunPhase::Progress
            && !snapshot.completed_steps.is_multiple_of(self.interval)
        {
            return;
        }
        self.line_buffer.clear();
        let _ = write!(
            &mut self.line_buffer,
            "step={} phase={:?} ",
            snapshot.completed_steps, snapshot.phase
        );
        let _ = snapshot.status.write_progress(&mut self.line_buffer);
        println!("{}", self.line_buffer);
        self.emitted_lines += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{ProgressStatus, StatusMessage};
    use serde::{Deserialize, Serialize};
    use std::{cell::RefCell, convert::Infallible, rc::Rc};

    #[derive(Clone, Default, Serialize, Deserialize)]
    struct DummyStatus {
        message: StatusMessage,
    }

    impl Status for DummyStatus {
        fn reset(&mut self) {
            self.message.reset();
        }

        fn message(&self) -> &StatusMessage {
            &self.message
        }

        fn set_message(&mut self) -> &mut StatusMessage {
            &mut self.message
        }
    }

    impl ProgressStatus for DummyStatus {}

    #[derive(Default)]
    struct DummyAlgorithm;

    impl Algorithm<(), DummyStatus, (), Infallible> for DummyAlgorithm {
        type Summary = ();
        type Config = ();
        type Init = ();

        fn initialize(
            &mut self,
            _problem: &(),
            status: &mut DummyStatus,
            _args: &(),
            _init: &Self::Init,
            _config: &Self::Config,
        ) -> Result<(), Infallible> {
            status.set_message().initialize();
            Ok(())
        }

        fn step(
            &mut self,
            current_step: usize,
            _problem: &(),
            status: &mut DummyStatus,
            _args: &(),
            _config: &Self::Config,
        ) -> Result<(), Infallible> {
            status
                .set_message()
                .step_with_message(format!("step {}", current_step));
            Ok(())
        }

        fn summarize(
            &self,
            _current_step: usize,
            _problem: &(),
            _status: &DummyStatus,
            _args: &(),
            _init: &Self::Init,
            _config: &Self::Config,
        ) -> Result<Self::Summary, Infallible> {
            Ok(())
        }
    }

    #[test]
    fn progress_observer_formats_one_line_status() {
        let mut status = DummyStatus::default();
        status.set_message().step_with_message("EXPAND");
        let mut observer = ProgressObserver::default();
        observer.observe(RunSnapshot {
            phase: RunPhase::Progress,
            completed_steps: 7,
            status: &status,
        });

        assert_eq!(
            observer.line_buffer,
            "step=7 phase=Progress status=Step: EXPAND"
        );
    }

    #[test]
    fn progress_observer_respects_interval() {
        let steps = Rc::new(RefCell::new(Vec::new()));
        let recorded = steps.clone();
        let mut observer = ProgressObserver::new(2);
        let mut algorithm = DummyAlgorithm;
        let callbacks = Callbacks::empty()
            .with_terminator(MaxSteps(5))
            .with_run_observer(move |snapshot: RunSnapshot<'_, DummyStatus>| {
                let event = (snapshot.phase, snapshot.completed_steps);
                let emitted = observer.emitted_lines();
                observer.observe(snapshot);
                if observer.emitted_lines() > emitted {
                    recorded.borrow_mut().push(event);
                }
            });

        algorithm.process(&(), &(), (), (), callbacks).unwrap();

        assert_eq!(
            *steps.borrow(),
            [
                (RunPhase::Started, 0),
                (RunPhase::Progress, 2),
                (RunPhase::Progress, 4),
                (RunPhase::Finished, 5),
            ]
        );
    }
}
