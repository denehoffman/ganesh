use super::{restart_seed, MultiStartState, MultiStartSummary, RestartBundle};
use crate::{
    core::{LinearAlgebra, MinimizationSummary, RealScalar},
    traits::{AbortSignal, Algorithm, Status, StopReason, Terminator},
};
use rayon::{prelude::*, ThreadPool};
use std::{ops::ControlFlow, sync::Arc};

/// A fixed set of independent runs for [`minimize_multistart_parallel`].
#[derive(Clone)]
pub struct ParallelRestarts {
    total_runs: usize,
    base_seed: u64,
    abort_signal: Option<Arc<dyn AbortSignal>>,
}

impl ParallelRestarts {
    /// Set the number of runs and the base seed passed to [`restart_seed`].
    pub const fn new(total_runs: usize, base_seed: u64) -> Self {
        Self {
            total_runs,
            base_seed,
            abort_signal: None,
        }
    }

    /// Read one base seed from a caller-owned RNG before any runs are scheduled.
    ///
    /// Each run receives its seed from [`restart_seed`] using its index in the batch.
    #[cfg(feature = "rand-core")]
    pub fn from_rng(total_runs: usize, rng: &mut (impl rand_core::Rng + ?Sized)) -> Self {
        Self::new(total_runs, rng.next_u64())
    }

    /// Let all runs observe the same abort signal. Each run checks it after initialization
    /// and at subsequent step boundaries. The caller controls when the signal is reset.
    pub fn with_abort_signal(mut self, signal: impl AbortSignal + 'static) -> Self {
        self.abort_signal = Some(Arc::new(signal));
        self
    }
}

#[derive(Clone)]
struct BatchCancellation(Arc<dyn AbortSignal>);

impl BatchCancellation {
    fn check(&self, status: &mut impl Status) -> ControlFlow<()> {
        if self.0.is_aborted() {
            status.set_message().set_stop_reason(StopReason::Cancelled);
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

impl<A, P, S, U, E, C> Terminator<A, P, S, U, E, C> for BatchCancellation
where
    S: Status,
    A: Algorithm<P, S, U, E, Config = C>,
{
    fn check_on_start(&mut self, _next_step: usize, status: &mut S) -> ControlFlow<()> {
        self.check(status)
    }

    fn check_for_termination(
        &mut self,
        _current_step: usize,
        _algorithm: &mut A,
        _problem: &P,
        status: &mut S,
        _args: &U,
        _config: &C,
    ) -> ControlFlow<()> {
        self.check(status)
    }
}

/// Run independent starts in a caller-owned Rayon thread pool with the `parallel` feature.
///
/// The factory receives each run index and its deterministic seed. It creates the optimizer,
/// initial state, config, and callbacks on the worker. The problem and user data are shared.
/// To reproduce results across thread counts, make each run depend on its index, seed, and
/// read-only inputs.
///
/// Summaries are ordered by run index. Finite endpoints are eligible for selection even
/// after an early stop, and objective ties go to the lowest index. An abort signal stops
/// each run cooperatively at a callback boundary. All scheduled runs still initialize.
/// Their final work counts and stop reasons are available in the summary.
///
/// ```
/// use ganesh::{
///     algorithms::gradient_free::NelderMead,
///     core::{minimize_multistart_parallel, MaxSteps, ParallelRestarts},
///     traits::{Algorithm, Objective},
///     Vector,
/// };
///
/// let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
/// let objective = Objective::new(|x: &Vector, _: &()| x.dot(x));
/// let summary = minimize_multistart_parallel(
///     &objective,
///     &(),
///     &pool,
///     ParallelRestarts::new(4, 7),
///     |_, seed| {
///         let mut rng = fastrand::Rng::with_seed(seed);
///         (
///             NelderMead::default(),
///             [rng.f64(), rng.f64()].into(),
///             Default::default(),
///             NelderMead::default_callbacks().with_terminator(MaxSteps(200)),
///         )
///     },
/// )?;
/// assert_eq!(summary.completed_runs(), 4);
/// assert!(summary.total_evaluations().f() > 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
/// After all planned runs return, the batch propagates the error from the lowest failing
/// run index, if any.
pub fn minimize_multistart_parallel<P, U, E, A, S, T, B>(
    problem: &P,
    user_data: &U,
    pool: &ThreadPool,
    restarts: ParallelRestarts,
    restart_factory: impl Fn(usize, u64) -> RestartBundle<A, P, S, U, E> + Sync,
) -> Result<MultiStartSummary<T, B>, E>
where
    P: Sync,
    U: Sync,
    E: Send,
    S: Status,
    T: RealScalar,
    B: LinearAlgebra<T>,
    A: Algorithm<P, S, U, E, Summary = MinimizationSummary<T, B>>,
{
    let outcomes: Vec<_> = pool.install(|| {
        (0..restarts.total_runs)
            .into_par_iter()
            .map(|index| {
                let (mut algorithm, init, config, mut callbacks) =
                    restart_factory(index, restart_seed(restarts.base_seed, index));
                if let Some(signal) = &restarts.abort_signal {
                    callbacks =
                        callbacks.with_terminator_first(BatchCancellation(Arc::clone(signal)));
                }
                algorithm.process(problem, user_data, init, config, callbacks)
            })
            .collect()
    });
    let mut state = MultiStartState::new();
    for result in outcomes {
        state.push(result?);
    }
    Ok(state.into_summary())
}
