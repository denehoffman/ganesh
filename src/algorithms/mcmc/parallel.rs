use super::{plan::DefaultSamplingLimit, EnsembleStatus, ProposalFailure};
use crate::{
    core::{Callbacks, EvalCounts},
    traits::Algorithm,
    LinearAlgebra, RandomScalar,
};
use rayon::{prelude::*, ThreadPool};
use std::ops::ControlFlow;

/// Run AIES or ESS with parallel updates within each active walker group.
///
/// The target and its user data must support shared access. For a deterministic
/// target, successful runs agree across pool sizes. AIES uses the same random
/// draws as serial AIES. Parallel ESS assigns each walker its own random stream
/// and divides the sweep's remaining expansion budget among active walkers in
/// walker order. Bracket expansion and shrink searches run in parallel, and
/// unfinished bracket searches can use any allowance left over in the group.
///
/// Each group reads the same complementary walkers until its updates finish.
/// The next group then sees the accepted positions. If a group fails, the
/// sampler restores the positions from the start of the sweep. The whole active
/// group can make evaluation calls, including workers that finish after a peer
/// fails. Results and errors from each batch of parallel evaluations are
/// inspected in active walker order. An atomic evaluation budget remains a hard
/// cap, with reservations arriving in worker execution order.
///
/// ```
/// use ganesh::{
///     algorithms::mcmc::{AIESConfig, AIESInit, ParallelEnsemble, SamplingPlan, AIES},
///     traits::{Algorithm, LogDensity},
///     Vector,
/// };
/// use std::convert::Infallible;
///
/// struct Normal;
/// impl LogDensity for Normal {
///     fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
///         Ok(-0.5 * x.dot(x))
///     }
/// }
///
/// let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
/// let mut sampler = ParallelEnsemble::new(AIES::new(Some(42)), &pool);
/// let start = AIESInit::new(vec![[-1.0].into(), [-0.5].into(), [0.5].into(), [1.0].into()])?;
/// let config = AIESConfig::default().with_sampling_plan(SamplingPlan::new(20, 100)?);
/// let result = sampler.process_with_default_callbacks(&Normal, &(), start, config)?;
/// assert_eq!(result.dimension, (4, 100, 1));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct ParallelEnsemble<'a, A> {
    algorithm: A,
    pool: &'a ThreadPool,
}

impl<'a, A> ParallelEnsemble<'a, A> {
    /// Use the given sampler and caller-owned Rayon pool.
    pub const fn new(algorithm: A, pool: &'a ThreadPool) -> Self {
        Self { algorithm, pool }
    }
}

pub(super) trait ParallelSweep<P, S: crate::traits::Status, U, E>:
    Algorithm<P, S, U, E>
{
    fn step_parallel(
        &mut self,
        problem: &P,
        status: &mut S,
        args: &U,
        config: &Self::Config,
        pool: &ThreadPool,
    ) -> Result<(), E>;
}

impl<A, T, B, P, U, E> Algorithm<P, EnsembleStatus<T, B>, U, E> for ParallelEnsemble<'_, A>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    A: ParallelSweep<P, EnsembleStatus<T, B>, U, E>,
{
    type Summary = A::Summary;
    type Config = A::Config;
    type Init = A::Init;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<(), E> {
        self.algorithm
            .initialize(problem, status, args, init, config)
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        self.algorithm
            .step_parallel(problem, status, args, config, self.pool)
    }

    fn check_termination(
        &self,
        status: &mut EnsembleStatus<T, B>,
        config: &Self::Config,
    ) -> ControlFlow<()> {
        self.algorithm.check_termination(status, config)
    }

    fn postprocessing(
        &mut self,
        problem: &P,
        status: &mut EnsembleStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        self.algorithm.postprocessing(problem, status, args, config)
    }

    fn summarize(
        &self,
        current_step: usize,
        problem: &P,
        status: &EnsembleStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<Self::Summary, E> {
        self.algorithm
            .summarize(current_step, problem, status, args, init, config)
    }

    fn reset(&mut self) {
        self.algorithm.reset();
    }

    fn default_callbacks() -> Callbacks<Self, P, EnsembleStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty().with_terminator(DefaultSamplingLimit::default())
    }
}

pub(super) fn evaluate_group<J, R, E>(
    pool: &ThreadPool,
    jobs: Vec<J>,
    evals: &mut EvalCounts,
    update: impl Fn(J, &mut EvalCounts) -> Result<R, ProposalFailure<E>> + Send + Sync,
) -> Result<Vec<R>, ProposalFailure<E>>
where
    J: Send,
    R: Send,
    E: Send,
{
    let results: Vec<_> = pool.install(|| {
        jobs.into_par_iter()
            .map(|job| {
                let mut evals = EvalCounts::default();
                let result = update(job, &mut evals);
                (result, evals)
            })
            .collect()
    });
    for (_, count) in &results {
        *evals += *count;
    }
    results.into_iter().map(|(result, _)| result).collect()
}
