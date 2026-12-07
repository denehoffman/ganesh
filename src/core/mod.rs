/// Useful implementations of [`AbortSignal`](`crate::traits::AbortSignal`).
pub mod abort_signals;
pub use abort_signals::{AtomicAbortSignal, CtrlCAbortSignal};

/// [`Callbacks`] and some other implementors of [`Terminator`](`crate::traits::Terminator`) and [`Observer`](`crate::traits::Observer`).
pub mod callbacks;
#[cfg(feature = "tracing")]
pub use callbacks::TracingObserver;
pub use callbacks::{Callbacks, DebugObserver, MaxSteps, ProgressObserver};

/// Checkpoint helpers and signal-triggered checkpointing utilities.
pub mod checkpoints;
pub use checkpoints::{
    AtomicCheckpointSignal, CheckpointAction, CheckpointFile, CheckpointOnSignal, CheckpointStore,
    CtrlCCheckpointSignal, DiskCheckpoint,
};

/// Diagnostics computed from retained MCMC chains.
pub mod mcmc_diagnostics;
pub use mcmc_diagnostics::{
    independent_chain_diagnostics, IndependentChainDiagnostics, MCMCDiagnostics,
};

/// Shared evaluation-count bookkeeping.
pub mod eval_counts;
pub use eval_counts::EvalCounts;

/// Opt-in limits on calls to an objective.
pub mod evaluation_budget;
pub use evaluation_budget::{BudgetedGradientObjective, BudgetedObjective, EvaluationBudget};

pub(crate) mod batch;

/// Scalar support shared by current and future generic optimizer APIs.
pub mod scalar;
pub use scalar::{RandomScalar, RealScalar};

#[cfg(feature = "rand-core")]
pub mod rng;

/// Linear algebra provider traits and implementations.
pub mod linalg;
#[cfg(feature = "backend-faer")]
pub use linalg::FaerProvider;
#[cfg(feature = "backend-ndarray")]
pub use linalg::NdArrayProvider;
pub use linalg::{
    ComplexMatrix, Determinant, LinearAlgebra, LinearSolve, LuSolver, Matrix, NalgebraProvider,
    PseudoInverse, QrLeastSquares, Scalar, SymmetricEigen, Vector,
};

/// [`Point`] type for defining a point in the parameter space.
pub mod point;
pub use point::{EvaluatedPoint, Point};

/// Summary types for the result of the minimization.
pub mod summary;
pub use summary::{
    MCMCSummary, MinimizationSummary, RenderedSummary, SummaryExport, Uncertainty,
    UncertaintyFailure,
};

/// Multistart minimization orchestration helpers.
pub mod multistart;
pub use multistart::{
    minimize_multistart, restart_seed, FixedRestarts, MultiStartState, MultiStartSummary,
    RestartBundle, RestartFactory, RestartPolicy,
};
#[cfg(feature = "parallel")]
pub use multistart::{minimize_multistart_parallel, ParallelRestarts};

/// Profile-likelihood scans using affine elimination and existing minimizers.
pub mod profile;

/// Utility functions.
pub mod utils;
