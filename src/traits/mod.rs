/// Module containing the [`AbortSignal`] trait.
pub mod abort_signal;
pub use abort_signal::AbortSignal;

/// Module containing the [`Algorithm`] and configuration helper traits.
pub mod algorithm;
pub use algorithm::{Algorithm, SupportsParameterNames};

/// Observers, run snapshots, and termination policies.
pub mod callback;
pub use callback::{Observer, RunObserver, RunPhase, RunSnapshot, Terminator};

/// Module containing the [`CheckpointableAlgorithm`] trait.
pub mod checkpoint;
pub use checkpoint::CheckpointableAlgorithm;

/// Scalar- and linear-algebra-generic numerical problem traits.
pub mod numeric_problem;
pub use numeric_problem::{
    DifferentiableLogDensity, GradientHessian, ScalarCostFunction as CostFunction,
    ScalarGradient as Gradient, ScalarLogDensity as LogDensity, ValueGradientHessian,
};

/// Closure adapters for numerical objective traits.
pub mod objective;
pub use objective::{Objective, ValueGradientObjective};

/// Bound-aware numerical derivatives for value-only objectives.
pub mod finite_differences;
pub use finite_differences::BoundedFiniteDifferences;

/// Forward-only affine parameter maps.
pub mod affine;
pub use affine::{AffineMap, AffineObjective};

/// Residual and Jacobian evaluations for least-squares algorithms.
pub mod least_squares;
pub use least_squares::{LeastSquaresProblem, ResidualEvaluation};

/// Elimination of linear coefficients from nonlinear least squares.
pub mod variable_projection;
pub use variable_projection::{BasisEvaluation, VariableProjection, VariableProjectionResult};

/// Candidate and objective interfaces for batched evaluations.
pub mod batch;
pub use batch::{
    AskTell, BatchCandidate, BatchCandidateId, BatchCostFunction, BatchScore, CandidateBatch,
};

/// Module containing various line-search methods.
pub mod linesearch;
pub use linesearch::{LineSearch, LineSearchOutput, LineSearchResult, LineSearchStart};

/// Module containing the [`Status`] trait.
pub mod status;
pub use status::{ProgressStatus, Status, StatusMessage, StatusType, StopReason};

/// Scalar- and linear-algebra-generic coordinate transforms.
pub mod transform;
pub use transform::{
    Bounds, IdentityTransform, PeriodicTransform, PreparedTransform, ScalarBound, ScaleTransform,
    Transform, TransformChain, TransformEvaluation, TransformedProblem,
};

/// Apply a transform to selected positions in a parameter vector.
pub mod indexed_transform;
pub use indexed_transform::IndexedTransform;

/// Coordinates for positive-definite and positive-semidefinite matrices.
pub mod normalized_cholesky;
pub use normalized_cholesky::NormalizedCholesky;

/// Euclidean projections for constrained minimization.
pub mod projection;
pub use projection::{FixedTracePsd, IntersectionProjection, Projection};
