use std::convert::Infallible;
use thiserror::Error;

/// A result from ganesh, optionally carrying a problem callback's error type.
pub type GaneshResult<T, E = Infallible> = Result<T, GaneshError<E>>;

/// Errors from ganesh APIs, with the original error type for fallible problem callbacks.
#[derive(Error, Debug)]
pub enum GaneshError<E = Infallible> {
    /// Variant for errors which may occur while configuring an [`Algorithm`](crate::traits::algorithm::Algorithm)
    #[error("Configuration error: {0}")]
    ConfigError(String),
    /// Variant for numerical failures such as singular solves or invalid covariance factorizations
    #[error("Numerical error: {0}")]
    NumericalError(String),
    /// The linear part of a separable least-squares model is rank deficient.
    #[error("The linear model has rank {rank} for {columns} coefficients")]
    RankDeficientLinearModel {
        /// Numerical rank of the scaled basis.
        rank: usize,
        /// Number of linear coefficients.
        columns: usize,
    },
    /// Failure specific to bounded finite differences.
    #[error(transparent)]
    FiniteDifference(#[from] FiniteDifferenceError),
    /// An evaluation budget had no remaining calls when an evaluation was requested.
    #[error("Evaluation budget exhausted after {limit} calls")]
    EvaluationLimit {
        /// The maximum number of calls allowed.
        limit: usize,
    },
    /// The problem callback returned an error during evaluation.
    #[error("Problem evaluation failed: {0}")]
    Evaluation(E),
    /// An I/O error while exporting samples.
    #[error("Sample output failed: {0}")]
    SampleOutput(#[from] std::io::Error),
    /// An I/O error while reading or writing a checkpoint file.
    #[error("Checkpoint file I/O failed: {0}")]
    CheckpointIo(#[source] std::io::Error),
}

impl<E> GaneshError<E> {
    pub(crate) fn exhausted_evaluation_limit(
        &self,
        from_evaluation: impl FnOnce(&E) -> Option<usize>,
    ) -> Option<usize> {
        match self {
            Self::EvaluationLimit { limit } => Some(*limit),
            Self::Evaluation(error) => from_evaluation(error),
            _ => None,
        }
    }
}

impl GaneshError {
    /// Carry a setup error into a result that can also contain callback errors of type `E`.
    pub fn with_evaluation_error<E>(self) -> GaneshError<E> {
        match self {
            Self::ConfigError(message) => GaneshError::ConfigError(message),
            Self::NumericalError(message) => GaneshError::NumericalError(message),
            Self::RankDeficientLinearModel { rank, columns } => {
                GaneshError::RankDeficientLinearModel { rank, columns }
            }
            Self::FiniteDifference(error) => GaneshError::FiniteDifference(error),
            Self::EvaluationLimit { limit } => GaneshError::EvaluationLimit { limit },
            Self::Evaluation(error) => match error {},
            Self::SampleOutput(error) => GaneshError::SampleOutput(error),
            Self::CheckpointIo(error) => GaneshError::CheckpointIo(error),
        }
    }
}

/// Details of a bounded finite-difference failure.
#[derive(Error, Debug)]
pub enum FiniteDifferenceError {
    /// The evaluation point has a different dimension than the box.
    #[error("finite differences expected {expected} coordinates, got {actual}")]
    Dimension {
        /// Number of bounds.
        expected: usize,
        /// Number of coordinates in the evaluation point.
        actual: usize,
    },
    /// A coordinate is nonfinite or outside its box.
    #[error("coordinate {index} is nonfinite or outside its finite-difference bounds")]
    InvalidCoordinate {
        /// Zero-based coordinate index.
        index: usize,
    },
    /// A coordinate has no distinct, finite probe inside its box.
    #[error("no representable finite-difference probe for coordinate {index}")]
    NoFeasibleProbe {
        /// Zero-based coordinate index.
        index: usize,
    },
}
