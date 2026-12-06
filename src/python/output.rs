use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::prelude::*;

use crate::{
    core::{EvalCounts, MCMCSummary, MinimizationSummary, MultiStartSummary, Uncertainty},
    traits::{StatusMessage, StopReason},
    NalgebraProvider,
};

use super::numeric::{matrix_to_py, vector_to_py};

/// Python-facing evaluation counts.
#[pyclass(name = "EvalCounts", frozen, from_py_object)]
#[derive(Clone, Copy, Debug)]
pub struct PyEvalCounts {
    f: usize,
    g: usize,
    h: usize,
}

#[pymethods]
impl PyEvalCounts {
    #[getter]
    const fn f(&self) -> usize {
        self.f
    }
    #[getter]
    const fn g(&self) -> usize {
        self.g
    }
    #[getter]
    const fn h(&self) -> usize {
        self.h
    }
}

impl From<EvalCounts> for PyEvalCounts {
    fn from(value: EvalCounts) -> Self {
        Self {
            f: value.f(),
            g: value.g(),
            h: value.h(),
        }
    }
}

/// Python-facing status message.
#[pyclass(name = "StatusMessage", frozen, from_py_object)]
#[derive(Clone, Debug)]
pub struct PyStatusMessage {
    success: bool,
    text: Option<String>,
    display: String,
    stop_reason: Option<StopReason>,
    completed_steps: Option<usize>,
}

#[pymethods]
impl PyStatusMessage {
    #[getter]
    const fn success(&self) -> bool {
        self.success
    }
    #[getter]
    fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }
    /// The machine-readable stop reason, or None when unavailable.
    #[getter]
    fn stop_reason(&self) -> Option<&'static str> {
        self.stop_reason.map(StopReason::as_str)
    }
    /// Total steps completed, including those from a checkpoint, or None when unavailable.
    #[getter]
    const fn completed_steps(&self) -> Option<usize> {
        self.completed_steps
    }
    fn __str__(&self) -> &str {
        &self.display
    }
}

impl From<StatusMessage> for PyStatusMessage {
    fn from(value: StatusMessage) -> Self {
        Self {
            success: value.success(),
            text: value.text().map(ToOwned::to_owned),
            display: value.to_string(),
            stop_reason: value.stop_reason(),
            completed_steps: value.completed_steps(),
        }
    }
}

/// Python-facing minimization result.
#[pyclass(name = "MinimizationSummary", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyMinimizationSummary {
    inner: MinimizationSummary<f64, NalgebraProvider>,
}

#[pymethods]
impl PyMinimizationSummary {
    #[getter]
    fn x0(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        vector_to_py(py, self.inner.x0.to_vec())
    }
    #[getter]
    fn x(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        vector_to_py(py, self.inner.x.to_vec())
    }
    /// Parameter standard errors, or None when no estimate is available.
    #[getter]
    fn std(&self, py: Python<'_>) -> Option<Py<PyArray1<f64>>> {
        self.inner
            .standard_errors()
            .map(|errors| vector_to_py(py, errors.to_vec()))
    }
    #[getter]
    const fn fx(&self) -> f64 {
        self.inner.fx
    }
    #[getter]
    fn evals(&self) -> PyEvalCounts {
        self.inner.evals.into()
    }
    #[getter]
    fn message(&self) -> PyStatusMessage {
        self.inner.message.clone().into()
    }
    #[getter]
    fn parameter_names(&self) -> Option<Vec<String>> {
        self.inner.parameter_names.clone()
    }
    /// Covariance in external parameter coordinates, or None when unavailable.
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Option<Py<PyArray2<f64>>>> {
        let Some(covariance) = self.inner.covariance() else {
            return Ok(None);
        };
        let rows = covariance.rows();
        let cols = covariance.cols();
        let values = (0..rows)
            .flat_map(|row| (0..cols).map(move |col| covariance.get(row, col)))
            .collect();
        matrix_to_py(py, rows, cols, values).map(Some)
    }
    /// Numerical rank of the final Hessian, or None when unavailable.
    #[getter]
    fn uncertainty_rank(&self) -> Option<usize> {
        self.inner.uncertainty.rank()
    }
    /// Absolute eigenvalue cutoff used to determine the rank, or None when unavailable.
    #[getter]
    const fn uncertainty_eigenvalue_tolerance(&self) -> Option<f64> {
        self.inner.uncertainty.eigenvalue_tolerance()
    }
    /// One row per unresolved direction in external parameter coordinates, or None otherwise.
    #[getter]
    fn unresolved_directions(&self, py: Python<'_>) -> PyResult<Option<Py<PyArray2<f64>>>> {
        let Uncertainty::RankDeficient {
            unresolved_directions,
            ..
        } = &self.inner.uncertainty
        else {
            return Ok(None);
        };
        let values = unresolved_directions
            .iter()
            .flat_map(|direction| direction.to_vec())
            .collect();
        matrix_to_py(py, unresolved_directions.len(), self.inner.x.len(), values).map(Some)
    }
    /// Explanation of why full parameter uncertainty is unavailable, or None otherwise.
    #[getter]
    fn uncertainty_failure(&self) -> Option<String> {
        match &self.inner.uncertainty {
            Uncertainty::Unavailable { reason } => Some(reason.to_string()),
            Uncertainty::RankDeficient { .. } => Some("rank-deficient final Hessian".into()),
            _ => None,
        }
    }
    fn __str__(&self) -> String {
        self.inner.to_string()
    }
}

impl From<MinimizationSummary<f64, NalgebraProvider>> for PyMinimizationSummary {
    fn from(inner: MinimizationSummary<f64, NalgebraProvider>) -> Self {
        Self { inner }
    }
}

/// Python-facing multistart minimization result.
#[pyclass(name = "MultiStartSummary", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyMultiStartSummary {
    inner: MultiStartSummary<f64, NalgebraProvider>,
}

#[pymethods]
impl PyMultiStartSummary {
    #[getter]
    fn runs(&self) -> Vec<PyMinimizationSummary> {
        self.inner.runs.iter().cloned().map(Into::into).collect()
    }
    /// Index of the best run with finite final parameters and objective value, or None.
    #[getter]
    const fn best_run_index(&self) -> Option<usize> {
        self.inner.best_run_index
    }
    #[getter]
    const fn restart_count(&self) -> usize {
        self.inner.restart_count
    }
    /// Best run with finite final parameters and objective value, or None.
    #[getter]
    fn best(&self) -> Option<PyMinimizationSummary> {
        self.inner.best().cloned().map(Into::into)
    }
    fn __str__(&self) -> String {
        self.inner.to_string()
    }
}

impl From<MultiStartSummary<f64, NalgebraProvider>> for PyMultiStartSummary {
    fn from(inner: MultiStartSummary<f64, NalgebraProvider>) -> Self {
        Self { inner }
    }
}

/// Python-facing MCMC result.
#[pyclass(name = "MCMCSummary", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyMCMCSummary {
    inner: MCMCSummary<f64, NalgebraProvider>,
}

#[pymethods]
impl PyMCMCSummary {
    #[getter]
    const fn dimension(&self) -> (usize, usize, usize) {
        self.inner.dimension
    }
    /// Completed warmup sweeps.
    #[getter]
    const fn warmup_sweeps(&self) -> usize {
        self.inner.sampling.warmup_sweeps
    }
    /// Completed post-warmup sweeps before thinning.
    #[getter]
    const fn draw_sweeps(&self) -> usize {
        self.inner.sampling.draw_sweeps
    }
    /// Original sweep numbers in retained order.
    #[getter]
    fn retained_steps(&self) -> Vec<usize> {
        self.inner.sampling.retained_steps.clone()
    }
    /// Pairs of proposed and accepted counts in walker order.
    #[getter]
    fn proposal_counts(&self) -> Vec<(usize, usize)> {
        self.inner
            .sampling
            .proposals
            .iter()
            .map(|counts| (counts.proposed, counts.accepted))
            .collect()
    }
    #[getter]
    fn evals(&self) -> PyEvalCounts {
        self.inner.evals.into()
    }
    #[getter]
    fn message(&self) -> PyStatusMessage {
        self.inner.message.clone().into()
    }
    #[getter]
    fn parameter_names(&self) -> Option<Vec<String>> {
        self.inner.parameter_names.clone()
    }
    #[getter]
    fn chain(&self, py: Python<'_>) -> PyResult<Py<PyArray3<f64>>> {
        let (walkers, steps, variables) = self.inner.dimension;
        let values = self
            .inner
            .chain
            .iter()
            .flatten()
            .flat_map(|point| point.to_vec())
            .collect();
        let array = numpy::ndarray::Array3::from_shape_vec((walkers, steps, variables), values)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(PyArray3::from_owned_array(py, array).unbind())
    }
    fn __str__(&self) -> String {
        self.inner.to_string()
    }
}

impl From<MCMCSummary<f64, NalgebraProvider>> for PyMCMCSummary {
    fn from(inner: MCMCSummary<f64, NalgebraProvider>) -> Self {
        Self { inner }
    }
}
