#[pyo3::pymodule]
mod ganesh_python_fixture {
    #[pymodule_export]
    use ::ganesh::python::ganesh;

    use ::ganesh::{
        algorithms::gradient::{LBFGSBGTerminator, LBFGSB},
        core::{Callbacks, MaxSteps},
        python::{
            process_with_python_callbacks, GaneshConfigError, PyLBFGSBConfig, PyMaxSteps,
            PyMinimizationSummary, PyVectorInit, PythonCallbackBundle,
        },
        traits::ValueGradientObjective,
        Vector,
    };
    use pyo3::{exceptions::PyValueError, prelude::*};

    /// Minimize a function that returns its value and gradient together.
    #[pyfunction]
    #[pyo3(signature = (objective, init, config, limit, *, observer=None, terminator=None))]
    fn minimize(
        objective: Py<PyAny>,
        init: PyVectorInit,
        config: PyLBFGSBConfig,
        limit: PyMaxSteps,
        observer: Option<Py<PyAny>>,
        terminator: Option<Py<PyAny>>,
    ) -> PyResult<PyMinimizationSummary> {
        let config = config
            .to_rust()
            .map_err(|error| GaneshConfigError::new_err(error.to_string()))?;
        let objective = ValueGradientObjective::try_new(move |x: &Vector, _: &()| {
            Python::attach(|py| {
                let (value, gradient) = objective
                    .call1(py, (x.to_vec(),))?
                    .extract::<(f64, Vec<f64>)>(py)?;
                if gradient.len() != x.len() {
                    return Err(PyValueError::new_err(
                        "gradient length must match the number of parameters",
                    ));
                }
                Ok((value, gradient.into()))
            })
        });
        let mut callbacks = PythonCallbackBundle::new(Callbacks::empty());
        if let Some(observer) = observer {
            callbacks = callbacks.with_python_observer(observer);
        }
        if let Some(terminator) = terminator {
            callbacks = callbacks.with_python_terminator(terminator);
        }
        callbacks = callbacks
            .with_terminator(MaxSteps::from(limit))
            .with_terminator(LBFGSBGTerminator::default());

        process_with_python_callbacks(
            &mut LBFGSB::default(),
            &objective,
            &(),
            init.to_rust(),
            config,
            callbacks,
            |error| error,
        )
        .map(Into::into)
    }
}
