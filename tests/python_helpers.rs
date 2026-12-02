#![cfg(feature = "python")]

#[pyo3::pymodule]
mod downstream_extension {
    #[pymodule_export]
    use ganesh::python::ganesh;
}

#[test]
fn declarative_submodule_can_be_reexported_downstream() {
    // Compilation of the module above is the contract under test. Keeping this as an
    // integration test also catches accidental reliance on crate-private items.
}

#[test]
fn python_max_steps_zero_stops_after_initializing() {
    use ganesh::{
        algorithms::gradient_free::{DifferentialEvolution, DifferentialEvolutionConfig},
        core::{Callbacks, MaxSteps},
        python::{PyMaxSteps, PyStatusMessage},
        test_functions::Rosenbrock,
        traits::Algorithm,
    };
    use pyo3::prelude::*;

    Python::initialize();
    let limit = Python::attach(|py| {
        py.get_type::<PyMaxSteps>()
            .call1((0,))
            .unwrap()
            .extract::<PyMaxSteps>()
            .unwrap()
    });
    let config = DifferentialEvolutionConfig::<f64>::default()
        .with_population_size(4)
        .unwrap();
    let summary = DifferentialEvolution::default()
        .process(
            &Rosenbrock { n: 2 },
            &(),
            [2.0, 2.0],
            config,
            Callbacks::empty().with_terminator(MaxSteps::from(limit)),
        )
        .unwrap();

    assert_eq!(summary.evals.f(), 4);
    assert_eq!(
        summary.message.text(),
        Some("Maximum number of steps reached (0)")
    );
    Python::attach(|py| {
        let message = Py::new(py, PyStatusMessage::from(summary.message)).unwrap();
        assert_eq!(
            message
                .getattr(py, "stop_reason")
                .unwrap()
                .extract::<String>(py)
                .unwrap(),
            "step_limit"
        );
        assert_eq!(
            message
                .getattr(py, "completed_steps")
                .unwrap()
                .extract::<usize>(py)
                .unwrap(),
            0
        );
    });
}
