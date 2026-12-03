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
fn python_value_and_gradient_fit_through_a_typed_closure() {
    use ganesh::{
        algorithms::gradient::{ConjugateGradient, ConjugateGradientConfig},
        python::{process_with_python_callbacks, PythonCallbackBundle},
        traits::{Algorithm, ValueGradientObjective},
        Vector,
    };
    use pyo3::{exceptions::PyZeroDivisionError, prelude::*};

    Python::initialize();
    let callback = Python::attach(|py| {
        py.eval(
            c"lambda x, target: ((x - target)**2, [2 * (x - target)]) if target > 0 else 1 / 0",
            None,
            None,
        )
        .unwrap()
        .unbind()
    });
    let objective = ValueGradientObjective::try_new(move |x: &Vector, target: &f64| {
        Python::attach(|py| {
            let (value, gradient) = callback
                .call1(py, (x.get(0), *target))?
                .extract::<(f64, Vec<f64>)>(py)?;
            Ok::<_, PyErr>((value, gradient.into()))
        })
    });

    let fit = process_with_python_callbacks(
        &mut ConjugateGradient::<f64>::default(),
        &objective,
        &2.0,
        [-1.0].into(),
        ConjugateGradientConfig::default(),
        PythonCallbackBundle::new(ConjugateGradient::default_callbacks()),
        |error| error,
    )
    .unwrap();
    assert!(fit.message.success());
    assert!((fit.x.get(0) - 2.0).abs() < 1e-5);

    let error = ConjugateGradient::<f64>::default()
        .process_default(&objective, &-1.0, [0.0])
        .unwrap_err();
    Python::attach(|py| assert!(error.is_instance_of::<PyZeroDivisionError>(py)));
}

#[test]
fn rust_and_python_terminators_reject_invalid_absolute_tolerances() {
    use ganesh::{
        algorithms::gradient::{
            ConjugateGradientGTerminator, LBFGSBFTerminator, LBFGSBGTerminator,
            LBFGSBInfNormGTerminator, TrustRegionGTerminator,
        },
        python::PyLBFGSBGTerminator,
    };
    use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

    Python::initialize();
    for tolerance in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        assert!(ConjugateGradientGTerminator::new(tolerance).is_err());
        assert!(LBFGSBFTerminator::new(tolerance).is_err());
        assert!(LBFGSBGTerminator::new(tolerance).is_err());
        assert!(LBFGSBInfNormGTerminator::new(tolerance).is_err());
        assert!(TrustRegionGTerminator::new(tolerance).is_err());
        Python::attach(|py| {
            let kwargs = PyDict::new(py);
            kwargs.set_item("eps_abs", tolerance).unwrap();
            let error = py
                .get_type::<PyLBFGSBGTerminator>()
                .call((), Some(&kwargs))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }
}

#[test]
fn python_max_steps_zero_stops_after_initializing() {
    use ganesh::{
        algorithms::gradient_free::{DifferentialEvolution, DifferentialEvolutionConfig},
        core::{Callbacks, DebugObserver, MaxSteps, ProgressObserver},
        python::{
            process_with_python_callbacks, PyDebugObserver, PyMaxSteps, PyProgressObserver,
            PyStatusMessage, PythonCallbackBundle,
        },
        test_functions::Rosenbrock,
    };
    use pyo3::prelude::*;

    Python::initialize();
    let (limit, debug, progress) = Python::attach(|py| {
        (
            py.get_type::<PyMaxSteps>()
                .call1((0,))
                .unwrap()
                .extract::<PyMaxSteps>()
                .unwrap(),
            py.get_type::<PyDebugObserver>()
                .call0()
                .unwrap()
                .extract::<PyDebugObserver>()
                .unwrap(),
            py.get_type::<PyProgressObserver>()
                .call0()
                .unwrap()
                .extract::<PyProgressObserver>()
                .unwrap(),
        )
    });
    let config = DifferentialEvolutionConfig::<f64>::default()
        .with_population_size(4)
        .unwrap();
    let bundle = PythonCallbackBundle::new(Callbacks::empty())
        .with_terminator(MaxSteps::from(limit))
        .with_run_observer(DebugObserver::from(debug))
        .with_run_observer(ProgressObserver::from(progress));
    let summary = process_with_python_callbacks(
        &mut DifferentialEvolution::default(),
        &Rosenbrock { n: 2 },
        &(),
        [2.0, 2.0].into(),
        config,
        bundle,
        |never| match never {},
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

#[test]
fn python_observer_and_terminator_keep_callback_order_and_snapshots() {
    use ganesh::{
        algorithms::gradient_free::{DifferentialEvolution, DifferentialEvolutionConfig},
        core::{Callbacks, MaxSteps},
        python::{process_with_python_callbacks, PythonCallbackBundle},
        test_functions::Rosenbrock,
    };
    use pyo3::{prelude::*, types::PyDict};

    Python::initialize();
    let (observer, terminator, seen) = Python::attach(|py| {
        let globals = PyDict::new(py);
        py.run(
            cr#"
seen = []

def observe(step, status):
    seen.append((step, status))

def stop(step, status):
    assert seen[-1][0] == step
    return step == 1
"#,
            Some(&globals),
            None,
        )
        .unwrap();
        (
            globals.get_item("observe").unwrap().unwrap().unbind(),
            globals.get_item("stop").unwrap().unwrap().unbind(),
            globals.get_item("seen").unwrap().unwrap().unbind(),
        )
    });
    let config = DifferentialEvolutionConfig::<f64>::default()
        .with_population_size(4)
        .unwrap();
    let summary = process_with_python_callbacks(
        &mut DifferentialEvolution::default(),
        &Rosenbrock { n: 2 },
        &(),
        [2.0, 2.0].into(),
        config,
        PythonCallbackBundle::new(Callbacks::empty())
            .with_python_observer(observer)
            .with_python_terminator(terminator)
            .with_terminator(MaxSteps(4)),
        |never| match never {},
    )
    .unwrap();
    assert_eq!(summary.message.completed_steps(), Some(2));
    Python::attach(|py| {
        let seen = seen.extract::<Vec<(usize, Py<PyAny>)>>(py).unwrap();
        assert_eq!(seen.len(), 2);
        for (index, (step, snapshot)) in seen.into_iter().enumerate() {
            assert_eq!(step, index);
            assert_eq!(
                snapshot
                    .getattr(py, "step")
                    .unwrap()
                    .extract::<usize>(py)
                    .unwrap(),
                index
            );
        }
    });
}

#[test]
fn python_callbacks_propagate_exceptions_and_require_boolean_termination() {
    use ganesh::{
        algorithms::gradient_free::{DifferentialEvolution, DifferentialEvolutionConfig},
        core::{Callbacks, MaxSteps},
        python::{process_with_python_callbacks, PythonCallbackBundle},
        test_functions::Rosenbrock,
    };
    use pyo3::{
        exceptions::{PyTypeError, PyZeroDivisionError},
        prelude::*,
    };

    Python::initialize();
    for expects_bool in [false, true] {
        let callback = Python::attach(|py| {
            let code = if expects_bool {
                c"lambda step, status: 'stop'"
            } else {
                c"lambda step, status: 1 / 0"
            };
            py.eval(code, None, None).unwrap().unbind()
        });
        let bundle = PythonCallbackBundle::new(Callbacks::empty());
        let bundle = if expects_bool {
            bundle.with_python_terminator(callback)
        } else {
            bundle.with_python_observer(callback)
        };
        let config = DifferentialEvolutionConfig::<f64>::default()
            .with_population_size(4)
            .unwrap();
        let error = process_with_python_callbacks(
            &mut DifferentialEvolution::default(),
            &Rosenbrock { n: 2 },
            &(),
            [2.0, 2.0].into(),
            config,
            bundle.with_terminator(MaxSteps(2)),
            |never| match never {},
        )
        .unwrap_err();
        Python::attach(|py| {
            if expects_bool {
                assert!(error.is_instance_of::<PyTypeError>(py));
                assert!(error
                    .to_string()
                    .contains("Python terminator must return bool"));
            } else {
                assert!(error.is_instance_of::<PyZeroDivisionError>(py));
            }
        });
    }
}
