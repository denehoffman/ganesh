# Migrating from ganesh 0.30.1

Most fits still use an `Algorithm`, a problem, an initial point, and a
configuration. The changes most likely to affect an existing caller are optional
uncertainty, typed termination, observer registration, and how samplers advance
and retain draws.

## Read the fit status and uncertainty separately

| In 0.30.1 | After upgrading |
| --- | --- |
| Read the Rust fields `fit.std` and `fit.covariance`. | Call `fit.standard_errors()` and `fit.covariance()`. Both return `Option`. Match on `fit.uncertainty` for the reason an estimate is absent. |
| Treat Python `fit.std` and `fit.covariance` as arrays. | Check for `None` first. The Python property names are the same. `uncertainty_rank` and `unresolved_directions` explain a rank-deficient result. |
| Inspect terminal text to identify the stop. | Use `fit.message.stop_reason()` in Rust and `fit.message.stop_reason` in Python. The Python values include strings such as `"converged"`, `"step_limit"`, and `"evaluation_limit"`. |
| Read top-level `std` and `covariance` in exported JSON. | Read the `uncertainty` object and its `status` field. This object contains the estimate or failure details. |

A fit may still be usable after a step or evaluation limit. Use the returned
point and its stop reason to decide whether it is good enough for your
application. An error during optional curvature estimation leaves the returned
fit available and records the uncertainty failure separately.

Full-rank covariance is the inverse Hessian in the reported parameter
coordinates, with the normalization of the objective you supplied. If your
objective is `−2 log L`, multiply the covariance by two and the standard errors
by √2 to get the usual likelihood-based estimates. This is the scaling laddu
applies to its fit results. Near an active bound or for asymmetric uncertainties,
a [profile fit](solver-cookbook.md#uncertainty-and-profile-likelihood) can be more
informative.

A rank-deficient fit can estimate some combinations of parameters. In the
example below, the sum is determined and the difference is unresolved. The
Rust `RankDeficient` variant reports the pseudoinverse on the resolved subspace
and the unresolved directions. Only combinations orthogonal to those directions
have a local variance estimate from that pseudoinverse.

## Update observers

Rust's built-in `DebugObserver` and `ProgressObserver` now register through
`with_run_observer`. This applies to both `Callbacks` and `PythonCallbackBundle`.
A custom `RunObserver` receives a borrowed status and the completed-step count
at the start, after each valid step, and after finalization. You can still
implement `Observer` and register it with `with_observer` when your callback
needs the algorithm, objective, or its inputs.

This Rust example combines a run observer with a rank-deficient fit. The bound
on steps is an additional stop condition alongside the solver defaults.

```rust
use ganesh::{
    algorithms::gradient::{GradientStatus, LBFGSBConfig, LBFGSB},
    core::{MaxSteps, Uncertainty},
    traits::{Algorithm, RunPhase, RunSnapshot, StopReason, ValueGradientObjective},
    Vector,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let objective = ValueGradientObjective::new(|x: &Vector, _: &()| {
        let residual = x.get(0) + x.get(1) - 2.0;
        (residual * residual, [2.0 * residual, 2.0 * residual].into())
    });
    let callbacks = LBFGSB::<f64>::default_callbacks()
        .with_terminator(MaxSteps(20))
        .with_run_observer(|snapshot: RunSnapshot<'_, GradientStatus>| {
            if snapshot.phase == RunPhase::Finished {
                println!("completed steps = {}", snapshot.completed_steps);
            }
        });
    let fit = LBFGSB::<f64>::default().process(
        &objective,
        &(),
        [0.0, 0.0],
        LBFGSBConfig::default(),
        callbacks,
    )?;

    assert_eq!(fit.message.stop_reason(), Some(StopReason::Converged));
    assert!(fit.standard_errors().is_none());
    if let Uncertainty::RankDeficient {
        rank,
        unresolved_directions,
        ..
    } = &fit.uncertainty
    {
        assert_eq!(*rank, 1);
        println!(
            "unresolved direction {:?}",
            unresolved_directions[0].to_vec()
        );
    } else {
        panic!("expected a rank-deficient Hessian");
    }
    Ok(())
}
```

In Python, your extension still provides the solver entry point and re-exports
the ganesh types. The example below uses the
[downstream fixture wheel](../tests/downstream_python/README.md) so you can run
it as written. If your extension uses the shared callback bridge, Python
observers still receive `(step, status)`, and exceptions raised by an objective
or callback propagate back to the caller.

```python
from ganesh_python_fixture import ganesh, minimize


def objective(x):
    residual = sum(x) - 2.0
    return residual**2, [2.0 * residual] * len(x)


def observe(step, status):
    assert step == status.step


def fit_from(initial):
    return minimize(
        objective,
        ganesh.VectorInit(initial),
        ganesh.LBFGSBConfig(),
        ganesh.MaxSteps(20),
        observer=observe,
    )


regular = fit_from([0.0])
assert regular.message.stop_reason == "converged"
assert regular.std is not None
print("standard error", regular.std[0])

redundant = fit_from([0.0, 0.0])
assert redundant.message.stop_reason == "converged"
assert redundant.std is None and redundant.covariance is None
assert redundant.uncertainty_rank == 1
print("unresolved direction", redundant.unresolved_directions)
```

For an extension built with PyO3, update it to the PyO3 0.30 series alongside
ganesh's `python` feature. If the extension directly uses the Rust `numpy`
crate, use its 0.30 series as well. The minimum supported Python version is 3.9.
The existing inline `#[pymodule]` re-export also carries the metadata for type
stub generation. [Binding setup](../README.md#python-bindings-for-downstream-crates)

## Recheck sampling and reproducibility

AIES and ESS now update one group of walkers at a time against a fixed
complement, and the second group sees the first group's updated positions.
Consequently, a seed from 0.30.1 can produce a different trajectory. When
validating an upgrade, compare estimates or diagnostics across independent
runs. Keep the library version, seed, starting ensemble, configuration, and
execution mode with results that need to be replayed.

With a transform, give AIES or ESS a log density in the external parameter
coordinates. The sampler adds the log absolute Jacobian determinant in its
internal coordinates. Remove any manual compensation you added for the old
sampling behavior. The built-in bounds and scale transforms supply the
correction. A custom chart must implement `Transform::log_abs_det_jacobian` if
you want to sample through it. Every initial walker must have finite coordinates
and finite log density. ESS also reports exhausted slice shrinkage as a
failure.

If you previously chose a run length with `MaxSteps` and sliced the chain to
remove warmup, you can express those choices in a `SamplingPlan`. The plan
below advances 20 warmup sweeps and 50 draw sweeps, retaining one sweep out of
two starting at sweep 21. Each retained sweep contains all walkers. The
storage policy can further limit how many of those draws stay in memory. A
terminator can still stop the run early.

```rust
use ganesh::{
    algorithms::mcmc::{AIESConfig, AIESInit, SamplingPlan, AIES},
    traits::{Algorithm, Bounds, LogDensity},
    Vector,
};
use std::convert::Infallible;

struct Normal;

impl LogDensity for Normal {
    fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
        Ok(-0.5 * x.dot(x))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let plan = SamplingPlan::new(20, 50)?.with_stride(2)?;
    let config = AIESConfig::default()
        .with_sampling_plan(plan)
        .with_transform(Bounds::new([(-5.0, 5.0)])?);
    let init = AIESInit::new(vec![
        [-1.5].into(),
        [-0.5].into(),
        [0.5].into(),
        [1.5].into(),
    ])?;
    let draws = AIES::new(Some(42)).process_with_default_callbacks(&Normal, &(), init, config)?;

    assert_eq!(draws.sampling.warmup_sweeps, 20);
    assert_eq!(draws.sampling.draw_sweeps, 50);
    assert_eq!(draws.sampling.retained_steps.len(), 25);
    assert_eq!(draws.sampling.retained_steps[0], 21);
    Ok(())
}
```

The equivalent Python configuration can be passed to a downstream sampler.
When it returns an `MCMCSummary`, inspect `retained_steps` before slicing
`chain` by draw number.

```python
from ganesh_python_fixture import ganesh

plan = ganesh.SamplingPlan(warmup=20, draws=50, stride=2)
config = ganesh.AIESConfig(
    sampling_plan=plan,
    transform=ganesh.Bounds([(-5.0, 5.0)]),
)
```

The default AIES and ESS callbacks cap a run at 4,000 sweeps when you omit a
sampling plan. With a plan, the plan supplies the length. Existing custom
terminators still control any additional stops.

## Other compatibility changes

- Configurations and starting points are validated before a run proceeds.
  Invalid geometry can produce `InvalidInitialization` in the summary before
  the objective is called. If a wrapper returns `GaneshError<E>` for a
  fallible objective, `with_evaluation_error` lifts a configuration
  `GaneshError` into that type. The generic algorithm and objective traits
  still let a downstream callback retain its own error type.
- `Transform::to_internal` and `TransformedProblem::to_internal` now return
  `GaneshResult`. Calls to `try_to_internal` can use `to_internal` with the same
  error handling. Custom transforms can return an error for an invalid seed
  or use the default implementation when they have no inverse.
- If you use `with_parameter_names` as an extension method, import
  `ganesh::traits::SupportsParameterNames`. This replaces the separate
  `HasParameterNames` trait for summaries.
- An `EvaluationBudget` counts attempted calls. Inspect the accepted point on
  `EvaluationLimit` where the solver returns a partial summary. For numerical
  gradients, `BoundedFiniteDifferences` can share the budget so that every
  value probe counts and remains within the specified box.
- Keep the original library version for replaying old checkpoint state. For
  new disk checkpoints, `CheckpointFile` validates the format, solver
  configuration, and your run identity before resuming. Set `MaxSteps(n)`
  for the desired total number of completed steps, including the saved steps.
  [Checkpoint example](../examples/disk_checkpoint.rs)
