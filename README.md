<p align="center">
  <img
    width="800"
    src="media/wordmark.png"
  />
</p>
<p align="center">
  <h1 align="center">Function Minimization in Rust, Simplified</h1>
</p>
<p align="center">
  <a href="https://github.com/denehoffman/ganesh/releases" alt="Releases">
    <img alt="GitHub Release" src="https://img.shields.io/github/v/release/denehoffman/ganesh?style=for-the-badge&logo=github"></a>
  <a href="https://github.com/denehoffman/ganesh/commits/main/" alt="Latest Commits">
    <img alt="GitHub last commit" src="https://img.shields.io/github/last-commit/denehoffman/ganesh?style=for-the-badge&logo=github"></a>
  <a href="https://github.com/denehoffman/ganesh/actions" alt="Build Status">
    <img alt="GitHub Actions Workflow Status" src="https://img.shields.io/github/actions/workflow/status/denehoffman/ganesh/rust.yml?style=for-the-badge&logo=github"></a>
  <a href="LICENSE-APACHE" alt="License">
    <img alt="GitHub License" src="https://img.shields.io/github/license/denehoffman/ganesh?style=for-the-badge"></a>
  <a href="https://crates.io/crates/ganesh" alt="Ganesh on crates.io">
    <img alt="Crates.io Version" src="https://img.shields.io/crates/v/ganesh?style=for-the-badge&logo=rust&logoColor=red&color=red"></a>
  <a href="https://docs.rs/ganesh" alt="Rustitude documentation on docs.rs">
    <img alt="docs.rs" src="https://img.shields.io/docsrs/ganesh?style=for-the-badge&logo=rust&logoColor=red"></a>
  <a href="https://app.codecov.io/github/denehoffman/ganesh/tree/main/" alt="Codecov coverage report">
    <img alt="Codecov" src="https://img.shields.io/codecov/c/github/denehoffman/ganesh?style=for-the-badge&logo=codecov"></a>
  <a href="https://codspeed.io/denehoffman/ganesh">
    <img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fcodspeed.io%2Fbadge.json&style=for-the-badge" alt="CodSpeed"/></a>
</p>

`ganesh` (/ɡəˈneɪʃ/), named after the Hindu god of wisdom, provides minimization and sampling algorithms through scalar- and linear-algebra-generic Rust interfaces. Most users implement [`CostFunction`](https://docs.rs/ganesh/latest/ganesh/traits/trait.CostFunction.html), optionally implement [`Gradient`](https://docs.rs/ganesh/latest/ganesh/traits/trait.Gradient.html), and run an algorithm. Default finite differences keep analytic derivatives optional.

# Table of Contents
- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [Algorithms](#algorithms)
- [Examples](#examples)
- [Python Bindings for Downstream Crates](#python-bindings-for-downstream-crates)
- [Parameter Transforms](#parameter-transforms)
- [Future Plans](#future-plans)
- [Citations](#citations)

## Key Features
* Algorithms that are simple to use with sensible defaults.
* Traits which make developing future algorithms simple and consistent.
* A simple interface that lets new users get started quickly.
* A pure Rust implementation of the [`L-BFGS-B`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/lbfgsb/struct.LBFGSB.html) algorithm.
* Scalar- and linear-algebra-generic Rust APIs with `f64`/nalgebra defaults, native `f32`, and optional
  ndarray support.
* Composable scaling, bounds, and periodic parameter transforms with first- and second-order
  derivative propagation.

Rust precision is selected through type parameters, so `f32` and `f64` can coexist without feature
switching. The default build remains Python-free. Downstream extension crates can enable the
optional `python` feature to reuse typed PyO3 configuration, initialization, callback, transform,
and result objects without Ganesh publishing a Python package of its own.

The `backend-ndarray` feature deliberately does not choose an `ndarray-linalg` LAPACK source.
Applications using it should depend on `ndarray-linalg` directly and enable exactly one of its
source features before linking an executable that uses those operations.

## Quick Start

This crate provides some common test functions in the [`test_functions`](https://docs.rs/ganesh/latest/ganesh/test_functions/) module. Consider the following implementation of the Rosenbrock function:

```rust
use ganesh::traits::*;
use ganesh::{LinearAlgebra, RealScalar, Vector};
use std::convert::Infallible;

pub struct Rosenbrock {
    pub n: usize,
}
impl<T, B> CostFunction<T, B> for Rosenbrock
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn evaluate(&self, x: &Vector<T, B>, _args: &()) -> Result<T, Infallible> {
        Ok((0..(self.n - 1)).fold(T::zero(), |sum, i| {
            sum + T::literal(100.0) * (x.get(i + 1) - x.get(i).powi(2)).powi(2)
                + (T::one() - x.get(i)).powi(2)
        }))
    }
}
```
To minimize this function, we could consider using the Nelder-Mead algorithm:
```rust
use ganesh::algorithms::gradient_free::NelderMead;
use ganesh::traits::*;
use ganesh::test_functions::Rosenbrock;
use std::convert::Infallible;

fn main() -> Result<(), Infallible> {
    let problem = Rosenbrock { n: 2 };
    let mut nm: NelderMead = Default::default();
    let result = nm.process_default(&problem, &(), [2.0, 2.0])?;
    println!("{}", result);
    Ok(())
}
```

We could also use some more verbose syntax if we wanted additional customization:
```rust
use ganesh::algorithms::gradient_free::{NelderMead, NelderMeadConfig};
use ganesh::traits::*;
use ganesh::test_functions::Rosenbrock;
use std::convert::Infallible;

fn main() -> Result<(), Infallible> {
    let problem = Rosenbrock { n: 2 };
    let mut nm: NelderMead = Default::default();
    let config = NelderMeadConfig::default();
    let result = nm.process(
        &problem,
        &(),
        vec![2.0, 2.0],
        config,
        NelderMead::default_callbacks(),
    )?;
    println!("{}", result);
    Ok(())
}
```

The same program is available as `cargo run --example readme`. It outputs
```shell
╭───────────────────────────────────────────────────────────────╮
│                     MINIMIZATION SUMMARY                      │
├─────────────┬─────────┬─────────────┬─────────┬───────────────┤
│ Status      │ f(x)    │ # f(x)      │ # ∇f(x) │ # H(x)        │
├─────────────┼─────────┼─────────────┼─────────┼───────────────┤
│ Converged   │ 0.00009 │ 80          │ 0       │ 0             │
├─────────────┼─────────┴─────────────┴─────────┴───────────────┤
│ Message     │ Success: term_f = STDDEV                        │
├─────────────┼─────────────────────────────────────────────────┤
│ Uncertainty │ Not requested                                   │
├─────────────┴─────────────────────────────────┬───────────────┤
│ Parameters                                    │ Bounds        │
├─────────────┬─────────┬─────────────┬─────────┼───────┬───────┤
│ Name        │ Value   │ Uncertainty │ Initial │ Lower │ Upper │
│ x_0         │ 1.00410 │ —           │ 2.00000 │ −∞    │ ∞     │
│ x_1         │ 1.00909 │ —           │ 2.00000 │ −∞    │ ∞     │
╰─────────────┴─────────┴─────────────┴─────────┴───────┴───────╯
```

The `ganesh` crate uses algorithm methods such as `Algorithm::process`,
`Algorithm::process_with_default_callbacks`,
and `Algorithm::process_default` as the primary
entrypoints for running optimizers and samplers.

For a completed run, `result.message.stop_reason()` gives an optional Rust `StopReason`, such as
`Converged`, `StepLimit`, or `Cancelled`. Python exposes the same classification as
`result.message.stop_reason` using names such as `"step_limit"`. The display message and
`success` flag still describe the legacy status. For example, a sampler that reaches its step
budget reports success with `StopReason::StepLimit`. Older JSON summaries can omit the reason.
Construct custom `StatusMessage` values with `StatusMessage::default()` and its setters.

`result.message.completed_steps()` in Rust and `result.message.completed_steps` in Python
report the total steps that reached the post-step termination checks. The count includes saved
steps on resume. For example, resuming at step 500 with `MaxSteps(800)` reports 800 after
300 more completed steps. Samplers report completed sweeps independently of how many draws they
keep. JSON summaries include `completed_steps` on the message.

Use `ganesh::core::EvaluationBudget::new(limit)` to put a hard cap on calls to a value-only
objective or log density, then pass `&budget.value_only(&problem)` to the solver. For
`BoundedFiniteDifferences`, attach the budget with `.with_evaluation_budget(&budget)` so each
feasible probe is counted. `budget.attempted()` includes calls that returned an error. When a
required call would exceed the cap, the default behavior is to propagate `GaneshError::EvaluationLimit`.
If the cap blocks an optional final Hessian, the fit remains available with
`UncertaintyFailure::EvaluationLimit`.

For an objective with its own derivatives, use `budget.with_derivatives(&problem)` to preserve
its derivative and fused callbacks. `budget.attempted()` counts each forwarded invocation once,
including fused calls. The solver's `EvalCounts` reports the quantities requested. Work performed
inside a forwarded callback, including default numerical derivatives, is part of that one call.
Use `value_only` or `BoundedFiniteDifferences` for per-probe accounting. To cap work at a custom
boundary, put `budget.evaluate(|| ...)` around the operation that should reserve one call.

Differential evolution can return a fit with `StopReason::EvaluationLimit` from `process` and
its default-callback variants. During an interrupted generation it returns the best point from
the last committed population, and reports evaluations spent on the unfinished generation.
If initialization runs out of budget, the best finite point already evaluated is available.
With no finite point, the error propagates. The fixed-generation `run_steps` API propagates
budget exhaustion as an error.

L-BFGS-B returns the last accepted point with `StopReason::EvaluationLimit` when a line search
runs out of calls. This also applies to runs resumed from a checkpoint. When the budget stops
the line search, L-BFGS-B skips any requested final Hessian. Budget errors during initialization
propagate if the initial value and gradient could not both be computed.

Trust-region `process` also returns the last accepted fit when a trial exhausts the budget.
It applies a trial's radius change when the step completes, after any required gradient and
Hessian evaluations. Exhaustion while preparing the starting model or during a fixed-step
`run_steps` call returns an error.

Adam and conjugate gradient also return the last accepted fit with `StopReason::EvaluationLimit`
if a step runs out of calls. Adam commits its trial point and moment updates together after the
trial value succeeds. Conjugate gradient skips the final Hessian after a budget stop. A budget too
small to evaluate the starting point still returns an error.

Nelder–Mead returns the best vertex of the last completed simplex with
`StopReason::EvaluationLimit`, including on runs resumed from a checkpoint. It applies a shrink
after all replacement vertices have been evaluated. A checkpoint saved at a budget stop can
retry the interrupted step with a fresh budget. Budget exhaustion before the starting simplex
is ready returns an error.

CMA-ES returns the best fit through the last completed generation when the evaluation budget
runs out. Calls spent on a partial generation are counted. Simulated annealing returns its best
fit so far and leaves the temperature at the last completed step. Both return an error if the
initial objective evaluation exceeds the budget.

Minimization results report the final point and objective value separately from optional uncertainty
estimation. A final Hessian error leaves the fit available, with an `Uncertainty::Unavailable`
reason in the summary. Rust callers can use `result.covariance()` and `result.standard_errors()`
to obtain optional estimates. In Python, `result.covariance` and `result.std` return `None` when
estimates are absent, and `result.uncertainty_failure` describes any failure. Rust JSON summaries
include an `uncertainty` object with a `status` and either the estimate or the failure reason, as
applicable. CMA-ES exposes its internal sampling covariance through `CMAES::search_covariance()`.

Minimizers report incompatible starting geometry as a failed summary before evaluating the
objective. Fixed-step differential evolution, fixed-step trust region, and bounded finite
differences use `ganesh::error::GaneshError<E>`. The `Evaluation(E)` variant carries the original
callback error. Use `Transform::try_to_internal` and `Transform::try_to_external` for checked
conversion with built-in transforms and their compositions.

L-BFGS-B and Nelder–Mead check saved geometry before restoring a checkpoint. `restore` and
`process_from_checkpoint` return `GaneshError::ConfigError` for incompatible dimensions or
saved state. Resume with the original objective and coordinate mapping because the solver reuses
saved evaluations.

## Algorithms

At the moment, `ganesh` contains the following [`Algorithm`](https://docs.rs/ganesh/latest/ganesh/traits/algorithm/trait.Algorithm.html)s:
- Gradient descent/quasi-Newton:
  - [`L-BFGS-B`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/lbfgsb/struct.LBFGSB.html)
  - [`Adam`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/adam/struct.Adam.html) (for stochastic [`CostFunction`](https://docs.rs/ganesh/latest/ganesh/traits/cost_function/trait.CostFunction.html)s)
  - [`Conjugate-Gradient`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/conjugate_gradient/struct.ConjugateGradient.html)
  - [`Trust Region`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/trust_region/struct.TrustRegion.html)
- Gradient-free:
  - [`Nelder-Mead`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/nelder_mead/struct.NelderMead.html)
  - [`Simulated Annealing`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/simulated_annealing/struct.SimulatedAnnealing.html)
  - [`CMAES`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/cmaes/struct.CMAES.html)
  - [`Differential Evolution`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/differential_evolution/struct.DifferentialEvolution.html)
- Markov Chain Monte Carlo (MCMC):
  - [`AIES`](https://docs.rs/ganesh/latest/ganesh/algorithms/mcmc/aies/struct.AIES.html)
  - [`ESS`](https://docs.rs/ganesh/latest/ganesh/algorithms/mcmc/ess/struct.ESS.html)
- Swarms:
  - [`PSO`](https://docs.rs/ganesh/latest/ganesh/algorithms/particles/pso/struct.PSO.html) (a basic form of particle swarm optimization)

All algorithms are written in pure Rust, including [`L-BFGS-B`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/lbfgsb/struct.LBFGSB.html), which is typically a binding to
`FORTRAN` code in other crates.

### Certified global minimization

Enable `certified` to use `ganesh::algorithms::global::CertifiedMinimizer`, backed by maryada.
Supply a finite box and an interval callback that encloses the same continuous objective on every
sub-box, including singletons. The requested absolute tolerance is measured in objective units.

Run it with `Algorithm::process`, a `CertifiedConfig`, and `()` in the initial-state slot.
Each step processes one domain. `MaxSteps` limits domain steps, and
`CertifiedConfig::with_max_evaluations` caps objective calls for that run. Save the frontier with
`save_checkpoint()` and resume through `CheckpointableAlgorithm::process_from_checkpoint` using the
same objective and box. The result reports the minimum-value enclosure and the best evaluated
point with its own enclosure. `StopReason::Converged` means the absolute gap was certified.
Budget stops and `SearchExhausted` can return a wider enclosure.

Run the [multimodal example](examples/certified_global/main.rs) to pause and resume a search with two
known global minima.

```shell
cargo run --release --features certified --example certified_global
```

## Examples

The `examples` directory contains a compact generic numeric example and polished showcase examples
for optimization, fitting, multistart minimization, swarms, and ensemble sampling. In particular,
`periodic_fit` combines scaling, positivity, and cyclic phase coordinates, while `multistart`
searches the local basins of the Rastrigin function. Run any Rust example directly:

```shell
cargo run --release --example pso
```

Each showcase directory also contains a `.justfile`. For example,
`just --justfile examples/pso/.justfile show` runs the Rust code and renders the visualization with
a standalone `uv` script whose Python dependencies are pinned inline.

## Python Bindings for Downstream Crates

Enable the `python` feature alongside PyO3 0.30 in the downstream extension crate. Use Python
3.9 or later and `numpy` 0.30 if the extension also depends directly on the Rust NumPy bindings.
For example, an extension crate next to a ganesh checkout can use the following dependencies.

```toml
[lib]
crate-type = ["cdylib"]

[dependencies]
ganesh = { path = "../ganesh", features = ["python"] }
pyo3 = { version = "0.30.1", features = ["extension-module"] }
```

Re-export the declarative submodule from the downstream module. This preserves PyO3's
introspection metadata, so `maturin generate-stubs` can generate type hints for both the Ganesh
objects and the downstream API:

```rust
#[pyo3::pymodule]
mod my_extension {
    #[pymodule_export]
    use ganesh::python::ganesh;
}
```

Python users can then construct fully validated settings without the downstream crate duplicating
Ganesh's option surface:

```python
from my_extension.ganesh import (
    AIESConfig,
    AIESMove,
    ChainStorage,
    MaxSteps,
    MoreThuenteLineSearch,
    ConjugateGradientConfig,
)

cg = ConjugateGradientConfig(
    update="hager_zhang",
    line_search=MoreThuenteLineSearch(c1=1e-4, c2=0.8),
)
aies = AIESConfig(
    moves=[AIESMove.stretch(scale=2.5, weight=0.8), AIESMove.walk(weight=0.2)],
    chain_storage=ChainStorage.sampled(keep_every=10, max_samples=5000),
)
limit = MaxSteps(20_000)
```

Each Rust wrapper exposes `to_rust` (or an `Into`/`TryInto` conversion) for downstream bindings.
`PythonCallbackBundle` starts from an algorithm's normal Rust callbacks, accepts any downstream
Rust `Observer` or `Terminator`, and can also append Python callables with `(step, status)`
signatures. Use `process_with_python_callbacks` to run the algorithm and propagate Python callback
exceptions correctly. The helper layer currently targets Ganesh's default `f64`/nalgebra backend;
downstream crates remain free to expose additional numeric specializations and custom status data.

## Parameter Transforms
All [`Algorithm`](https://docs.rs/ganesh/latest/ganesh/traits/algorithm/trait.Algorithm.html)s in `ganesh` can be constructed to have access to a feature which allows algorithms which usually function in unbounded parameter spaces to only return results inside a bounding box. This is done via a parameter transformation, similar to that used by [`LMFIT`](https://lmfit.github.io/lmfit-py/) and [`MINUIT`](https://root.cern.ch/doc/master/classTMinuit.html). This transform is not directly useful with algorithms which already have bounded implementations, like [`L-BFGS-B`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/lbfgsb/struct.LBFGSB.html), but it can be combined with other transformations which may be useful to algorithms with bounds. While the user inputs parameters within the bounds, unbounded algorithms can (and in practice will) convert those values to a set of unbounded "internal" parameters. When functions are called, however, these internal parameters are converted back into bounded "external" parameters, via the following transformations:

Upper and lower bounds:
```math
x_\text{int} = \frac{u}{\sqrt{1 - u^2}}
```
```math
x_\text{ext} = c + w \frac{x_\text{int}}{\sqrt{x_\text{int}^2 + 1}}
```
where
```math
u = \frac{x_\text{ext} - c}{w},\ c = \frac{x_\text{min} + x_\text{max}}{2},\ w = \frac{x_\text{max} - x_\text{min}}{2}
```
Upper bound only:
```math
x_\text{int} = \frac{1}{2}\left(\frac{1}{(x_\text{max} - x_\text{ext})} - (x_\text{max} - x_\text{ext}) \right)
```
```math
x_\text{ext} = x_\text{max} - (\sqrt{x_\text{int}^2 + 1} - x_\text{int})
```
Lower bound only:
```math
x_\text{int} = \frac{1}{2}\left((x_\text{ext} - x_\text{min}) - \frac{1}{(x_\text{ext} - x_\text{min})} \right)
```
```math
x_\text{ext} = x_\text{min} + (\sqrt{x_\text{int}^2 + 1} + x_\text{int})
```
While `MINUIT` and `LMFIT` recommend caution in interpreting covariance matrices obtained from
fits with bounds transforms, `ganesh` does not, since it implements higher-order derivatives on
these bounds while these other libraries use linear approximations.

Transforms can be composed in application order with [`Transform::then`](https://docs.rs/ganesh/latest/ganesh/traits/trait.Transform.html#method.then). For example, a scaling transform can be followed by periodic canonicalization and then a bounds transform.

### Sampling with transforms

AIES and ESS default callbacks limit a run to 4,000 ensemble steps. For a different budget,
call `process` with a fresh callback set containing `MaxSteps(n)`. ESS also has a separate
`with_max_shrink_steps` setting for the slice search within each ensemble step.

AIES and ESS take a `LogDensity` defined with respect to the external coordinates.
They sample in internal coordinates by adding the log absolute Jacobian determinant
of the transform and report draws in external coordinates. Remove any Jacobian
correction previously added by the density callback.

`Bounds`, `ScaleTransform`, and `IdentityTransform` supply this correction. A
chain supports sampling when each stage supplies its own correction. Custom
Rust transforms can implement `Transform::log_abs_det_jacobian` for a one-to-one
sampling chart and return negative infinity outside its domain. AIES and ESS
report a failed run when the transform cannot supply a sampling density.

Every starting walker must have finite coordinates and finite log density in
the sampling chart. AIES and ESS check the entire ensemble's geometry before
calling the density and retain initial samples only after every walker passes.

### Periodic parameters

[`PeriodicTransform`](https://docs.rs/ganesh/latest/ganesh/traits/struct.PeriodicTransform.html)
represents cyclic coordinates on a canonical half-open interval `[a, b)` while leaving the
optimizer's internal coordinate unbounded:

```math
x_\text{ext} = a + (x_\text{int} - a) \mathbin{\operatorname{rem\_euclid}} (b-a)
```

Away from the displayed seam, the transform has an identity Jacobian and zero component Hessians.
The objective must be genuinely periodic: its value and derivatives must agree across the seam.
AIES and ESS reject this transform because its repeated unbounded lift produces an improper
internal density.

## Future Plans

* Eventually, I would like to implement some more modern gradient-free optimization techniques.
* There are probably many optimizations and algorithm extensions that I'm missing right now.
* There should be more tests and documentation (as usual).

## Citations
While this project does not currently have an associated paper, most of the algorithms it implements do, and they should be cited appropriately. Citations are also generally available in the documentation.

### ESS MCMC Sampler
```text
@article{karamanis2020ensemble,
  title = {Ensemble slice sampling: Parallel, black-box and gradient-free inference for correlated & multimodal distributions},
  author = {Karamanis, Minas and Beutler, Florian},
  journal = {arXiv preprint arXiv: 2002.06212},
  year = {2020}
}
```

### scikit-learn (used in constructing a Bayesian Mixture Model in the Global ESS step)
```text
@article{scikit-learn,
  title={Scikit-learn: Machine Learning in {P}ython},
  author={Pedregosa, F. and Varoquaux, G. and Gramfort, A. and Michel, V.
          and Thirion, B. and Grisel, O. and Blondel, M. and Prettenhofer, P.
          and Weiss, R. and Dubourg, V. and Vanderplas, J. and Passos, A. and
          Cournapeau, D. and Brucher, M. and Perrot, M. and Duchesnay, E.},
  journal={Journal of Machine Learning Research},
  volume={12},
  pages={2825--2830},
  year={2011}
}
```

### AIES MCMC Sampler
```text
@article{Goodman2010,
  title = {Ensemble samplers with affine invariance},
  volume = {5},
  ISSN = {1559-3940},
  url = {http://dx.doi.org/10.2140/camcos.2010.5.65},
  DOI = {10.2140/camcos.2010.5.65},
  number = {1},
  journal = {Communications in Applied Mathematics and Computational Science},
  publisher = {Mathematical Sciences Publishers},
  author = {Goodman,  Jonathan and Weare,  Jonathan},
  year = {2010},
  month = jan,
  pages = {65–80}
}
```
