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

`ganesh` (/ɡəˈneɪʃ/), named after the Hindu god of wisdom, provides minimization and sampling algorithms through scalar- and linear-algebra-generic Rust interfaces. Most users implement [`CostFunction`](https://docs.rs/ganesh/latest/ganesh/traits/numeric_problem/trait.ScalarCostFunction.html), optionally implement [`Gradient`](https://docs.rs/ganesh/latest/ganesh/traits/numeric_problem/trait.ScalarGradient.html), and run an algorithm. Default finite differences keep analytic derivatives optional.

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
  faer and ndarray backends.
* Composable scaling, bounds, and periodic parameter transforms with first- and second-order
  derivative propagation.

Rust precision is selected through type parameters, so `f32` and `f64` can coexist without feature
switching. The default build remains Python-free. Downstream extension crates can enable the
optional `python` feature to reuse typed PyO3 configuration, initialization, callback, transform,
and result objects without Ganesh publishing a Python package of its own.

The `backend-faer` feature adds `FaerProvider` with native faer storage and dense kernels.
For example, `LBFGSB::<f64, FaerProvider>::default()` selects faer for a fit. The provider
supports both `f32` and `f64` and uses pure Rust kernels.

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

[`EvaluationBudget`](https://docs.rs/ganesh/latest/ganesh/core/evaluation_budget/struct.EvaluationBudget.html)
lets you cap the number of calls to your objective, and each solver's documentation explains
what it returns when that limit is reached.

## Algorithms

At the moment, `ganesh` contains the following [`Algorithm`](https://docs.rs/ganesh/latest/ganesh/traits/algorithm/trait.Algorithm.html)s:
- Gradient descent/quasi-Newton:
  - [`L-BFGS-B`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/lbfgsb/struct.LBFGSB.html)
  - [`Adam`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/adam/struct.Adam.html) (for stochastic [`CostFunction`](https://docs.rs/ganesh/latest/ganesh/traits/numeric_problem/trait.ScalarCostFunction.html)s)
  - [`Conjugate-Gradient`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/conjugate_gradient/struct.ConjugateGradient.html)
  - [`Trust Region`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/trust_region/struct.TrustRegion.html)
  - [`Projected Gradient`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/projected_gradient/struct.ProjectedGradient.html) for minimization over convex constraints
- Nonlinear least squares:
  - [`Levenberg–Marquardt`](https://docs.rs/ganesh/latest/ganesh/algorithms/least_squares/struct.LevenbergMarquardt.html) for fitting residual models
- Gradient-free:
  - [`Nelder-Mead`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/nelder_mead/struct.NelderMead.html)
  - [`Simulated Annealing`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/simulated_annealing/struct.SimulatedAnnealing.html)
  - [`CMAES`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/cmaes/struct.CMAES.html)
    - [`BatchedCMAES`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/cmaes/struct.BatchedCMAES.html) for batch objective evaluation
  - [`Differential Evolution`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/differential_evolution/struct.DifferentialEvolution.html)
    - [`BatchedDifferentialEvolution`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient_free/differential_evolution/struct.BatchedDifferentialEvolution.html) for batch objective evaluation
- Markov Chain Monte Carlo (MCMC):
  - [`AIES`](https://docs.rs/ganesh/latest/ganesh/algorithms/mcmc/aies/struct.AIES.html)
  - [`ESS`](https://docs.rs/ganesh/latest/ganesh/algorithms/mcmc/ess/struct.ESS.html)
  - [`HMC`](https://docs.rs/ganesh/latest/ganesh/algorithms/mcmc/hmc/struct.HMC.html) for fixed-time Hamiltonian Monte Carlo
- Swarms:
  - [`PSO`](https://docs.rs/ganesh/latest/ganesh/algorithms/particles/pso/struct.PSO.html) (a basic form of particle swarm optimization)
- Certified global minimization:
  - [`CertifiedMinimizer`](https://docs.rs/ganesh/latest/ganesh/algorithms/global/struct.CertifiedMinimizer.html) (with the `certified` feature)

All algorithms are written in pure Rust, including [`L-BFGS-B`](https://docs.rs/ganesh/latest/ganesh/algorithms/gradient/lbfgsb/struct.LBFGSB.html), which is typically a binding to
`FORTRAN` code in other crates.

### Certified global minimization

The `certified` feature adds `ganesh::algorithms::global::CertifiedMinimizer`, which uses maryada
to bound the global minimum of a continuous objective over a finite box. The interval callback
you supply must enclose the objective over each sub-box it receives, including boxes that contain
only a single point.

You can run the minimizer with `Algorithm::process` by passing a `CertifiedConfig` and `()` as
the initial state. Each step processes one domain, so `MaxSteps` limits how many domains are
processed, while `CertifiedConfig::with_max_evaluations` caps calls to the interval callback.
The result gives an enclosure for the global minimum and, when available, the best evaluated
point with its own enclosure. The solver reports `StopReason::Converged` when the enclosure
meets the requested absolute tolerance in objective units, while a budget stop or
`SearchExhausted` can leave a wider enclosure.

You can save the search frontier with `save_checkpoint()` and pick up where you left off with
`CheckpointableAlgorithm::process_from_checkpoint`, using the same objective and box. The
[multimodal example](examples/certified_global/main.rs) demonstrates this on a function with
two known global minima.

```shell
cargo run --release --features certified --example certified_global
```

## Examples

The `examples` directory contains a compact generic numeric example and polished showcase examples
for optimization, fitting, multistart minimization, swarms, and ensemble sampling. In particular,
`periodic_fit` combines scaling, positivity, and cyclic phase coordinates, while `multistart`
searches the local basins of the Rastrigin function. You can run any Rust example directly,
including the particle swarm example below.

```shell
cargo run --release --example pso
```

Each showcase directory also contains a `.justfile`. For example,
`just --justfile examples/pso/.justfile show` runs the Rust code and renders the visualization with
a standalone `uv` script whose Python dependencies are pinned inline.

The [solver and fitting cookbook](docs/solver-cookbook.md) matches these examples
to different fitting problems and explains how to read the results.
The [guide to migrating from 0.30.1](docs/migration-0.30.1.md) shows how to update
existing Rust and Python callers.

## Python Bindings for Downstream Crates

The `python` feature lets downstream extension crates reuse ganesh's bindings with PyO3 0.30
and Python 3.9 or later. An extension that also uses the Rust NumPy bindings can declare
`numpy` 0.30 directly. Here's what the dependencies look like for an extension crate next to a
ganesh checkout.

```toml
[lib]
crate-type = ["cdylib"]

[dependencies]
ganesh = { path = "../ganesh", features = ["python"] }
pyo3 = { version = "0.30.1", features = ["experimental-inspect"] }
```

When your extension re-exports the declarative submodule, it preserves PyO3's introspection
metadata so `maturin generate-stubs` can generate type hints for both the ganesh objects and the
downstream API.

```rust
#[pyo3::pymodule]
mod my_extension {
    #[pymodule_export]
    use ganesh::python::ganesh;
}
```

Python users can import the `ganesh` attribute from the extension and use it to construct the
same validated settings as the Rust API.

`HMCConfig`, `AIESConfig`, and `ESSConfig` accept `SamplingPlan` and
`ChainStorage`. Use `LevenbergMarquardtConfig` to configure damping,
tolerances, weights, and the residual loss. Downstream adapters supply the
projection when converting a `ProjectedGradientConfig` to Rust.
With the `certified` feature, `CertifiedConfig` takes an ordered finite box,
an absolute objective gap, and optional initial point and evaluation budget.
Use its Rust conversion with an `EnclosureObjective`. The final search
summary includes the viable boxes and their certified lower bounds.

```python
from my_extension import ganesh

cg = ganesh.ConjugateGradientConfig(
    update="hager_zhang",
    line_search=ganesh.MoreThuenteLineSearch(c1=1e-4, c2=0.8),
)
aies = ganesh.AIESConfig(
    moves=[ganesh.AIESMove.stretch(scale=2.5, weight=0.8), ganesh.AIESMove.walk(weight=0.2)],
    chain_storage=ganesh.ChainStorage.sampled(keep_every=10, max_samples=5000),
)
limit = ganesh.MaxSteps(20_000)
```

Each Rust wrapper exposes `to_rust` (or an `Into`/`TryInto` conversion) for downstream bindings.
`PythonCallbackBundle` starts from an algorithm's normal Rust callbacks, accepts any downstream
Rust `Observer` or `Terminator`, and can also append Python callables with `(step, status)`
signatures. You can run the algorithm with `process_with_python_callbacks`, which propagates
exceptions raised by Python callbacks. The helper layer uses ganesh's default `f64`/nalgebra
backend, and downstream crates can expose additional numeric specializations and custom status data.
The [downstream Python fixture](tests/downstream_python/README.md) contains a complete extension
you can build and run.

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

Transforms can be composed in application order with [`Transform::then`](https://docs.rs/ganesh/latest/ganesh/traits/transform/trait.Transform.html#method.then). For example, a scaling transform can be followed by periodic canonicalization and then a bounds transform.

### Sampling with transforms

AIES and ESS default to 4,000 ensemble steps, though you can pass a fresh callback set with
`MaxSteps(n)` to `process` if you want a different limit. ESS also has a separate
`with_max_shrink_steps` setting for the slice search within each ensemble step.

AIES and ESS take a `LogDensity` defined in external coordinates and report draws in those
same coordinates. Internally, the samplers add the log absolute Jacobian determinant of the
transform, so including that correction in the density callback would count it twice.

`Bounds`, `ScaleTransform`, and `IdentityTransform` supply this correction. A
chain supports sampling when each stage supplies its own correction. Custom
Rust transforms can implement `Transform::log_abs_det_jacobian` for a one-to-one
sampling chart and return negative infinity outside its domain. AIES and ESS
report a failed run when the transform cannot supply a sampling density.

Every starting walker must have finite coordinates and finite log density in
the sampling chart. AIES and ESS check the entire ensemble's geometry before
calling the density and retain initial samples only after every walker passes.

### Periodic parameters

[`PeriodicTransform`](https://docs.rs/ganesh/latest/ganesh/traits/transform/struct.PeriodicTransform.html)
represents cyclic coordinates on a canonical half-open interval `[a, b)` while leaving the
optimizer's internal coordinate unbounded:

```math
x_\text{ext} = a + ((x_\text{int} - a) \bmod (b - a))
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

If you use `ganesh` in published work, you can find the software citation in
[`CITATION.cff`](CITATION.cff) and include the exact version you used.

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
