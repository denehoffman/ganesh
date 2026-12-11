# Choosing a solver and checking a fit

Most of these fits use `Algorithm::process_with_default_callbacks`. The choice of
solver depends on what the model can return and what you need from the result.
You can run the examples below from the ganesh checkout.

| Problem | Starting point | What to check |
| --- | --- | --- |
| Smooth scalar objective and a useful starting point | L-BFGS-B with a gradient. Conjugate gradient is another option for smooth problems with [transformed coordinates](#scales-and-periodic-parameters). | Final objective, parameter values, and stop reason. |
| Smooth objective with hard parameter limits | [L-BFGS-B with native bounds](#closed-box-bounds). | Parameters on active bounds and which convergence criterion was met. |
| One residual per observation | [Levenberg–Marquardt](#residuals-and-jacobians), with an analytic or numerical Jacobian. | Residuals, Jacobian rank, and why the fit stopped. |
| Few parameters and no usable gradient | Nelder–Mead, as in [the minimal example](../examples/readme.rs) (`cargo run --locked --example readme`). | Final objective and the solver's stopping criterion. |
| Several plausible basins | [Multistart](#multiple-basins) with a local solver, or Bayesian search followed by refinement if model calls are expensive. | Per-run stop reasons, final objectives, and evaluations spent. |
| A model whose simulator can reject intermediate trials | [Backtracking with a recoverable domain error](#recoverable-domain-errors). | A converged fit at a valid point and the number of rejected calls. |
| Error bars or a likelihood interval | [Final curvature or a profile likelihood](#uncertainty-and-profile-likelihood). | The uncertainty status and numerical rank, or the outcome of each profile refit. |
| A guaranteed bound on the best value over a finite box | [Certified minimization](#certified-global-minimum) with an interval objective. | The minimum enclosure, its width, and the proof stop reason. |

For a minimization summary, `message.stop_reason()` gives the typed reason,
`x` and `fx` give the returned point and value, and `evals` records the solver's
evaluation counts. `Converged` means the configured criterion was met.
A result returned at `StepLimit` or `EvaluationLimit` can still contain a usable
fit. If each model call is expensive, an `EvaluationBudget` can track those calls
directly. A fused value-and-gradient callback can count as one model call.
[Summary](../src/core/summary.rs) · [Stop reasons](../src/traits/status.rs) ·
[Evaluation budget](../src/core/evaluation_budget.rs)

## Closed box bounds

The profile likelihood example fits a Gaussian model with an unbounded signal
and a background constrained to `[0.0, 0.9]`. It passes those limits to
`LBFGSBConfig::with_bounds`. Native bounds include the endpoints, so the
projected gradient can vanish at a solution where the ordinary gradient in the
background coordinate is nonzero. A smooth `Bounds` transform maps finite
internal coordinates into the interior in exact arithmetic.
[Profile example](../examples/profile_likelihood/main.rs) ·
[L-BFGS-B configuration](../src/algorithms/gradient/lbfgsb.rs)

```sh
cargo run --locked --example profile_likelihood
```

The reference fit prints its status and bounds. The example checks convergence
for every conditional refit before writing `examples/profile_likelihood/data.json`.
Some `signal` entries in that file have a fitted background exactly at an
endpoint.

## Residuals and Jacobians

Levenberg–Marquardt takes the residual vector and an optional Jacobian with one
row per observation and one column per parameter. You can return
`jacobian: None` to use numerical derivatives. The solver can also apply
observation weights or a Huber loss to the raw residuals. The NIST example runs
both Jacobian choices at two starting points per data set.
[NIST example](../examples/nist_to_target.rs) ·
[Residual interface](../src/traits/least_squares.rs)

```sh
cargo run --locked --example nist_to_target
```

The CSV reports the stop reason, residual calls, final Jacobian rank, and error
relative to the reference fit. With the default quadratic loss, twice
`summary.fit.fx` is the residual sum of squares. `summary.residuals` keeps
the raw residuals in observation order. A `jacobian_rank` below the parameter
count flags directions the final local model cannot resolve, even if
`summary.fit.message.stop_reason()` reports convergence.
[Least-squares summary](../src/algorithms/least_squares.rs)

## Multiple basins

The multistart example runs Nelder–Mead from 24 seeded points on the Rastrigin
function. It finds a value below `0.001` near the known minimum at the origin.
`summary.best()` ranks finite endpoints by objective value, so check the
selected run's `message` as well as its objective. If evaluations dominate the
cost, the egobox example shows how to share one model-call budget between a
Bayesian search and bounded local refinement.
[Multistart example](../examples/multistart/main.rs) ·
[Bayesian search recipe](../examples/egobox/README.md)

```sh
cargo run --locked --example multistart
```

## Scales and periodic parameters

When typical changes in the parameters have very different sizes, you can
give those sizes to `ScaleTransform::from_parameter_scales`. The sinusoid fit
uses scales `[0.5, 2.0, π]` for its offset, amplitude, and phase. It combines
scaling with a periodic interval for the phase and a positivity transform for
the amplitude. You can pass the initial point in model coordinates and read
the fitted `summary.x` in the same units. The example checks the recovered
amplitude and uses circular distance to compare phases across the seam.
[Periodic fit](../examples/periodic_fit/main.rs)

```sh
cargo run --locked --example periodic_fit
```

## Recoverable domain errors

The Poisson example estimates a positive rate from 40 events over 20 units of
exposure. From the initial rate of 6, a full step along the negative gradient
tries a negative rate. The objective returns `RateError::OutsideDomain` and
opts that error into recovery with `CostFunction::is_recoverable_trial_error`.
`BacktrackingLineSearch` then tries a shorter step.
[Poisson rate example](../examples/rejected_trial.rs)

```sh
cargo run --locked --example rejected_trial
```

The fit reports `Converged`, a rate of 2, and the number of domain rejections.
The recovery hook applies to unaccepted line-search trials. An invalid initial
point still returns an error, and the line search returns an error if it
exhausts recovery. Other errors, such as a data-loading failure, should
propagate immediately.
[Trial-error contract](../src/traits/numeric_problem.rs)

## Uncertainty and profile likelihood

The Poisson fit also prints a local standard error of about `0.31623` from the
inverse Hessian of its negative log likelihood. You can inspect `fit.uncertainty`
independently of `fit.message`. `Estimated` contains the covariance and standard
errors in external coordinates. `RankDeficient` reports unresolved directions
and the pseudoinverse on the resolved subspace. `Unavailable` carries a failure
reason, and `NotRequested` means the final estimate was skipped.
[Uncertainty variants](../src/core/summary.rs)

Hessian-based errors use the objective's normalization and describe local
curvature. If a bound influences the fit or the likelihood is asymmetric, you
can scan the likelihood while reoptimizing the remaining parameters. The
example above compares scans of the signal and an affine observable. For each
scan point, you can check its `ProfileOutcome` and the conditional fit's stop
reason before using its `cost_increment`.
[Profile example](../examples/profile_likelihood/main.rs)

## Certified global minimum

The certified example uses maryada interval arithmetic to enclose the objective
on each sub-box of a finite search domain. The enclosure callback must also
handle singleton boxes so the solver can bound the values at sampled points.
The example first exhausts its evaluation budget and then resumes from a
checkpoint to certify a function with two global minima.
[Certified example](../examples/certified_global/main.rs)

```sh
cargo run --locked --features certified --example certified_global
```

`progress.minimum` encloses the best objective value over the entire box.
`progress.best_sample` gives the coordinates and value enclosure of the best
evaluated point. The resumed run checks for `StopReason::Converged` and an
enclosure containing zero with width at most `1e-8`. After a budget stop or
`SearchExhausted`, the width shows how much uncertainty remains about the
minimum value. The same optimal value can occur at several parameter points.
[Certified status](../src/algorithms/global.rs)

With Taylor bounds enabled, the solver can tighten the natural enclosure
using a midpoint value and a verified gradient over the box. When the box
is narrow enough and a verified Hessian is available, a quadratic Taylor
enclosure can further raise the lower bound. For the original interval
subdivision papers, the mean-value and Taylor forms, and the derivative-based
split rule, see the [certified search references](references.md#certified-global-minimization).
