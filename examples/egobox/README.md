# Bayesian search with egobox and ganesh

This example fits the amplitude $A$ and angular frequency $\omega$ of a signal
$A \cos(\omega t)$ to synthetic observations. The loss is half the mean squared
residual. Frequencies that only partially match the observed signal create local
minima, so the fit uses a Bayesian search to choose a starting point before
bounded L-BFGS-B refines it. The data were generated with $A=1.35$ and $\omega=3.7$.

You can run the example from the ganesh checkout.

```sh
cargo run --release --locked --target-dir target --manifest-path examples/egobox/Cargo.toml
```

The recipe gives both stages the same `EvaluationBudget` of 40 model calls.

1. The Bayesian stage spends 18 calls, including the nine points in the initial
   design. egobox fits a Gaussian-process surrogate to the points and losses
   already in the table and proposes a new point using expected improvement.
   The example evaluates each proposal once and appends the observation. [egobox](https://github.com/relf/egobox)
2. ganesh starts from the lowest observed loss and can spend the remaining 22
   calls, including its evaluation of the starting point. The supplied model
   computes the loss and its analytic gradient in one pass. L-BFGS-B skips the
   optional final Hessian, and each line-search trial draws from the same budget.

The output reports the fitted parameters and model calls for each stage, plus
ganesh's stop status. Surrogate fitting and acquisition optimization use the
saved observations, so they use compute time without spending model calls.
This example uses a small synthetic model so it runs quickly. The same budget
applies if one call represents an expensive simulation.

In one release run, egobox reached a loss of `0.4302` in 18 model calls.
ganesh used 21 more calls to recover $A=1.350000$ and $\omega=3.700000$, with
a final loss of about `1.9e-15`.
