# Benchmarking and correctness plan

Start with a deterministic evaluations-to-target baseline and the three small numerical regressions in this change. Use the existing Criterion/CodSpeed suite for performance comparisons.

| Order | Work | How to verify it |
| ---: | --- | --- |
| 1 | Establish a seeded solver-quality baseline and fix rectangular transform curvature, lost fused callbacks, and low-scale trust-region steps. | Run the CSV benchmark on the base and changed implementations. Compare counts and outcomes and account for any differences. Use targeted regression tests for the three changed paths. |
| 2 | Correct sampler transitions and density transforms. Address ESS shrink-cap exhaustion alongside active/passive updates, then fix nonlinear sampling Jacobians and convergence diagnostics. | Check individual transitions with deterministic fixtures, including cap exhaustion and stuck traces. Compare independent ensembles on known joint distributions and a transformed bounded target. Measure evaluations per effective sample after the correctness checks. |
| 3 | Harden optimization at domain and lifecycle edges. Address external-coordinate uncertainty, feasible numerical differentiation, invalid starts, and parity between fresh and resumed runs. | Add the reproduced quadratic, boundary, invalid-input, and checkpoint cases to the test suite. Compare evaluation counts and accepted endpoints with the existing L-BFGS-B fixtures. |
| 4 | Broaden the benchmark matrix as the release grows. Use COCO/BBOB for optimizer quality, then add NIST StRD for nonlinear least squares and finite-box certificate fixtures for maryada. | Report seeds, dimensions, budgets, target attainment, and timed work. For certification, record gap, point and interval calls, and frontier memory. Compare allocation and timing regressions on cheap and expensive models using Criterion. |

## Run the first baseline

```sh
cargo run --locked --release --quiet --example evaluations_to_target > evaluations.csv
cargo run --locked --release --quiet --example evaluations_to_target -- --smoke
cargo bench --locked --bench benchmark_matrix
```

The CSV runner covers Rosenbrock and Rastrigin at dimensions 2 and 8. It uses three fixed seeds and the same initial point for every solver in an instance. Nelder–Mead, differential evolution, and CMA-ES run on both problems. L-BFGS-B and trust region also run on Rosenbrock with its analytic gradient. L-BFGS-B skips uncertainty estimation. Trust region uses its default finite-difference Hessian from the analytic gradient, including at finalization. Smoke mode keeps a single dimension and seed and uses a smaller budget.

Both objectives have known minimum zero. `first_hit` is the one-based count of the first actual value evaluation at or below the absolute target. It is empty when the solver misses the target. A value at an evaluated trial qualifies before the solver makes an acceptance decision. `best_value` records the best trial evaluated. The objective wrapper counts actual value and gradient invocations and enforces the value budget, including initialization. A separate iteration cap bounds runs that make no further objective calls.

Compare target hits and call counts across runs with the same dimensions, seeds, budgets, and build settings. Use Criterion for repeated timing comparisons. The CSV's elapsed time is a single observation per run.

## First-pass results

Compared `63d4448` with the initial fixes across all 48 release-mode runs. Target hits, first-hit indices, value-call counts, best values, and stop statuses matched. Only trust-region gradient counts changed. Across its six Rosenbrock runs, gradient calls fell from 1,956 to 1,830 after the transformed objective wrapper stopped reevaluating gradients in combined calls.

## COCO BBOB

The standalone package in [benches/bbob](../../benches/bbob/Cargo.toml) runs the official noiseless BBOB reference suite through a small adapter over `coco-sys`. It exercises all 24 functions, including the shifted and rotated instances. The package needs a C compiler, Clang/libclang, and C standard-library headers. In environments with nonstandard library or header locations, point `LIBCLANG_PATH` at the libclang library directory and supply the system header search paths in `BINDGEN_EXTRA_CLANG_ARGS`. The regular ganesh build and Criterion jobs use their existing dependencies. [COCO suite](https://numbbo.github.io/coco/testsuites/bbob) · [C interface](https://numbbo.github.io/coco-doc/C/)

```sh
cargo test --locked --manifest-path benches/bbob/Cargo.toml
cargo run --locked --release --manifest-path benches/bbob/Cargo.toml -- --smoke
cargo run --locked --release --manifest-path benches/bbob/Cargo.toml > bbob.csv
cargo run --locked --release --manifest-path benches/bbob/Cargo.toml -- --full > bbob-full.csv
cargo run --locked --release --manifest-path benches/bbob/Cargo.toml -- \
    --case 9 10 3 --solver trust-region --budget-per-dimension 200
```

| Run | Functions | Dimensions | Instances per dimension | Problems | Solver runs |
| --- | ---: | --- | ---: | ---: | ---: |
| Smoke | 24 | 2 | 1 | 24 | 120 |
| Default | 24 | 2, 5, 10 | 5 | 360 | 1,800 |
| Full | 24 | 2, 3, 5, 10, 20, 40 | 15 | 2,160 | 10,800 |

The tests evaluate all 2,160 problems at their COCO starting points, run all five ganesh solvers over the smoke matrix, and check that numerical derivative probes consume the budget. The CLI uses COCO's starting point and defaults to RNG seed 7. With `--seeds 7,42,2026`, differential evolution and CMA-ES run once per seed on each selected instance. Deterministic solvers run once per instance and keep the first seed in the CSV. Nelder–Mead, differential evolution, and CMA-ES use point evaluations. L-BFGS-B and trust region use ganesh's numerical derivatives. The default budget is 200 objective evaluations per dimension, including the derivative probes and any finalization calls. An iteration cap also protects runs that make progress without requesting more evaluations. The runner uses ganesh's standard stopping rules and skips optional L-BFGS-B curvature estimation. BBOB is unconstrained, so the suite supplies the starting point and objective over the search domain.

The CSV records the first evaluated point to reach each of four gaps above the reference optimum, from 10 down to `1e-8`. It includes trial points and numerical derivative probes. `best_gap` measures the best evaluation, and `returned_gap` measures the solver's returned fit when it produces one. A returned gap can exceed the best evaluated gap. Empty target fields mean the target was missed. `detail` records the solver's stop message or the nonfinite value and maximum coordinate magnitude from a failing objective call. The documented protocol uses CSV for ganesh regression investigation. COCO observer logs and postprocessing would be a separate step for comparison against the published COCO archive.

## Save a benchmark report

You can build, run, and summarize a suite with [the report script](../../benches/report.py) and Python 3.11 or newer. Arguments after `--` go to the selected runner.

```sh
python3 benches/report.py --output /tmp/ganesh-baseline -- --smoke
python3 benches/report.py --suite bbob --output /tmp/ganesh-bbob -- --smoke --seeds 7,42,2026
```

Use a new output directory for each run. It contains the raw `trials.csv`, a `summary.json` grouped by problem or BBOB function, dimension, solver, budget, and target, and a `metadata.json` with the revision, worktree status, lockfile and binary hashes, toolchain, machine, seeds, and command arguments. Build and runner time are measured separately. Individual trial timings include solver initialization and finalization.

The summary records hit rate, stop counts, total calls, and the distribution of first-hit calls among successes. Expected runtime (ERT) sums first-hit calls for successful trials and all calls spent on misses, then divides by the number of hits. A target with zero hits has a null ERT. A trial can hit a target and later exhaust its budget, so stop counts and hit rates describe different outcomes. Timing and call distributions include the median and the nearest-rank 90th percentile. [COCO performance assessment](https://numbbo.github.io/coco-doc/perf-assessment/)

### NIST least squares and finite-box certification

```sh
python3 benches/report.py --suite nist --output /tmp/ganesh-nist
python3 benches/report.py --suite certified --output /tmp/ganesh-certified
python3 benches/report.py --suite certified --output /tmp/ganesh-certified-short -- --budget 31
```

The NIST runner fits Misra1a and BoxBOD from both published starts with analytic and numerical Jacobians. The first hit is the first residual callback whose RSS satisfies `abs(RSS / reference_RSS - 1) <= target`, including finite-difference probes. The raw rows record the relative RSS error, maximum relative parameter error, Jacobian calls, and Jacobian rank when a fit is available. [Misra1a](https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat) · [BoxBOD](https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/BoxBOD.dat)

The certified runner enables the `certified` feature and uses a boundary quadratic, a double well, and a coupled quadratic. The first hit is the first completed search step whose enclosure of the global minimum is narrow enough. The raw rows include the final enclosure, the best sampled upper bound, separate box and singleton call counts, and peak pending boxes as a measure of frontier size. Both runners target `1e-2`, `1e-4`, and `1e-8`. You can override the defaults of 400 residual calls and 4,096 enclosure calls with `--budget N`. The summaries report ERT in the corresponding units. Objective timing measures time inside the model callbacks, including timer overhead, while solver timing covers the full run.

### First BBOB findings

Ran all 1,800 default solver cases at 200 calls per dimension and all 10,800 full-suite cases at 50 calls per dimension. Checked coverage, budgets, target ordering, and consistency between hits and best gaps.

- **Large trial steps can hit objective overflow.** Eleven default L-BFGS-B runs stopped on nonfinite Bent Cigar evaluations. For `--case 12 5 1 --solver lbfgsb`, COCO returned infinity on evaluation 12 at a maximum coordinate magnitude of about `9.06e6`. A scratch probe with ganesh's existing opt-in trial-recovery hook reached a best gap of about `3.72e-5` on the same case. The runner records the strict nonfinite outcome so these cases remain visible. The full sweep found 73 Bent Cigar overflows and one on f18. [Trial error contract](../../src/traits/numeric_problem.rs)
- **L-BFGS-B reported function convergence after a rejected line search.** For `--case 10 2 1 --solver lbfgsb`, it reported `F_EVAL CONVERGED` after 242 calls with a returned gap of about `1.99` and a best evaluated gap of `0.0891`. The final search rejected its trials and left the accepted iterate unchanged. The function terminator treated that unchanged value as convergence. L-BFGS-B now retries with its curvature history cleared and reports `LINE SEARCH FAILED` if the search with empty history also rejects a nonstationary point. With the fix this case reached a best evaluated gap of `0.00346` at the 400-call budget. [L-BFGS-B step and terminator](../../src/algorithms/gradient/lbfgsb.rs)

After the fix, 32 of the 360 default L-BFGS-B runs changed from convergence to line-search failure, and 53 changed from convergence to budget exhaustion. L-BFGS-B gained 14 target hits across the four thresholds in the default sweep. In the full sweep at 50 calls per dimension, 57 of its 2,160 runs changed from convergence to budget exhaustion. Every previously hit target was still reached in both sweeps. The comparisons used identical cases, seeds, and budgets and excluded elapsed time.
