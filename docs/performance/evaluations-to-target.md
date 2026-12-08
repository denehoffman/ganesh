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
cargo run --locked --release --manifest-path benches/bbob/Cargo.toml -- \
    --case 12 5 1 --solver lbfgsb --recover-nonfinite-trials
```

| Run | Functions | Dimensions | Instances per dimension | Problems | Solver runs |
| --- | ---: | --- | ---: | ---: | ---: |
| Smoke | 24 | 2 | 1 | 24 | 120 |
| Default | 24 | 2, 5, 10 | 5 | 360 | 1,800 |
| Full | 24 | 2, 3, 5, 10, 20, 40 | 15 | 2,160 | 10,800 |

The tests evaluate all 2,160 problems at their COCO starting points, run all five ganesh solvers over the smoke matrix, and check that numerical derivative probes consume the budget. The CLI uses COCO's starting point and defaults to RNG seed 7. With `--seeds 7,42,2026`, differential evolution and CMA-ES run once per seed on each selected instance. Deterministic solvers run once per instance and keep the first seed in the CSV. Nelder–Mead, differential evolution, and CMA-ES use point evaluations. L-BFGS-B and trust region use ganesh's numerical derivatives. The default budget is 200 objective evaluations per dimension, including the derivative probes and any finalization calls. An iteration cap also protects runs that make progress without requesting more evaluations. The runner uses ganesh's standard stopping rules and skips optional L-BFGS-B curvature estimation. BBOB is unconstrained, so the suite supplies the starting point and objective over the search domain.

The CSV records the first evaluated point to reach each of four gaps above the reference optimum, from 10 down to `1e-8`. It includes trial points and numerical derivative probes. `best_gap` measures the best evaluation, and `returned_gap` measures the solver's returned fit when it produces one. A returned gap can exceed the best evaluated gap. Empty target fields mean the target was missed. `detail` records the solver's stop message or the nonfinite value and maximum coordinate magnitude from a failing objective call. The documented protocol uses CSV for ganesh regression investigation. COCO observer logs and postprocessing would be a separate step for comparison against the published COCO archive.

By default, a nonfinite objective value stops the run. With `--recover-nonfinite-trials`, a solver with a trial recovery hook can reject that line-search trial and try a smaller step. Each call to COCO, including one that returns a nonfinite value, still counts toward the budget. Budget errors and nonfinite input coordinates still propagate.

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

### Release regression pass

On December 8, 2026, `727c3bf` reproduced every non-timing field in the recorded 3,240-trial BBOB run with seeds `7,42,2026` and 200 evaluations per dimension. In the original single-seed default and full reports, every previous target was still reached. In the full run at 50 calls per dimension, target counts at all four thresholds matched the recorded report.

For the timing comparison, `29fc326` and `727c3bf` were both rebuilt in release mode using their locked dependencies and the same Rust toolchain. Four default runs per revision used seed 7, 200 calls per dimension, and one pinned logical CPU on an AMD Ryzen 7 3700X. The table uses the median across runs of each solver's summed trial times, including initialization and finalization. Median elapsed time for the entire runner was 2.373 s at `29fc326` and 2.375 s at `727c3bf`.

| Solver | `29fc326` | `727c3bf` | Change | Numerical result |
| --- | ---: | ---: | ---: | --- |
| Differential evolution | 422.27 ms | 399.68 ms | −5.4% | Same target hits, first-hit calls, total calls, and returned outcomes. |
| CMA-ES | 1,281.29 ms | 1,241.42 ms | −3.1% | Same numerical results. |
| Nelder–Mead | 170.28 ms | 167.07 ms | −1.9% | Same numerical results. |
| Trust region | 318.50 ms | 321.44 ms | +0.9% | The median matched case took 15.7% fewer calls to reach `1e-8`. The full sweep gained 14 hits at gap 10 and two at `1e-8`. |
| L-BFGS-B | 143.17 ms | 210.70 ms | +47.2% | The line-search correction added 24.5% more calls and gained 14 hits across thresholds. The 258 cases with matching work and results took 82.10 ms before and 81.75 ms after, summing per-case median times. |

L-BFGS-B's additional work raises expected evaluations to target in the default matrix. At `1e-3`, the aggregate value rises from 1,514 to 1,819 calls, including work spent on misses, even as hits rise from 99 to 102. In the full matrix at the smaller budget, total L-BFGS-B calls increase 1.1% and target counts match. The strict runner still records 11 Bent Cigar overflows in the default sweep and 74 overflows in the full sweep, of which 73 are Bent Cigar. The representative `f12`, dimension 5, instance 1 failure still occurs on evaluation 12 at a maximum coordinate magnitude of about `9.06e6`.

The NIST and certified fixtures match `8fb8ba8` on every non-timing field. All eight NIST fits converged at full Jacobian rank and met `1e-8` relative RSS error. The boundary quadratic, double well, and coupled quadratic certified the known minimum to `1e-8` in 440, 802, and 1,138 enclosure calls respectively. With a 31-call budget, all three reported the evaluation limit and retained enclosures containing the known minima. In 32 short, interleaved runs per revision, median summed NIST time was 230 µs before and 228 µs after, and median summed certified time was 850 µs before and 880 µs after. These timings apply to the small reference fixtures.

### Bent Cigar overflow investigation

The strict reproduction is `--case 12 3 1 --solver lbfgsb`. The start and six finite-difference probes are finite. The initial L-BFGS-B direction is the negative gradient, with norm `5.29e6`. The default line search tries that full displacement on call 8. After COCO rotates the point, its asymmetric transform raises a coordinate of `5.12e6` to a power of about `1132`. The logarithm of that result is about `17,493`, above the binary64 limit of `710`, before COCO reaches the weighted sum of squares. [COCO Bent Cigar definition](https://numbbo.github.io/temp-doc-bbob/bbob/def.html#f_12-bent-cigar-function) · [Default line search](../../src/algorithms/line_search/more_thuente.rs)

The runner's `--recover-nonfinite-trials` flag uses `CostFunction::is_recoverable_trial_error`. Both policies ran all five solvers with seed 7. The default matrix used 200 calls per dimension, and the full matrix used 50. Strict mode matched the release regression CSVs on every non-timing field. Recovery preserved every previous target hit and matched every non-timing field on trials that had already stopped for another reason. [Trial-recovery contract](../../src/traits/numeric_problem.rs)

| Matrix | Trials per policy | Nonfinite stops | Bent Cigar hits at `1e-3` | Total L-BFGS-B calls |
| --- | ---: | ---: | ---: | ---: |
| Default | 1,800 | 11 → 0 | 4 → 12 of 15 | 199,688 → 212,264 |
| Full | 10,800 | 74 → 0 | 7 → 11 of 90 | 1,174,783 → 1,230,351 |

All changed outcomes came from L-BFGS-B. Of the 11 previously aborted default fits, five converged, five reached the budget, and one ended with a line-search failure. Of the 74 previously aborted full fits, which included 73 Bent Cigar cases and one f18 case, two converged and 72 reached the budget.

A separate scratch run limited the first trial's displacement to one unit while allowing the search to expand. This is similar to the initial step in the reference Fortran L-BFGS-B for problems without two-sided bounds on every coordinate. It also removed all overflow stops, but the full matrix lost 30 previous hits and gained 20 at `1e-3`. The results favor opt-in trial recovery for this workload. [Reference L-BFGS-B line search](https://jonathanschilling.github.io/L-BFGS-B/lnsrlb_8f_source.html)
