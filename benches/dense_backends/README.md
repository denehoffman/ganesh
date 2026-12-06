# Dense backend experiment

This standalone benchmark compares nalgebra 0.35.0, ndarray 0.17.2 with
ndarray-linalg 0.18.1, and faer 0.24.4. The experiment lives outside the ganesh
crate so it can compare library kernels and a QR-only prototype directly.

The square workloads use partial-pivoted LU, LU plus one right-hand side, and
full symmetric eigendecomposition. The tall workloads use a seeded dense
`2n × n` matrix to compare QR least-squares solves and the diagonal of
column-pivoted QR used for rank estimation. The ndarray provider uses ganesh's
generic Householder QR. The separate `ndarray-lapack` row solves the same
least-squares problem using ndarray-linalg's public QR API, which forms an
explicit Q. [ndarray-linalg QR documentation](https://docs.rs/ndarray-linalg/0.18.1/ndarray_linalg/qr/trait.QR.html)

The whole-fit workload runs ganesh's Levenberg–Marquardt through `Algorithm` at
64 and 256 parameters. Its residuals are $A(w(x)-w(x_*))$, where
$w(x)_i = x_i + 0.1x_i^2$. The faer adapter borrows the existing nalgebra
storage and supplies both QR operations. This isolates the effect of changing
the QR kernels without changing vector arithmetic, matrix layout, or the solver.

The program checks the recovered solutions, eigenpair residuals and
orthogonality, pivoted QR volumes, and fit convergence and rank before
measuring each case. Timings are per operation, with a median and quartiles
from 11 batches. Input data generation and validation run outside the
measurement. Input copies made by the measured call are included.

On Linux with OpenBLAS available to the linker and loader, you can run both
passes from the ganesh checkout. The two thread settings cover OpenBLAS builds
that use pthreads or OpenMP. [OpenBLAS runtime variables](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/)

```sh
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export RUSTFLAGS="-l dylib=openblas"

cargo run --release --locked --target-dir target \
    --manifest-path benches/dense_backends/Cargo.toml > timings.csv
cargo run --release --locked --target-dir target --features allocations \
    --manifest-path benches/dense_backends/Cargo.toml > allocations.csv
```

The allocation pass measures peak live Rust heap bytes, total allocated bytes,
and allocation counts for one warmed call. It uses a separate build so the
allocation counter stays out of the timing pass. OpenBLAS allocations made
through the native allocator are outside this measurement.

## Results

The release build ran on an AMD Ryzen 7 3700X with rustc 1.101.0-nightly and
OpenBLAS 0.3.33. Both faer and OpenBLAS ran single-threaded, pinned to one
logical CPU. The table gives median milliseconds per operation.

| Workload | Columns | nalgebra | ndarray | faer |
| --- | ---: | ---: | ---: | ---: |
| LU factor | 64 | 0.022 | 0.024 | 0.018 |
| LU factor | 256 | 1.30 | 0.455 | 0.800 |
| LU factor | 512 | 11.6 | 2.90 | 4.54 |
| LU factor and solve | 64 | 0.022 | 0.026 | 0.020 |
| LU factor and solve | 256 | 1.29 | 0.473 | 0.816 |
| LU factor and solve | 512 | 11.7 | 3.00 | 4.82 |
| Symmetric eigenpairs | 64 | 0.306 | 0.487 | 0.314 |
| Symmetric eigenpairs | 256 | 14.7 | 18.7 | 6.23 |
| Symmetric eigenpairs | 512 | 112.5 | 145.7 | 32.5 |
| QR least-squares solve | 64 | 0.121 | 1.11 | 0.136 |
| QR least-squares solve | 256 | 6.44 | 69.5 | 2.12 |
| QR least-squares solve | 512 | 48.5 | 889.8 | 12.4 |
| Pivoted QR diagonal | 64 | 0.217 | 4.48 | 0.106 |
| Pivoted QR diagonal | 256 | 12.6 | 283.0 | 3.14 |
| Pivoted QR diagonal | 512 | 97.1 | 2623.2 | 21.6 |
| Whole LM fit | 64 | 5.02 | 35.7 | 5.34 |
| Whole LM fit | 256 | 238.6 | 2427.6 | 133.4 |

The separate ndarray-linalg QR solve took 0.300, 11.3, and 74.4 ms at 64, 256,
and 512 columns. The whole fit used 16 steps and 11 residual evaluations at
64 parameters and 19 steps and 13 residual evaluations at 256 parameters for
all three providers.

### Peak Rust heap use

The table reports additional live allocations in MiB during the measured call.

| Workload | Columns | nalgebra | ndarray | faer |
| --- | ---: | ---: | ---: | ---: |
| LU factor and solve | 512 | 2.01 | 2.01 | 4.02 |
| Symmetric eigenpairs | 512 | 4.01 | 4.14 | 8.19 |
| QR least-squares solve | 512 | 6.02 | 4.01 | 10.21 |
| Pivoted QR diagonal | 512 | 6.01 | 4.00 | 10.20 |
| Whole LM fit | 64 | 0.19 | 0.16 | 0.29 |
| Whole LM fit | 256 | 3.02 | 2.52 | 4.59 |

The explicit-Q ndarray-linalg QR solve used 14.0 MiB at 512 columns.

### What the measurements support

The 256-parameter fit was 1.79× as fast with faer QR as with nalgebra, with
about 52% more peak Rust heap use. At 64 parameters, nalgebra was slightly
faster over the whole fit even though faer computed the pivoted QR diagonal
about twice as fast. At 512 columns faer delivered the fastest symmetric
eigenpairs, while ndarray with OpenBLAS had the fastest LU factor-and-solve.

The whole-fit figures describe the QR-only prototype. The public
`FaerProvider` uses native faer storage for all its operations, so its
end-to-end performance can differ from these measurements.
