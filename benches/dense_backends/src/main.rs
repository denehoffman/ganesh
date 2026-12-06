use faer::{linalg::solvers::Solve as FaerSolve, MatRef, Side};
use ganesh::{
    algorithms::least_squares::LevenbergMarquardt,
    core::{LinearSolve, NdArrayProvider, SymmetricEigen},
    traits::{Algorithm, ResidualEvaluation},
    Matrix, NalgebraProvider, QrLeastSquares, Vector,
};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2};
use ndarray_linalg::{Diag, Factorize, QRInto, Solve as NdarraySolve, SolveTriangularInto, UPLO};
#[cfg(not(feature = "allocations"))]
use std::time::Instant;
use std::{convert::Infallible, hint::black_box};

mod faer_qr;
use faer_qr::{matrix_view, FaerQr};

struct FitWork {
    steps: usize,
    residual_evals: usize,
}

fn benchmark<T>(
    case: &str,
    backend: &str,
    n: usize,
    run: impl Fn() -> T,
    check: impl FnOnce(&T) -> Option<FitWork>,
) {
    let work = check(&run());
    let (steps, residual_evals) = work.map_or_else(
        || (String::new(), String::new()),
        |work| (work.steps.to_string(), work.residual_evals.to_string()),
    );

    #[cfg(not(feature = "allocations"))]
    {
        let start = Instant::now();
        drop(black_box(run()));
        let iterations = (20_000_000 / start.elapsed().as_nanos().max(1)).clamp(1, 1_000);
        let mut samples = [0; 11];
        for sample in &mut samples {
            let start = Instant::now();
            for _ in 0..iterations {
                drop(black_box(run()));
            }
            *sample = start.elapsed().as_nanos() / iterations;
        }
        samples.sort_unstable();
        println!(
            "{case},{backend},{n},{steps},{residual_evals},{},{},{}",
            samples[5], samples[2], samples[8]
        );
    }
    #[cfg(feature = "allocations")]
    {
        let memory = allocation_counter::measure(|| drop(black_box(run())));
        println!(
            "{case},{backend},{n},{steps},{residual_evals},{},{},{}",
            memory.bytes_max, memory.bytes_total, memory.count_total
        );
    }
}

fn ndarray_matrix(matrix: &DMatrix<f64>) -> Array2<f64> {
    Array2::from_shape_fn(matrix.shape(), |(row, col)| matrix[(row, col)])
}

fn check_solution(actual: impl IntoIterator<Item = f64>, expected: &DVector<f64>, tol: f64) {
    let actual = DVector::from_vec(actual.into_iter().collect());
    assert_eq!(actual.len(), expected.len());
    let error = (&actual - expected).norm() / expected.norm();
    assert!(error < tol, "relative solution error {error:e}");
}

fn linear_systems(n: usize, rng: &mut fastrand::Rng, truth: &DVector<f64>) {
    let a = DMatrix::from_fn(n, n, |row, col| {
        if row == col {
            1.5
        } else {
            (rng.f64() - 0.5) / (n as f64).sqrt()
        }
    });
    let b = &a * truth;
    let nd_a = ndarray_matrix(&a);
    let nd_b = Array1::from_vec(b.as_slice().to_vec());
    let faer_a = matrix_view(&a);
    let faer_b = MatRef::from_column_major_slice(b.as_slice(), n, 1);

    benchmark(
        "lu_factor",
        "nalgebra",
        n,
        || a.clone().lu(),
        |factor| {
            check_solution(factor.solve(&b).unwrap().iter().copied(), truth, 1e-12);
            None
        },
    );
    benchmark(
        "lu_factor",
        "ndarray",
        n,
        || nd_a.factorize().unwrap(),
        |factor| {
            check_solution(factor.solve(&nd_b).unwrap(), truth, 1e-12);
            None
        },
    );
    benchmark(
        "lu_factor",
        "faer",
        n,
        || faer_a.partial_piv_lu(),
        |factor| {
            let solved = factor.solve(faer_b);
            check_solution((0..n).map(|i| solved[(i, 0)]), truth, 1e-12);
            None
        },
    );

    benchmark(
        "lu_solve",
        "nalgebra",
        n,
        || NalgebraProvider::lu_solve(&a, &b).unwrap(),
        |x| {
            check_solution(x.iter().copied(), truth, 1e-12);
            None
        },
    );
    benchmark(
        "lu_solve",
        "ndarray",
        n,
        || NdArrayProvider::lu_solve(&nd_a, &nd_b).unwrap(),
        |x| {
            check_solution(x.iter().copied(), truth, 1e-12);
            None
        },
    );
    benchmark(
        "lu_solve",
        "faer",
        n,
        || faer_a.partial_piv_lu().solve(faer_b),
        |x| {
            check_solution((0..n).map(|i| x[(i, 0)]), truth, 1e-12);
            None
        },
    );
}

fn check_eigen(a: &DMatrix<f64>, values: DVector<f64>, vectors: DMatrix<f64>) {
    let scaled = &vectors * DMatrix::from_diagonal(&values);
    let residual = (a * &vectors - scaled).norm() / a.norm();
    let orthogonality = (vectors.tr_mul(&vectors) - DMatrix::identity(a.nrows(), a.ncols())).norm();
    assert!(
        residual < 1e-10 && orthogonality < 1e-9,
        "{residual:e}, {orthogonality:e}"
    );
}

fn symmetric_eigen(n: usize, rng: &mut fastrand::Rng) {
    let mut a = DMatrix::zeros(n, n);
    for col in 0..n {
        a[(col, col)] = 1.0 + col as f64 / n as f64;
        for row in col + 1..n {
            let off_diagonal = (rng.f64() - 0.5) / (n as f64).sqrt();
            a[(row, col)] = off_diagonal;
            a[(col, row)] = off_diagonal;
        }
    }
    let nd_a = ndarray_matrix(&a);
    let faer_a = matrix_view(&a);
    benchmark(
        "symmetric_eigen",
        "nalgebra",
        n,
        || NalgebraProvider::symmetric_eigen(&a).unwrap(),
        |(values, vectors)| {
            check_eigen(&a, values.clone(), vectors.clone());
            None
        },
    );
    benchmark(
        "symmetric_eigen",
        "ndarray",
        n,
        || NdArrayProvider::symmetric_eigen(&nd_a).unwrap(),
        |(values, vectors)| {
            check_eigen(
                &a,
                DVector::from_iterator(n, values.iter().copied()),
                DMatrix::from_fn(n, n, |i, j| vectors[(i, j)]),
            );
            None
        },
    );
    benchmark(
        "symmetric_eigen",
        "faer",
        n,
        || faer_a.self_adjoint_eigen(Side::Lower).unwrap(),
        |eigen| {
            let values = eigen.S().column_vector();
            let vectors = eigen.U();
            check_eigen(
                &a,
                DVector::from_iterator(n, (0..n).map(|i| values[i])),
                DMatrix::from_fn(n, n, |i, j| vectors[(i, j)]),
            );
            None
        },
    );
}

fn to_provider<B: QrLeastSquares<f64>>(matrix: &DMatrix<f64>) -> Matrix<f64, B> {
    let (rows, cols) = matrix.shape();
    Matrix::from_vec(
        rows,
        cols,
        (0..rows)
            .flat_map(|row| (0..cols).map(move |col| matrix[(row, col)]))
            .collect(),
    )
}

fn least_squares<B: QrLeastSquares<f64>>(
    backend: &str,
    design: &DMatrix<f64>,
    truth: &DVector<f64>,
    log_volume: f64,
) {
    let design = to_provider::<B>(design);
    let n = design.cols();
    let x = Vector::<f64, B>::from_vec(truth.as_slice().to_vec());
    let b = &design * &x;
    let design_storage = design.clone().into_storage();
    let rhs_storage = b.into_storage();

    benchmark(
        "qr_solve",
        backend,
        n,
        || B::qr_least_squares(design_storage.clone(), rhs_storage.clone()).unwrap(),
        |x| {
            check_solution(B::vector_to_vec(x), truth, 1e-12);
            None
        },
    );
    benchmark(
        "pivoted_qr_diagonal",
        backend,
        n,
        || B::pivoted_qr_diagonal(design_storage.clone()),
        |diag| {
            let diag = B::vector_to_vec(diag);
            assert_eq!(diag.len(), n);
            let observed = diag.into_iter().map(|d| d.abs().ln()).sum::<f64>();
            assert!((observed - log_volume).abs() < 1e-9 * n as f64);
            None
        },
    );

    // The generic ndarray rank-revealing QR is already slow at 256 columns.
    if n <= 256 {
        fit(backend, &design, truth);
    }
}

fn lapack_qr(design: &DMatrix<f64>, truth: &DVector<f64>) {
    let a = ndarray_matrix(design);
    let b = Array1::from_vec((design * truth).as_slice().to_vec());
    benchmark(
        "qr_solve",
        "ndarray-lapack",
        design.ncols(),
        || {
            let (q, r) = a.clone().qr_into().unwrap();
            r.solve_triangular_into(UPLO::Upper, Diag::NonUnit, q.t().dot(&b))
                .unwrap()
        },
        |x| {
            check_solution(x.iter().copied(), truth, 1e-12);
            None
        },
    );
}

fn warp(x: f64) -> f64 {
    x + 0.1 * x * x
}

fn fit<B: QrLeastSquares<f64>>(backend: &str, design: &Matrix<f64, B>, truth: &DVector<f64>) {
    let (rows, cols) = (design.rows(), design.cols());
    let target = design * &Vector::from_vec(truth.iter().copied().map(warp).collect());
    let problem = |x: &Vector<f64, B>, _: &()| {
        let warped = Vector::from_vec((0..cols).map(|col| warp(x.get(col))).collect());
        let scales: Vec<_> = (0..cols).map(|col| 1.0 + 0.2 * x.get(col)).collect();
        let mut jacobian = design.clone();
        for (col, &scale) in scales.iter().enumerate() {
            for row in 0..rows {
                jacobian.set(row, col, design.get(row, col) * scale);
            }
        }
        Ok::<_, Infallible>(ResidualEvaluation {
            residuals: design * &warped - &target,
            jacobian: Some(jacobian),
        })
    };
    benchmark(
        "lm_fit",
        backend,
        cols,
        || {
            LevenbergMarquardt::<f64, B>::default()
                .process_default(&problem, &(), Vector::zeros(cols))
                .unwrap()
        },
        |fit| {
            assert!(fit.fit.message.success(), "{}", fit.fit.message);
            assert_eq!(fit.jacobian_rank, cols);
            check_solution(fit.fit.x.to_vec(), truth, 1e-7);
            Some(FitWork {
                steps: fit.fit.message.completed_steps().unwrap(),
                residual_evals: fit.fit.evals.f(),
            })
        },
    );
}

fn main() {
    faer::set_global_parallelism(faer::Par::Seq);

    #[cfg(not(feature = "allocations"))]
    println!("workload,backend,n,steps,residual_evals,median_ns,p25_ns,p75_ns");
    #[cfg(feature = "allocations")]
    println!(
        "workload,backend,n,steps,residual_evals,peak_rust_bytes,total_rust_bytes,allocations"
    );

    for n in [64, 256, 512] {
        let mut rng = fastrand::Rng::with_seed(7);
        let truth = DVector::from_fn(n, |_, _| rng.f64() - 0.5);
        linear_systems(n, &mut rng, &truth);
        symmetric_eigen(n, &mut rng);

        let design = DMatrix::from_fn(2 * n, n, |i, j| {
            (rng.f64() - 0.5) / (n as f64).sqrt() + if i == j { 1.0 } else { 0.0 }
        });
        let r = design.clone().qr().r();
        let log_volume = (0..n).map(|i| r[(i, i)].abs().ln()).sum();
        lapack_qr(&design, &truth);
        least_squares::<NalgebraProvider>("nalgebra", &design, &truth, log_volume);
        least_squares::<NdArrayProvider>("ndarray", &design, &truth, log_volume);
        least_squares::<FaerQr>("faer-qr", &design, &truth, log_volume);
    }
}
