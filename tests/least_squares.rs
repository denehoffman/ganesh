use ganesh::{
    algorithms::least_squares::{LeastSquaresLoss, LevenbergMarquardt, LevenbergMarquardtConfig},
    core::EvaluationBudget,
    error::GaneshError,
    traits::{Algorithm, ResidualEvaluation, StopReason},
    Matrix, NalgebraProvider, QrLeastSquares, RealScalar, Vector,
};
use std::{convert::Infallible, sync::Arc};

// Predictor and observed values from NIST StRD Misra1a and BoxBOD, respectively.
// https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat
const MISRA: [(f64, f64); 14] = [
    (77.6, 10.07),
    (114.9, 14.73),
    (141.1, 17.94),
    (190.8, 23.93),
    (239.9, 29.61),
    (289.0, 35.18),
    (332.8, 40.02),
    (378.4, 44.82),
    (434.8, 50.76),
    (477.3, 55.05),
    (536.8, 61.01),
    (593.1, 66.40),
    (689.1, 75.47),
    (760.0, 81.78),
];
// https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/BoxBOD.dat
const BOX_BOD: [(f64, f64); 6] = [
    (1.0, 109.0),
    (2.0, 149.0),
    (3.0, 149.0),
    (5.0, 191.0),
    (7.0, 213.0),
    (10.0, 224.0),
];

fn exponential_model(
    data: &[(f64, f64)],
    start: [f64; 2],
    analytic: bool,
) -> ganesh::algorithms::least_squares::LeastSquaresSummary {
    let problem = |p: &Vector, _: &()| {
        let (a, b) = (p.get(0), p.get(1));
        let mut residuals = Vec::with_capacity(data.len());
        let mut jacobian = analytic.then(|| Matrix::zeros(data.len(), 2));
        for (row, &(t, y)) in data.iter().enumerate() {
            let exponent = -b * t;
            let response = -exponent.exp_m1();
            residuals.push(a.mul_add(response, -y));
            if let Some(jacobian) = &mut jacobian {
                jacobian.set(row, 0, response);
                jacobian.set(row, 1, a * t * exponent.exp());
            }
        }
        Ok::<_, Infallible>(ResidualEvaluation {
            residuals: residuals.into(),
            jacobian,
        })
    };
    LevenbergMarquardt::default()
        .process_default(&problem, &(), start)
        .unwrap()
}

#[test]
fn nist_reference_fits_converge_from_both_certified_starts() {
    for (name, data, starts, expected, rss) in [
        (
            "Misra1a",
            MISRA.as_slice(),
            [[500.0, 0.0001], [250.0, 0.0005]],
            [238.94212918, 0.00055015643181],
            0.12455138894,
        ),
        (
            "BoxBOD",
            BOX_BOD.as_slice(),
            [[1.0, 1.0], [100.0, 0.75]],
            [213.80940889, 0.54723748542],
            1168.0088766,
        ),
    ] {
        for start in starts {
            for analytic in [true, false] {
                let result = exponential_model(data, start, analytic);
                assert!(
                    result.fit.message.success(),
                    "{name}, {start:?}, analytic {analytic}: {}",
                    result.fit
                );
                for (actual, expected) in result.fit.x.to_vec().into_iter().zip(expected) {
                    assert!(
                        (actual / expected - 1.0).abs() < 5e-6,
                        "{name}, {start:?}, analytic {analytic}: {actual} vs {expected}"
                    );
                }
                assert!((2.0 * result.fit.fx / rss - 1.0).abs() < 1e-8);
                assert_eq!(result.jacobian_rank, 2);
            }
        }
    }
}

#[test]
fn reports_the_rank_of_the_undamped_jacobian() {
    let problem = |x: &Vector, _: &()| {
        let residual = x.get(0) + x.get(1) - 1.0;
        Ok::<_, Infallible>(ResidualEvaluation {
            residuals: [residual, 2.0 * residual].into(),
            jacobian: Some(Matrix::from_vec(2, 2, vec![1.0, 1.0, 2.0, 2.0])),
        })
    };
    let result = LevenbergMarquardt::default()
        .process_default(&problem, &(), [0.0, 0.0])
        .unwrap();
    assert!(result.fit.message.success());
    assert!(result.fit.fx < 1e-20);
    assert_eq!(result.jacobian_rank, 1);
}

#[test]
fn can_fit_with_fewer_residuals_than_parameters() {
    let problem = |x: &Vector, _: &()| {
        Ok::<_, Infallible>(ResidualEvaluation {
            residuals: [x.get(0) + x.get(1) - 2.0].into(),
            jacobian: Some(Matrix::from_vec(1, 2, vec![1.0, 1.0])),
        })
    };
    let result = LevenbergMarquardt::default()
        .process_default(&problem, &(), [0.0, 0.0])
        .unwrap();
    assert!(result.fit.message.success());
    assert!(result.fit.fx < 1e-20);
    assert_eq!(result.jacobian_rank, 1);
}

#[test]
fn budget_interrupted_trial_keeps_the_last_complete_fit() {
    let problem = |x: &Vector, _: &()| {
        Ok::<_, Infallible>(ResidualEvaluation {
            residuals: [x.get(0) - 2.0].into(),
            jacobian: None,
        })
    };
    let budget = Arc::new(EvaluationBudget::new(4));
    let config = LevenbergMarquardtConfig::default().with_evaluation_budget(budget.clone());
    let result = LevenbergMarquardt::default()
        .process_with_default_callbacks(&problem, &(), [0.0], config)
        .unwrap();
    assert_eq!(
        result.fit.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    assert_eq!(result.fit.x, [0.0].into());
    assert_eq!(result.residuals, [-2.0].into());
    assert_eq!(result.fit.evals.f(), budget.attempted());
    assert_eq!(budget.attempted(), 4);
    assert_eq!(result.fit.evals.g(), 1);
}

#[test]
fn malformed_jacobian_returns_a_configuration_error() {
    let problem = |_: &Vector, _: &()| {
        Ok::<_, Infallible>(ResidualEvaluation {
            residuals: [1.0, 2.0].into(),
            jacobian: Some(Matrix::zeros(1, 1)),
        })
    };
    let error = LevenbergMarquardt::default()
        .process_default(&problem, &(), [0.0])
        .unwrap_err();
    assert!(matches!(error, GaneshError::ConfigError(_)));
}

#[test]
fn observation_weights_fit_the_weighted_mean() {
    let problem = |x: &Vector, _: &()| {
        Ok::<_, Infallible>(ResidualEvaluation {
            residuals: [x.get(0), x.get(0) - 4.0].into(),
            jacobian: None,
        })
    };
    let config = LevenbergMarquardtConfig::default()
        .with_observation_weights([1.0, 3.0])
        .unwrap();
    let result = LevenbergMarquardt::default()
        .process_with_default_callbacks(&problem, &(), [0.0], config)
        .unwrap();
    assert!(result.fit.message.success(), "{}", result.fit);
    assert!((result.fit.x.get(0) - 3.0).abs() < 1e-6);
    assert!((result.fit.fx - 6.0).abs() < 1e-10);
    assert!((result.residuals.get(1) + 1.0).abs() < 1e-6);
}

#[test]
fn huber_loss_uses_standardized_residuals_and_reports_the_true_cost() {
    for analytic in [true, false] {
        let problem = |x: &Vector, _: &()| {
            Ok::<_, Infallible>(ResidualEvaluation {
                residuals: [x.get(0), x.get(0), x.get(0) - 12.0].into(),
                jacobian: analytic.then(|| Matrix::from_vec(3, 1, vec![1.0; 3])),
            })
        };
        for weights in [None, Some([4.0, 1.0, 4.0])] {
            let mut config = LevenbergMarquardtConfig::default()
                .with_loss(LeastSquaresLoss::Huber { delta: 1.0 })
                .unwrap();
            let (expected_x, expected_cost) = if let Some(weights) = weights {
                config = config.with_observation_weights(weights).unwrap();
                // The inlier score is 5*x and the standardized outlier contributes -2.
                (0.4, 23.1)
            } else {
                (0.5, 11.25)
            };
            let result = LevenbergMarquardt::default()
                .process_with_default_callbacks(&problem, &(), [8.0], config)
                .unwrap();
            assert!(result.fit.message.success(), "{}", result.fit);
            assert!((result.fit.x.get(0) - expected_x).abs() < 1e-6);
            assert!((result.fit.fx - expected_cost).abs() < 1e-10);
            assert_eq!(result.jacobian_rank, 1);
        }
    }
}

#[test]
fn zero_weights_exclude_rows_from_the_fit_and_rank() {
    for analytic in [true, false] {
        let problem = |x: &Vector, _: &()| {
            Ok::<_, Infallible>(ResidualEvaluation {
                residuals: [x.get(0) - 1.0, x.get(1) + 1.0, f64::NAN].into(),
                jacobian: analytic
                    .then(|| Matrix::from_vec(3, 2, vec![1.0, 0.0, 0.0, 1.0, f64::NAN, f64::NAN])),
            })
        };
        let config = LevenbergMarquardtConfig::default()
            .with_observation_weights([1.0, 0.0, 0.0])
            .unwrap();
        let result = LevenbergMarquardt::default()
            .process_with_default_callbacks(&problem, &(), [0.0, 3.0], config)
            .unwrap();
        assert!(result.fit.message.success(), "{}", result.fit);
        assert!(result.fit.fx < 1e-20);
        assert_eq!(result.jacobian_rank, 1);
        assert_eq!(result.residuals.get(1), 4.0);
        assert!(result.residuals.get(2).is_nan());
    }
}

#[test]
fn rejects_invalid_weights_and_huber_cutoffs() {
    for weights in [[1.0, -1.0], [1.0, f64::NAN], [1.0, f64::INFINITY], [0.0; 2]] {
        let error = LevenbergMarquardtConfig::default()
            .with_observation_weights(weights)
            .unwrap_err();
        assert!(matches!(error, GaneshError::ConfigError(_)));
    }
    for delta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let error = LevenbergMarquardtConfig::default()
            .with_loss(LeastSquaresLoss::Huber { delta })
            .unwrap_err();
        assert!(matches!(error, GaneshError::ConfigError(_)));
    }

    let problem = |_: &Vector, _: &()| {
        Ok::<_, Infallible>(ResidualEvaluation {
            residuals: [1.0, 2.0].into(),
            jacobian: None,
        })
    };
    let config = LevenbergMarquardtConfig::default()
        .with_observation_weights([1.0])
        .unwrap();
    let error = LevenbergMarquardt::default()
        .process_with_default_callbacks(&problem, &(), [0.0], config)
        .unwrap_err();
    assert!(matches!(error, GaneshError::ConfigError(_)));
}

fn check_generic_fit<T: RealScalar, B: QrLeastSquares<T>>() {
    for analytic in [true, false] {
        let problem = |x: &Vector<T, B>, _: &()| {
            let (a, b) = (x.get(0), x.get(1));
            let residuals = [
                a + T::literal(2.0) * b - T::literal(5.0),
                T::literal(3.0) * a - b - T::one(),
                a + b - T::literal(3.0),
            ]
            .into();
            let jacobian = analytic.then(|| {
                Matrix::from_vec(3, 2, [1.0, 2.0, 3.0, -1.0, 1.0, 1.0].map(T::literal).into())
            });
            Ok::<_, Infallible>(ResidualEvaluation {
                residuals,
                jacobian,
            })
        };
        let config = LevenbergMarquardtConfig::default();
        let robust = config
            .clone()
            .with_observation_weights([T::literal(2.0), T::one(), T::zero()])
            .unwrap()
            .with_loss(LeastSquaresLoss::Huber { delta: T::one() })
            .unwrap();
        for config in [config, robust] {
            let result = LevenbergMarquardt::<T, B>::default()
                .process_with_default_callbacks(&problem, &(), [T::zero(), T::zero()], config)
                .unwrap();
            assert!(result.fit.message.success(), "{}", result.fit);
            for (actual, expected) in result.fit.x.to_vec().into_iter().zip([1.0, 2.0]) {
                assert!((actual - T::literal(expected)).abs() < T::literal(1e-5));
            }
            assert_eq!(result.jacobian_rank, 2);
            assert!(result.rank_tolerance >= T::epsilon());
        }
    }
}

#[test]
fn fits_in_single_precision_with_analytic_and_numerical_jacobians() {
    check_generic_fit::<f32, NalgebraProvider>();
}

#[cfg(feature = "backend-ndarray")]
#[test]
fn fits_with_ndarray_in_both_precisions() {
    check_generic_fit::<f64, ganesh::NdArrayProvider>();
    check_generic_fit::<f32, ganesh::NdArrayProvider>();
}
