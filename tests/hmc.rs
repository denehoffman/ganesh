use std::{cell::Cell, convert::Infallible};

use ganesh::{
    algorithms::mcmc::{HMCConfig, SamplingPlan, HMC},
    core::{utils::sample_standard_normal, EvalCounts, EvaluationBudget, MCMCSummary},
    traits::{Algorithm, StopReason},
    LinearAlgebra, NalgebraProvider, Vector,
};

fn standard_normal(point: &Vector, _: &()) -> Result<(f64, Vector), Infallible> {
    Ok((-0.5 * point.dot(point), point.neg()))
}

#[test]
fn one_leapfrog_step_matches_the_hamiltonian_update() {
    let seed = 42;
    let initial = 1.2_f64;
    for (epsilon, expected_acceptance) in [(0.2_f64, true), (4.0, false)] {
        let mut rng = fastrand::Rng::with_seed(seed);
        let momentum: f64 = sample_standard_normal(&mut rng);
        let half_step = -0.5 * epsilon;
        let midpoint_momentum = half_step.mul_add(initial, momentum);
        let position = epsilon.mul_add(midpoint_momentum, initial);
        let end_momentum = half_step.mul_add(position, midpoint_momentum);
        let initial_energy = 0.5 * initial.mul_add(initial, momentum * momentum);
        let end_energy = 0.5 * position.mul_add(position, end_momentum * end_momentum);
        let accepted = rng.f64().ln() < initial_energy - end_energy;
        assert_eq!(accepted, expected_acceptance);

        let result = HMC::new(Some(seed))
            .process_with_default_callbacks(
                &standard_normal,
                &(),
                [initial],
                HMCConfig::new(epsilon, 1)
                    .unwrap()
                    .with_sampling_plan(SamplingPlan::new(0, 1).unwrap()),
            )
            .unwrap();
        let expected = if accepted { position } else { initial };
        assert!((result.chain[0][0].get(0) - expected).abs() < 1e-14);
        assert_eq!(result.evals, EvalCounts::new(2, 2, 0));
        assert_eq!(result.sampling.proposals[0].accepted, usize::from(accepted));
    }
}

fn check_pair(result: &MCMCSummary, readout: impl Fn(&Vector) -> (f64, f64), covariance: f64) {
    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::SamplingComplete)
    );
    let draws = &result.chain[0];
    let mut sums = [0.0; 5];
    for point in draws {
        let (x, y) = readout(point);
        for (sum, value) in sums.iter_mut().zip([x, y, x * x, y * y, x * y]) {
            *sum += value;
        }
    }
    for (observed, expected) in sums.into_iter().zip([0.0, 0.0, 1.0, 1.0, covariance]) {
        let observed = observed / draws.len() as f64;
        assert!(
            (observed - expected).abs() < 0.08,
            "{observed} vs {expected}"
        );
    }
}

#[test]
fn fixed_time_hmc_recovers_a_correlated_gaussian() {
    let rho = 0.65_f64;
    let sigma = (-rho).mul_add(rho, 1.0).sqrt();
    let target = |p: &Vector, _: &()| {
        let x = p.get(0);
        let y = p.get(1);
        let residual = (-rho).mul_add(x, y) / sigma;
        let log_density = -0.5 * x.mul_add(x, residual * residual);
        let gradient = [rho.mul_add(residual / sigma, -x), -residual / sigma].into();
        Ok::<_, Infallible>((log_density, gradient))
    };
    let result = HMC::new(Some(41))
        .process_with_default_callbacks(
            &target,
            &(),
            [2.0, -1.0],
            HMCConfig::new(0.16, 8)
                .unwrap()
                .with_sampling_plan(SamplingPlan::new(300, 6_000).unwrap()),
        )
        .unwrap();
    check_pair(&result, |p| (p.get(0), p.get(1)), rho);
    assert_eq!(result.sampling.retained_steps[0], 301);
    assert_eq!(result.evals, EvalCounts::new(50_401, 50_401, 0));
    assert!(result.sampling.proposals[0].acceptance_rate().unwrap() > 0.9);
}

#[test]
fn fixed_time_hmc_recovers_funnel_marginal_and_conditional_moments() {
    // y ~ N(0, 1.5^2) and x | y ~ N(0, exp(y)).
    let target = |p: &Vector, _: &()| {
        let y = p.get(0);
        let x = p.get(1);
        let inverse_scale = (-0.5 * y).exp();
        let residual = x * inverse_scale;
        let log_density = -0.5 * y.mul_add(y / 2.25, residual.mul_add(residual, y));
        let gradient = [
            0.5_f64.mul_add(residual.mul_add(residual, -1.0), -y / 2.25),
            -residual * inverse_scale,
        ];
        Ok::<_, Infallible>((log_density, gradient.into()))
    };
    let result = HMC::new(Some(12))
        .process_with_default_callbacks(
            &target,
            &(),
            [1.0, -1.0],
            HMCConfig::new(0.05, 26)
                .unwrap()
                .with_sampling_plan(SamplingPlan::new(500, 10_000).unwrap()),
        )
        .unwrap();
    check_pair(
        &result,
        |p| {
            let y = p.get(0);
            let conditional_scale = (0.5 * y).exp();
            (y / 1.5, p.get(1) / conditional_scale)
        },
        0.0,
    );
}

#[test]
fn budget_interruption_keeps_the_last_completed_draw() {
    let config = || {
        HMCConfig::new(0.2, 3)
            .unwrap()
            .with_sampling_plan(SamplingPlan::new(0, 3).unwrap())
    };
    let full = HMC::new(Some(12))
        .process_with_default_callbacks(&standard_normal, &(), [1.0], config())
        .unwrap();
    let budget = EvaluationBudget::new(6);
    let partial = HMC::new(Some(12))
        .process_with_default_callbacks(
            &budget.with_derivatives(&standard_normal),
            &(),
            [1.0],
            config(),
        )
        .unwrap();
    assert_eq!(
        partial.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    assert_eq!(partial.message.completed_steps(), Some(1));
    assert_eq!(budget.attempted(), 6);
    assert_eq!(partial.evals, EvalCounts::new(6, 6, 0));
    assert_eq!(partial.chain[0], full.chain[0][..1]);
    assert_eq!(partial.sampling.retained_steps, [1]);
    assert_eq!(partial.sampling.proposals[0].proposed, 1);
}

#[test]
fn unsupported_trajectories_reject_and_record_a_repeat_draw() {
    let target = |point: &Vector, _: &()| {
        Ok::<_, Infallible>(if point.get(0).abs() < 1e-15 {
            (0.0, Vector::zeros(1))
        } else {
            (f64::NEG_INFINITY, Vector::zeros(0))
        })
    };
    let result = HMC::new(Some(12))
        .process_with_default_callbacks(
            &target,
            &(),
            [0.0],
            HMCConfig::new(0.2, 3)
                .unwrap()
                .with_sampling_plan(SamplingPlan::new(0, 4).unwrap()),
        )
        .unwrap();
    assert_eq!(
        result.message.stop_reason(),
        Some(StopReason::SamplingComplete)
    );
    assert_eq!(result.chain[0], vec![Vector::zeros(1); 4]);
    assert_eq!(result.sampling.proposals[0].proposed, 4);
    assert_eq!(result.sampling.proposals[0].accepted, 0);
    assert_eq!(result.evals, EvalCounts::new(5, 5, 0));
}

#[test]
fn malformed_gradients_stop_initialization_or_the_interrupted_trajectory() {
    assert!(HMCConfig::<f64>::new(f64::NAN, 5).is_err());
    assert!(HMCConfig::<f64>::new(0.1, 0).is_err());
    let plan = SamplingPlan::new(0, 4).unwrap();
    for valid_calls in [0, 2] {
        let calls = Cell::new(0);
        let target = |point: &Vector, args: &()| {
            let previous = calls.replace(calls.get() + 1);
            if previous < valid_calls {
                standard_normal(point, args)
            } else {
                Ok((0.0, Vector::zeros(0)))
            }
        };
        let result = HMC::new(Some(12))
            .process_with_default_callbacks(
                &target,
                &(),
                [0.0],
                HMCConfig::new(0.2, 3).unwrap().with_sampling_plan(plan),
            )
            .unwrap();
        let expected = if valid_calls == 0 {
            StopReason::InvalidInitialization
        } else {
            StopReason::NumericalFailure
        };
        assert_eq!(result.message.stop_reason(), Some(expected));
        assert_eq!(result.message.completed_steps(), Some(0));
        assert!(result.sampling.retained_steps.is_empty());
        assert_eq!(
            result.evals,
            EvalCounts::new(valid_calls + 1, valid_calls + 1, 0)
        );
    }
}

fn check_f32<B: LinearAlgebra<f32>>() {
    let normal = |point: &Vector<f32, B>, _: &()| {
        Ok::<_, Infallible>((-0.5 * point.dot(point), point.neg()))
    };
    let result = HMC::<f32, B>::new(Some(12))
        .process_with_default_callbacks(
            &normal,
            &(),
            Vector::from_vec(vec![1.0, 0.0]),
            HMCConfig::new(0.2, 7)
                .unwrap()
                .with_sampling_plan(SamplingPlan::new(10, 30).unwrap()),
        )
        .unwrap();
    assert_eq!(result.dimension, (1, 30, 2));
    assert_eq!(result.evals, EvalCounts::new(281, 281, 0));
    assert!(result.sampling.proposals[0].accepted > 35);
}

#[test]
fn hmc_uses_each_provider_with_f32() {
    check_f32::<NalgebraProvider>();
    #[cfg(feature = "backend-faer")]
    check_f32::<ganesh::FaerProvider>();
    #[cfg(feature = "backend-ndarray")]
    check_f32::<ganesh::NdArrayProvider>();
}
