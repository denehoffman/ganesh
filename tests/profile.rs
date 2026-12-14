use std::cell::Cell;

use ganesh::{
    algorithms::gradient::{
        ConjugateGradient, LBFGSBConfig, LBFGSBErrorMode, LBFGSBInfNormGTerminator, LBFGSB,
    },
    core::{
        profile::{ProfileFit, ProfileLikelihood, ProfileOutcome},
        Callbacks, MaxSteps,
    },
    error::{GaneshError, GaneshResult},
    traits::{Algorithm, StopReason, SupportsParameterNames, ValueGradientObjective},
    NalgebraProvider, SymmetricEigen, Vector,
};

fn fitted<E: std::fmt::Debug>(
    outcome: &ProfileOutcome<f64, ganesh::NalgebraProvider, E>,
) -> &ProfileFit {
    let ProfileOutcome::Fit(fit) = outcome else {
        panic!("expected a profile fit, got {outcome:?}");
    };
    assert!(fit.fit.message.success(), "{}", fit.fit);
    fit
}

#[test]
fn profiles_by_name_and_warm_starts_each_side_across_a_failed_point() {
    let problem = ValueGradientObjective::try_new(|x: &Vector, _: &()| {
        let a = x.get(0);
        if a == -2.0 {
            return Err("outside the likelihood domain");
        }
        let d = x.get(1) - a;
        Ok((a * a + d * d, [2.0 * (a - d), 2.0 * d].into()))
    });
    let mut solver = ConjugateGradient::<f64>::default();
    let mut reference = solver.process_default(&problem, &(), [0.0, 0.0]).unwrap();
    reference.parameter_names = Some(vec!["signal".into(), "nuisance".into()]);
    let targets = [2.0, -3.0, -2.0, 1.0, -1.0];
    let profile = ProfileLikelihood::named_parameter(&reference, "signal")
        .unwrap()
        .scan(&problem, &(), &reference, targets, &mut solver, |_, _| {
            Ok(Default::default())
        })
        .unwrap();
    assert_eq!(profile.reference_cost, 0.0);
    assert_eq!(profile.reference_target, 0.0);
    for (point, target) in profile.points.iter().zip(targets) {
        assert_eq!(point.target, target);
        if target == -2.0 {
            assert!(matches!(
                point.outcome,
                ProfileOutcome::Error(GaneshError::Evaluation("outside the likelihood domain"))
            ));
            continue;
        }
        let fit = fitted(&point.outcome);
        assert_eq!(fit.achieved_target, target);
        assert!((fit.parameters.get(1) - target).abs() < 1e-8);
        assert!((fit.cost_increment - target * target).abs() < 1e-8);
        assert!(fit.fit.evals.f() > 0);
    }
    assert_eq!(fitted(&profile.points[3].outcome).fit.x0, [0.0].into());
    assert_eq!(fitted(&profile.points[4].outcome).fit.x0, [0.0].into());
    assert_eq!(fitted(&profile.points[0].outcome).fit.x0, [1.0].into());
    assert_eq!(fitted(&profile.points[1].outcome).fit.x0, [-1.0].into());
}

#[test]
fn fixed_scan_preserves_box_bounds_and_keeps_infeasible_targets() {
    let problem = ValueGradientObjective::new(|x: &Vector, _: &()| {
        let a = x.get(0);
        let d = x.get(1) - 2.0 * a;
        (a * a + d * d, [2.0 * a - 4.0 * d, 2.0 * d].into())
    });
    let mut solver = LBFGSB::<f64>::default();
    let reference = solver
        .process_with_default_callbacks(
            &problem,
            &(),
            [0.0, 0.0],
            LBFGSBConfig::default()
                .with_parameter_names(["signal", "nuisance"])
                .with_bounds([(-1.0, 1.0), (-0.5, 0.5)])
                .unwrap()
                .with_error_mode(LBFGSBErrorMode::Skip),
        )
        .unwrap();
    let profile = ProfileLikelihood::named_parameter(&reference, "signal")
        .unwrap()
        .scan(
            &problem,
            &(),
            &reference,
            [2.0, 1.0, 0.5],
            &mut solver,
            |target, bounds| {
                assert_eq!(bounds, &[(-0.5, 0.5)]);
                if target == 0.5 {
                    return LBFGSBConfig::default().with_bounds([(-1.0, 1.0); 2]);
                }
                Ok(LBFGSBConfig::default()
                    .with_bounds(bounds.iter().copied())?
                    .with_error_mode(LBFGSBErrorMode::Skip))
            },
        )
        .unwrap();
    assert!(matches!(
        profile.points[0].outcome,
        ProfileOutcome::Infeasible
    ));
    let fit = fitted(&profile.points[1].outcome);
    assert_eq!(fit.parameters, [1.0, 0.5].into());
    assert_eq!(fit.cost_increment, 3.25);
    let ProfileOutcome::InvalidFit(fit) = &profile.points[2].outcome else {
        panic!("expected the solver's invalid initialization summary");
    };
    assert_eq!(
        fit.message.stop_reason(),
        Some(StopReason::InvalidInitialization)
    );
    assert_eq!(fit.evals.f(), 0);

    let coupled = ProfileLikelihood::affine([1.0, 1.0], 0.0).unwrap();
    let error = coupled
        .scan(&problem, &(), &reference, [0.0], &mut solver, |_, _| {
            Ok(Default::default())
        })
        .unwrap_err();
    assert!(matches!(error, GaneshError::ConfigError(_)));
}

#[test]
fn affine_scan_eliminates_an_unbounded_coordinate_and_retains_the_nuisance_box() {
    let problem = ValueGradientObjective::new(|x: &Vector, _: &()| (x.dot(x), x.scale(2.0)));
    let mut solver = LBFGSB::<f64>::default();
    let reference = solver
        .process_with_default_callbacks(
            &problem,
            &(),
            [0.0, 0.0],
            LBFGSBConfig::default()
                .with_bounds([(-1.0, 1.0), (f64::NEG_INFINITY, f64::INFINITY)])
                .unwrap()
                .with_error_mode(LBFGSBErrorMode::Skip),
        )
        .unwrap();
    let profile = ProfileLikelihood::affine([2.0, -1.0], 3.0)
        .unwrap()
        .scan(
            &problem,
            &(),
            &reference,
            [7.0],
            &mut solver,
            |_, bounds| {
                assert_eq!(bounds, &[(-1.0, 1.0)]);
                Ok(LBFGSBConfig::default()
                    .with_bounds(bounds.iter().copied())?
                    .with_error_mode(LBFGSBErrorMode::Skip))
            },
        )
        .unwrap();
    let fit = fitted(&profile.points[0].outcome);
    assert_eq!(profile.reference_target, 3.0);
    assert_eq!(fit.achieved_target, 7.0);
    assert_eq!(fit.parameters, [1.0, -2.0].into());
    assert_eq!(fit.cost_increment, 5.0);
}

#[test]
fn fixing_the_only_parameter_needs_one_evaluation_per_point() -> GaneshResult<()> {
    let calls = Cell::new(0);
    let problem = ValueGradientObjective::new(|x: &Vector, _: &()| {
        calls.set(calls.get() + 1);
        (x.dot(x), x.scale(2.0))
    });
    let mut solver = ConjugateGradient::<f64>::default();
    let reference = solver
        .process(
            &problem,
            &(),
            [1.0],
            Default::default(),
            Callbacks::empty().with_terminator(MaxSteps(0)),
        )
        .unwrap();
    calls.set(0);
    let profile = ProfileLikelihood::parameter(1, 0)?.scan(
        &problem,
        &(),
        &reference,
        [-3.0, 0.0],
        &mut solver,
        |_, _| panic!("no nuisance configuration"),
    )?;
    for point in &profile.points {
        let fit = fitted(&point.outcome);
        assert!(fit.fit.x.is_empty());
        assert_eq!(fit.fit.evals.f(), 1);
        assert_eq!(fit.cost_increment, point.target.powi(2) - 1.0);
    }
    assert_eq!(calls.get(), 2);
    Ok(())
}

fn check_single_precision_affine<B: SymmetricEigen<f32>>() {
    let problem =
        ValueGradientObjective::new(|x: &Vector<f32, B>, _: &()| (x.dot(x), x.scale(2.0)));
    let mut solver = ConjugateGradient::<f32, B>::default();
    let reference = solver.process_default(&problem, &(), [0.0, 0.0]).unwrap();
    let profile = ProfileLikelihood::affine([1.0, 1.0], 0.0)
        .unwrap()
        .scan(&problem, &(), &reference, [1.0], &mut solver, |_, _| {
            Ok(Default::default())
        })
        .unwrap();
    let ProfileOutcome::Fit(fit) = &profile.points[0].outcome else {
        panic!("expected a single-precision fit");
    };
    assert!(fit.fit.message.success());
    assert!((fit.cost_increment - 0.5).abs() < 1e-5);
}

#[test]
fn affine_scan_supports_single_precision_and_multiple_backends() {
    check_single_precision_affine::<NalgebraProvider>();
    #[cfg(feature = "backend-ndarray")]
    check_single_precision_affine::<ganesh::NdArrayProvider>();
}

#[test]
fn fixed_nuisance_bound_survives_a_profile_scan() {
    let problem = ValueGradientObjective::new(|x: &Vector, _: &()| (x.dot(x), x.scale(2.0)));
    let mut solver = LBFGSB::<f64>::default();
    let reference = solver
        .process_with_default_callbacks(
            &problem,
            &(),
            [0.0, 1.0],
            LBFGSBConfig::default()
                .with_bounds([(-2.0, 2.0), (1.0, 1.0)])
                .unwrap()
                .with_error_mode(LBFGSBErrorMode::Skip),
        )
        .unwrap();
    let profile = ProfileLikelihood::parameter(2, 0)
        .unwrap()
        .scan(
            &problem,
            &(),
            &reference,
            [-0.5, 0.5],
            &mut solver,
            |_, bounds| {
                assert_eq!(bounds, &[(1.0, 1.0)]);
                Ok(LBFGSBConfig::default()
                    .with_bounds(bounds.iter().copied())?
                    .with_error_mode(LBFGSBErrorMode::Skip))
            },
        )
        .unwrap();
    for point in profile.points {
        let conditional = fitted(&point.outcome);
        assert_eq!(conditional.parameters.get(1), 1.0);
        assert_eq!(conditional.cost_increment, 0.25);
    }
}

#[test]
fn profile_can_stop_at_a_stationary_warm_start_before_the_line_search() {
    let problem = ValueGradientObjective::new(|x: &Vector, _: &()| {
        let d = x.get(1) - 1.0;
        (x.get(0).powi(2) + d * d, [2.0 * x.get(0), 2.0 * d].into())
    });
    let mut reference = LBFGSB::<f64>::default()
        .process_default(&problem, &(), [0.0, 1.0])
        .unwrap();
    // The nuisance optimum is independent of the coordinate being profiled.
    reference.x.set(1, 1.0 + f64::EPSILON);
    let profile = ProfileLikelihood::parameter(2, 0)
        .unwrap()
        .scan_with(
            &problem,
            &(),
            &reference,
            [1.0, 1.0, 2.0],
            |projected, _, _, initial| {
                LBFGSB::<f64>::default().process(
                    projected,
                    &(),
                    initial.clone(),
                    LBFGSBConfig::default().with_error_mode(LBFGSBErrorMode::Skip),
                    LBFGSB::<f64>::default_callbacks()
                        .with_initial_terminator(LBFGSBInfNormGTerminator::default()),
                )
            },
        )
        .unwrap();
    for point in profile.points {
        let fit = fitted(&point.outcome);
        assert_eq!(fit.fit.evals.g(), 1);
        assert_eq!(fit.fit.message.completed_steps(), Some(0));
        assert_eq!(fit.cost_increment, point.target.powi(2));
    }
}
