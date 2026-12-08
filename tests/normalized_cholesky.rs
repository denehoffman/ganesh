use ganesh::{
    algorithms::gradient::lbfgsb::{LBFGSBConfig, LBFGSBErrorMode, LBFGSB},
    error::GaneshError,
    traits::{
        AffineMap, Algorithm, IndexedTransform, NormalizedCholesky, Transform,
        ValueGradientObjective,
    },
    ComplexMatrix, Matrix, NalgebraProvider, RealScalar, SymmetricEigen, Vector,
};

fn check_block_roundtrip<T: RealScalar, B: SymmetricEigen<T>>() {
    let chart = NormalizedCholesky::hermitian_with_trace(&[2, 1], T::one()).unwrap();
    let coordinates: Vector<T, B> =
        Vector::from_vec([0.0, -0.3, 0.4, 0.0].into_iter().map(T::literal).collect());
    let matrix = chart.try_to_external(&coordinates).unwrap();
    let tolerance = T::literal(16.0) * T::epsilon();
    // The factor has unit diagonal and conjugate off-diagonal entries in its Gram matrix.
    for (actual, expected) in matrix.to_vec().into_iter().zip([1.0, -0.3, 0.4, 1.25, 1.0]) {
        assert!((actual - T::literal(expected / 3.25)).abs() <= tolerance);
    }
    let roundtrip = chart.to_internal(&matrix).unwrap();
    assert!(roundtrip.sub(&coordinates).norm() <= tolerance);
    let expected_eigenvalue = (2.25 - 1.0625_f64.sqrt()) / 6.5;
    assert!(
        (chart.minimum_eigenvalue(&matrix).unwrap() - T::literal(expected_eigenvalue)).abs()
            <= tolerance
    );

    let cone = NormalizedCholesky::hermitian_semidefinite_with_trace(&[2, 1], T::one()).unwrap();
    let boundary = Vector::<T, B>::from_vec(
        [0.5, 0.0, 0.5, 0.5, 0.0]
            .into_iter()
            .map(T::literal)
            .collect(),
    );
    let coordinates = cone.to_internal(&boundary).unwrap();
    assert_eq!(coordinates.len(), chart.internal_dimension());
    assert!(cone.to_external(&coordinates).sub(&boundary).norm() <= tolerance);
    assert!(cone.minimum_eigenvalue(&boundary).unwrap().abs() <= tolerance);

    let free = NormalizedCholesky::hermitian(&[2, 1]).unwrap();
    let matrix = Vector::<T, B>::from_vec(
        [2.5, -0.4, 0.8, 1.7, 2.2]
            .into_iter()
            .map(T::literal)
            .collect(),
    );
    let coordinates = free.to_internal(&matrix).unwrap();
    assert_eq!(coordinates.len(), matrix.len());
    assert!(free.to_external(&coordinates).sub(&matrix).norm() <= T::literal(4.0) * tolerance);
    assert!(free.log_abs_det_jacobian(&coordinates).unwrap().is_finite());
}

#[test]
fn packed_hermitian_blocks_round_trip_on_native_backends() {
    check_block_roundtrip::<f64, NalgebraProvider>();
    check_block_roundtrip::<f32, NalgebraProvider>();
    #[cfg(feature = "backend-faer")]
    {
        check_block_roundtrip::<f64, ganesh::FaerProvider>();
        check_block_roundtrip::<f32, ganesh::FaerProvider>();
    }
    #[cfg(feature = "backend-ndarray")]
    {
        check_block_roundtrip::<f64, ganesh::NdArrayProvider>();
        check_block_roundtrip::<f32, ganesh::NdArrayProvider>();
    }
}

#[test]
fn analytic_pullbacks_agree_with_differences_of_a_hermitian_readout() {
    check_pullbacks(
        &NormalizedCholesky::hermitian_with_trace(&[1, 3], 1.7).unwrap(),
        &[-0.2, 0.35, -0.3, 0.4, 0.2, 0.23, -0.17, 0.54, 0.33].into(),
    );
    check_pullbacks(
        &NormalizedCholesky::hermitian_semidefinite_with_trace(&[1, 3], 1.7).unwrap(),
        &[-1.2, 0.35, -0.3, 0.4, 0.2, 0.23, -0.17, 0.54, 0.33].into(),
    );
    check_pullbacks(
        &NormalizedCholesky::hermitian_semidefinite_with_trace(&[1, 3], 1.7).unwrap(),
        &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].into(),
    );
    for free in [
        NormalizedCholesky::hermitian(&[1, 3]).unwrap(),
        NormalizedCholesky::hermitian_semidefinite(&[1, 3]).unwrap(),
    ] {
        check_pullbacks(
            &free,
            &[-0.2, 0.35, -0.3, 0.4, 0.2, 0.23, -0.17, 0.54, 0.33, -0.35].into(),
        );
    }

    let chart = NormalizedCholesky::symmetric_with_trace(&[2], 1.0).unwrap();
    let readout = AffineMap::new(
        Matrix::from_vec(2, 3, vec![0.0, 1.0, 0.0, 1.0, 0.0, -1.0]),
        [0.1, 0.0],
    )
    .unwrap();
    check_pullbacks(&chart.then(readout), &[0.25, -0.4].into());
}

#[test]
fn free_trace_log_jacobian_matches_the_real_and_hermitian_determinants() {
    for (chart, coordinates) in [
        (
            NormalizedCholesky::symmetric(&[2, 1]).unwrap(),
            Vector::<f64>::from([0.3, 0.4, -0.1, 0.8]),
        ),
        (
            NormalizedCholesky::hermitian(&[2, 1]).unwrap(),
            [0.3, 0.4, -0.2, -0.1, 0.8].into(),
        ),
    ] {
        let log_jacobian = chart.log_abs_det_jacobian(&coordinates).unwrap();
        let jacobian = chart.to_external_jacobian(&coordinates);
        assert!((log_jacobian - jacobian.determinant().unwrap().abs().ln()).abs() < 1e-14);
    }
    let fixed = NormalizedCholesky::symmetric_with_trace(&[2], 1.7).unwrap();
    assert_eq!(
        fixed.log_abs_det_jacobian(&Vector::<f64>::from([0.1, 0.3])),
        None
    );
}

#[test]
fn free_trace_cone_can_recover_a_singular_covariance_of_arbitrary_scale() {
    let cone = NormalizedCholesky::symmetric_semidefinite(&[2]).unwrap();
    let matrix: Vector = [4.0, 6.0, 9.0].into();
    let coordinates = cone.to_internal(&matrix).unwrap();
    assert_eq!(cone.to_external(&coordinates), matrix);
    assert_eq!(cone.log_abs_det_jacobian(&coordinates), None);
}

#[test]
fn covariance_transform_gathers_noncontiguous_indices_in_order() {
    let covariance = NormalizedCholesky::symmetric(&[2]).unwrap();
    let chart = IndexedTransform::new([3, 1, 4], covariance.clone()).unwrap();
    let point: Vector = [1.2, 0.2, 2.3, 0.5, -0.1].into();
    let packed: Vector = covariance.to_external(&[0.5, 0.2, -0.1].into());
    let physical = chart.to_external(&point);
    assert_eq!(
        physical.to_vec(),
        vec![1.2, packed.get(1), 2.3, packed.get(0), packed.get(2)]
    );
    assert!(chart.to_internal(&physical).unwrap().sub(&point).norm() < 1e-14);
    let expected = (4.0_f64).ln() + 3.0 * 0.5 - 2.0 * 0.1;
    assert!((chart.log_abs_det_jacobian(&point).unwrap() - expected).abs() < 1e-14);
    let weights: Vector = [-1.0, 0.5, 0.4, -0.2, 0.8].into();
    let jacobian = chart.to_external_jacobian(&point);
    assert!(
        chart
            .pullback_gradient(&point, &weights)
            .sub(&jacobian.transpose_mul_vec(&weights))
            .norm()
            < 1e-14
    );
    assert!(chart.to_internal(&Vector::<f64>::from([0.0])).is_err());
    assert!(IndexedTransform::new([1, 1], covariance).is_err());
}

#[test]
fn indexed_transform_supports_a_rectangular_covariance_block() {
    let covariance = NormalizedCholesky::symmetric_with_trace(&[2], 1.7).unwrap();
    let chart = IndexedTransform::with_layout([2, 0], [1, 3, 0], covariance.clone()).unwrap();
    let point: Vector = [0.4, 5.0, -0.2].into();
    let packed: Vector = covariance.to_external(&[-0.2, 0.4].into());
    let physical = chart.try_to_external(&point).unwrap();
    assert_eq!(
        physical.to_vec(),
        vec![packed.get(2), packed.get(0), 5.0, packed.get(1)]
    );
    assert!(chart.to_internal(&physical).unwrap().sub(&point).norm() < 1e-14);
    assert!(chart.log_abs_det_jacobian(&point).is_none());

    let weights: Vector = [0.4, -0.7, 0.5, -0.2].into();
    let jacobian = chart.to_external_jacobian(&point);
    let gradient = chart.pullback_gradient(&point, &weights);
    assert!(gradient.sub(&jacobian.transpose_mul_vec(&weights)).norm() < 1e-14);
    assert_eq!(gradient.get(1), 0.5);
    let mut hessian = Matrix::zeros(point.len(), point.len());
    chart.add_weighted_component_hessians(&point, &weights, &mut hessian);
    let step = 1e-6;
    for col in 0..point.len() {
        let mut probe = point.clone();
        probe.set(col, point.get(col) + step);
        let upper = chart.pullback_gradient(&probe, &weights);
        probe.set(col, point.get(col) - step);
        let lower = chart.pullback_gradient(&probe, &weights);
        for row in 0..point.len() {
            let numerical = (upper.get(row) - lower.get(row)) / (2.0 * step);
            assert!((hessian.get(row, col) - numerical).abs() < 1e-9);
        }
    }
}

fn check_pullbacks(chart: &dyn Transform<f64, NalgebraProvider>, coordinates: &Vector) {
    let jacobian = chart.to_external_jacobian(coordinates);
    let weights = [0.5, 0.99, -0.8, 0.7, -0.9, 0.3, 0.2, 0.4, -0.6, -0.1];
    let weights = Vector::from_vec(weights[..jacobian.rows()].to_vec());
    let gradient = chart.pullback_gradient(coordinates, &weights);
    assert!(gradient.sub(&jacobian.transpose_mul_vec(&weights)).norm() < 1e-14);
    let mut hessian = Matrix::zeros(coordinates.len(), coordinates.len());
    chart.add_weighted_component_hessians(coordinates, &weights, &mut hessian);
    let step = 1e-6;
    for col in 0..coordinates.len() {
        let mut probe = coordinates.clone();
        probe.set(col, coordinates.get(col) + step);
        let upper = chart.to_external(&probe);
        let upper_gradient = chart.pullback_gradient(&probe, &weights);
        probe.set(col, coordinates.get(col) - step);
        let lower = chart.to_external(&probe);
        let lower_gradient = chart.pullback_gradient(&probe, &weights);
        for row in 0..weights.len() {
            let numerical = (upper.get(row) - lower.get(row)) / (2.0 * step);
            assert!((jacobian.get(row, col) - numerical).abs() < 1e-9);
        }
        for row in 0..coordinates.len() {
            let numerical = (upper_gradient.get(row) - lower_gradient.get(row)) / (2.0 * step);
            let analytic = hessian.get(row, col);
            assert!(
                (analytic - numerical).abs() < 1e-9,
                "at ({row}, {col}) for {coordinates:?}: {analytic} vs {numerical}"
            );
        }
    }
}

#[test]
fn complex_matrix_factors_and_eigenvalues_use_the_linear_algebra_interface() {
    let expected = ComplexMatrix::from_parts(
        Matrix::<f64>::from_vec(2, 2, vec![2.0, 0.0, -0.3, 1.0]),
        Matrix::from_vec(2, 2, vec![0.0, 0.0, 0.4, 0.0]),
    )
    .unwrap();
    let matrix = expected.gram();
    let lower = matrix.cholesky_lower().unwrap();
    for (actual, reference) in [
        (lower.real(), expected.real()),
        (lower.imaginary().unwrap(), expected.imaginary().unwrap()),
    ] {
        for row in 0..2 {
            for col in 0..2 {
                assert!((actual.get(row, col) - reference.get(row, col)).abs() < 1e-14);
            }
        }
    }
    let eigenvalues = matrix.hermitian_eigenvalues().unwrap();
    assert_eq!(eigenvalues.len(), 2);
    assert!((eigenvalues.get(0) + eigenvalues.get(1) - 5.25).abs() < 1e-13);
    assert!((eigenvalues.get(0) * eigenvalues.get(1) - 4.0).abs() < 1e-13);
}

#[test]
fn lbfgsb_fits_a_readout_and_reports_physical_matrix_entries() {
    let chart = NormalizedCholesky::hermitian_with_trace(&[2], 1.0).unwrap();
    let readout = AffineMap::new(
        Matrix::from_vec(2, 4, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        [0.0, 0.0],
    )
    .unwrap();
    let objective = ValueGradientObjective::new(|p: &Vector, target: &Vector| {
        let r = p.sub(target);
        (r.dot(&r), r.scale(2.0))
    });
    let config = LBFGSBConfig::<f64>::default()
        .with_transform(chart.clone())
        .unwrap()
        .with_error_mode(LBFGSBErrorMode::Skip);
    let target = [0.2, -0.1].into();
    let result = LBFGSB::default()
        .process_with_default_callbacks(
            &readout.project(&objective),
            &target,
            [0.5, 0.0, 0.0, 0.5],
            config,
        )
        .unwrap();
    assert!(result.message.success(), "{}", result.message);
    assert!(readout.to_external(&result.x).unwrap().sub(&target).norm() < 1e-5);
    assert!((result.x.get(0) + result.x.get(3) - 1.0).abs() < 1e-14);
    assert!(chart.minimum_eigenvalue(&result.x).unwrap() > 0.0);
}

#[test]
fn optimizer_approaches_the_known_rank_one_optimum() {
    let chart = NormalizedCholesky::symmetric_with_trace(&[2], 1.0).unwrap();
    let objective =
        ValueGradientObjective::new(|x: &Vector, _: &()| (-x.get(1), [0.0, -1.0, 0.0].into()));
    let config = LBFGSBConfig::<f64>::default()
        .with_transform(chart.clone())
        .unwrap()
        .with_error_mode(LBFGSBErrorMode::Skip);
    let result = LBFGSB::default()
        .process_with_default_callbacks(&objective, &(), [0.5, 0.0, 0.5], config)
        .unwrap();
    assert!(result.message.success(), "{}", result.message);
    // On the closed cone the exact optimizer is the rank-one matrix with all entries 1/2.
    assert!((result.fx + 0.5).abs() < 1e-5);
    assert!(chart.minimum_eigenvalue(&result.x).unwrap().abs() < 1e-5);
    let boundary: Vector = [0.5, 0.5, 0.5].into();
    assert!(chart.minimum_eigenvalue(&boundary).unwrap().abs() < 1e-14);
    assert!(matches!(
        chart.to_internal(&boundary),
        Err(GaneshError::ConfigError(_))
    ));
}

#[test]
fn lbfgsb_can_start_on_the_semidefinite_boundary_and_rotate_a_rank_one_matrix() {
    let chart = NormalizedCholesky::symmetric_semidefinite_with_trace(&[2], 1.0).unwrap();
    let objective =
        ValueGradientObjective::new(|x: &Vector, _: &()| (-x.get(1), [0.0, -1.0, 0.0].into()));
    let config = LBFGSBConfig::<f64>::default()
        .with_transform(chart.clone())
        .unwrap()
        .with_error_mode(LBFGSBErrorMode::Skip);
    let result = LBFGSB::default()
        .process_with_default_callbacks(&objective, &(), [1.0, 0.0, 0.0], config)
        .unwrap();
    assert!(result.message.success(), "{}", result.message);
    assert!((result.fx + 0.5).abs() < 1e-5);
    assert!(chart.minimum_eigenvalue(&result.x).unwrap().abs() < 1e-5);
    for boundary in [Vector::<f64>::from([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0].into()] {
        let coordinates = chart.to_internal(&boundary).unwrap();
        assert!(coordinates.all_finite());
        assert_eq!(chart.to_external(&coordinates), boundary);
    }
    for indefinite in [
        Vector::<f64>::from([0.0, 0.1, 1.0]),
        [0.5, -1.0, 0.5].into(),
    ] {
        assert!(matches!(
            chart.to_internal(&indefinite),
            Err(GaneshError::ConfigError(_))
        ));
    }
}

#[test]
fn checked_conversion_keeps_extreme_steps_finite_and_rejects_bad_geometry() {
    let chart = NormalizedCholesky::symmetric_with_trace(&[2], 1.0).unwrap();
    let extreme: Vector = [1000.0, 1e300].into();
    let mapped = chart.try_to_external(&extreme).unwrap();
    assert!(mapped.all_finite());
    assert_eq!(mapped.get(0), 1.0);
    assert!(mapped.get(1) > 0.0);
    assert!((mapped.get(1) / (1e300_f64.ln() - 1000.0).exp() - 1.0).abs() < 1e-14);
    assert!(chart.try_to_external(&Vector::<f64>::from([0.0])).is_err());
    assert!(chart
        .to_internal(&Vector::<f64>::from([0.0, 0.0, 0.0]))
        .is_err());
    assert!(NormalizedCholesky::symmetric_with_trace(&[usize::MAX], 1.0).is_err());
}
