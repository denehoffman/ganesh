use ganesh::core::{independent_chain_diagnostics, IndependentChainDiagnostics};
use ganesh::error::GaneshError;

fn reference_draws(ar: f64, transform: impl Fn(u32, f64) -> f64) -> Vec<Vec<f64>> {
    (0..4)
        .map(|chain| {
            let mut state: u32 = 493 + chain * 19_381;
            let mut previous = 0.0;
            (0..129)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = (f64::from(state) + 0.5) / 2_147_483_648.0 - 1.0;
                    previous = ar.mul_add(previous, noise);
                    transform(chain, previous)
                })
                .collect()
        })
        .collect()
}

#[test]
fn independent_chain_metrics_match_reference_outputs() {
    // ArviZ 0.23.4, using the full pooled median before splitting for the folded
    // component, as in Stan posterior. Means and tail thresholds also use all draws.
    let cases = [
        (
            "AR(1)",
            reference_draws(0.75, |_, draw| draw),
            [
                1.027668914,
                1.000803464,
                83.645825548,
                147.527135791,
                0.087213422,
            ],
        ),
        (
            "separated",
            reference_draws(0.0, |chain, draw| draw + f64::from(2 * chain)),
            [
                2.847892739,
                1.732978725,
                4.892041001,
                33.676388225,
                1.087367700,
            ],
        ),
        (
            "heavy tails",
            reference_draws(0.0, |_, draw| draw / (1.0 - draw.abs())),
            [
                0.995634437,
                0.997415185,
                614.371846983,
                537.523444845,
                10.690583855,
            ],
        ),
        (
            "different scales",
            reference_draws(
                0.0,
                |chain, draw| if chain == 0 { 10.0 * draw } else { draw },
            ),
            [
                0.995002030,
                1.402692431,
                736.543190573,
                33.676388225,
                0.112941368,
            ],
        ),
    ];
    for (name, chains, expected) in cases {
        let result = independent_chain_diagnostics(&chains).unwrap();
        let actual = [
            result.rank_r_hat,
            result.folded_r_hat,
            result.ess_bulk,
            result.ess_tail,
            result.mcse_mean,
        ];
        for (actual, expected) in actual.into_iter().zip(expected) {
            let actual = actual.unwrap();
            assert!(
                (actual - expected).abs() < 1e-8,
                "{name}: {actual} vs {expected}"
            );
        }
        assert_eq!(
            result.r_hat(),
            result
                .rank_r_hat
                .zip(result.folded_r_hat)
                .map(|(a, b)| a.max(b))
        );
    }
}

#[test]
fn degenerate_draws_do_not_look_like_convergence() {
    let identical = [[2.0_f32; 16]; 2];
    assert_eq!(
        independent_chain_diagnostics(&identical).unwrap(),
        IndependentChainDiagnostics::default()
    );
    let separated = [[0.0; 16], [4.0; 16]];
    let result = independent_chain_diagnostics(&separated).unwrap();
    assert_eq!(result.r_hat(), Some(f64::INFINITY));
    assert_eq!(result.folded_r_hat, None);
    assert_eq!(result.ess_bulk, None);
    assert_eq!(result.ess_tail, None);
    assert_eq!(result.mcse_mean, None);
}

#[test]
fn short_chains_only_report_r_hat() {
    let chains = [[0.0, 1.0, 2.0, 3.0], [2.5, 0.0, 3.5, 1.0]];
    let result = independent_chain_diagnostics(&chains).unwrap();
    assert!(result.r_hat().is_some());
    assert_eq!(result.ess_bulk, None);
    assert_eq!(result.ess_tail, None);
    assert_eq!(result.mcse_mean, None);
}

#[test]
fn reflected_discrete_tails_have_the_same_ess() {
    let chains = reference_draws(0.75, |_, draw| (draw * 3.0).round());
    let reflected: Vec<_> = chains
        .iter()
        .map(|chain| chain.iter().map(|&draw| -draw).collect::<Vec<_>>())
        .collect();
    let original = independent_chain_diagnostics(&chains).unwrap();
    let reflected = independent_chain_diagnostics(&reflected).unwrap();
    assert!((original.ess_tail.unwrap() - reflected.ess_tail.unwrap()).abs() < 1e-10);
}

#[test]
fn extreme_finite_draws_preserve_rank_and_scaled_mcse() {
    let transform = |_: u32, draw: f64| {
        if draw > 0.9 {
            draw
        } else {
            0.5_f64.mul_add(draw, -0.375)
        }
    };
    let normalized = reference_draws(0.0, transform);
    let extreme = reference_draws(0.0, |chain, draw| transform(chain, draw) * f64::MAX);
    let normalized = independent_chain_diagnostics(&normalized).unwrap();
    let extreme = independent_chain_diagnostics(&extreme).unwrap();
    assert!((normalized.folded_r_hat.unwrap() - extreme.folded_r_hat.unwrap()).abs() < 1e-12);
    assert!((normalized.mcse_mean.unwrap() - extreme.mcse_mean.unwrap() / f64::MAX).abs() < 1e-12);
}

#[test]
fn diagnostics_reject_malformed_inputs() {
    let no_chains: &[&[f64]] = &[];
    let length_six: &[f64] = &[0.0; 6];
    let length_three: &[f64] = &[0.0; 3];
    let length_five: &[f64] = &[0.0; 5];
    let nonfinite: &[f64] = &[0.0, 1.0, 2.0, 3.0, 4.0, f64::NAN];
    for chains in [
        no_chains,
        &[length_six][..],
        &[length_three, length_three][..],
        &[length_six, length_five][..],
        &[length_six, nonfinite][..],
    ] {
        assert!(matches!(
            independent_chain_diagnostics(chains),
            Err(GaneshError::ConfigError(_))
        ));
    }
}
