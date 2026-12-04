//! Profile a Gaussian likelihood over a signal and an affine observable with a bounded nuisance.
//!
//! You can run and plot this example with
//! `just --justfile examples/profile_likelihood/.justfile show`.

use ganesh::{
    algorithms::gradient::{LBFGSBConfig, LBFGSBErrorMode, LBFGSB},
    core::profile::{ProfileLikelihood, ProfileOutcome, ProfileSummary},
    error::GaneshResult,
    traits::{Algorithm, SupportsParameterNames, ValueGradientObjective},
    Vector,
};
use serde_json::{json, Value};
use std::{error::Error, fs::File, io, path::PathBuf};

const BACKGROUND_BOUNDS: (f64, f64) = (0.0, 0.9);
const BACKGROUND_CENTER: f64 = 0.25;
const BACKGROUND_SLOPE: f64 = 0.85;
const BACKGROUND_WIDTH: f64 = 0.40;
const AFFINE_FACTOR: f64 = 0.65;

fn fit_config(bounds: impl IntoIterator<Item = (f64, f64)>) -> GaneshResult<LBFGSBConfig> {
    Ok(LBFGSBConfig::default()
        .with_bounds(bounds)?
        .with_error_mode(LBFGSBErrorMode::Skip))
}

fn plot_points(scan: ProfileSummary) -> io::Result<Vec<Value>> {
    scan.points
        .into_iter()
        .map(|point| match point.outcome {
            ProfileOutcome::Fit(fit) if fit.fit.message.success() => Ok(json!({
                "target": fit.achieved_target,
                "delta_nll": fit.cost_increment,
                "parameters": fit.parameters.to_vec(),
            })),
            outcome => Err(io::Error::other(format!(
                "profile refit at {} did not converge: {outcome:?}",
                point.target
            ))),
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let likelihood = ValueGradientObjective::new(|x: &Vector, _: &()| {
        let signal = x.get(0);
        let background = x.get(1);
        let pull = (background - BACKGROUND_CENTER - BACKGROUND_SLOPE * signal) / BACKGROUND_WIDTH;
        let gradient_y = pull / BACKGROUND_WIDTH;
        (
            0.5 * (signal * signal + pull * pull),
            [signal - BACKGROUND_SLOPE * gradient_y, gradient_y].into(),
        )
    });
    let mut optimizer = LBFGSB::<f64>::default();
    let reference = optimizer.process_with_default_callbacks(
        &likelihood,
        &(),
        [0.4, 0.5],
        fit_config([(f64::NEG_INFINITY, f64::INFINITY), BACKGROUND_BOUNDS])?
            .with_parameter_names(["signal", "background"]),
    )?;
    assert!(reference.message.success(), "{reference}");

    let signal = ProfileLikelihood::named_parameter(&reference, "signal")?.scan(
        &likelihood,
        &(),
        &reference,
        (-60..=60).map(|i| f64::from(i) / 40.0),
        &mut optimizer,
        |_, bounds| fit_config(bounds.iter().copied()),
    )?;
    let observable =
        ProfileLikelihood::affine([1.0, -AFFINE_FACTOR], AFFINE_FACTOR * BACKGROUND_CENTER)?.scan(
            &likelihood,
            &(),
            &reference,
            (-60..=60).map(|i| f64::from(i) / 60.0),
            &mut optimizer,
            |_, bounds| fit_config(bounds.iter().copied()),
        )?;

    // Project the unconstrained covariance onto the affine readout for the local quadratic curve.
    let affine_variance = (1.0 - AFFINE_FACTOR * BACKGROUND_SLOPE).powi(2)
        + (AFFINE_FACTOR * BACKGROUND_WIDTH).powi(2);
    let output =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/profile_likelihood/data.json");
    serde_json::to_writer_pretty(
        File::create(&output)?,
        &json!({
            "background_bounds": BACKGROUND_BOUNDS,
            "background_center": BACKGROUND_CENTER,
            "background_slope": BACKGROUND_SLOPE,
            "background_width": BACKGROUND_WIDTH,
            "affine_factor": AFFINE_FACTOR,
            "affine_variance": affine_variance,
            "fit": reference.x.to_vec(),
            "signal": plot_points(signal)?,
            "observable": plot_points(observable)?,
        }),
    )?;
    println!("{reference}");
    println!("wrote {}", output.display());
    Ok(())
}
