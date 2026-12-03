use std::convert::Infallible;

use ganesh::{
    algorithms::global::{
        CertifiedConfig, CertifiedMinimizer, EnclosureOps, Interval, IntervalOps,
    },
    core::{Callbacks, MaxSteps},
    traits::{Algorithm, CheckpointableAlgorithm, StopReason},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The objective has minima at (±1, 0.25) with value zero.
    let objective = |x: &[Interval], _: &()| {
        Ok::<_, Infallible>(
            (x[0].sqr() - Interval::ONE).sqr() + (x[1] - Interval::singleton(0.25)).sqr(),
        )
    };
    let config = CertifiedConfig::new(&[(-2.0, 2.0), (-1.0, 1.0)], 1e-8)?;
    let mut search = CertifiedMinimizer::default();
    let early = search.process(
        &objective,
        &(),
        (),
        config.clone().with_max_evaluations(3),
        Callbacks::empty().with_terminator(MaxSteps(100)),
    )?;
    assert_eq!(
        early.message.stop_reason(),
        Some(StopReason::EvaluationLimit)
    );
    println!(
        "First advance stopped after {} domain step(s)",
        early.progress.domain_steps
    );
    if let Some(minimum) = early.progress.minimum {
        println!("Initial minimum enclosure {minimum}");
    }

    let checkpoint = search.save_checkpoint()?;
    let fit = CertifiedMinimizer::default().process_from_checkpoint(
        &objective,
        &(),
        (),
        config,
        &checkpoint,
        Callbacks::empty().with_terminator(MaxSteps(2_000)),
    )?;
    assert_eq!(fit.message.stop_reason(), Some(StopReason::Converged));
    let minimum = fit
        .progress
        .minimum
        .expect("convergence provides a minimum enclosure");
    assert!(minimum.inf() <= 0.0 && minimum.sup() >= 0.0 && minimum.wid() <= 1e-8);
    let sample = fit
        .progress
        .best_sample
        .expect("the search evaluated a midpoint");
    println!("Certified minimum enclosure {minimum}");
    println!(
        "Best sampled point {:?} with value {}",
        sample.coordinates().collect::<Vec<_>>(),
        sample.value
    );
    Ok(())
}
