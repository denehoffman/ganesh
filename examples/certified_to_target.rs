//! Measure enclosure calls to certify analytical minima over finite boxes.

use std::{cell::Cell, convert::Infallible, rc::Rc, time::Instant};

use ganesh::{
    algorithms::global::{
        CertifiedConfig, CertifiedMinimizer, CertifiedStatus, EnclosureOps, Interval, IntervalOps,
    },
    core::Callbacks,
    traits::{Algorithm, RunSnapshot, StopReason},
};

#[path = "../benches/fixtures/quality.rs"]
mod quality;

use quality::{budget_from_args, csv_optional, TargetHits, HIT_COLUMNS, TARGETS};

struct Fixture {
    name: &'static str,
    bounds: &'static [(f64, f64)],
    minimum: f64,
    evaluate: fn(&[Interval]) -> Interval,
}

const FIXTURES: [Fixture; 3] = [
    Fixture {
        name: "boundary-quadratic",
        bounds: &[(0.0, 2.0), (-2.0, 2.0)],
        minimum: 1.0,
        evaluate: |x| (x[0] + Interval::ONE).sqr() + x[1].sqr(),
    },
    Fixture {
        name: "double-well",
        bounds: &[(-2.0, 2.0), (-1.0, 1.0)],
        minimum: 0.0,
        evaluate: |x| (x[0].sqr() - Interval::ONE).sqr() + (x[1] - Interval::singleton(0.25)).sqr(),
    },
    Fixture {
        name: "coupled-quadratic",
        bounds: &[(-1.0, 1.0), (-1.0, 1.0), (-0.5, 0.5)],
        minimum: 0.0,
        evaluate: |x| {
            (x[0] + x[1] - Interval::singleton(0.125)).sqr()
                + (x[0] - x[1] - Interval::singleton(0.375)).sqr()
                + (x[2] - Interval::singleton(0.25)).sqr()
        },
    },
];

#[derive(Clone, Copy, Default)]
struct Measurements {
    hits: TargetHits,
    peak_pending_boxes: usize,
}

fn measure(fixture: &Fixture, budget: usize) -> Result<(), Box<dyn std::error::Error>> {
    let objective_elapsed_ns = Cell::new(0);
    let problem = |x: &[Interval], _: &()| {
        let timer = Instant::now();
        let value = (fixture.evaluate)(x);
        objective_elapsed_ns.set(objective_elapsed_ns.get() + timer.elapsed().as_nanos());
        Ok::<_, Infallible>(value)
    };
    let measurements = Rc::new(Cell::new(Measurements::default()));
    let observed = Rc::clone(&measurements);
    let callbacks =
        Callbacks::empty().with_run_observer(move |snapshot: RunSnapshot<'_, CertifiedStatus>| {
            let progress = &snapshot.status.progress;
            let mut data = observed.get();
            data.peak_pending_boxes = data.peak_pending_boxes.max(progress.pending_boxes);
            if let Some(minimum) = progress.minimum {
                data.hits.record(
                    progress.box_evaluations + progress.singleton_evaluations,
                    minimum.wid(),
                );
            }
            observed.set(data);
        });
    let config = CertifiedConfig::new(fixture.bounds, TARGETS[TARGETS.len() - 1])?
        .with_max_evaluations(budget);
    let mut solver = CertifiedMinimizer::default();
    let timer = Instant::now();
    let fit = solver.process(&problem, &(), (), config, callbacks)?;
    let elapsed_ns = timer.elapsed().as_nanos();
    let data = measurements.get();
    let progress = fit.progress;
    if let Some(enclosure) = progress.minimum {
        assert!(
            enclosure.inf() <= fixture.minimum && fixture.minimum <= enclosure.sup(),
            "{} returned an invalid minimum enclosure {enclosure}",
            fixture.name
        );
    }
    let lower = csv_optional(progress.minimum.map(|value| value.inf()));
    let upper = csv_optional(progress.minimum.map(|value| value.sup()));
    let width = csv_optional(progress.minimum.map(|value| value.wid()));
    let best_upper = csv_optional(progress.best_sample.map(|sample| sample.value.sup()));
    let enclosure_calls = progress.box_evaluations + progress.singleton_evaluations;
    let stop = fit
        .message
        .stop_reason()
        .map_or("solver_stop", StopReason::as_str);
    let hits = data.hits.csv_fields();
    println!(
        "{},{},certified-minimizer,{},{budget},{enclosure_calls},{hits},{},{},{},{},{},{},\
         {lower},{upper},{width},{best_upper},{stop},{elapsed_ns},{}",
        fixture.name,
        fixture.bounds.len(),
        fixture.minimum,
        progress.box_evaluations,
        progress.singleton_evaluations,
        progress.domain_steps,
        data.peak_pending_boxes,
        progress.pending_boxes,
        progress.unresolved_boxes,
        objective_elapsed_ns.get(),
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let budget = budget_from_args(4096)?;
    println!(
        "problem,dimension,solver,reference_minimum,enclosure_budget,enclosure_calls,{HIT_COLUMNS},box_calls,\
         singleton_calls,domain_steps,peak_pending_boxes,pending_boxes,unresolved_boxes,\
         minimum_lower,minimum_upper,minimum_width,best_sample_upper,stop,elapsed_ns,objective_elapsed_ns"
    );
    for fixture in FIXTURES {
        measure(&fixture, budget)?;
    }
    Ok(())
}
