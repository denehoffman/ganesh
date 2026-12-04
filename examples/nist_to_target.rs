//! Measure residual calls to reach the published NIST nonlinear least-squares solutions.

use std::{cell::Cell, convert::Infallible, sync::Arc, time::Instant};

use ganesh::{
    algorithms::least_squares::{LevenbergMarquardt, LevenbergMarquardtConfig},
    core::EvaluationBudget,
    error::GaneshError,
    traits::{Algorithm, StopReason},
    Vector,
};

#[path = "../benches/fixtures/nist.rs"]
mod nist;
#[path = "../benches/fixtures/quality.rs"]
mod quality;

use quality::{budget_from_args, csv_optional, TargetHits, HIT_COLUMNS};

#[derive(Clone, Copy)]
struct Measurements {
    residual_calls: usize,
    objective_elapsed_ns: u128,
    best_relative_rss_error: f64,
    hits: TargetHits,
}

fn measure(fixture: &nist::Fixture, start: usize, analytic: bool, budget: usize) {
    let measurements = Cell::new(Measurements {
        residual_calls: 0,
        objective_elapsed_ns: 0,
        best_relative_rss_error: f64::INFINITY,
        hits: TargetHits::default(),
    });
    let problem = |x: &Vector, _: &()| {
        let timer = Instant::now();
        let result = fixture.evaluate(x, analytic);
        let elapsed = timer.elapsed().as_nanos();
        let mut data = measurements.get();
        data.residual_calls += 1;
        data.objective_elapsed_ns += elapsed;
        let rss = result.residuals.dot(&result.residuals);
        let deviation = (rss / fixture.rss - 1.0).abs();
        data.best_relative_rss_error = data.best_relative_rss_error.min(deviation);
        data.hits.record(data.residual_calls, deviation);
        measurements.set(data);
        Ok::<_, Infallible>(result)
    };

    let config = LevenbergMarquardtConfig::default()
        .with_evaluation_budget(Arc::new(EvaluationBudget::new(budget)));
    let mut solver = LevenbergMarquardt::default();
    let timer = Instant::now();
    let result =
        solver.process_with_default_callbacks(&problem, &(), fixture.starts[start], config);
    let elapsed_ns = timer.elapsed().as_nanos();
    let data = measurements.into_inner();

    let stop = match &result {
        Ok(summary) => summary
            .fit
            .message
            .stop_reason()
            .map_or("solver_stop", StopReason::as_str),
        Err(GaneshError::EvaluationLimit { .. }) => StopReason::EvaluationLimit.as_str(),
        Err(error) => {
            eprintln!("{} start {}: {error}", fixture.name, start + 1);
            "error"
        }
    };
    let fit = result.ok();
    let jacobian_calls = csv_optional(fit.as_ref().map(|fit| fit.fit.evals.g()));
    let rank = csv_optional(fit.as_ref().map(|fit| fit.jacobian_rank));
    let best_error = csv_optional(
        data.best_relative_rss_error
            .is_finite()
            .then_some(data.best_relative_rss_error),
    );
    let rss_error = csv_optional(
        fit.as_ref()
            .map(|fit| (2.0 * fit.fit.fx / fixture.rss - 1.0).abs()),
    );
    let parameter_error = csv_optional(fit.as_ref().map(|fit| {
        fixture
            .parameters
            .into_iter()
            .enumerate()
            .map(|(i, expected)| (fit.fit.x.get(i) / expected - 1.0).abs())
            .fold(0.0, f64::max)
    }));
    let jacobian = if analytic { "analytic" } else { "numeric" };
    let hits = data.hits.csv_fields();
    println!(
        "{},2,{},levenberg-marquardt-{jacobian},{},{},{budget},{},{hits},{jacobian_calls},\
         {best_error},{rss_error},{parameter_error},{rank},{stop},{elapsed_ns},{}",
        fixture.name,
        start + 1,
        fixture.observations.len(),
        fixture.rss,
        data.residual_calls,
        data.objective_elapsed_ns,
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let budget = budget_from_args(400)?;
    println!(
        "problem,dimension,start,solver,observations,reference_rss,residual_budget,residual_calls,{HIT_COLUMNS},\
         jacobian_calls,best_relative_rss_error,returned_relative_rss_error,returned_relative_parameter_error,\
         jacobian_rank,stop,elapsed_ns,objective_elapsed_ns"
    );
    for fixture in nist::FIXTURES {
        for start in 0..fixture.starts.len() {
            for analytic in [true, false] {
                measure(&fixture, start, analytic, budget);
            }
        }
    }
    Ok(())
}
