//! Fit a Poisson rate with a backtracking line search that rejects nonpositive trials.

use std::cell::Cell;

use ganesh::{
    algorithms::{
        gradient::{ConjugateGradient, ConjugateGradientConfig},
        line_search::BacktrackingLineSearch,
    },
    traits::{Algorithm, CostFunction, Gradient, StopReason, SupportsParameterNames},
    NalgebraProvider, Vector,
};

#[derive(Debug, thiserror::Error)]
enum RateError {
    #[error("the Poisson rate must be finite and positive, got {0}")]
    OutsideDomain(f64),
}

struct PoissonRate {
    events: f64,
    exposure: f64,
    domain_rejections: Cell<usize>,
}

impl PoissonRate {
    fn rate(&self, parameters: &Vector) -> Result<f64, RateError> {
        let rate = parameters.get(0);
        if rate.is_finite() && rate > 0.0 {
            Ok(rate)
        } else {
            self.domain_rejections.set(self.domain_rejections.get() + 1);
            Err(RateError::OutsideDomain(rate))
        }
    }
}

impl CostFunction<f64, NalgebraProvider, (), RateError> for PoissonRate {
    fn evaluate(&self, parameters: &Vector, _: &()) -> Result<f64, RateError> {
        let rate = self.rate(parameters)?;
        Ok(self.exposure * rate - self.events * rate.ln())
    }

    fn is_recoverable_trial_error(&self, error: &RateError) -> bool {
        matches!(error, RateError::OutsideDomain(_))
    }
}

impl Gradient<f64, NalgebraProvider, (), RateError> for PoissonRate {
    fn gradient(&self, parameters: &Vector, _: &()) -> Result<Vector, RateError> {
        let rate = self.rate(parameters)?;
        Ok([self.exposure - self.events / rate].into())
    }
}

fn main() -> Result<(), RateError> {
    let model = PoissonRate {
        events: 40.0,
        exposure: 20.0,
        domain_rejections: Cell::new(0),
    };
    let config = ConjugateGradientConfig::<f64>::default()
        .with_line_search(BacktrackingLineSearch::default())
        .with_parameter_names(["rate"]);
    let mut solver = ConjugateGradient::<f64, NalgebraProvider, BacktrackingLineSearch>::default();
    // The first unit-length step from 6.0 crosses zero, so backtracking tries a smaller step.
    let fit = solver.process_with_default_callbacks(&model, &(), [6.0], config)?;

    let expected = model.events / model.exposure;
    assert_eq!(fit.message.stop_reason(), Some(StopReason::Converged));
    assert!((fit.x.get(0) - expected).abs() < 1e-6);
    assert!(model.domain_rejections.get() > 0);
    println!("{fit}");
    println!(
        "Rejected domain evaluations {}",
        model.domain_rejections.get()
    );
    Ok(())
}
