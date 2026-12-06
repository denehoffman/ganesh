use std::{convert::Infallible, error::Error};

use egobox_ego::{EgorServiceBuilder, InfillStrategy};
use ganesh::{
    algorithms::gradient::{LBFGSBConfig, LBFGSBErrorMode, LBFGSB},
    core::{EvaluationBudget, MinimizationSummary},
    error::GaneshResult,
    traits::{Algorithm, ValueGradientObjective},
    Vector,
};
use ndarray::{arr2, array, Array2, ArrayView1};

const BOUNDS: [(f64, f64); 2] = [(0.3, 2.0), (1.0, 7.0)];
const BAYESIAN_CALLS: usize = 18;
const TOTAL_CALLS: usize = 40;

fn observations() -> Vec<(f64, f64)> {
    (0..128)
        .map(|i| {
            let time = f64::from(i) / 16.0;
            (time, 1.35 * (3.7 * time).cos())
        })
        .collect()
}

fn loss_and_gradient(
    [amplitude, frequency]: [f64; 2],
    observations: &[(f64, f64)],
) -> (f64, [f64; 2]) {
    let mut sum_squared = 0.0;
    let mut gradient = [0.0; 2];
    for &(time, observed) in observations {
        let (sine, cosine) = (frequency * time).sin_cos();
        let residual = amplitude * cosine - observed;
        sum_squared += residual * residual;
        gradient[0] += residual * cosine;
        gradient[1] -= residual * amplitude * time * sine;
    }
    let count = observations.len() as f64;
    (
        0.5 * sum_squared / count,
        gradient.map(|entry| entry / count),
    )
}

fn bayesian_search(
    observations: &[(f64, f64)],
    budget: &EvaluationBudget,
) -> Result<([f64; 2], f64), Box<dyn Error>> {
    let bounds = arr2(&BOUNDS.map(|(lower, upper)| [lower, upper]));
    let search = EgorServiceBuilder::optimize()
        .configure(|config| {
            config
                .seed(42)
                .n_start(8)
                .infill_strategy(InfillStrategy::EI)
                .configure_qei(|qei| qei.batch(1))
        })
        .min_within(&bounds)?;

    let evaluate = |row: ArrayView1<'_, f64>| {
        budget.evaluate(|| Ok::<_, Infallible>(loss_and_gradient([row[0], row[1]], observations).0))
    };
    let mut x_data = array![
        [0.5, 1.5],
        [0.5, 4.0],
        [0.5, 6.5],
        [1.1, 1.5],
        [1.1, 4.0],
        [1.1, 6.5],
        [1.7, 1.5],
        [1.7, 4.0],
        [1.7, 6.5],
    ];
    let initial_values = x_data
        .rows()
        .into_iter()
        .map(evaluate)
        .collect::<Result<Vec<_>, _>>()?;
    let mut y_data = Array2::from_shape_vec((x_data.nrows(), 1), initial_values)?;
    for _ in x_data.nrows()..BAYESIAN_CALLS {
        let candidate = search.suggest(&x_data, &y_data)?;
        if candidate.dim() != (1, 2) {
            return Err("egobox returned an unexpected suggestion shape".into());
        }
        let point = candidate.row(0);
        let value = evaluate(point)?;
        x_data.push_row(point)?;
        y_data.push_row(array![value].view())?;
    }

    let best = search.best_index(&x_data, &y_data);
    Ok(([x_data[[best, 0]], x_data[[best, 1]]], y_data[[best, 0]]))
}

fn refine(
    initial: [f64; 2],
    observations: &[(f64, f64)],
    budget: &EvaluationBudget,
) -> GaneshResult<MinimizationSummary> {
    let objective = ValueGradientObjective::new(|x: &Vector, _: &()| {
        let (value, gradient) = loss_and_gradient([x.get(0), x.get(1)], observations);
        (value, gradient.into())
    });
    let config = LBFGSBConfig::default()
        .with_bounds(BOUNDS)?
        .with_error_mode(LBFGSBErrorMode::Skip);
    LBFGSB::<f64>::default().process_with_default_callbacks(
        &budget.with_derivatives(&objective),
        &(),
        initial,
        config,
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let observations = observations();
    let budget = EvaluationBudget::new(TOTAL_CALLS);
    let (initial, initial_loss) = bayesian_search(&observations, &budget)?;
    let global_calls = budget.attempted();
    let fit = refine(initial, &observations, &budget)?;
    let total_calls = budget.attempted();

    println!(
        "egobox    A={:.6}  ω={:.6}  loss={initial_loss:.3e}  calls={global_calls}",
        initial[0], initial[1]
    );
    println!(
        "ganesh    A={:.6}  ω={:.6}  loss={:.3e}  calls={}",
        fit.x.get(0),
        fit.x.get(1),
        fit.fx,
        total_calls - global_calls
    );
    println!("Local stop  {}", fit.message);
    println!("Total model calls  {total_calls}/{}", budget.limit());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ganesh::traits::StopReason;

    #[test]
    fn refinement_obeys_the_budget_left_by_the_bayesian_search() {
        let observations = observations();
        let budget = EvaluationBudget::new(BAYESIAN_CALLS + 1);
        let (initial, initial_loss) = bayesian_search(&observations, &budget).unwrap();
        assert_eq!(budget.attempted(), BAYESIAN_CALLS);

        let fit = refine(initial, &observations, &budget).unwrap();
        assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
        assert_eq!(budget.attempted(), budget.limit());
        assert_eq!(fit.x, initial.into());
        assert_eq!(fit.fx, initial_loss);
    }
}
