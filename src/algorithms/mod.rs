use crate::{
    core::{LinearAlgebra, RealScalar},
    traits::{CostFunction, Status},
};

/// Certified global optimization over finite boxes.
#[cfg(feature = "certified")]
pub mod global;
/// Various gradient-based optimization algorithms.
pub mod gradient;
/// Various gradient-free optimization algorithms.
pub mod gradient_free;
/// Dense nonlinear least-squares solvers.
pub mod least_squares;
/// Various line search algorithms.
pub mod line_search;
/// Various Markov-Chain Monte Carlo algorithms.
pub mod mcmc;
/// Various particle swarm optimization algorithms.
pub mod particles;

fn stop_on_evaluation_limit<T: RealScalar, B: LinearAlgebra<T>, U, E>(
    status: &mut impl Status,
    problem: &impl CostFunction<T, B, U, E>,
    error: E,
) -> Result<(), E> {
    let Some(limit) = problem.exhausted_evaluation_limit(&error) else {
        return Err(error);
    };
    status.set_message().stop_at_evaluation_limit(limit);
    Ok(())
}
