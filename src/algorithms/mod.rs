/// Certified global optimization over finite boxes.
#[cfg(feature = "certified")]
pub mod global;
/// Various gradient-based optimization algorithms.
pub mod gradient;
/// Various gradient-free optimization algorithms.
pub mod gradient_free;
/// Various line search algorithms.
pub mod line_search;
/// Various Markov-Chain Monte Carlo algorithms.
pub mod mcmc;
/// Various particle swarm optimization algorithms.
pub mod particles;
