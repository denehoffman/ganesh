//! Scalar- and linear-algebra-generic More–Thuente-style strong-Wolfe line search.

use super::{reject_trial, SearchLine};
use crate::core::{EvalCounts, LinearAlgebra, NalgebraProvider, RealScalar, Vector};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::{Gradient, LineSearch, LineSearchOutput, LineSearchResult, LineSearchStart};
use std::marker::PhantomData;

/// Generic implementation of the Moré–Thuente search and zoom procedure.
///
/// Trials start at `min(1, max_step)` and expand by a factor of four. `None` leaves the
/// step unbounded. Trials always respect a supplied upper limit.
///
/// At that limit, an Armijo-decreasing step with a negative directional derivative
/// is also accepted: a constrained minimum can occur before the strong-Wolfe
/// curvature condition can be met. Interior steps must satisfy both conditions.
///
/// # References
///
/// - [Moré and Thuente (1994)](https://doi.org/10.1145/192115.192132) — Sufficient-decrease and curvature line search.
#[derive(Clone, Debug, serde::Serialize)]
pub struct MoreThuenteLineSearch<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    max_iterations: usize,
    max_zoom: usize,
    c1: T,
    c2: T,
    #[serde(skip)]
    _provider: PhantomData<B>,
}

impl<T, B> Default for MoreThuenteLineSearch<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_zoom: 100,
            c1: T::literal(1e-4),
            c2: T::literal(0.9),
            _provider: PhantomData,
        }
    }
}

impl<T, B> MoreThuenteLineSearch<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Set the maximum number of bracketing iterations.
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set the maximum number of zoom iterations.
    pub const fn with_max_zoom(mut self, max_zoom: usize) -> Self {
        self.max_zoom = max_zoom;
        self
    }

    /// Set the Armijo constant.
    ///
    /// # Errors
    /// Returns a configuration error unless `0 < c1 < c2`.
    pub fn with_c1(mut self, c1: T) -> GaneshResult<Self> {
        if c1 <= T::zero() || c1 >= self.c2 {
            return Err(GaneshError::ConfigError(
                "MoreThuenteLineSearch requires 0 < c1 < c2".to_string(),
            ));
        }
        self.c1 = c1;
        Ok(self)
    }

    /// Set the curvature constant.
    ///
    /// # Errors
    /// Returns a configuration error unless `c1 < c2 < 1`.
    pub fn with_c2(mut self, c2: T) -> GaneshResult<Self> {
        if c2 <= self.c1 || c2 >= T::one() {
            return Err(GaneshError::ConfigError(
                "MoreThuenteLineSearch requires c1 < c2 < 1".to_string(),
            ));
        }
        self.c2 = c2;
        Ok(self)
    }

    /// Set both strong-Wolfe constants.
    ///
    /// # Errors
    /// Returns a configuration error unless `0 < c1 < c2 < 1`.
    pub fn with_c1_c2(mut self, c1: T, c2: T) -> GaneshResult<Self> {
        if c1 <= T::zero() || c1 >= c2 || c2 >= T::one() {
            return Err(GaneshError::ConfigError(
                "MoreThuenteLineSearch requires 0 < c1 < c2 < 1".to_string(),
            ));
        }
        self.c1 = c1;
        self.c2 = c2;
        Ok(self)
    }

    fn zoom<P, U, E>(
        &self,
        line: &mut SearchLine<'_, T, B, P, U>,
        mut alpha_low: T,
        mut alpha_high: T,
        mut f_low: T,
        mut rejected: Option<E>,
    ) -> Result<LineSearchResult<T, B>, E>
    where
        P: Gradient<T, B, U, E> + ?Sized,
    {
        let f0 = line.start.fx;
        let dphi0 = line.start.gradient.dot(line.direction);
        let problem = line.problem;
        for iteration in 0..=self.max_zoom {
            let alpha = alpha_low + (alpha_high - alpha_low) / T::literal(2.0);
            let exhausted = iteration == self.max_zoom || alpha == alpha_low || alpha == alpha_high;
            let x = line.point(alpha);
            let recoverable = |error: &E| !exhausted && problem.is_recoverable_trial_error(error);
            let Some(fx) = reject_trial(line.value(&x), recoverable, &mut rejected)? else {
                alpha_high = alpha;
                continue;
            };
            let gradient =
                if !fx.is_finite() || fx > dphi0.mul_add(self.c1 * alpha, f0) || fx >= f_low {
                    alpha_high = alpha;
                    None
                } else {
                    let Some(gradient) =
                        reject_trial(line.gradient(&x), recoverable, &mut rejected)?
                    else {
                        alpha_high = alpha;
                        continue;
                    };
                    let dphi = gradient.dot(line.direction);
                    if dphi.abs() <= -self.c2 * dphi0 {
                        return Ok(Ok(LineSearchOutput {
                            alpha,
                            fx,
                            gradient,
                        }));
                    }
                    if dphi * (alpha_high - alpha_low) >= T::zero() {
                        alpha_high = alpha_low;
                    }
                    alpha_low = alpha;
                    f_low = fx;
                    Some(gradient)
                };
            if exhausted {
                if let Some(error) = rejected {
                    return Err(error);
                }
                let gradient = match gradient {
                    Some(gradient) => gradient,
                    None => line.gradient(&x)?,
                };
                let output = LineSearchOutput {
                    alpha,
                    fx,
                    gradient,
                };
                return Ok(Err(output));
            }
        }
        unreachable!("bounded zoom loop always returns")
    }
}

impl<T, B, P, U, E> LineSearch<T, B, P, U, E> for MoreThuenteLineSearch<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: Gradient<T, B, U, E> + ?Sized,
{
    fn search_from(
        &mut self,
        start: LineSearchStart<'_, T, B>,
        direction: &Vector<T, B>,
        max_step: Option<T>,
        problem: &P,
        args: &U,
        evals: &mut EvalCounts,
    ) -> Result<LineSearchResult<T, B>, E> {
        let mut line = SearchLine {
            start,
            direction,
            problem,
            args,
            evals,
        };
        let f0 = line.start.fx;
        let g0 = line.start.gradient;
        let alpha_max = max_step.unwrap_or_else(T::infinity);
        let mut previous_alpha = T::zero();
        let mut alpha = if alpha_max < T::one() {
            alpha_max
        } else {
            T::one()
        };
        let mut previous_fx = f0;
        let dphi0 = g0.dot(direction);
        if !dphi0.is_finite() || dphi0 >= T::zero() || alpha_max.is_nan() || alpha_max <= T::zero()
        {
            return Ok(Err(LineSearchOutput {
                alpha: T::zero(),
                fx: f0,
                gradient: g0.clone(),
            }));
        }
        let recoverable = |error: &E| problem.is_recoverable_trial_error(error);
        for iteration in 0..=self.max_iterations {
            let x = line.point(alpha);
            let zoom = |line: &mut SearchLine<'_, T, B, P, U>, rejected| {
                self.zoom(line, previous_alpha, alpha, previous_fx, rejected)
            };
            let mut rejected = None;
            let Some(fx) = reject_trial(line.value(&x), recoverable, &mut rejected)? else {
                return zoom(&mut line, rejected);
            };
            if !fx.is_finite()
                || fx > dphi0.mul_add(self.c1 * alpha, f0)
                || (iteration > 0 && fx >= previous_fx)
            {
                return zoom(&mut line, None);
            }
            let Some(gradient) = reject_trial(line.gradient(&x), recoverable, &mut rejected)?
            else {
                return zoom(&mut line, rejected);
            };
            let dphi = gradient.dot(direction);
            if dphi.abs() <= self.c2 * dphi0.abs()
                || (alpha == alpha_max && fx < f0 && dphi.is_finite() && dphi < T::zero())
            {
                return Ok(Ok(LineSearchOutput {
                    alpha,
                    fx,
                    gradient,
                }));
            }
            if dphi >= T::zero() {
                return self.zoom(&mut line, alpha, previous_alpha, fx, None);
            }
            let expanded = alpha * T::literal(4.0);
            let next_alpha = if expanded < alpha_max {
                expanded
            } else {
                alpha_max
            };
            if iteration == self.max_iterations || !next_alpha.is_finite() || next_alpha <= alpha {
                return Ok(Err(LineSearchOutput {
                    alpha,
                    fx,
                    gradient,
                }));
            }
            previous_alpha = alpha;
            previous_fx = fx;
            alpha = next_alpha;
        }
        unreachable!("bounded search loop always returns")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configuration_validation_matches_wolfe_ordering() {
        assert!(MoreThuenteLineSearch::<f64>::default()
            .with_c1_c2(1e-3, 0.8)
            .is_ok());
        assert!(MoreThuenteLineSearch::<f64>::default()
            .with_c1_c2(0.8, 0.1)
            .is_err());
    }
}
