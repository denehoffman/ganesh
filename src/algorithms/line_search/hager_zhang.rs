//! Scalar- and linear-algebra-generic Hager–Zhang line search.

use super::{ProbeError, SearchLine};
use crate::core::{EvalCounts, LinearAlgebra, NalgebraProvider, RealScalar, Vector};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::{Gradient, LineSearch, LineSearchOutput, LineSearchResult, LineSearchStart};
use std::marker::PhantomData;

/// Generic Hager–Zhang approximate-Wolfe line search.
///
/// # References
///
/// - [Hager and Zhang (2005)](https://doi.org/10.1137/030601880) — The approximate-Wolfe line search.
#[derive(Clone, Debug, serde::Serialize)]
pub struct HagerZhangLineSearch<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    delta: T,
    sigma: T,
    epsilon: T,
    theta: T,
    gamma: T,
    max_iterations: usize,
    max_bisects: usize,
    #[serde(skip)]
    _provider: PhantomData<B>,
}

impl<T, B> Default for HagerZhangLineSearch<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            delta: T::literal(0.1),
            sigma: T::literal(0.9),
            epsilon: T::epsilon().cbrt(),
            theta: T::literal(0.5),
            gamma: T::literal(0.66),
            max_iterations: 100,
            max_bisects: 50,
            _provider: PhantomData,
        }
    }
}

impl<T, B> HagerZhangLineSearch<T, B>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    /// Set the maximum number of secant iterations. A limit of zero skips secant refinements
    /// and still checks the initial bracket endpoints.
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set the Armijo parameter.
    ///
    /// # Errors
    /// Returns a configuration error unless `0 < delta < sigma`.
    pub fn with_delta(mut self, delta: T) -> GaneshResult<Self> {
        if delta <= T::zero() || delta >= self.sigma {
            return Err(GaneshError::ConfigError(
                "HagerZhangLineSearch requires 0 < delta < sigma".to_string(),
            ));
        }
        self.delta = delta;
        Ok(self)
    }

    /// Set the curvature parameter.
    ///
    /// # Errors
    /// Returns a configuration error unless `delta < sigma < 1`.
    pub fn with_sigma(mut self, sigma: T) -> GaneshResult<Self> {
        if sigma <= self.delta || sigma >= T::one() {
            return Err(GaneshError::ConfigError(
                "HagerZhangLineSearch requires delta < sigma < 1".to_string(),
            ));
        }
        self.sigma = sigma;
        Ok(self)
    }

    /// Set both Wolfe parameters.
    ///
    /// # Errors
    /// Returns a configuration error unless `0 < delta < sigma < 1`.
    pub fn with_delta_sigma(mut self, delta: T, sigma: T) -> GaneshResult<Self> {
        if delta <= T::zero() || delta >= sigma || sigma >= T::one() {
            return Err(GaneshError::ConfigError(
                "HagerZhangLineSearch requires 0 < delta < sigma < 1".to_string(),
            ));
        }
        self.delta = delta;
        self.sigma = sigma;
        Ok(self)
    }

    /// Set the approximate-Wolfe tolerance.
    ///
    /// # Errors
    /// Returns a configuration error unless `epsilon > 0`.
    pub fn with_epsilon(mut self, epsilon: T) -> GaneshResult<Self> {
        if epsilon <= T::zero() {
            return Err(GaneshError::ConfigError(
                "HagerZhangLineSearch epsilon must be > 0".to_string(),
            ));
        }
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Set the interval interpolation parameter.
    ///
    /// # Errors
    /// Returns a configuration error unless `theta` is in `(0, 1)`.
    pub fn with_theta(mut self, theta: T) -> GaneshResult<Self> {
        if theta <= T::zero() || theta >= T::one() {
            return Err(GaneshError::ConfigError(
                "HagerZhangLineSearch theta must be in (0, 1)".to_string(),
            ));
        }
        self.theta = theta;
        Ok(self)
    }

    /// Set the interval-contraction threshold.
    ///
    /// # Errors
    /// Returns a configuration error unless `gamma` is in `(0, 1)`.
    pub fn with_gamma(mut self, gamma: T) -> GaneshResult<Self> {
        if gamma <= T::zero() || gamma >= T::one() {
            return Err(GaneshError::ConfigError(
                "HagerZhangLineSearch gamma must be in (0, 1)".to_string(),
            ));
        }
        self.gamma = gamma;
        Ok(self)
    }

    /// Set the maximum number of interval bisections.
    pub const fn with_max_bisects(mut self, max_bisects: usize) -> Self {
        self.max_bisects = max_bisects;
        self
    }

    fn secant(a: T, dphi_a: T, b: T, dphi_b: T) -> T {
        a.mul_add(dphi_b, -(b * dphi_a)) / (dphi_b - dphi_a)
    }

    fn update<P, U, E>(
        &self,
        line: &mut SearchLine<'_, T, B, P, U>,
        epsilon_k: T,
        a: T,
        b: T,
        c: T,
    ) -> Result<(T, T), ProbeError<T, E>>
    where
        P: Gradient<T, B, U, E> + ?Sized,
    {
        if c <= a || c >= b {
            return Ok((a, b));
        }
        let direction = line.direction;
        let phi0 = line.start.fx;
        let trial = line.point(c);
        let error = |source| ProbeError { alpha: c, source };
        let gradient_c = line.gradient(&trial).map_err(error)?;
        if gradient_c.dot(direction) >= T::zero() {
            return Ok((a, c));
        }
        let phi_c = line.value(&trial).map_err(error)?;
        if phi_c <= phi0 + epsilon_k {
            return Ok((c, b));
        }
        let mut a_hat = a;
        let mut b_hat = c;
        for iteration in 0..=self.max_bisects {
            let d = a_hat.mul_add(T::one() - self.theta, self.theta * b_hat);
            let trial = line.point(d);
            let error = |source| ProbeError { alpha: d, source };
            let gradient_d = line.gradient(&trial).map_err(error)?;
            if gradient_d.dot(direction) >= T::zero() || iteration == self.max_bisects {
                return Ok((a_hat, d));
            }
            let phi_d = line.value(&trial).map_err(error)?;
            if phi_d <= phi0 + epsilon_k {
                a_hat = d;
            } else {
                b_hat = d;
            }
        }
        unreachable!("bounded bisection loop always returns")
    }

    fn secant2<P, U, E>(
        &self,
        line: &mut SearchLine<'_, T, B, P, U>,
        epsilon_k: T,
        a: T,
        dphi_a: T,
        b: T,
        dphi_b: T,
    ) -> Result<(T, T), ProbeError<T, E>>
    where
        P: Gradient<T, B, U, E> + ?Sized,
    {
        let c = Self::secant(a, dphi_a, b, dphi_b);
        let direction = line.direction;
        let (a_star, b_star) = self.update(line, epsilon_k, a, b, c)?;
        let next = if c == a_star {
            let gradient = line.probe(a_star, SearchLine::gradient)?;
            Self::secant(a, dphi_a, a_star, gradient.dot(direction))
        } else if c == b_star {
            let gradient = line.probe(b_star, SearchLine::gradient)?;
            Self::secant(b, dphi_b, b_star, gradient.dot(direction))
        } else {
            return Ok((a_star, b_star));
        };
        self.update(line, epsilon_k, a_star, b_star, next)
    }

    #[allow(clippy::too_many_arguments)]
    fn satisfies_wolfe(&self, alpha: T, phi: T, dphi: T, phi0: T, dphi0: T, epsilon_k: T) -> bool {
        let standard = phi - phi0 <= self.delta * alpha * dphi0 && dphi >= self.sigma * dphi0;
        standard
            || ((T::literal(2.0) * self.delta - T::one()) * dphi0 >= dphi
                && dphi >= self.sigma * dphi0
                && phi <= phi0 + epsilon_k)
    }
}

impl<T, B, P, U, E> LineSearch<T, B, P, U, E> for HagerZhangLineSearch<T, B>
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
        let phi0 = line.start.fx;
        let dphi0 = line.start.gradient.dot(direction);
        let epsilon_k = self.epsilon * phi0.abs();
        let search = (|| -> Result<_, ProbeError<T, E>> {
            let mut a = T::epsilon();
            let mut b = max_step.unwrap_or_else(|| T::literal(1e5));
            let mut refinements_left = self.max_iterations;
            loop {
                let (phi_a, gradient_a) = line.probe(a, SearchLine::value_and_gradient)?;
                let dphi_a = gradient_a.dot(direction);
                if self.satisfies_wolfe(a, phi_a, dphi_a, phi0, dphi0, epsilon_k) {
                    return Ok(Ok(LineSearchOutput {
                        alpha: a,
                        fx: phi_a,
                        gradient: gradient_a,
                    }));
                }
                let (phi_b, gradient_b) = line.probe(b, SearchLine::value_and_gradient)?;
                let dphi_b = gradient_b.dot(direction);
                if self.satisfies_wolfe(b, phi_b, dphi_b, phi0, dphi0, epsilon_k) {
                    return Ok(Ok(LineSearchOutput {
                        alpha: b,
                        fx: phi_b,
                        gradient: gradient_b,
                    }));
                }
                if refinements_left == 0 {
                    return Ok(Err(LineSearchOutput {
                        alpha: a,
                        fx: phi_a,
                        gradient: gradient_a,
                    }));
                }
                let (mut next_a, mut next_b) =
                    self.secant2(&mut line, epsilon_k, a, dphi_a, b, dphi_b)?;
                if next_b - next_a > self.gamma * (b - a) {
                    let midpoint = (next_a + next_b) / T::literal(2.0);
                    (next_a, next_b) =
                        self.update(&mut line, epsilon_k, next_a, next_b, midpoint)?;
                }
                (a, b) = (next_a, next_b);
                refinements_left -= 1;
            }
        })();
        let ProbeError {
            alpha: mut high,
            source: mut rejected,
        } = match search {
            Ok(result) => return Ok(result),
            Err(error) if problem.is_recoverable_trial_error(&error.source) => error,
            Err(error) => return Err(error.source),
        };

        // A rejected point has no derivative for secant interpolation.
        // Bisect back toward the known valid start using the same Wolfe conditions.
        if let Some(cap) = max_step.filter(|cap| *cap < high) {
            high = cap;
        }
        let mut low = T::zero();
        for _ in 0..=self.max_bisects {
            let alpha = low.mul_add(T::one() - self.theta, self.theta * high);
            if !alpha.is_finite() || alpha <= low || alpha >= high {
                break;
            }
            let trial = line.probe(alpha, |line, x| Ok((line.value(x)?, line.gradient(x)?)));
            match trial {
                Ok((fx, gradient)) => {
                    let dphi = gradient.dot(direction);
                    if fx.is_finite()
                        && dphi.is_finite()
                        && self.satisfies_wolfe(alpha, fx, dphi, phi0, dphi0, epsilon_k)
                    {
                        return Ok(Ok(LineSearchOutput {
                            alpha,
                            fx,
                            gradient,
                        }));
                    }
                    if !fx.is_finite()
                        || !dphi.is_finite()
                        || fx > phi0 + epsilon_k
                        || dphi >= T::zero()
                    {
                        high = alpha;
                    } else {
                        low = alpha;
                    }
                }
                Err(ProbeError { source, .. }) if problem.is_recoverable_trial_error(&source) => {
                    rejected = source;
                    high = alpha;
                }
                Err(ProbeError { source, .. }) => return Err(source),
            }
        }
        Err(rejected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configuration_validation_matches_wolfe_ordering() {
        assert!(HagerZhangLineSearch::<f64>::default()
            .with_delta_sigma(0.1, 0.8)
            .is_ok());
        assert!(HagerZhangLineSearch::<f64>::default()
            .with_delta_sigma(0.8, 0.1)
            .is_err());
    }
}
