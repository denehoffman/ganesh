//! Random number generator interoperability and reproducibility.
//!
//! With the `rand-core` feature, the stochastic solvers' `from_rng` constructors take
//! any infallible [`rand_core::Rng`] from `rand_core` 0.10. A constructor reads one
//! `u64`, exactly as if you passed `Some(rng.next_u64())` to `new`.
//! The solver owns the resulting `fastrand` stream, so random draws elsewhere in
//! the application have no effect on the run.
//! This also works for the batched constructors used by ask/tell. If you want to
//! log the exact seed, you can read it first and pass it to `new`. For a fallible
//! [`rand_core::TryRng`], you can pass `Some(rng.try_next_u64()?)`.
//!
//! For example, an application can seed a solver from an RNG it already owns.
//!
//! ```
//! use ganesh::algorithms::gradient_free::DifferentialEvolution;
//!
//! fn optimizer(rng: &mut impl rand_core::Rng) -> DifferentialEvolution {
//!     DifferentialEvolution::from_rng(rng)
//! }
//! ```
//!
//! To reproduce a seeded run, record the seed, ganesh and dependency versions, scalar
//! precision, backend, run settings, and objective inputs. Releases can change draw
//! order or numerical behavior. Different backends and floating-point environments
//! can make different decisions near acceptance or stopping thresholds.
//!
//! With `parallel`, fixed multistart derives a seed for each run index from a base
//! seed before the solver runs on its worker. Thread count has no effect on that
//! assignment. Reproducing results also requires that each run's objective and
//! callbacks produce the same results independently of scheduling.
//!
//! Disk checkpoints for L-BFGS-B and Nelder–Mead record deterministic solver state.
//! A seed can replay a stochastic run from initialization. Resuming one mid-run
//! would require saving the current solver state and its current RNG state.

use std::convert::Infallible;

/// Borrows a `fastrand` generator for APIs that accept a [`rand_core::Rng`].
///
/// For example, a custom simulated annealing proposal can wrap the generator passed to
/// it by ganesh and use sampling utilities from the rand ecosystem. The adapter
/// advances that same stream.
///
/// ```
/// use ganesh::core::rng::FastrandAdapter;
/// use rand_core::Rng;
///
/// let mut source = fastrand::Rng::with_seed(7);
/// let mut reference = source.clone();
/// assert_eq!(FastrandAdapter::new(&mut source).next_u64(), reference.u64(..));
/// assert_eq!(source, reference);
/// ```
#[derive(Debug)]
pub struct FastrandAdapter<'a>(&'a mut fastrand::Rng);

impl<'a> FastrandAdapter<'a> {
    /// Wrap a mutable reference to an existing random stream.
    pub const fn new(rng: &'a mut fastrand::Rng) -> Self {
        Self(rng)
    }
}

impl rand_core::TryRng for FastrandAdapter<'_> {
    type Error = Infallible;

    #[inline]
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.0.u32(..))
    }

    #[inline]
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(self.0.u64(..))
    }

    #[inline]
    fn try_fill_bytes(&mut self, destination: &mut [u8]) -> Result<(), Self::Error> {
        self.0.fill(destination);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::FastrandAdapter;
    use rand_core::Rng;

    #[test]
    fn adapter_advances_the_borrowed_stream() {
        let mut source = fastrand::Rng::with_seed(91);
        let mut reference = source.clone();
        let mut wrapped = FastrandAdapter::new(&mut source);
        let mut actual = [0; 11];
        let mut expected = [0; 11];

        assert_eq!(wrapped.next_u32(), reference.u32(..));
        wrapped.fill_bytes(&mut actual);
        reference.fill(&mut expected);
        assert_eq!(actual, expected);
        assert_eq!(wrapped.next_u64(), reference.u64(..));
        assert_eq!(source, reference);
    }
}
