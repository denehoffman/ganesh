use crate::core::{EvalCounts, LinearAlgebra, RealScalar, Vector};
use crate::traits::{Gradient, LineSearchStart};

/// Backtracking line search.
pub mod backtracking_line_search;
pub use backtracking_line_search::BacktrackingLineSearch;

/// Hager-Zhang line search.
pub mod hager_zhang;
pub use hager_zhang::HagerZhangLineSearch;

/// More-Thuente line search.
pub mod more_thuente;
pub use more_thuente::MoreThuenteLineSearch;

/// Strong-Wolfe line search.
pub mod strong_wolfe;
pub use strong_wolfe::StrongWolfeLineSearch;

struct SearchLine<'a, T: RealScalar, B: LinearAlgebra<T>, P: ?Sized, U> {
    start: LineSearchStart<'a, T, B>,
    direction: &'a Vector<T, B>,
    problem: &'a P,
    args: &'a U,
    evals: &'a mut EvalCounts,
}

struct ProbeError<T, E> {
    alpha: T,
    source: E,
}

impl<T: RealScalar, B: LinearAlgebra<T>, P: ?Sized, U> SearchLine<'_, T, B, P, U> {
    fn point(&self, alpha: T) -> Vector<T, B> {
        self.start.x.add_scaled(self.direction, alpha)
    }

    fn value<E>(&mut self, x: &Vector<T, B>) -> Result<T, E>
    where
        P: Gradient<T, B, U, E>,
    {
        self.evals.record_f();
        self.problem.evaluate(x, self.args)
    }

    fn gradient<E>(&mut self, x: &Vector<T, B>) -> Result<Vector<T, B>, E>
    where
        P: Gradient<T, B, U, E>,
    {
        self.evals.record_g();
        self.problem.gradient(x, self.args)
    }

    fn value_and_gradient<E>(&mut self, x: &Vector<T, B>) -> Result<(T, Vector<T, B>), E>
    where
        P: Gradient<T, B, U, E>,
    {
        self.evals.record_fg();
        self.problem.evaluate_with_gradient(x, self.args)
    }

    fn probe<V, E>(
        &mut self,
        alpha: T,
        evaluate: impl FnOnce(&mut Self, &Vector<T, B>) -> Result<V, E>,
    ) -> Result<V, ProbeError<T, E>> {
        let x = self.point(alpha);
        evaluate(self, &x).map_err(|source| ProbeError { alpha, source })
    }
}

// Retain a rejected trial's error so an exhausted search can return it intact.
fn reject_trial<V, E>(
    result: Result<V, E>,
    recoverable: impl FnOnce(&E) -> bool,
    rejected: &mut Option<E>,
) -> Result<Option<V>, E> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if recoverable(&error) => {
            *rejected = Some(error);
            Ok(None)
        }
        Err(error) => Err(error),
    }
}
