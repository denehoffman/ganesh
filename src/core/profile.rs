//! Refit nuisance parameters along fixed-parameter or affine profile grids.

use crate::{
    core::{EvalCounts, MinimizationSummary, Uncertainty},
    error::{GaneshError, GaneshResult},
    traits::{
        transform::check_dimension, AffineMap, AffineObjective, Algorithm, CostFunction,
        ScalarBound, Status, StatusMessage, StopReason,
    },
    LinearAlgebra, Matrix, NalgebraProvider, RealScalar, Vector,
};
use std::convert::Infallible;

/// A scalar readout `offset + coefficients · x` to hold at each target of a profile scan.
///
/// You can profile a single parameter with [`Self::parameter`] or [`Self::named_parameter`].
#[derive(Clone, Debug)]
pub struct ProfileLikelihood<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    coefficients: Vector<T, B>,
    offset: T,
}

/// A grid of conditional fits relative to the supplied reference fit.
#[derive(Debug)]
pub struct ProfileSummary<
    T: RealScalar = f64,
    B: LinearAlgebra<T> = NalgebraProvider,
    E = Infallible,
> {
    /// The profiled readout at the reference fit.
    pub reference_target: T,
    /// The objective at the reference fit.
    pub reference_cost: T,
    /// Outcomes in the original order of the requested targets.
    pub points: Vec<ProfilePoint<T, B, E>>,
}

/// The result for one requested value of the profiled readout.
#[derive(Debug)]
pub struct ProfilePoint<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider, E = Infallible>
{
    /// The requested value.
    pub target: T,
    /// How the conditional fit ended.
    pub outcome: ProfileOutcome<T, B, E>,
}

/// Distinguishes a returned fit from an infeasible target or a failed run.
#[derive(Debug)]
#[non_exhaustive]
pub enum ProfileOutcome<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider, E = Infallible>
{
    /// The optimizer returned a finite, feasible endpoint. Check its termination status.
    Fit(Box<ProfileFit<T, B>>),
    /// The target forces a fixed coordinate outside its bounds.
    Infeasible,
    /// The refit returned a summary with an unusable endpoint. Its stop reason and counts
    /// are retained in nuisance coordinates.
    InvalidFit(Box<MinimizationSummary<T, B>>),
    /// The refit ended with an error before returning a summary.
    Error(GaneshError<E>),
}

/// The fitted point in the original coordinates and the minimizer's conditional summary.
#[derive(Debug)]
pub struct ProfileFit<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// All fitted parameters, including the eliminated coordinate.
    pub parameters: Vector<T, B>,
    /// Readout evaluated at the fitted point, which can differ from the target by roundoff.
    pub achieved_target: T,
    /// Fitted cost minus the reference cost. A negative value indicates a better endpoint.
    pub cost_increment: T,
    /// Termination, evaluation counts, and optional uncertainty in the nuisance coordinates.
    /// Those coordinates keep their original order with the eliminated coordinate removed.
    pub fit: MinimizationSummary<T, B>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> ProfileLikelihood<T, B> {
    /// Construct an affine readout to profile.
    ///
    /// # Errors
    /// The coefficients and offset must be finite, with at least one nonzero coefficient.
    pub fn affine(coefficients: impl Into<Vector<T, B>>, offset: T) -> GaneshResult<Self> {
        let coefficients = coefficients.into();
        if !offset.is_finite()
            || !coefficients.all_finite()
            || !(0..coefficients.len()).any(|i| coefficients.get(i) != T::zero())
        {
            return Err(GaneshError::ConfigError(
                "a profile needs finite coefficients and offset, with a nonzero coefficient".into(),
            ));
        }
        Ok(Self {
            coefficients,
            offset,
        })
    }

    /// Profile one zero-based coordinate in a problem with `dimension` parameters.
    ///
    /// # Errors
    /// The index must be smaller than the dimension.
    pub fn parameter(dimension: usize, index: usize) -> GaneshResult<Self> {
        if index >= dimension {
            return Err(GaneshError::ConfigError(
                "profile parameter index is out of range".into(),
            ));
        }
        let mut coefficients = Vector::zeros(dimension);
        coefficients.set(index, T::one());
        Ok(Self {
            coefficients,
            offset: T::zero(),
        })
    }

    /// Profile a parameter named in an existing minimization summary.
    ///
    /// # Errors
    /// The summary must have one name per parameter, with a unique match for `name`.
    pub fn named_parameter(
        reference: &MinimizationSummary<T, B>,
        name: &str,
    ) -> GaneshResult<Self> {
        if let Some(names) = &reference.parameter_names {
            check_dimension("profile parameter names", names.len(), reference.x.len())?;
            let mut matching = names.iter().enumerate().filter(|&(_, label)| label == name);
            if let (Some((index, _)), None) = (matching.next(), matching.next()) {
                return Self::parameter(reference.x.len(), index);
            }
        }
        Err(GaneshError::ConfigError(format!(
            "expected one reference parameter named {name:?}"
        )))
    }

    /// Scan a grid with a caller-selected minimizer.
    ///
    /// Each side starts from the reference fit and moves outward, warm-starting from the most
    /// recent converged fit on that side. Failed and nonconverged points remain in the result.
    /// `configure` receives the target and nuisance box bounds for each refit. Use a
    /// solver and configuration that honor those bounds when any of them are finite.
    /// When the problem has only one parameter, each feasible target requires one objective
    /// evaluation and there are no nuisance parameters to minimize.
    ///
    /// ```
    /// use ganesh::{
    ///     algorithms::gradient::ConjugateGradient,
    ///     core::profile::{ProfileLikelihood, ProfileOutcome},
    ///     traits::{Algorithm, ValueGradientObjective},
    ///     Vector,
    /// };
    ///
    /// let problem = ValueGradientObjective::new(|x: &Vector, _: &()| (x.dot(x), x.scale(2.0)));
    /// let mut optimizer = ConjugateGradient::<f64>::default();
    /// let reference = optimizer.process_default(&problem, &(), [1.0, 1.0])?;
    /// let scan = ProfileLikelihood::affine([1.0, 1.0], 0.0)?.scan(
    ///     &problem, &(), &reference, [-1.0, 1.0], &mut optimizer, |_, _| Ok(Default::default()),
    /// )?;
    /// let ProfileOutcome::Fit(point) = &scan.points[1].outcome else { panic!("missing fit") };
    /// assert!((point.cost_increment - 0.5).abs() < 1e-8);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    /// Returns a configuration error for inconsistent reference geometry or incompatible bounds.
    /// An affine readout involving multiple coordinates requires
    /// an unbounded coordinate with a nonzero coefficient for elimination, so the remaining
    /// constraints are still box bounds. Target-specific failures are reported on their points.
    pub fn scan<P, U, E, A, S, C>(
        &self,
        problem: &P,
        args: &U,
        reference: &MinimizationSummary<T, B>,
        targets: impl IntoIterator<Item = T>,
        optimizer: &mut A,
        mut configure: impl FnMut(T, &[(T, T)]) -> GaneshResult<C>,
    ) -> GaneshResult<ProfileSummary<T, B, E>>
    where
        P: CostFunction<T, B, U, E> + ?Sized,
        S: Status,
        for<'a> A: Algorithm<
            AffineObjective<'a, P, T, B>,
            S,
            U,
            GaneshError<E>,
            Summary = MinimizationSummary<T, B>,
            Config = C,
            Init = Vector<T, B>,
        >,
    {
        self.scan_with(
            problem,
            args,
            reference,
            targets,
            |projected, target, bounds, initial| {
                let config =
                    configure(target, bounds).map_err(GaneshError::with_evaluation_error)?;
                optimizer.process_with_default_callbacks(projected, args, initial.clone(), config)
            },
        )
    }

    /// Run a profile with a custom conditional fit, for example to apply
    /// problem-specific termination criteria to each nuisance minimization.
    /// The callback receives the projected objective, requested target, nuisance
    /// bounds, and warm start. It must return a summary in nuisance coordinates.
    /// A one-parameter problem is evaluated directly without calling the callback.
    ///
    /// # Errors
    /// As in [`Self::scan`], invalid reference geometry fails the scan, while
    /// conditional errors remain attached to the corresponding grid points.
    pub fn scan_with<P, U, E>(
        &self,
        problem: &P,
        args: &U,
        reference: &MinimizationSummary<T, B>,
        targets: impl IntoIterator<Item = T>,
        mut refit: impl FnMut(
            &AffineObjective<'_, P, T, B>,
            T,
            &[(T, T)],
            &Vector<T, B>,
        ) -> GaneshResult<MinimizationSummary<T, B>, E>,
    ) -> GaneshResult<ProfileSummary<T, B, E>>
    where
        P: CostFunction<T, B, U, E> + ?Sized,
    {
        let dimension = self.coefficients.len();
        check_dimension(
            "reference profile coordinates",
            reference.x.len(),
            dimension,
        )
        .map_err(GaneshError::with_evaluation_error)?;
        let reference_target = self.readout(&reference.x);
        let reference_cost = reference.fx;
        if !reference.x.all_finite() || !reference_target.is_finite() || !reference_cost.is_finite()
        {
            return Err(GaneshError::ConfigError(
                "the profile reference must be finite".into(),
            ));
        }
        let bounds = reference_bounds(reference).map_err(GaneshError::with_evaluation_error)?;
        let pivot = self
            .pivot(&bounds)
            .map_err(GaneshError::with_evaluation_error)?;
        let nuisance_bounds: Vec<_> = bounds
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(i, bound)| (i != pivot).then_some(bound))
            .collect();
        let pivot_coefficient = self.coefficients.get(pivot);
        let linear = (dimension > 1)
            .then(|| self.linear_map(pivot))
            .transpose()
            .map_err(GaneshError::with_evaluation_error)?;
        let start = Vector::from_vec(
            (0..dimension)
                .filter(|&i| i != pivot)
                .map(|i| reference.x.get(i))
                .collect(),
        );

        let (mut left, mut right): (Vec<_>, Vec<_>) = targets
            .into_iter()
            .enumerate()
            .partition(|&(_, target)| target < reference_target);
        left.sort_by(|a, b| b.1.total_cmp(&a.1));
        right.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut points = Vec::with_capacity(left.len() + right.len());
        let mut sample =
            |target: T, initial: &Vector<T, B>| -> GaneshResult<ProfileOutcome<T, B, E>, E> {
                let eliminated = (target - self.offset) / pivot_coefficient;
                if !target.is_finite() || !eliminated.is_finite() {
                    return Err(GaneshError::ConfigError(
                        "the profile target must give a finite chart offset".into(),
                    ));
                }
                let (lower, upper) = bounds[pivot];
                if eliminated < lower || eliminated > upper {
                    return Ok(ProfileOutcome::Infeasible);
                }
                let mut offset = Vector::zeros(dimension);
                offset.set(pivot, eliminated);
                let (fit, parameters) = if let Some(linear) = &linear {
                    let map = AffineMap::new(linear.clone(), offset)
                        .map_err(GaneshError::with_evaluation_error)?;
                    let fit = refit(&map.project(problem), target, &nuisance_bounds, initial)?;
                    let parameters = map.to_external(&fit.x).ok();
                    (fit, parameters)
                } else {
                    (evaluate_fixed(problem, args, &offset)?, Some(offset))
                };
                let Some(parameters) = parameters else {
                    return Ok(ProfileOutcome::InvalidFit(Box::new(fit)));
                };
                let achieved_target = self.readout(&parameters);
                let target_tolerance =
                    T::epsilon() * T::literal(dimension as f64 + 2.0) * (T::one() + target.abs());
                if !fit.fx.is_finite()
                    || !achieved_target.is_finite()
                    || !within_bounds(&parameters, &bounds)
                    || (achieved_target - target).abs() > target_tolerance
                {
                    return Ok(ProfileOutcome::InvalidFit(Box::new(fit)));
                }
                Ok(ProfileOutcome::Fit(Box::new(ProfileFit {
                    parameters,
                    achieved_target,
                    cost_increment: fit.fx - reference_cost,
                    fit,
                })))
            };
        for side in [left, right] {
            let mut initial = start.clone();
            for (index, target) in side {
                let outcome = sample(target, &initial).unwrap_or_else(ProfileOutcome::Error);
                let converged = match &outcome {
                    ProfileOutcome::Fit(point) if point.fit.message.success() => Some(point),
                    _ => None,
                };
                if let Some(point) = converged {
                    initial = point.fit.x.clone();
                }
                points.push((index, ProfilePoint { target, outcome }));
            }
        }
        points.sort_unstable_by_key(|&(index, _)| index);
        Ok(ProfileSummary {
            reference_target,
            reference_cost,
            points: points.into_iter().map(|(_, point)| point).collect(),
        })
    }

    fn readout(&self, parameters: &Vector<T, B>) -> T {
        self.offset + self.coefficients.dot(parameters)
    }

    fn linear_map(&self, pivot: usize) -> GaneshResult<Matrix<T, B>> {
        let dimension = self.coefficients.len();
        let mut linear = Matrix::zeros(dimension, dimension - 1);
        for (col, row) in (0..dimension).filter(|&i| i != pivot).enumerate() {
            let coefficient = -self.coefficients.get(row) / self.coefficients.get(pivot);
            if !coefficient.is_finite() {
                return Err(GaneshError::ConfigError(
                    "the profile chart has nonfinite coefficients".into(),
                ));
            }
            linear.set(row, col, T::one());
            linear.set(pivot, col, coefficient);
        }
        Ok(linear)
    }

    fn pivot(&self, bounds: &[(T, T)]) -> GaneshResult<usize> {
        let mut active =
            (0..self.coefficients.len()).filter(|&i| self.coefficients.get(i) != T::zero());
        if let (Some(first), None) = (active.next(), active.next()) {
            return Ok(first);
        }
        (0..self.coefficients.len())
            .filter(|&i| bounds[i] == (-T::infinity(), T::infinity()) && self.coefficients.get(i) != T::zero())
            .max_by(|&a, &b| self.coefficients.get(a).abs().total_cmp(&self.coefficients.get(b).abs()))
            .ok_or_else(|| GaneshError::ConfigError(
                "affine profiles with coupled box constraints require a nonzero coefficient on an unbounded coordinate".into()
            ))
    }
}

fn reference_bounds<T: RealScalar, B: LinearAlgebra<T>>(
    reference: &MinimizationSummary<T, B>,
) -> GaneshResult<Vec<(T, T)>> {
    let bounds = if let Some(bounds) = &reference.bounds {
        check_dimension("reference profile bounds", bounds.len(), reference.x.len())?;
        bounds
            .iter()
            .map(|&bound| {
                let (lower, upper) = bound.limits();
                ScalarBound::for_minimization(lower, upper).map(ScalarBound::limits)
            })
            .collect::<GaneshResult<Vec<_>>>()?
    } else {
        vec![(-T::infinity(), T::infinity()); reference.x.len()]
    };
    if !within_bounds(&reference.x, &bounds) {
        return Err(GaneshError::ConfigError(
            "the profile reference lies outside its bounds".into(),
        ));
    }
    Ok(bounds)
}

fn within_bounds<T: RealScalar, B: LinearAlgebra<T>>(x: &Vector<T, B>, bounds: &[(T, T)]) -> bool {
    x.all_finite()
        && bounds
            .iter()
            .enumerate()
            .all(|(i, &(lower, upper))| (lower..=upper).contains(&x.get(i)))
}

fn evaluate_fixed<T, B, P, U, E>(
    problem: &P,
    args: &U,
    external: &Vector<T, B>,
) -> GaneshResult<MinimizationSummary<T, B>, E>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E> + ?Sized,
{
    let value = problem
        .evaluate(external, args)
        .map_err(GaneshError::Evaluation)?;
    let mut status = StatusMessage::default();
    if value.is_finite() {
        status.succeed_with_message("fixed point evaluated");
    } else {
        status.fail_with_message("fixed point has a nonfinite objective");
        status.set_stop_reason(StopReason::NumericalFailure);
    }
    let mut evals = EvalCounts::default();
    evals.record_f();
    let nuisance = Vector::zeros(0);
    Ok(MinimizationSummary::from_fit(
        &nuisance,
        (&nuisance, value),
        &status,
        evals,
        None,
        None,
        Uncertainty::NotRequested,
    ))
}
