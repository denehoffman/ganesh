//! Certified best-first minimization over finite boxes using maryada intervals.

use std::{
    cmp::Ordering,
    collections::{binary_heap::PeekMut, BinaryHeap},
    convert::Infallible,
    fmt::Write,
    ops::ControlFlow,
    sync::Arc,
};

use maryada::{Bisect, Midpoint};
pub use maryada::{EnclosureOps, Interval, IntervalOps};

use crate::{
    core::{Callbacks, EvaluationBudget, MaxSteps},
    error::{GaneshError, GaneshResult},
    traits::{
        Algorithm, CheckpointableAlgorithm, ProgressStatus, Status, StatusMessage, StopReason,
    },
};

/// An interval extension of a continuous real-valued objective.
///
/// Each returned interval must enclose the range of the same mathematical function over the
/// supplied box, including singleton boxes. The global certificate depends on this contract.
/// Closures taking an interval slice and user data implement this trait automatically.
pub trait EnclosureObjective<U = (), E = Infallible> {
    /// Bound the objective over `domain`, which uses external parameter coordinates.
    ///
    /// # Errors
    /// Returns the objective's error if an enclosure cannot be computed.
    fn enclose(&self, domain: &[Interval], args: &U) -> Result<Interval, E>;

    /// Optionally enclose the objective and all partial derivatives in the same call.
    ///
    /// `Some` requires a continuous objective on the box, differentiable in its
    /// relative interior, with the returned intervals enclosing the corresponding
    /// partial derivatives throughout that interior. Use `None` if this cannot be verified.
    ///
    /// # Errors
    /// Returns an objective error if evaluation fails.
    fn enclose_with_gradient(
        &self,
        domain: &[Interval],
        args: &U,
    ) -> Result<(Interval, Option<Vec<Interval>>), E> {
        self.enclose(domain, args).map(|value| (value, None))
    }

    /// Optionally return a verified interval Hessian with the natural bounds.
    /// A Hessian asserts twice-continuous differentiability on a neighborhood of
    /// the supplied box in its varying coordinates. Its entries must enclose the
    /// upper triangle in row-major order. Return `None` when the assertion or
    /// an interval bound on the derivatives cannot be established.
    ///
    /// # Errors
    /// Returns an objective error if evaluation fails.
    fn enclose_with_hessian(
        &self,
        domain: &[Interval],
        args: &U,
    ) -> Result<CertifiedSecondOrder, E> {
        let (value, gradient) = self.enclose_with_gradient(domain, args)?;
        Ok(CertifiedSecondOrder {
            value,
            gradient,
            hessian: None,
        })
    }
}

/// A natural objective bound and available derivative enclosures.
pub struct CertifiedSecondOrder {
    /// Enclosure of the objective over the whole supplied box.
    pub value: Interval,
    /// Partial derivatives in search coordinate order.
    pub gradient: Option<Vec<Interval>>,
    /// Symmetric Hessian in packed upper-triangular row order.
    pub hessian: Option<Vec<Interval>>,
}

impl<F, U, E> EnclosureObjective<U, E> for F
where
    F: Fn(&[Interval], &U) -> Result<Interval, E>,
{
    fn enclose(&self, domain: &[Interval], args: &U) -> Result<Interval, E> {
        self(domain, args)
    }
}

/// Bounds and stopping configuration for [`CertifiedMinimizer`].
#[derive(Clone, Debug)]
pub struct CertifiedConfig {
    domain: Vec<Interval>,
    absolute_tolerance: f64,
    max_evaluations: Option<usize>,
    seed_point: Option<Vec<Interval>>,
    taylor_bounds: bool,
    taylor_width_fraction: f64,
}

impl CertifiedConfig {
    /// Set the closed parameter bounds and absolute objective-gap tolerance.
    ///
    /// # Errors
    /// Returns a configuration error for missing coordinates, invalid bounds, or a tolerance
    /// that is nonfinite or nonpositive.
    pub fn new(bounds: &[(f64, f64)], absolute_tolerance: f64) -> GaneshResult<Self> {
        if bounds.is_empty() {
            return Err(GaneshError::ConfigError(
                "certified minimization requires at least one coordinate".into(),
            ));
        }
        if !absolute_tolerance.is_finite() || absolute_tolerance <= 0.0 {
            return Err(GaneshError::ConfigError(
                "the absolute proof tolerance must be finite and positive".into(),
            ));
        }
        let domain = bounds
            .iter()
            .enumerate()
            .map(|(index, &(lower, upper))| {
                if !lower.is_finite() || !upper.is_finite() || lower > upper {
                    return Err(GaneshError::ConfigError(format!(
                        "coordinate {index} needs finite ordered bounds"
                    )));
                }
                Ok(Interval::new(lower, upper))
            })
            .collect::<GaneshResult<Vec<_>>>()?;
        Ok(Self {
            domain,
            absolute_tolerance,
            max_evaluations: None,
            seed_point: None,
            taylor_bounds: false,
            taylor_width_fraction: 0.5,
        })
    }

    /// Limit objective calls in the next fresh or resumed run. A zero limit permits no calls.
    pub const fn with_max_evaluations(mut self, limit: usize) -> Self {
        self.max_evaluations = Some(limit);
        self
    }

    /// Certify a starting candidate with one singleton evaluation before processing boxes.
    ///
    /// # Errors
    /// Returns a configuration error for nonfinite coordinates, a dimension mismatch,
    /// or a point outside the search box.
    pub fn with_seed_point(mut self, point: &[f64]) -> GaneshResult<Self> {
        self.seed_point = Some(seed_box(&self.domain, point)?);
        Ok(self)
    }

    /// Use centered gradient and interval Taylor bounds where the objective supports them.
    pub const fn with_taylor_bounds(mut self, enabled: bool) -> Self {
        self.taylor_bounds = enabled;
        self
    }

    /// Request Hessians only once each width is at most this fraction of the root width.
    ///
    /// # Errors
    /// Returns an error for a fraction outside `(0, 1]`.
    pub fn with_taylor_width_fraction(mut self, fraction: f64) -> GaneshResult<Self> {
        if !fraction.is_finite() || fraction <= 0.0 || fraction > 1.0 {
            return Err(GaneshError::ConfigError(
                "the Taylor width fraction must be in (0, 1]".into(),
            ));
        }
        self.taylor_width_fraction = fraction;
        Ok(self)
    }
}

/// An evaluated singleton and its own objective enclosure.
#[derive(Clone, Debug)]
pub struct CertifiedSample {
    /// Singleton intervals in the original parameter coordinates.
    pub point: Arc<[Interval]>,
    /// An enclosure of the objective at this point.
    pub value: Interval,
}

impl CertifiedSample {
    /// Iterate over the sampled coordinates as binary64 values.
    pub fn coordinates(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.point.iter().map(|coordinate| coordinate.inf())
    }
}

/// Numerical progress of a certified search, without a copy of the frontier.
#[derive(Clone, Debug, Default)]
pub struct CertifiedProgress {
    /// An enclosure of the global minimum value after the first completed domain step.
    pub minimum: Option<Interval>,
    /// The evaluated singleton with the lowest upper objective endpoint, if available.
    pub best_sample: Option<CertifiedSample>,
    /// Deepest tracked subdivision containing the best sample. When a sample
    /// lies on a shared face, the first child is used.
    pub best_sample_box: Option<Arc<[Interval]>>,
    /// Cumulative number of domain steps completed.
    pub domain_steps: usize,
    /// Cumulative calls on non-singleton boxes, including callback errors.
    pub box_evaluations: usize,
    /// Cumulative calls on singleton boxes, including midpoint evaluations and callback errors.
    pub singleton_evaluations: usize,
    /// Boxes awaiting evaluation, including a domain interrupted by a budget or callback error.
    pub pending_boxes: usize,
    /// Terminal boxes that could not be subdivided at binary64 precision.
    pub unresolved_boxes: usize,
    /// Children pruned using their parent model before evaluating the objective on them.
    pub children_pruned: usize,
    /// Box and strip calls that returned a certified gradient enclosure.
    pub gradient_enclosures: usize,
    /// Whole-box calls that requested second derivatives.
    pub hessian_evaluations: usize,
    /// Whole-box calls that returned second derivatives.
    pub hessian_enclosures: usize,
    /// Boxes whose lower bound was improved by a Taylor enclosure.
    pub taylor_improvements: usize,
}

/// A box whose lower bound does not exceed the final certified upper bound.
#[derive(Clone, Debug)]
pub struct CertifiedBox {
    /// Closed box in external parameter order.
    pub bounds: Arc<[Interval]>,
    /// Certified lower bound for the objective on the box.
    pub lower_bound: f64,
}

/// Callback status and final summary returned by [`CertifiedMinimizer`].
#[derive(Clone, Debug, Default)]
pub struct CertifiedStatus {
    /// Current status and, at the end of a run, its stop reason and completed steps.
    pub message: StatusMessage,
    /// Certified bounds, sample, and work counts.
    pub progress: CertifiedProgress,
    /// Remaining boxes, in ascending lower-bound order. Populated in the final summary.
    pub viable_boxes: Vec<CertifiedBox>,
}

impl Status for CertifiedStatus {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn message(&self) -> &StatusMessage {
        &self.message
    }

    fn set_message(&mut self) -> &mut StatusMessage {
        &mut self.message
    }

    fn check_invariants(&mut self) -> ControlFlow<()> {
        if self.message.stops_minimization() {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
}

impl ProgressStatus for CertifiedStatus {
    fn write_progress(&self, out: &mut String) -> std::fmt::Result {
        write!(
            out,
            "status={} pending={}",
            self.message, self.progress.pending_boxes
        )?;
        if let Some(minimum) = self.progress.minimum {
            write!(out, " minimum={minimum}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct PendingBox {
    domain: Vec<Interval>,
    lower: f64,
    sequence: usize,
}

impl PartialEq for PendingBox {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for PendingBox {}

impl PartialOrd for PendingBox {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PendingBox {
    fn cmp(&self, other: &Self) -> Ordering {
        // Lowest lower bound wins, and ties process boxes in insertion order.
        other
            .lower
            .total_cmp(&self.lower)
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

#[derive(Clone, Debug)]
struct SearchState {
    root: Vec<Interval>,
    pending: BinaryHeap<PendingBox>,
    next_sequence: usize,
    upper: f64,
    unresolved_lower: f64,
    terminal: Vec<PendingBox>,
    seed_point: Option<Vec<Interval>>,
    best_sample_sequence: Option<usize>,
    progress: CertifiedProgress,
}

impl SearchState {
    fn new(config: &CertifiedConfig) -> Self {
        let root = &config.domain;
        let mut search = Self {
            root: root.to_vec(),
            pending: BinaryHeap::new(),
            next_sequence: 0,
            upper: f64::INFINITY,
            unresolved_lower: f64::INFINITY,
            terminal: Vec::new(),
            seed_point: config.seed_point.clone(),
            best_sample_sequence: None,
            progress: CertifiedProgress {
                pending_boxes: 1,
                ..Default::default()
            },
        };
        search.push(root.to_vec(), f64::NEG_INFINITY);
        search
    }

    fn push(&mut self, domain: Vec<Interval>, lower: f64) {
        let sequence = self.next_sequence;
        self.pending.push(PendingBox {
            domain,
            lower,
            sequence,
        });
        self.next_sequence = self.next_sequence.wrapping_add(1);
    }

    fn evaluate<P, U, E>(
        problem: &P,
        args: &U,
        domain: &[Interval],
        budget: Option<&EvaluationBudget>,
        evaluations: &mut usize,
    ) -> GaneshResult<Interval, E>
    where
        P: EnclosureObjective<U, E>,
    {
        if let Some(budget) = budget {
            budget.reserve()?;
        }
        *evaluations = evaluations.saturating_add(1);
        let value = problem
            .enclose(domain, args)
            .map_err(GaneshError::Evaluation)?;
        if value.is_empty() {
            return Err(GaneshError::NumericalError(
                "the objective returned an empty enclosure for a nonempty search box".into(),
            ));
        }
        Ok(value)
    }

    fn evaluate_gradient<P, U, E>(
        problem: &P,
        args: &U,
        domain: &[Interval],
        budget: Option<&EvaluationBudget>,
        evaluations: &mut usize,
    ) -> GaneshResult<(Interval, Option<Vec<Interval>>), E>
    where
        P: EnclosureObjective<U, E>,
    {
        if let Some(budget) = budget {
            budget.reserve()?;
        }
        *evaluations = evaluations.saturating_add(1);
        let (value, gradient) = problem
            .enclose_with_gradient(domain, args)
            .map_err(GaneshError::Evaluation)?;
        if value.is_empty()
            || gradient.as_ref().is_some_and(|gradient| {
                gradient.len() != domain.len() || gradient.iter().any(|g| g.is_empty())
            })
        {
            return Err(GaneshError::NumericalError(
                "expected a nonempty objective and one nonempty derivative interval per coordinate"
                    .into(),
            ));
        }
        Ok((value, gradient))
    }

    fn record_sample(&mut self, point: Vec<Interval>, value: Interval, entry: Option<&PendingBox>) {
        self.upper = self.upper.min(value.sup());
        if value.sup().is_finite()
            && self
                .progress
                .best_sample
                .as_ref()
                .is_none_or(|best| value.sup() < best.value.sup())
        {
            self.progress.best_sample = Some(CertifiedSample {
                point: point.into(),
                value,
            });
            self.progress.best_sample_box =
                Some(Arc::from(entry.map_or(self.root.as_slice(), |entry| {
                    entry.domain.as_slice()
                })));
            self.best_sample_sequence = entry.map(|entry| entry.sequence);
        }
    }

    fn update_minimum(&mut self) {
        let queued_lower = self
            .pending
            .peek()
            .map_or(f64::INFINITY, |entry| entry.lower);
        let minimum = Interval::new(queued_lower.min(self.unresolved_lower), self.upper);
        self.progress.minimum = Some(if minimum.is_empty() {
            Interval::ENTIRE
        } else {
            minimum
        });
        self.progress.pending_boxes = self.pending.len();
    }

    fn step<P, U, E>(
        &mut self,
        problem: &P,
        args: &U,
        budget: Option<&EvaluationBudget>,
        config: &CertifiedConfig,
    ) -> GaneshResult<bool, E>
    where
        P: EnclosureObjective<U, E>,
    {
        if let Some(point) = self.seed_point.clone() {
            let value = Self::evaluate(
                problem,
                args,
                &point,
                budget,
                &mut self.progress.singleton_evaluations,
            )?;
            self.seed_point = None;
            let containing_box = self
                .pending
                .iter()
                .chain(&self.terminal)
                .filter(|entry| contains_point(&entry.domain, &point))
                .max()
                .cloned();
            self.record_sample(point, value, containing_box.as_ref());
            self.update_minimum();
            if self
                .progress
                .minimum
                .is_some_and(|value| value.wid() <= config.absolute_tolerance)
            {
                return Ok(false);
            }
        }

        let Some(entry) = self.pending.peek_mut() else {
            return Ok(false);
        };
        let singleton = Bisect::is_singleton(&entry.domain);
        let known_sample = self
            .progress
            .best_sample
            .as_ref()
            .filter(|sample| singleton && sample.point.as_ref() == entry.domain.as_slice());
        let want_hessian =
            !singleton
                && config.taylor_bounds
                && entry.domain.iter().zip(&self.root).all(|(&axis, &root)| {
                    relative_width(axis, root) <= config.taylor_width_fraction
                });
        let (mut box_value, gradient, hessian) = if let Some(sample) = known_sample {
            (sample.value, None, None)
        } else if want_hessian {
            if let Some(budget) = budget {
                budget.reserve()?;
            }
            self.progress.box_evaluations = self.progress.box_evaluations.saturating_add(1);
            self.progress.hessian_evaluations = self.progress.hessian_evaluations.saturating_add(1);
            let order = problem
                .enclose_with_hessian(&entry.domain, args)
                .map_err(GaneshError::Evaluation)?;
            let dimension = entry.domain.len();
            if order.value.is_empty()
                || order
                    .gradient
                    .as_ref()
                    .is_some_and(|g| g.len() != dimension || g.iter().any(|d| d.is_empty()))
                || order.hessian.as_ref().is_some_and(|h| {
                    order.gradient.is_none()
                        || h.len() != dimension * (dimension + 1) / 2
                        || h.iter().any(|d| d.is_empty())
                })
            {
                return Err(GaneshError::NumericalError(
                    "invalid second-order enclosure or derivative shape".into(),
                ));
            }
            if order.hessian.is_some() {
                self.progress.hessian_enclosures =
                    self.progress.hessian_enclosures.saturating_add(1);
            }
            (order.value, order.gradient, order.hessian)
        } else if !singleton && config.taylor_bounds {
            let (value, gradient) = Self::evaluate_gradient(
                problem,
                args,
                &entry.domain,
                budget,
                &mut self.progress.box_evaluations,
            )?;
            (value, gradient, None)
        } else {
            (
                Self::evaluate(
                    problem,
                    args,
                    &entry.domain,
                    budget,
                    if singleton {
                        &mut self.progress.singleton_evaluations
                    } else {
                        &mut self.progress.box_evaluations
                    },
                )?,
                None,
                None,
            )
        };
        if gradient.is_some() {
            self.progress.gradient_enclosures = self.progress.gradient_enclosures.saturating_add(1);
        }
        let viable = entry.lower.max(box_value.inf()) <= self.upper;
        let second_order = hessian.is_some() && viable;
        let midpoint_needed = !config.taylor_bounds
            || viable
                && (gradient.is_some()
                    || self
                        .progress
                        .best_sample
                        .as_ref()
                        .is_none_or(|best| box_value.sup() < best.value.sup()));
        let sample = if singleton {
            Some((entry.domain.clone(), box_value))
        } else if midpoint_needed {
            let point = entry.domain.midpoint().ok_or_else(|| {
                GaneshError::NumericalError("could not compute the search box midpoint".into())
            })?;
            let known = self
                .progress
                .best_sample
                .as_ref()
                .filter(|sample| sample.point.as_ref() == point.as_slice());
            let (value, point_gradient) = if second_order {
                Self::evaluate_gradient(
                    problem,
                    args,
                    &point,
                    budget,
                    &mut self.progress.singleton_evaluations,
                )?
            } else {
                let value = match known {
                    Some(sample) => sample.value,
                    None => Self::evaluate(
                        problem,
                        args,
                        &point,
                        budget,
                        &mut self.progress.singleton_evaluations,
                    )?,
                };
                (value, None)
            };
            if let Some(gradient) = &gradient {
                let centered = mean_value(&entry.domain, &point, gradient, value);
                box_value = box_value.intersection(centered);
                if box_value.is_empty() {
                    return Err(GaneshError::NumericalError(
                        "the centered and natural enclosures do not overlap".into(),
                    ));
                }
            }
            if let Some((hessian, point_gradient)) =
                hessian.as_deref().zip(point_gradient.as_deref())
            {
                let taylor = taylor_bound(&entry.domain, &point, value, point_gradient, hessian);
                if !taylor.is_empty() && taylor.inf() > box_value.inf() {
                    box_value = box_value.intersection(Interval::new(taylor.inf(), f64::INFINITY));
                    if box_value.is_empty() {
                        return Err(GaneshError::NumericalError(
                            "the Taylor and natural enclosures do not overlap".into(),
                        ));
                    }
                    self.progress.taylor_improvements =
                        self.progress.taylor_improvements.saturating_add(1);
                }
            }
            Some((point, value))
        } else {
            None
        };

        // Keep the parent queued until all of its enclosure calls succeed.
        let entry = PeekMut::pop(entry);
        let lower = entry.lower.max(box_value.inf());
        self.upper = self.upper.min(box_value.sup());
        let child_model = sample
            .as_ref()
            .zip(gradient.as_deref())
            .filter(|((_, value), _)| value.inf().is_finite() && value.sup().is_finite());
        if let Some((point, value)) = &sample {
            self.record_sample(point.clone(), *value, Some(&entry));
        }
        if lower <= self.upper {
            if let Some(children) = bisect_box(
                &entry.domain,
                &self.root,
                config.taylor_bounds,
                gradient.as_deref(),
            ) {
                let track_sample = self.best_sample_sequence == Some(entry.sequence);
                if track_sample {
                    self.best_sample_sequence = None;
                }
                for child in children {
                    let model_lower = child_model.map_or(lower, |((point, value), gradient)| {
                        let bound = mean_value(&child, point, gradient, *value);
                        if bound.is_empty() {
                            lower
                        } else {
                            lower.max(bound.inf())
                        }
                    });
                    if model_lower > self.upper {
                        self.progress.children_pruned =
                            self.progress.children_pruned.saturating_add(1);
                        continue;
                    }
                    if track_sample && self.best_sample_sequence.is_none() {
                        if let Some(sample) = &self.progress.best_sample {
                            if contains_point(&child, &sample.point) {
                                self.best_sample_sequence = Some(self.next_sequence);
                                self.progress.best_sample_box = Some(Arc::from(child.as_slice()));
                            }
                        }
                    }
                    self.push(child, model_lower);
                }
            } else {
                self.unresolved_lower = self.unresolved_lower.min(lower);
                self.terminal.push(PendingBox { lower, ..entry });
                self.progress.unresolved_boxes = self.progress.unresolved_boxes.saturating_add(1);
            }
        }
        self.update_minimum();
        self.progress.domain_steps = self.progress.domain_steps.saturating_add(1);
        Ok(true)
    }
}

fn seed_box(domain: &[Interval], point: &[f64]) -> GaneshResult<Vec<Interval>> {
    if point.len() != domain.len()
        || point
            .iter()
            .zip(domain)
            .any(|(&x, axis)| !x.is_finite() || x < axis.inf() || x > axis.sup())
    {
        return Err(GaneshError::ConfigError(
            "the seed must be a finite point inside the search box".into(),
        ));
    }
    Ok(point.iter().copied().map(Interval::singleton).collect())
}

fn mean_value(
    domain: &[Interval],
    center: &[Interval],
    gradient: &[Interval],
    value: Interval,
) -> Interval {
    domain
        .iter()
        .zip(center)
        .zip(gradient)
        .fold(value, |bound, ((&axis, &point), &slope)| {
            bound + slope * (axis - point)
        })
}

fn contains_point(domain: &[Interval], point: &[Interval]) -> bool {
    domain
        .iter()
        .zip(point)
        .all(|(axis, coordinate)| axis.inf() <= coordinate.inf() && coordinate.sup() <= axis.sup())
}

// Compute (sup - inf) / 2 without overflowing when the endpoints are far apart.
fn half_width(axis: Interval) -> f64 {
    axis.sup().midpoint(-axis.inf())
}

fn relative_width(axis: Interval, root: Interval) -> f64 {
    if axis.is_singleton() {
        0.0
    } else if root.wid().is_finite() {
        axis.wid() / root.wid()
    } else {
        half_width(axis) / half_width(root)
    }
}

fn taylor_bound(
    domain: &[Interval],
    point: &[Interval],
    value: Interval,
    gradient: &[Interval],
    hessian: &[Interval],
) -> Interval {
    let deltas: Vec<_> = domain
        .iter()
        .zip(point)
        .map(|(&axis, &center)| axis - center)
        .collect();
    let mut bound = value;
    let mut remaining = hessian;
    // Symmetry pairs the off-diagonal terms, so only diagonals carry a factor of one half.
    for (i, &delta) in deltas.iter().enumerate() {
        let (row, rest) = remaining.split_at(deltas.len() - i);
        remaining = rest;
        bound += gradient[i] * delta + row[0] * delta.sqr() * 0.5;
        for (&other, &mixed) in deltas[i + 1..].iter().zip(&row[1..]) {
            bound += mixed * delta * other;
        }
    }
    bound
}

fn bisect_box(
    domain: &[Interval],
    root: &[Interval],
    taylor: bool,
    gradient: Option<&[Interval]>,
) -> Option<[Vec<Interval>; 2]> {
    let gradient = gradient.filter(|gradient| {
        gradient
            .iter()
            .all(|g| g.inf().is_finite() && g.sup().is_finite())
            && gradient.iter().any(|g| *g != Interval::ZERO)
    });
    let mut best = None;
    for (i, (&axis, &original)) in domain.iter().zip(root).enumerate() {
        let Some(split) = Bisect::bisect(&axis) else {
            continue;
        };
        let log_width = |w: Interval| {
            let width = w.wid();
            if width.is_finite() {
                width.log2()
            } else {
                half_width(w).log2() + 1.0
            }
        };
        let score = match (taylor, gradient) {
            (false, _) => axis.wid(),
            (true, Some(gradient)) => log_width(axis) + gradient[i].abs().sup().log2(),
            (true, None) => log_width(axis) - log_width(original),
        };
        if best.as_ref().is_none_or(|&(_, _, current)| score > current) {
            best = Some((i, split, score));
        }
    }
    let (i, (a, b), _) = best?;
    let mut left = domain.to_vec();
    let mut right = left.clone();
    left[i] = a;
    right[i] = b;
    Some([left, right])
}

/// An in-memory checkpoint of a certified search.
#[derive(Clone, Debug)]
pub struct CertifiedCheckpoint {
    search: Option<Arc<SearchState>>,
    next_step: usize,
    replacement_seed: Option<Vec<Interval>>,
}

impl CertifiedCheckpoint {
    /// Original parameter box of the search, when initialized.
    pub fn domain(&self) -> Option<&[Interval]> {
        self.search.as_ref().map(|search| search.root.as_slice())
    }

    /// Verify a candidate at the start of the resumed run.
    ///
    /// The singleton call counts against the resumed budget. The incumbent
    /// and existing bounds remain valid until the candidate is verified.
    ///
    /// # Errors
    /// Returns a configuration error for an uninitialized search or a point
    /// outside the original domain.
    pub fn with_seed_point(mut self, point: &[f64]) -> GaneshResult<Self> {
        let domain = self.domain().ok_or_else(|| {
            GaneshError::ConfigError("the certified checkpoint has no initialized search".into())
        })?;
        self.replacement_seed = Some(seed_box(domain, point)?);
        Ok(self)
    }
}

/// A certified minimizer for finite parameter boxes.
///
/// You can run the minimizer with [`Algorithm::process`] by passing a [`CertifiedConfig`] and
/// `()` as the initial state. Each step processes one domain, so [`MaxSteps`] limits the number
/// of domains processed, while [`CertifiedConfig::with_max_evaluations`] limits enclosure calls
/// for the run.
///
/// The enclosure of the global minimum and the enclosure at the best sampled point can have
/// different upper bounds. [`StopReason::Converged`] certifies the requested absolute gap in
/// objective units, while a budget stop or [`StopReason::SearchExhausted`] may leave a wider
/// enclosure.
///
/// # References
///
/// - [Skelboe (1974)](https://doi.org/10.1007/BF01933121) — Interval subdivision.
/// - [Moore (1976)](https://doi.org/10.1007/BF02241975) — Multivariate interval range search.
/// - [Caprani and Madsen (1980)](https://doi.org/10.1007/BF02259640) — Mean-value interval enclosures.
/// - [Hansen (1980), §§3 and 7](https://doi.org/10.1007/BF01396702) — Interval Taylor expansion and objective cutoffs.
/// - [Rall (1983)](https://doi.org/10.1137/0514019) — Outward-rounded mean-value and Taylor forms.
/// - [Csendes and Ratz (1997), Rule C](https://doi.org/10.1137/S0036142995281528) — Derivative-weighted split selection.
#[derive(Debug, Default)]
pub struct CertifiedMinimizer {
    search: Option<Arc<SearchState>>,
    budget: Option<EvaluationBudget>,
}

impl CertifiedMinimizer {
    /// The checkpoint captures the current frontier, counters, and bounds, even if the run
    /// ended with a budget stop or an objective error. When you resume with
    /// [`CheckpointableAlgorithm::process_from_checkpoint`], the solver reuses completed work
    /// and retries any interrupted box. The proof remains valid when the objective and user data
    /// are the same as in the original run.
    ///
    /// # Errors
    /// Returns a configuration error if no search has been initialized.
    pub fn save_checkpoint(&self) -> GaneshResult<CertifiedCheckpoint> {
        let search = self.search.as_ref().ok_or_else(|| {
            GaneshError::ConfigError("the certified search has not been initialized".into())
        })?;
        Ok(CertifiedCheckpoint {
            search: Some(Arc::clone(search)),
            next_step: search.progress.domain_steps,
            replacement_seed: None,
        })
    }

    fn start_run(&mut self, search: Arc<SearchState>, config: &CertifiedConfig) -> CertifiedStatus {
        let status = CertifiedStatus {
            message: StatusMessage::default().set_initialized(),
            progress: search.progress.clone(),
            viable_boxes: Vec::new(),
        };
        self.search = Some(search);
        self.budget = config.max_evaluations.map(EvaluationBudget::new);
        status
    }
}

impl<P, U, E> Algorithm<P, CertifiedStatus, U, GaneshError<E>> for CertifiedMinimizer
where
    P: EnclosureObjective<U, E>,
{
    type Summary = CertifiedStatus;
    type Config = CertifiedConfig;
    type Init = ();

    fn initialize(
        &mut self,
        _: &P,
        status: &mut CertifiedStatus,
        _: &U,
        _: &(),
        config: &CertifiedConfig,
    ) -> GaneshResult<(), E> {
        *status = self.start_run(Arc::new(SearchState::new(config)), config);
        Ok(())
    }

    fn step(
        &mut self,
        _: usize,
        problem: &P,
        status: &mut CertifiedStatus,
        args: &U,
        config: &CertifiedConfig,
    ) -> GaneshResult<(), E> {
        let search = self.search.as_mut().ok_or_else(|| {
            GaneshError::ConfigError("the certified search has not been initialized".into())
        })?;
        let search = Arc::make_mut(search);
        let result = search.step(problem, args, self.budget.as_ref(), config);
        status.progress = search.progress.clone();
        match result {
            Ok(true) => status.message.step(),
            Ok(false) => {}
            Err(GaneshError::EvaluationLimit { limit }) => {
                status.message.stop_at_evaluation_limit(limit)
            }
            Err(error) => return Err(error),
        }
        Ok(())
    }

    fn check_termination(
        &self,
        status: &mut CertifiedStatus,
        config: &CertifiedConfig,
    ) -> ControlFlow<()> {
        if self
            .search
            .as_ref()
            .is_some_and(|search| search.seed_point.is_some())
        {
            return ControlFlow::Continue(());
        }
        if status
            .progress
            .minimum
            .is_some_and(|value| value.wid() <= config.absolute_tolerance)
        {
            status
                .message
                .succeed_with_message("Certified objective gap");
        } else if status.progress.pending_boxes == 0 {
            status
                .message
                .custom("Search exhausted at binary64 precision");
            status.message.set_stop_reason(StopReason::SearchExhausted);
        } else {
            return ControlFlow::Continue(());
        }
        ControlFlow::Break(())
    }

    fn summarize(
        &self,
        _: usize,
        _: &P,
        status: &CertifiedStatus,
        _: &U,
        _: &(),
        _: &CertifiedConfig,
    ) -> GaneshResult<Self::Summary, E> {
        let mut summary = status.clone();
        if let Some(search) = &self.search {
            let mut boxes: Vec<_> = search
                .pending
                .iter()
                .chain(&search.terminal)
                .filter(|entry| entry.lower <= search.upper)
                .collect();
            boxes.sort_unstable_by(|a, b| b.cmp(a));
            summary.viable_boxes = boxes
                .into_iter()
                .map(|entry| CertifiedBox {
                    bounds: Arc::from(entry.domain.as_slice()),
                    lower_bound: entry.lower,
                })
                .collect();
        }
        Ok(summary)
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn default_callbacks() -> Callbacks<Self, P, CertifiedStatus, U, GaneshError<E>, CertifiedConfig>
    {
        Callbacks::empty().with_terminator(MaxSteps::default())
    }
}

impl<P, U, E> CheckpointableAlgorithm<P, CertifiedStatus, U, GaneshError<E>> for CertifiedMinimizer
where
    P: EnclosureObjective<U, E>,
{
    type Checkpoint = CertifiedCheckpoint;

    fn checkpoint(&self, _: &CertifiedStatus, next_step: usize) -> CertifiedCheckpoint {
        CertifiedCheckpoint {
            search: self.search.clone(),
            next_step,
            replacement_seed: None,
        }
    }

    fn restore(
        &mut self,
        checkpoint: &CertifiedCheckpoint,
        config: &CertifiedConfig,
    ) -> GaneshResult<(CertifiedStatus, usize)> {
        let search = checkpoint.search.as_ref().ok_or_else(|| {
            GaneshError::ConfigError("the certified checkpoint has no initialized search".into())
        })?;
        if search.root != config.domain {
            return Err(GaneshError::ConfigError(
                "certified checkpoint bounds differ from the run configuration".into(),
            ));
        }
        if checkpoint.next_step != search.progress.domain_steps {
            return Err(GaneshError::ConfigError(
                "certified checkpoint step does not match completed work".into(),
            ));
        }
        let mut search = Arc::clone(search);
        if let Some(point) = &checkpoint.replacement_seed {
            Arc::make_mut(&mut search).seed_point = Some(point.clone());
        }
        Ok((self.start_run(search, config), checkpoint.next_step))
    }
}

#[cfg(test)]
mod tests {
    use super::{bisect_box, relative_width, Interval, IntervalOps};

    #[test]
    fn taylor_search_distinguishes_axes_even_when_both_widths_overflow() {
        let max = f64::MAX;
        let shorter = Interval::new(-max, max * 0.5);
        let longer = Interval::new(-max, max);
        let domain = [shorter, longer];
        assert!((relative_width(shorter, longer) - 0.75).abs() < f64::EPSILON);
        assert_eq!(
            bisect_box(&domain, &domain, true, Some(&[Interval::ONE; 2])),
            Some([
                vec![shorter, Interval::new(-max, 0.0)],
                vec![shorter, Interval::new(0.0, max)],
            ])
        );
    }
}
