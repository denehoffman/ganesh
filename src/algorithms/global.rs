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
        })
    }

    /// Limit objective calls in the next fresh or resumed run. A zero limit permits no calls.
    pub const fn with_max_evaluations(mut self, limit: usize) -> Self {
        self.max_evaluations = Some(limit);
        self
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
}

/// Callback status and final summary returned by [`CertifiedMinimizer`].
#[derive(Clone, Debug, Default)]
pub struct CertifiedStatus {
    /// Current status and, at the end of a run, its stop reason and completed steps.
    pub message: StatusMessage,
    /// Certified bounds, sample, and work counts.
    pub progress: CertifiedProgress,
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
    progress: CertifiedProgress,
}

impl SearchState {
    fn new(root: &[Interval]) -> Self {
        let mut search = Self {
            root: root.to_vec(),
            pending: BinaryHeap::new(),
            next_sequence: 0,
            upper: f64::INFINITY,
            unresolved_lower: f64::INFINITY,
            progress: CertifiedProgress {
                pending_boxes: 1,
                ..Default::default()
            },
        };
        search.push(root.to_vec(), f64::NEG_INFINITY);
        search
    }

    fn push(&mut self, domain: Vec<Interval>, lower: f64) {
        self.pending.push(PendingBox {
            domain,
            lower,
            sequence: self.next_sequence,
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

    fn step<P, U, E>(
        &mut self,
        problem: &P,
        args: &U,
        budget: Option<&EvaluationBudget>,
    ) -> GaneshResult<bool, E>
    where
        P: EnclosureObjective<U, E>,
    {
        let Some(entry) = self.pending.peek_mut() else {
            return Ok(false);
        };
        let singleton = Bisect::is_singleton(&entry.domain);
        let box_value = Self::evaluate(
            problem,
            args,
            &entry.domain,
            budget,
            if singleton {
                &mut self.progress.singleton_evaluations
            } else {
                &mut self.progress.box_evaluations
            },
        )?;
        let sample = if singleton {
            Some((entry.domain.clone(), box_value))
        } else if let Some(point) = entry.domain.midpoint() {
            let value = Self::evaluate(
                problem,
                args,
                &point,
                budget,
                &mut self.progress.singleton_evaluations,
            )?;
            Some((point, value))
        } else {
            None
        };

        // Keep this box and its inherited lower bound queued until all of its calls succeed.
        let entry = PeekMut::pop(entry);
        let lower = entry.lower.max(box_value.inf());
        self.upper = self.upper.min(box_value.sup());
        if let Some((point, value)) = sample {
            self.upper = self.upper.min(value.sup());
            if self
                .progress
                .best_sample
                .as_ref()
                .is_none_or(|best| value.sup() < best.value.sup())
            {
                self.progress.best_sample = Some(CertifiedSample {
                    point: point.into(),
                    value,
                });
            }
        }
        if lower <= self.upper {
            if let Some((left, right)) = entry.domain.bisect() {
                self.push(left, lower);
                self.push(right, lower);
            } else {
                self.unresolved_lower = self.unresolved_lower.min(lower);
                self.progress.unresolved_boxes = self.progress.unresolved_boxes.saturating_add(1);
            }
        }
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
        self.progress.domain_steps = self.progress.domain_steps.saturating_add(1);
        Ok(true)
    }
}

/// An in-memory checkpoint of a certified search.
#[derive(Clone, Debug)]
pub struct CertifiedCheckpoint {
    search: Option<Arc<SearchState>>,
    next_step: usize,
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
        })
    }

    fn start_run(&mut self, search: Arc<SearchState>, config: &CertifiedConfig) -> CertifiedStatus {
        let status = CertifiedStatus {
            message: StatusMessage::default().set_initialized(),
            progress: search.progress.clone(),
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
        *status = self.start_run(Arc::new(SearchState::new(&config.domain)), config);
        Ok(())
    }

    fn step(
        &mut self,
        _: usize,
        problem: &P,
        status: &mut CertifiedStatus,
        args: &U,
        _: &CertifiedConfig,
    ) -> GaneshResult<(), E> {
        let search = self.search.as_mut().ok_or_else(|| {
            GaneshError::ConfigError("the certified search has not been initialized".into())
        })?;
        let search = Arc::make_mut(search);
        let result = search.step(problem, args, self.budget.as_ref());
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
        Ok(status.clone())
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
        Ok((
            self.start_run(Arc::clone(search), config),
            checkpoint.next_step,
        ))
    }
}
