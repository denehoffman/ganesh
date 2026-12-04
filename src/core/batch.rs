use std::sync::Arc;

use crate::{
    algorithms::gradient_free::GradientFreeStatus,
    core::{EvalCounts, EvaluationBudget},
    error::{GaneshError, GaneshResult},
    traits::{
        batch::batch_candidates, AskTell, BatchCostFunction, BatchScore, CandidateBatch, Status,
        Transform, TransformedProblem,
    },
    LinearAlgebra, RealScalar, Vector,
};

use super::MinimizationSummary;

#[derive(Clone, Debug, Default)]
pub struct BatchEvaluator {
    next_generation: usize,
    budget: Option<Arc<EvaluationBudget>>,
}

impl BatchEvaluator {
    pub fn set_budget(&mut self, budget: Arc<EvaluationBudget>) {
        self.budget = Some(budget);
    }

    fn reserve(&mut self, size: usize, evals: &mut EvalCounts) -> GaneshResult<usize> {
        let generation = self.next_generation;
        let next_generation = generation
            .checked_add(1)
            .ok_or_else(|| GaneshError::ConfigError("batch generation ID exhausted".into()))?;
        if let Some(budget) = &self.budget {
            budget.reserve_batch(size)?;
        }
        self.next_generation = next_generation;
        evals.record_many_f(size);
        Ok(generation)
    }
}

fn order_scores<T: RealScalar>(
    generation: usize,
    size: usize,
    scores: &[BatchScore<T>],
) -> GaneshResult<Vec<T>> {
    if scores.len() != size {
        return Err(GaneshError::ConfigError(format!(
            "generation {generation} expected {size} scores, received {}",
            scores.len(),
        )));
    }
    let mut ordered = vec![None; size];
    for score in scores {
        let id = score.id;
        let Some(slot) = ordered
            .get_mut(id.index)
            .filter(|_| id.generation == generation)
        else {
            return Err(GaneshError::ConfigError(format!(
                "unexpected candidate {id:?} in generation {generation}"
            )));
        };
        if slot.replace(score.fx).is_some() {
            return Err(GaneshError::ConfigError(format!(
                "duplicate score for candidate {id:?}"
            )));
        }
    }
    // Exactly `size` distinct, in-range IDs have filled the slots.
    Ok(ordered.into_iter().flatten().collect())
}

pub struct Proposal<T: RealScalar, B: LinearAlgebra<T>, D> {
    pub points: Vec<Vector<T, B>>,
    pub data: D,
}

type BatchProposal<T, B, A> = Proposal<T, B, <A as BatchSearch<T, B>>::Data>;

pub struct PendingBatch<T: RealScalar, B: LinearAlgebra<T>, A: BatchSearch<T, B>> {
    generation: usize,
    proposal: BatchProposal<T, B, A>,
}

pub trait BatchSearch<T: RealScalar, B: LinearAlgebra<T>>: Sized {
    type Config;
    type Data;

    fn evaluator(&mut self) -> &mut BatchEvaluator;
    fn transform(config: &Self::Config) -> Option<&dyn Transform<T, B>>;
    fn parameter_names(config: &Self::Config) -> Option<&[String]>;

    fn propose_initial(
        &self,
        position: Vector<T, B>,
        config: &Self::Config,
    ) -> BatchProposal<T, B, Self>;

    fn propose_next(
        &self,
        status: &mut GradientFreeStatus<T, B>,
        config: &Self::Config,
    ) -> GaneshResult<Option<BatchProposal<T, B, Self>>>;

    fn accept(
        &mut self,
        proposal: BatchProposal<T, B, Self>,
        values: Vec<T>,
        initial: Option<&Vector<T, B>>,
        status: &mut GradientFreeStatus<T, B>,
        config: &Self::Config,
    ) -> GaneshResult<()>;

    fn prepare_batch(
        &mut self,
        initial: Option<&Vector<T, B>>,
        status: &mut GradientFreeStatus<T, B>,
        config: &Self::Config,
    ) -> GaneshResult<Option<PendingBatch<T, B, Self>>> {
        let proposal = if let Some(initial) = initial {
            let transformed = TransformedProblem::new(&(), Self::transform(config));
            match transformed.initial_position(initial) {
                Ok(position) => self.propose_initial(position, config),
                Err(error) => {
                    status.reject_initial_geometry(initial, error);
                    return Ok(None);
                }
            }
        } else {
            let Some(proposal) = self.propose_next(status, config)? else {
                return Ok(None);
            };
            proposal
        };
        match self
            .evaluator()
            .reserve(proposal.points.len(), &mut status.evals)
        {
            Err(GaneshError::EvaluationLimit { limit }) if initial.is_none() => {
                status.message.stop_at_evaluation_limit(limit);
                Ok(None)
            }
            result => result.map(|generation| {
                Some(PendingBatch {
                    generation,
                    proposal,
                })
            }),
        }
    }

    fn run_batch<P, U, E>(
        &mut self,
        problem: &P,
        args: &U,
        initial: Option<&Vector<T, B>>,
        status: &mut GradientFreeStatus<T, B>,
        config: &Self::Config,
    ) -> GaneshResult<(), E>
    where
        P: BatchCostFunction<T, B, U, E>,
    {
        let Some(PendingBatch {
            generation,
            proposal,
        }) = self
            .prepare_batch(initial, status, config)
            .map_err(GaneshError::with_evaluation_error)?
        else {
            return Ok(());
        };
        let size = proposal.points.len();
        let external = Self::transform(config).map(|transform| {
            proposal
                .points
                .iter()
                .map(|point| transform.to_external(point))
                .collect::<Vec<_>>()
        });
        let request: Vec<_> =
            batch_candidates(generation, external.as_deref().unwrap_or(&proposal.points)).collect();
        let scores = problem
            .evaluate_batch(&request, args)
            .map_err(GaneshError::Evaluation)?;
        let values =
            order_scores(generation, size, &scores).map_err(GaneshError::with_evaluation_error)?;
        self.accept(proposal, values, initial, status, config)
            .map_err(GaneshError::with_evaluation_error)
    }
}

pub struct BatchRun<'a, T: RealScalar, B: LinearAlgebra<T>, A: BatchSearch<T, B>> {
    solver: &'a mut A,
    initial: Vector<T, B>,
    config: A::Config,
    status: GradientFreeStatus<T, B>,
    pending: Option<PendingBatch<T, B, A>>,
    initialized: bool,
    completed_steps: usize,
}

impl<'a, T: RealScalar, B: LinearAlgebra<T>, A: BatchSearch<T, B>> BatchRun<'a, T, B, A> {
    pub fn new(solver: &'a mut A, initial: Vector<T, B>, config: A::Config) -> Self {
        Self {
            solver,
            initial,
            config,
            status: GradientFreeStatus::default(),
            pending: None,
            initialized: false,
            completed_steps: 0,
        }
    }
}

impl<T: RealScalar, B: LinearAlgebra<T>, A: BatchSearch<T, B>> AskTell<T, B>
    for BatchRun<'_, T, B, A>
{
    fn ask(&mut self) -> GaneshResult<Option<CandidateBatch<T, B>>> {
        if self.pending.is_some() {
            return Err(GaneshError::ConfigError(
                "a batch is already pending".into(),
            ));
        }
        if self.status.message.stops_minimization() {
            return Ok(None);
        }
        let initial = (!self.initialized).then_some(&self.initial);
        let Some(pending) = self
            .solver
            .prepare_batch(initial, &mut self.status, &self.config)?
        else {
            self.status
                .message
                .record_completed_steps(self.completed_steps);
            return Ok(None);
        };
        let transformed = TransformedProblem::new(&(), A::transform(&self.config));
        let points = pending
            .proposal
            .points
            .iter()
            .map(|point| transformed.to_external(point))
            .collect();
        let batch = CandidateBatch::new(pending.generation, points);
        self.pending = Some(pending);
        Ok(Some(batch))
    }

    fn tell(&mut self, scores: &[BatchScore<T>]) -> GaneshResult<()> {
        let pending = self
            .pending
            .take()
            .ok_or_else(|| GaneshError::ConfigError("no batch is pending".into()))?;
        let values = match order_scores(pending.generation, pending.proposal.points.len(), scores) {
            Ok(values) => values,
            Err(error) => {
                self.pending = Some(pending);
                return Err(error);
            }
        };
        let initial = (!self.initialized).then_some(&self.initial);
        self.solver.accept(
            pending.proposal,
            values,
            initial,
            &mut self.status,
            &self.config,
        )?;
        if self.status.check_invariants().is_continue() && self.initialized {
            self.completed_steps = self.completed_steps.saturating_add(1);
        }
        self.initialized = true;
        self.status
            .message
            .record_completed_steps(self.completed_steps);
        Ok(())
    }

    fn discard(&mut self) -> bool {
        self.pending.take().is_some()
    }

    fn status(&self) -> &GradientFreeStatus<T, B> {
        &self.status
    }

    fn summary(&self) -> Option<MinimizationSummary<T, B>> {
        self.initialized.then(|| {
            self.status.to_summary(
                &self.initial,
                A::parameter_names(&self.config),
                A::transform(&self.config),
            )
        })
    }
}
