use std::sync::Arc;

use crate::{
    core::{EvalCounts, EvaluationBudget},
    error::{GaneshError, GaneshResult},
    traits::{BatchCandidate, BatchCandidateId, BatchCostFunction, Transform},
    LinearAlgebra, RealScalar, Vector,
};

#[derive(Clone, Debug, Default)]
pub struct BatchEvaluator {
    next_generation: usize,
    budget: Option<Arc<EvaluationBudget>>,
}

impl BatchEvaluator {
    pub fn set_budget(&mut self, budget: Arc<EvaluationBudget>) {
        self.budget = Some(budget);
    }

    pub fn score<P, U, E, T, B>(
        &mut self,
        problem: &P,
        args: &U,
        points: &[Vector<T, B>],
        transform: Option<&dyn Transform<T, B>>,
        evals: &mut EvalCounts,
    ) -> GaneshResult<Vec<T>, E>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
        P: BatchCostFunction<T, B, U, E>,
    {
        let generation = self.next_generation;
        let next_generation = generation
            .checked_add(1)
            .ok_or_else(|| GaneshError::ConfigError("batch generation ID exhausted".into()))?;
        if let Some(budget) = &self.budget {
            budget.reserve_batch(points.len())?;
        }
        let external = transform.map(|transform| {
            points
                .iter()
                .map(|point| transform.to_external(point))
                .collect::<Vec<_>>()
        });
        let request: Vec<_> = external
            .as_deref()
            .unwrap_or(points)
            .iter()
            .enumerate()
            .map(|(index, x)| BatchCandidate {
                id: BatchCandidateId { generation, index },
                x,
            })
            .collect();
        self.next_generation = next_generation;
        evals.record_many_f(request.len());
        let scores = problem
            .evaluate_batch(&request, args)
            .map_err(GaneshError::Evaluation)?;
        if scores.len() != request.len() {
            return Err(GaneshError::ConfigError(format!(
                "generation {generation} expected {} scores, received {}",
                request.len(),
                scores.len(),
            )));
        }

        let mut ordered = vec![None; scores.len()];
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
        ordered
            .into_iter()
            .enumerate()
            .map(|(index, score)| {
                score.ok_or_else(|| {
                    GaneshError::ConfigError(format!(
                        "missing score for candidate {index} in generation {generation}"
                    ))
                })
            })
            .collect()
    }
}
