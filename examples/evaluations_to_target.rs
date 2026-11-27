//! A seeded benchmark that reports one CSV row per solver and problem instance.

use std::{cell::Cell, time::Instant};

use ganesh::{
    algorithms::{
        gradient::{LBFGSBConfig, LBFGSBErrorMode, TrustRegion, TrustRegionGTerminator, LBFGSB},
        gradient_free::{DifferentialEvolution, NelderMead, CMAES},
    },
    core::{Callbacks, MaxSteps, MinimizationSummary},
    test_functions::{Rastrigin, Rosenbrock},
    traits::{Algorithm, CostFunction, Gradient, StatusType},
    NalgebraProvider, Vector,
};

const TARGET: f64 = 1e-6;

#[derive(Debug)]
struct BudgetExhausted;

struct Measured<P> {
    problem: P,
    budget: usize,
    value_calls: Cell<usize>,
    gradient_calls: Cell<usize>,
    best_value: Cell<f64>,
    first_hit: Cell<Option<usize>>,
}

impl<P> Measured<P> {
    fn new(problem: P, budget: usize) -> Self {
        Self {
            problem,
            budget,
            value_calls: Cell::new(0),
            gradient_calls: Cell::new(0),
            best_value: Cell::new(f64::INFINITY),
            first_hit: Cell::new(None),
        }
    }
}

impl<P: CostFunction> CostFunction<f64, NalgebraProvider, (), BudgetExhausted> for Measured<P> {
    fn evaluate(&self, x: &Vector, args: &()) -> Result<f64, BudgetExhausted> {
        let previous_calls = self.value_calls.get();
        if previous_calls == self.budget {
            return Err(BudgetExhausted);
        }
        let calls = previous_calls + 1;
        self.value_calls.set(calls);
        let value = self.problem.evaluate(x, args).unwrap();
        if value.is_finite() {
            self.best_value.set(self.best_value.get().min(value));
            if value <= TARGET && self.first_hit.get().is_none() {
                self.first_hit.set(Some(calls));
            }
        }
        Ok(value)
    }
}

impl<P: Gradient> Gradient<f64, NalgebraProvider, (), BudgetExhausted> for Measured<P> {
    fn gradient(&self, x: &Vector, args: &()) -> Result<Vector, BudgetExhausted> {
        self.gradient_calls.set(self.gradient_calls.get() + 1);
        Ok(self.problem.gradient(x, args).unwrap())
    }
}

struct Case {
    name: &'static str,
    dimension: usize,
    seed: u64,
    budget: usize,
}

impl Case {
    fn initial(&self) -> Vector {
        let mut rng = fastrand::Rng::with_seed(self.seed);
        Vector::from_vec((0..self.dimension).map(|_| 6.0 * rng.f64() - 3.0).collect())
    }

    fn measure<P>(
        &self,
        solver: &str,
        problem: P,
        run: impl FnOnce(&Measured<P>, Vector) -> Result<MinimizationSummary, BudgetExhausted>,
    ) {
        let measured = Measured::new(problem, self.budget);
        let initial = self.initial();
        let start = Instant::now();
        let result = run(&measured, initial);
        let elapsed_ns = start.elapsed().as_nanos();
        let stop = match result {
            Err(BudgetExhausted) => "value_budget",
            Ok(summary) => match summary.message.status_type {
                StatusType::Success => "converged",
                StatusType::Failed => "failed",
                _ => "solver_stop",
            },
        };
        let first_hit = measured
            .first_hit
            .get()
            .map_or_else(String::new, |n| n.to_string());
        println!(
            "{},{},{},{solver},{},{TARGET},{},{},{first_hit},{},{stop},{elapsed_ns}",
            self.name,
            self.dimension,
            self.seed,
            self.budget,
            measured.value_calls.get(),
            measured.gradient_calls.get(),
            measured.best_value.get(),
        );
    }

    fn measure_derivative_free<P: CostFunction>(&self, problem: impl Fn() -> P) {
        self.measure("nelder_mead", problem(), |p, x| {
            NelderMead::default().process(
                p,
                &(),
                x,
                Default::default(),
                Callbacks::empty().with_terminator(MaxSteps(self.budget)),
            )
        });
        self.measure("differential_evolution", problem(), |p, x| {
            DifferentialEvolution::new(Some(self.seed)).process(
                p,
                &(),
                x,
                Default::default(),
                Callbacks::empty().with_terminator(MaxSteps(self.budget)),
            )
        });
        self.measure("cmaes", problem(), |p, x| {
            CMAES::new(Some(self.seed)).process(
                p,
                &(),
                x,
                Default::default(),
                Callbacks::empty().with_terminator(MaxSteps(self.budget)),
            )
        });
    }
}

fn main() {
    let smoke = std::env::args().any(|arg| arg == "--smoke");
    let (dimensions, seeds, budget): (&[_], &[_], _) = if smoke {
        (&[2], &[7], 80)
    } else {
        (&[2, 8], &[7, 42, 2026], 4_000)
    };
    println!(
        "problem,dimension,seed,solver,value_budget,target,value_calls,gradient_calls,\
         first_hit,best_value,stop,elapsed_ns"
    );
    for &dimension in dimensions {
        for &seed in seeds {
            let mut case = Case {
                name: "rosenbrock",
                dimension,
                seed,
                budget,
            };
            case.measure_derivative_free(|| Rosenbrock { n: dimension });
            case.measure("lbfgsb", Rosenbrock { n: dimension }, |p, x| {
                let config = LBFGSBConfig::<f64>::default().with_error_mode(LBFGSBErrorMode::Skip);
                LBFGSB::<f64>::default().process(
                    p,
                    &(),
                    x,
                    config,
                    Callbacks::empty().with_terminator(MaxSteps(budget)),
                )
            });
            case.measure("trust_region", Rosenbrock { n: dimension }, |p, x| {
                TrustRegion::<f64>::default().process(
                    p,
                    &(),
                    x,
                    Default::default(),
                    Callbacks::empty()
                        .with_terminator(TrustRegionGTerminator::default())
                        .with_terminator(MaxSteps(budget)),
                )
            });
            case.name = "rastrigin";
            case.measure_derivative_free(|| Rastrigin { n: dimension });
        }
    }
}
