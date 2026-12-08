use std::{cell::RefCell, env, fmt, io, io::Write, time::Instant};

use ganesh::{
    algorithms::{
        gradient::{LBFGSBConfig, LBFGSBErrorMode, TrustRegion, LBFGSB},
        gradient_free::{DifferentialEvolution, NelderMead, CMAES},
    },
    core::{MaxSteps, MinimizationSummary},
    traits::{Algorithm, CostFunction, Gradient, StatusType},
    NalgebraProvider, Vector,
};

mod reference;
use reference::{Problem, Suite};

const DIMENSIONS: [usize; 6] = [2, 3, 5, 10, 20, 40];
const TARGETS: [f64; 4] = [10.0, 0.1, 1e-3, 1e-8];
const DEFAULT_SEED: u64 = 7;
const HEADER: &str =
    "coco_version,problem,function,dimension,instance,solver,seed,budget,value_calls,\
                      hit_10,hit_0_1,hit_1e_3,hit_1e_8,best_gap,returned_gap,stop,detail,elapsed_ns";

#[derive(Clone, Copy, Debug)]
struct Case {
    function: usize,
    dimension: usize,
    instance: usize,
}

impl Case {
    fn problem(self, suite: &mut Suite) -> Problem<'_> {
        suite
            .problem(self.function, self.dimension, self.instance)
            .unwrap_or_else(|| panic!("COCO is missing {self:?}"))
    }
}

fn cases(dimensions: &[usize], instances: usize) -> impl Iterator<Item = Case> + '_ {
    dimensions.iter().flat_map(move |&dimension| {
        (1..=24).flat_map(move |function| {
            (1..=instances).map(move |instance| Case {
                function,
                dimension,
                instance,
            })
        })
    })
}

#[derive(Clone, Copy, Debug)]
enum EvaluationError {
    ValueBudget,
    NonfinitePoint,
    NonfiniteValue { value: f64, max_abs_coordinate: f64 },
}

struct Measurements<'suite> {
    problem: Problem<'suite>,
    calls: usize,
    best_gap: f64,
    first_hits: [Option<usize>; TARGETS.len()],
}

struct Objective<'suite> {
    measurements: RefCell<Measurements<'suite>>,
    optimum: f64,
    budget: usize,
    recover_nonfinite_trials: bool,
}

impl CostFunction<f64, NalgebraProvider, (), EvaluationError> for Objective<'_> {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, EvaluationError> {
        let mut data = self.measurements.borrow_mut();
        if data.calls == self.budget {
            return Err(EvaluationError::ValueBudget);
        }
        let x = x.as_slice().expect("nalgebra vectors are contiguous");
        if !x.iter().all(|value| value.is_finite()) {
            return Err(EvaluationError::NonfinitePoint);
        }

        let value = data.problem.evaluate(x);
        data.calls += 1;
        if !value.is_finite() {
            let max_abs_coordinate = x
                .iter()
                .map(|coordinate| coordinate.abs())
                .fold(0.0, f64::max);
            return Err(EvaluationError::NonfiniteValue {
                value,
                max_abs_coordinate,
            });
        }
        let gap = value - self.optimum;
        data.best_gap = data.best_gap.min(gap);
        let calls = data.calls;
        for (target, hit) in TARGETS.iter().zip(&mut data.first_hits) {
            if gap <= *target {
                hit.get_or_insert(calls);
            }
        }
        Ok(value)
    }

    fn is_recoverable_trial_error(&self, error: &EvaluationError) -> bool {
        self.recover_nonfinite_trials && matches!(error, EvaluationError::NonfiniteValue { .. })
    }
}

impl Gradient<f64, NalgebraProvider, (), EvaluationError> for Objective<'_> {}

#[derive(Clone, Copy, Debug)]
enum Solver {
    NelderMead,
    DifferentialEvolution,
    Cmaes,
    Lbfgsb,
    TrustRegion,
}

impl Solver {
    const ALL: [Self; 5] = [
        Self::NelderMead,
        Self::DifferentialEvolution,
        Self::Cmaes,
        Self::Lbfgsb,
        Self::TrustRegion,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::NelderMead => "nelder-mead",
            Self::DifferentialEvolution => "differential-evolution",
            Self::Cmaes => "cmaes",
            Self::Lbfgsb => "lbfgsb",
            Self::TrustRegion => "trust-region",
        }
    }

    const fn is_stochastic(self) -> bool {
        matches!(self, Self::DifferentialEvolution | Self::Cmaes)
    }

    fn solve(
        self,
        objective: &Objective<'_>,
        initial: Vector,
        seed: u64,
    ) -> Result<MinimizationSummary, EvaluationError> {
        let limit = MaxSteps(objective.budget);
        match self {
            Self::NelderMead => NelderMead::default().process(
                objective,
                &(),
                initial,
                Default::default(),
                NelderMead::default_callbacks().with_terminator(limit),
            ),
            Self::DifferentialEvolution => DifferentialEvolution::new(Some(seed)).process(
                objective,
                &(),
                initial,
                Default::default(),
                DifferentialEvolution::default_callbacks().with_terminator(limit),
            ),
            Self::Cmaes => CMAES::new(Some(seed)).process(
                objective,
                &(),
                initial,
                Default::default(),
                CMAES::default_callbacks().with_terminator(limit),
            ),
            Self::Lbfgsb => LBFGSB::<f64>::default().process(
                objective,
                &(),
                initial,
                LBFGSBConfig::<f64>::default().with_error_mode(LBFGSBErrorMode::Skip),
                LBFGSB::<f64>::default_callbacks().with_terminator(limit),
            ),
            Self::TrustRegion => TrustRegion::<f64>::default().process(
                objective,
                &(),
                initial,
                Default::default(),
                TrustRegion::<f64>::default_callbacks().with_terminator(limit),
            ),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Stop {
    ValueBudget,
    NonfinitePoint,
    NonfiniteValue,
    Converged,
    Failed,
    Other,
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ValueBudget => "value_budget",
            Self::NonfinitePoint => "nonfinite_point",
            Self::NonfiniteValue => "nonfinite_value",
            Self::Converged => "converged",
            Self::Failed => "failed",
            Self::Other => "solver_stop",
        })
    }
}

struct Report {
    calls: usize,
    first_hits: [Option<usize>; TARGETS.len()],
    best_gap: f64,
    returned_gap: Option<f64>,
    stop: Stop,
    detail: String,
    elapsed_ns: u128,
}

fn run(
    problem: Problem<'_>,
    solver: Solver,
    budget: usize,
    seed: u64,
    recover_nonfinite_trials: bool,
) -> Report {
    let mut start = vec![0.0; problem.dimension()];
    problem.initial_solution(&mut start);
    let objective = Objective {
        optimum: problem.best_value(),
        measurements: RefCell::new(Measurements {
            problem,
            calls: 0,
            best_gap: f64::INFINITY,
            first_hits: [None; TARGETS.len()],
        }),
        budget,
        recover_nonfinite_trials,
    };

    let start = Vector::from_vec(start);
    let timer = Instant::now();
    let result = solver.solve(&objective, start, seed);
    let elapsed_ns = timer.elapsed().as_nanos();
    let (stop, returned_gap, detail) = match result {
        Err(EvaluationError::ValueBudget) => (Stop::ValueBudget, None, String::new()),
        Err(EvaluationError::NonfinitePoint) => (Stop::NonfinitePoint, None, String::new()),
        Err(EvaluationError::NonfiniteValue {
            value,
            max_abs_coordinate,
        }) => (
            Stop::NonfiniteValue,
            None,
            format!("objective returned {value} at max |coordinate| = {max_abs_coordinate:e}"),
        ),
        Ok(summary) => {
            let stop = match summary.message.status_type {
                StatusType::Success => Stop::Converged,
                StatusType::Failed => Stop::Failed,
                _ => Stop::Other,
            };
            (
                stop,
                Some(summary.fx - objective.optimum),
                summary
                    .message
                    .text
                    .map_or_else(String::new, |text| text.into_owned()),
            )
        }
    };
    let data = objective.measurements.into_inner();
    debug_assert_eq!(data.calls, data.problem.evaluations());
    Report {
        calls: data.calls,
        first_hits: data.first_hits,
        best_gap: data.best_gap,
        returned_gap,
        stop,
        detail,
        elapsed_ns,
    }
}

fn print_row(
    output: &mut impl Write,
    suite: &mut Suite,
    case: Case,
    solver: Solver,
    budget_per_dimension: usize,
    seed: u64,
    recover_nonfinite_trials: bool,
) -> io::Result<()> {
    let problem = case.problem(suite);
    let id = problem.id().to_owned();
    let budget = budget_per_dimension * case.dimension;
    let report = run(problem, solver, budget, seed, recover_nonfinite_trials);
    write!(
        output,
        "{},{id},{},{},{},{},{seed},{budget},{}",
        reference::version(),
        case.function,
        case.dimension,
        case.instance,
        solver.name(),
        report.calls,
    )?;
    for hit in report.first_hits {
        write!(output, ",")?;
        if let Some(hit) = hit {
            write!(output, "{hit}")?;
        }
    }
    write!(output, ",{:e},", report.best_gap)?;
    if let Some(gap) = report.returned_gap {
        write!(output, "{gap:e}")?;
    }
    writeln!(
        output,
        ",{},\"{}\",{}",
        report.stop,
        report.detail.replace('"', "\"\""),
        report.elapsed_ns
    )
}

fn positive_number(value: Option<String>, argument: &str) -> Result<usize, String> {
    value
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|number| *number > 0)
        .ok_or_else(|| format!("{argument} needs a positive integer"))
}

fn parse_seeds(value: &str) -> Result<Vec<u64>, String> {
    let mut seeds = Vec::new();
    for entry in value.split(',') {
        let seed = entry.parse().map_err(|_| {
            format!("invalid seed {entry:?}; --seeds needs comma-separated u64 values")
        })?;
        if seeds.contains(&seed) {
            return Err(format!("duplicate seed {seed}"));
        }
        seeds.push(seed);
    }
    Ok(seeds)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut dimensions: &[usize] = &[2, 5, 10];
    let mut instances = 5;
    let mut budget = 200;
    let mut seeds = vec![DEFAULT_SEED];
    let mut selected_case = None;
    let mut selected_solver = None;
    let mut recover_nonfinite_trials = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--smoke" => {
                dimensions = &[2];
                instances = 1;
            }
            "--full" => {
                dimensions = &DIMENSIONS;
                instances = 15;
            }
            "--budget-per-dimension" => budget = positive_number(args.next(), &arg)?,
            "--seeds" => seeds = parse_seeds(&args.next().ok_or("--seeds needs a seed list")?)?,
            "--recover-nonfinite-trials" => recover_nonfinite_trials = true,
            "--case" => {
                let function = positive_number(args.next(), "--case FUNCTION")?;
                let dimension = positive_number(args.next(), "--case DIMENSION")?;
                let instance = positive_number(args.next(), "--case INSTANCE")?;
                if function > 24 || !DIMENSIONS.contains(&dimension) || instance > 15 {
                    return Err("--case needs a BBOB function (1..24), official dimension, and instance (1..15)".into());
                }
                selected_case = Some(Case {
                    function,
                    dimension,
                    instance,
                });
            }
            "--solver" => {
                let name = args.next().ok_or("--solver needs a name")?;
                selected_solver = Some(
                    Solver::ALL
                        .into_iter()
                        .find(|solver| solver.name() == name)
                        .ok_or_else(|| format!("unknown solver {name}"))?,
                );
            }
            "--help" | "-h" => {
                println!(
                    "ganesh-bbob [--smoke | --full] [--case FUNCTION DIMENSION INSTANCE]\n\
                     [--solver nelder-mead|differential-evolution|cmaes|lbfgsb|trust-region]\n\
                     [--budget-per-dimension N] [--seeds N[,N...]] [--recover-nonfinite-trials]"
                );
                return Ok(());
            }
            _ => return Err(format!("unknown argument {arg}; use --help").into()),
        }
    }
    if budget.checked_mul(*DIMENSIONS.last().unwrap()).is_none() {
        return Err("value budget overflows usize at the largest dimension".into());
    }

    let mut suite = Suite::bbob();
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "{HEADER}")?;
    let selected_cases: Box<dyn Iterator<Item = Case>> = match selected_case {
        Some(case) => Box::new(std::iter::once(case)),
        None => Box::new(cases(dimensions, instances)),
    };
    let solvers = selected_solver.as_slice();
    let solvers = if solvers.is_empty() {
        &Solver::ALL[..]
    } else {
        solvers
    };
    for case in selected_cases {
        for &solver in solvers {
            let trial_seeds = if solver.is_stochastic() {
                &seeds[..]
            } else {
                &seeds[..1]
            };
            for &seed in trial_seeds {
                print_row(
                    &mut output,
                    &mut suite,
                    case,
                    solver,
                    budget,
                    seed,
                    recover_nonfinite_trials,
                )?;
            }
        }
    }
    output.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_2160_official_problems_evaluate_at_the_reference_start() {
        let mut suite = Suite::bbob();
        assert_eq!(suite.number_of_problems(), 2160);
        for case in cases(&DIMENSIONS, 15) {
            let mut problem = case.problem(&mut suite);
            let mut initial = vec![0.0; case.dimension];
            problem.initial_solution(&mut initial);
            let value = problem.evaluate(&initial);
            let optimum = problem.best_value();
            assert!(optimum.is_finite(), "{case:?}");
            assert!(value.is_finite() && value >= optimum - 1e-10, "{case:?}");
            assert_eq!(problem.evaluations(), 1, "{case:?}");
        }
    }

    #[test]
    fn smoke_covers_all_functions_and_solvers() {
        let mut suite = Suite::bbob();
        for case in cases(&[2], 1) {
            for solver in Solver::ALL {
                let report = run(case.problem(&mut suite), solver, 200, DEFAULT_SEED, false);
                assert!(report.best_gap.is_finite(), "{case:?} {solver:?}");
                assert!((1..=200).contains(&report.calls), "{case:?} {solver:?}");
                if report.stop == Stop::ValueBudget {
                    assert_eq!(report.calls, 200);
                }
                for (target, hit) in TARGETS.iter().zip(report.first_hits) {
                    assert_eq!(
                        hit.is_some(),
                        report.best_gap <= *target,
                        "{case:?} {solver:?}"
                    );
                    if let Some(hit) = hit {
                        assert!((1..=report.calls).contains(&hit));
                    }
                }
            }
        }
    }

    #[test]
    fn finite_differences_spend_the_same_value_budget() {
        let mut suite = Suite::bbob();
        let case = Case {
            function: 1,
            dimension: 2,
            instance: 1,
        };
        for recover_nonfinite_trials in [false, true] {
            let report = run(
                case.problem(&mut suite),
                Solver::Lbfgsb,
                2,
                DEFAULT_SEED,
                recover_nonfinite_trials,
            );
            assert_eq!(report.stop, Stop::ValueBudget);
            assert_eq!(report.calls, 2);
        }
    }

    #[test]
    fn bent_cigar_can_recover_from_a_nonfinite_trial() {
        let mut suite = Suite::bbob();
        let case = Case {
            function: 12,
            dimension: 5,
            instance: 1,
        };
        let strict = run(
            case.problem(&mut suite),
            Solver::Lbfgsb,
            1000,
            DEFAULT_SEED,
            false,
        );
        assert_eq!(strict.stop, Stop::NonfiniteValue);

        let recovered = run(
            case.problem(&mut suite),
            Solver::Lbfgsb,
            1000,
            DEFAULT_SEED,
            true,
        );
        assert_ne!(recovered.stop, Stop::NonfiniteValue);
        assert!(recovered.first_hits[2].is_some(), "{:?}", recovered.stop);
        assert!(recovered.calls > strict.calls && recovered.calls <= 1000);
    }

    #[test]
    fn seed_lists_accept_zero_and_reject_duplicates() {
        assert_eq!(parse_seeds("7,0,42").unwrap(), [7, 0, 42]);
        for list in ["", "1,1", "1,", "-2"] {
            assert!(parse_seeds(list).is_err(), "{list}");
        }
    }
}
