//! Save after five steps and resume in a fresh process.
//!
//! `cargo run --example disk_checkpoint -- lbfgsb save fit.cbor`
//! `cargo run --example disk_checkpoint -- lbfgsb resume fit.cbor`
//!
//! You can also use `nelder-mead` with its own checkpoint path.

use ganesh::{
    algorithms::{
        gradient::{LBFGSBConfig, LBFGSBErrorMode, LBFGSB},
        gradient_free::{NelderMead, NelderMeadConfig},
    },
    core::{
        AtomicCheckpointSignal, Callbacks, CheckpointFile, CheckpointOnSignal, DiskCheckpoint,
        MaxSteps, MinimizationSummary,
    },
    error::{GaneshError, GaneshResult},
    test_functions::Rosenbrock,
    traits::{AbortSignal, CheckpointableAlgorithm, RunPhase, RunSnapshot, Status, StopReason},
    Vector,
};
use std::path::PathBuf;

fn run<A, S>(mut solver: A, config: A::Config, mode: &str, file: CheckpointFile) -> GaneshResult<()>
where
    A: CheckpointableAlgorithm<Rosenbrock, S, Init = Vector, Summary = MinimizationSummary>,
    A::Checkpoint: DiskCheckpoint<A::Config>,
    S: Status + 'static,
{
    let problem = Rosenbrock { n: 2 };
    let start = [-1.2, 1.0].into();
    let callbacks = Callbacks::empty().with_terminator(MaxSteps(40));
    let result = if mode == "save" {
        let signal = AtomicCheckpointSignal::new();
        let request = signal.clone();
        let callbacks = callbacks
            .with_run_observer(move |snapshot: RunSnapshot<'_, S>| {
                if snapshot.phase == RunPhase::Progress && snapshot.completed_steps == 4 {
                    request.abort();
                }
            })
            .with_terminator(CheckpointOnSignal::new(signal, file));
        let result = solver
            .process(&problem, &(), start, config, callbacks)
            .map_err(GaneshError::Evaluation)?;
        if result.message.stop_reason() != Some(StopReason::Checkpoint) {
            return Err(GaneshError::ConfigError(result.message.to_string()));
        }
        result
    } else {
        let checkpoint = file.load::<A::Checkpoint, _>(&config)?;
        solver.process_from_checkpoint(&problem, &(), start, config, &checkpoint, callbacks)?
    };
    println!("Steps completed: {:?}", result.message.completed_steps());
    println!("f(x) = {:.9} at {:?}", result.fx, result.x.to_vec());
    Ok(())
}

fn main() -> GaneshResult<()> {
    let mut args = std::env::args_os().skip(1);
    let (Some(solver), Some(mode), Some(path)) = (args.next(), args.next(), args.next()) else {
        return Err(usage());
    };
    let Some(mode @ ("save" | "resume")) = mode.to_str() else {
        return Err(usage());
    };
    let file = CheckpointFile::new(PathBuf::from(path), "rosenbrock-2d-start-minus1.2-1:v1");
    match solver.to_str() {
        Some("lbfgsb") => run(
            LBFGSB::<f64>::default(),
            LBFGSBConfig::default()
                .with_bounds([(-2.0, 2.0); 2])?
                .with_error_mode(LBFGSBErrorMode::Skip),
            mode,
            file,
        ),
        Some("nelder-mead") => run(
            NelderMead::<f64>::default(),
            NelderMeadConfig::default(),
            mode,
            file,
        ),
        _ => Err(usage()),
    }
}

fn usage() -> GaneshError {
    GaneshError::ConfigError(
        "usage: disk_checkpoint <lbfgsb|nelder-mead> <save|resume> <path>".into(),
    )
}
