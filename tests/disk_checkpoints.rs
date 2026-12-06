use ganesh::{
    algorithms::{
        gradient::{GradientStatus, LBFGSBCheckpoint, LBFGSBConfig, LBFGSB},
        gradient_free::{NelderMead, NelderMeadCheckpoint, NelderMeadConfig},
        line_search::{MoreThuenteLineSearch, StrongWolfeLineSearch},
    },
    core::{
        AtomicCheckpointSignal, Callbacks, CheckpointFile, CheckpointOnSignal, DiskCheckpoint,
        MaxSteps, MinimizationSummary,
    },
    error::GaneshError,
    test_functions::Rosenbrock,
    traits::{
        AbortSignal, Algorithm, CheckpointableAlgorithm, CostFunction, Gradient, RunPhase,
        RunSnapshot, Status, StopReason, SupportsParameterNames,
    },
    NalgebraProvider, ScaleTransform, Vector,
};
use serde::{Deserialize, Serialize, Serializer};
use std::{cell::RefCell, convert::Infallible, fs, io::Write, path::PathBuf};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("ganesh-checkpoint-test-{:016x}", fastrand::u64(..)));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct TracedRosenbrock(RefCell<Vec<Vector>>);

impl CostFunction for TracedRosenbrock {
    fn evaluate(&self, x: &Vector, args: &()) -> Result<f64, Infallible> {
        self.0.borrow_mut().push(x.clone());
        Rosenbrock { n: 2 }.evaluate(x, args)
    }
}

impl Gradient for TracedRosenbrock {
    fn gradient(&self, x: &Vector, args: &()) -> Result<Vector, Infallible> {
        Rosenbrock { n: 2 }.gradient(x, args)
    }
}

fn compare_replay<A, S>(config: impl Fn() -> A::Config)
where
    A: Default
        + CheckpointableAlgorithm<TracedRosenbrock, S, Init = Vector, Summary = MinimizationSummary>,
    A::Checkpoint: DiskCheckpoint<A::Config>,
    S: Status + 'static,
{
    const PAUSE: usize = 7;
    const STOP: usize = 18;
    let directory = Scratch::new();
    let file = CheckpointFile::new(directory.0.join("fit.cbor"), "rosenbrock:2d:v1");
    let problem = TracedRosenbrock::default();
    let init = Vector::from([-1.2, 1.0]);
    let expected = A::default()
        .process(
            &problem,
            &(),
            init.clone(),
            config(),
            Callbacks::empty().with_terminator(MaxSteps(STOP)),
        )
        .unwrap();
    let expected_trace = problem.0.take();

    let signal = AtomicCheckpointSignal::new();
    let request = signal.clone();
    let paused = A::default()
        .process(
            &problem,
            &(),
            init.clone(),
            config(),
            Callbacks::empty()
                .with_run_observer(move |snapshot: RunSnapshot<'_, S>| {
                    if snapshot.phase == RunPhase::Progress && snapshot.completed_steps == PAUSE - 1
                    {
                        request.abort();
                    }
                })
                .with_terminator(CheckpointOnSignal::new(signal, file.clone()))
                .with_terminator(MaxSteps(STOP)),
        )
        .unwrap();
    assert_eq!(paused.message.stop_reason(), Some(StopReason::Checkpoint));
    assert_eq!(paused.message.completed_steps(), Some(PAUSE));
    assert_eq!(paused.evals.h(), 0);

    let config = config();
    let checkpoint = file.load::<A::Checkpoint, _>(&config).unwrap();
    let resumed = A::default()
        .process_from_checkpoint(
            &problem,
            &(),
            init,
            config,
            &checkpoint,
            Callbacks::empty().with_terminator(MaxSteps(STOP)),
        )
        .unwrap();
    assert_eq!(problem.0.take(), expected_trace);
    assert_eq!(
        (resumed.x, resumed.fx, resumed.evals),
        (expected.x, expected.fx, expected.evals)
    );
    assert_eq!(
        resumed.message.stop_reason(),
        expected.message.stop_reason()
    );
    assert_eq!(resumed.message.completed_steps(), Some(STOP));
}

#[test]
fn disk_resume_replays_every_objective_probe() {
    compare_replay::<LBFGSB, _>(|| {
        LBFGSBConfig::default()
            .with_bounds([(-2.0, 2.0); 2])
            .unwrap()
            .with_memory_limit(4)
            .unwrap()
    });
    compare_replay::<NelderMead, _>(|| {
        NelderMeadConfig::default()
            .with_transform(ScaleTransform::from_multipliers([0.5, 2.0]).unwrap())
            .with_parameter_names(["x", "y"])
    });
}

#[test]
fn disk_checkpoint_configuration_keeps_provider_names_stable() {
    let config = LBFGSBConfig::<f64>::default();
    let configuration = LBFGSBCheckpoint::<f64, NalgebraProvider>::configuration(&config);
    let encoded = serde_json::to_value(configuration).unwrap();
    assert_eq!(
        encoded[0],
        concat!(
            "(f64, ganesh::core::linalg::NalgebraProvider, ",
            "ganesh::algorithms::line_search::strong_wolfe::StrongWolfeLineSearch)"
        )
    );

    #[cfg(feature = "backend-ndarray")]
    {
        use ganesh::NdArrayProvider;
        let config = NelderMeadConfig::<f32, NdArrayProvider>::default();
        let configuration = NelderMeadCheckpoint::<f32, NdArrayProvider>::configuration(&config);
        let encoded = serde_json::to_value(configuration).unwrap();
        assert_eq!(encoded[0], "(f32, ganesh::core::linalg::NdArrayProvider)");

        let config = LBFGSBConfig::<
            f32,
            StrongWolfeLineSearch<f32, NdArrayProvider>,
            NdArrayProvider,
        >::default();
        let configuration = LBFGSBCheckpoint::<f32, NdArrayProvider>::configuration(&config);
        let encoded = serde_json::to_value(configuration).unwrap();
        assert_eq!(
            encoded[0],
            concat!(
                "(f32, ganesh::core::linalg::NdArrayProvider, ",
                "ganesh::algorithms::line_search::strong_wolfe::StrongWolfeLineSearch<",
                "f32, ganesh::core::linalg::NdArrayProvider>)"
            )
        );
    }
}

#[test]
fn file_rejects_wrong_run_settings_mapping_and_schema() {
    type Saved = LBFGSBCheckpoint<f64, NalgebraProvider>;
    let directory = Scratch::new();
    let path = directory.0.join("fit.cbor");
    let file = CheckpointFile::new(&path, "rosenbrock:2d:v1");
    let config = |multiplier| {
        LBFGSBConfig::default()
            .with_transform(ScaleTransform::from_multipliers([multiplier, 2.0]).unwrap())
            .unwrap()
            .with_parameter_names(["x", "y"])
    };
    let mut solver = LBFGSB::<f64>::default();
    let mut status = GradientStatus::default();
    let problem = Rosenbrock { n: 2 };
    solver
        .initialize(
            &problem,
            &mut status,
            &(),
            &[-1.2, 1.0].into(),
            &config(0.5),
        )
        .unwrap();
    let saved = CheckpointableAlgorithm::<Rosenbrock, _>::checkpoint(&solver, &status, 0);
    file.save(&saved, &config(0.5)).unwrap();

    let restored = file.load::<Saved, _>(&config(0.5)).unwrap();
    assert_eq!(restored.f_previous, f64::INFINITY);
    assert_eq!(restored.x, saved.x);
    let error = CheckpointFile::new(&path, "different-model")
        .load::<Saved, _>(&config(0.5))
        .unwrap_err();
    assert!(matches!(error, GaneshError::ConfigError(message) if message.contains("run identity")));
    let error = file.load::<Saved, _>(&config(1.0)).unwrap_err();
    assert!(
        matches!(error, GaneshError::ConfigError(message) if message.contains("coordinate mapping"))
    );
    let error = file
        .load::<Saved, _>(&config(0.5).with_memory_limit(3).unwrap())
        .unwrap_err();
    assert!(
        matches!(error, GaneshError::ConfigError(message) if message.contains("configuration"))
    );
    let error = file
        .load::<Saved, _>(
            &config(0.5).with_line_search(StrongWolfeLineSearch::<f64>::from(
                MoreThuenteLineSearch::default().with_max_iterations(19),
            )),
        )
        .unwrap_err();
    assert!(
        matches!(error, GaneshError::ConfigError(message) if message.contains("configuration"))
    );
    let error = file
        .load::<NelderMeadCheckpoint<f64, NalgebraProvider>, _>(&NelderMeadConfig::default())
        .unwrap_err();
    assert!(matches!(error, GaneshError::ConfigError(message) if message.contains("schema")));

    fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(b"x")
        .unwrap();
    let error = file.load::<Saved, _>(&config(0.5)).unwrap_err();
    assert!(
        matches!(error, GaneshError::ConfigError(message) if message.contains("unexpected data"))
    );
}

#[derive(Deserialize, Debug)]
struct Value(u8);

#[derive(Debug, Serialize, Deserialize)]
struct ValueV2(u8);

impl DiskCheckpoint<()> for ValueV2 {
    const SCHEMA: &'static str = "value";
    const VERSION: u32 = 2;

    fn configuration(_: &()) -> impl Serialize {}

    fn validate_for_file(&self, _: &()) -> Result<(), GaneshError> {
        Ok(())
    }
}

impl Serialize for Value {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0 == 0 {
            return Err(serde::ser::Error::custom("synthetic serialization failure"));
        }
        serializer.serialize_u8(self.0)
    }
}

impl DiskCheckpoint<()> for Value {
    const SCHEMA: &'static str = "value";
    const VERSION: u32 = 1;

    fn configuration(_: &()) -> impl Serialize {}

    fn validate_for_file(&self, _: &()) -> Result<(), GaneshError> {
        Ok(())
    }
}

#[test]
fn a_failed_save_leaves_the_previous_checkpoint_available() {
    let directory = Scratch::new();
    let path = directory.0.join("fit.cbor");
    let file = CheckpointFile::new(&path, "test");
    file.save(&Value(1), &()).unwrap();
    let original = fs::read(&path).unwrap();
    assert!(file.save(&Value(0), &()).is_err());
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(directory.0.read_dir().unwrap().count(), 1);
    file.save(&Value(2), &()).unwrap();
    assert_eq!(file.load::<Value, _>(&()).unwrap().0, 2);
    let error = file.load::<ValueV2, _>(&()).unwrap_err();
    assert!(
        matches!(error, GaneshError::ConfigError(message) if message.contains("value v1 does not match value v2"))
    );
}

#[cfg(any(feature = "backend-ndarray", feature = "backend-faer"))]
fn check_f32_checkpoint_replay<B>(model_id: &str)
where
    B: ganesh::LinearSolve<f32> + ganesh::SymmetricEigen<f32>,
    B::VectorStorage: Serialize + serde::de::DeserializeOwned,
    B::MatrixStorage: Serialize + serde::de::DeserializeOwned,
{
    let directory = Scratch::new();
    let file = CheckpointFile::new(directory.0.join("fit.cbor"), model_id);
    let problem = Rosenbrock { n: 2 };
    let start = [-1.2_f32, 1.0];
    let config = || {
        LBFGSBConfig::default()
            .with_bounds([(-2.0_f32, 2.0); 2])
            .unwrap()
    };
    let expected = LBFGSB::<f32, B>::default()
        .process(
            &problem,
            &(),
            start,
            config(),
            Callbacks::empty().with_terminator(MaxSteps(9)),
        )
        .unwrap();
    let signal = AtomicCheckpointSignal::new();
    signal.abort();
    let paused = LBFGSB::<f32, B>::default()
        .process(
            &problem,
            &(),
            start,
            config(),
            Callbacks::empty().with_terminator(CheckpointOnSignal::new(signal, file.clone())),
        )
        .unwrap();
    assert_eq!(paused.message.stop_reason(), Some(StopReason::Checkpoint));
    let saved = file.load::<LBFGSBCheckpoint<f32, B>, _>(&config()).unwrap();
    let resumed = LBFGSB::<f32, B>::default()
        .process_from_checkpoint(
            &problem,
            &(),
            start.into(),
            config(),
            &saved,
            Callbacks::empty().with_terminator(MaxSteps(9)),
        )
        .unwrap();
    assert_eq!(
        (resumed.x, resumed.fx, resumed.evals),
        (expected.x, expected.fx, expected.evals)
    );
}

#[cfg(feature = "backend-ndarray")]
#[test]
fn ndarray_f32_checkpoint_replays_with_native_storage() {
    check_f32_checkpoint_replay::<ganesh::NdArrayProvider>("rosenbrock:f32:ndarray");
}

#[cfg(feature = "backend-faer")]
#[test]
fn faer_f32_checkpoint_replays_with_native_storage() {
    check_f32_checkpoint_replay::<ganesh::FaerProvider>("rosenbrock:f32:faer");
}

#[test]
fn signal_reports_io_failure_at_the_completed_boundary() {
    let directory = Scratch::new();
    let file = CheckpointFile::new(directory.0.join("missing/fit.cbor"), "rosenbrock:v1");
    let signal = AtomicCheckpointSignal::new();
    signal.abort();
    let stopped = NelderMead::<f64>::default()
        .process(
            &Rosenbrock { n: 2 },
            &(),
            [-1.2, 1.0],
            NelderMeadConfig::default(),
            Callbacks::empty().with_terminator(CheckpointOnSignal::new(signal, file)),
        )
        .unwrap();
    assert_eq!(
        stopped.message.stop_reason(),
        Some(StopReason::CheckpointFailure)
    );
    assert_eq!(stopped.message.completed_steps(), Some(1));
}
