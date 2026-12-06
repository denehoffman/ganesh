#![cfg(feature = "tracing")]

use ganesh::{
    algorithms::gradient::{Adam, AdamConfig},
    core::{Callbacks, MaxSteps, TracingObserver},
    test_functions::Rosenbrock,
    traits::Algorithm,
};
use serde_json::{json, Map, Value};
use std::{
    fmt::Debug,
    sync::{Arc, Mutex},
};
use tracing::{
    field::{Field, Visit},
    Event, Level, Subscriber,
};
use tracing_subscriber::{layer::Context, prelude::*, Layer};

#[derive(Default)]
struct Fields(Map<String, Value>);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.0
            .insert(field.name().into(), json!(format!("{value:?}")));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().into(), json!(value));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0.insert(field.name().into(), json!(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name().into(), json!(value));
    }
}

#[derive(Clone, Default)]
struct RecordedEvents(Arc<Mutex<Vec<(Level, Fields)>>>);

impl<S: Subscriber> Layer<S> for RecordedEvents {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        assert_eq!(event.metadata().target(), "ganesh::run");
        let mut fields = Fields::default();
        event.record(&mut fields);
        self.0
            .lock()
            .unwrap()
            .push((*event.metadata().level(), fields));
    }
}

#[test]
fn tracing_reports_run_ids_phases_sampled_progress_and_typed_stops() {
    let events = RecordedEvents::default();
    tracing::subscriber::with_default(tracing_subscriber::registry().with(events.clone()), || {
        for observer in [
            TracingObserver::new("sampled").with_progress_interval(2),
            TracingObserver::new("lifecycle-only"),
        ] {
            let summary = Adam::<f64>::default()
                .process(
                    &Rosenbrock { n: 2 },
                    &(),
                    [2.0, 2.0],
                    AdamConfig::default(),
                    Callbacks::empty()
                        .with_terminator(MaxSteps(5))
                        .with_run_observer(observer),
                )
                .unwrap();
            assert_eq!(summary.message.completed_steps(), Some(5));
        }
    });

    let expected = [
        ("sampled", Level::INFO, "started", 0),
        ("sampled", Level::DEBUG, "progress", 2),
        ("sampled", Level::DEBUG, "progress", 4),
        ("sampled", Level::INFO, "finished", 5),
        ("lifecycle-only", Level::INFO, "started", 0),
        ("lifecycle-only", Level::INFO, "finished", 5),
    ];
    let events = events.0.lock().unwrap();
    assert_eq!(events.len(), expected.len());
    for ((level, Fields(fields)), (id, expected_level, phase, steps)) in events.iter().zip(expected)
    {
        assert_eq!(*level, expected_level);
        assert_eq!(fields["run_id"], id);
        assert_eq!(fields["phase"], phase);
        assert_eq!(fields["completed_steps"], steps);
        assert_eq!(fields["success"], false);
        if phase == "finished" {
            assert_eq!(fields["stop_reason"], "step_limit");
            assert!(fields["status"]
                .as_str()
                .unwrap()
                .contains("Maximum number of steps"));
        } else {
            assert!(!fields.contains_key("stop_reason"));
            assert!(fields["status"].is_string());
        }
    }
}
