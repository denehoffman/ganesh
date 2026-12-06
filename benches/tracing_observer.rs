use criterion::{criterion_group, criterion_main, BatchSize, Criterion};
use ganesh::{
    algorithms::gradient::{Adam, AdamConfig},
    core::{Callbacks, MaxSteps, TracingObserver},
    test_functions::Rosenbrock,
    traits::Algorithm,
};
use std::{hint::black_box, io};

fn benchmark_tracing(c: &mut Criterion) {
    let mut group = c.benchmark_group("observer/tracing");
    for (name, interval, subscribed) in [
        ("no_observer", None, false),
        ("no_subscriber", Some(32), false),
        ("lifecycle_only", Some(0), true),
        ("every_32_steps", Some(32), true),
        ("every_step", Some(1), true),
    ] {
        let subscriber = subscribed.then(|| {
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::DEBUG)
                .without_time()
                .with_ansi(false)
                .with_writer(io::sink)
                .finish()
        });
        let _guard = subscriber.map(|subscriber| {
            tracing::dispatcher::set_default(&tracing::Dispatch::new(subscriber))
        });
        group.bench_function(name, |b| {
            b.iter_batched(
                || {
                    let callbacks = Callbacks::empty().with_terminator(MaxSteps(1024));
                    let callbacks = if let Some(interval) = interval {
                        callbacks.with_run_observer(
                            TracingObserver::new("benchmark").with_progress_interval(interval),
                        )
                    } else {
                        callbacks
                    };
                    (Adam::<f64>::default(), AdamConfig::default(), callbacks)
                },
                |(mut algorithm, config, callbacks)| {
                    black_box(
                        algorithm
                            .process(&Rosenbrock { n: 2 }, &(), [2.0, 2.0], config, callbacks)
                            .unwrap(),
                    );
                },
                BatchSize::SmallInput,
            );
        });
    }
}

criterion_group!(benches, benchmark_tracing);
criterion_main!(benches);
