//! Borrowed output from completed sampling transitions.

use super::plan::{selects_sweep, SamplingPlan};
use crate::{
    error::{GaneshError, GaneshResult},
    LinearAlgebra, NalgebraProvider, RealScalar, Vector,
};
use parking_lot::Mutex;
use std::num::NonZeroUsize;

/// One completed ensemble sweep or HMC transition, borrowed for the output callback.
#[derive(Debug)]
pub struct SampleSweep<'a, T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// The original sweep number, starting at one after initialization.
    pub step: usize,
    /// The number of initial sweeps omitted from this stream.
    pub warmup: usize,
    /// The interval in sweeps between emitted draws.
    pub stride: NonZeroUsize,
    /// Positions in output coordinates, in walker order. HMC supplies one position.
    pub walkers: &'a [Vector<T, B>],
}

type Sink<T, B> = dyn FnMut(SampleSweep<'_, T, B>) -> GaneshResult<()> + Send;

/// Sends selected sweeps to a caller-owned output callback.
///
/// Streaming is independent of in-memory retention and sampler adaptation. By default
/// the callback receives every completed sweep. With warmup and a stride, it receives
/// sweep `warmup + 1` and then every `stride` sweeps. Initialization and interrupted
/// sweeps are omitted. The callback may borrow positions while it runs.
/// A configured [`SamplingPlan`] supplies the stream's warmup and stride.
///
/// If the callback returns an error, the sampler stops with
/// [`StopReason::SampleOutputFailure`](crate::traits::StopReason::SampleOutputFailure).
/// The completed sweep counts toward the run and is retained if the storage policy
/// selects it. Output already written by the callback remains available to the caller.
///
/// ```
/// use ganesh::{
///     algorithms::mcmc::{AIES, AIESConfig, AIESInit, ChainStorageMode, SampleStream, SampleSweep},
///     core::{Callbacks, MaxSteps},
///     traits::{Algorithm, LogDensity},
///     Vector,
/// };
/// use std::{convert::Infallible, io::Write, sync::Arc};
/// use parking_lot::Mutex;
///
/// struct Normal;
/// impl LogDensity for Normal {
///     fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
///         Ok(-0.5 * x.dot(x))
///     }
/// }
/// let output = Arc::new(Mutex::new(Vec::new()));
/// let writer = output.clone();
/// let stream = SampleStream::new(move |sweep: SampleSweep<'_>| {
///     let mut writer = writer.lock();
///     for (walker, position) in sweep.walkers.iter().enumerate() {
///         writeln!(writer, "{},{},{}", sweep.step, walker, position.get(0))?;
///     }
///     Ok(())
/// }).with_warmup(2).with_stride(3)?;
/// let config = AIESConfig::default()
///     .with_chain_storage(ChainStorageMode::Disabled)
///     .with_sample_stream(stream);
/// let init = AIESInit::new(vec![[-1.0].into(), [1.0].into()])?;
/// let summary = AIES::default().process(
///     &Normal, &(), init, config, Callbacks::empty().with_terminator(MaxSteps(8)),
/// )?;
/// assert!(summary.message.success());
/// assert_eq!(summary.dimension, (2, 0, 1));
/// assert_eq!(String::from_utf8(output.lock().clone())?.lines().count(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SampleStream<T: RealScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    warmup: usize,
    stride: NonZeroUsize,
    sink: Mutex<Box<Sink<T, B>>>,
}

impl<T: RealScalar, B: LinearAlgebra<T>> SampleStream<T, B> {
    /// Create a stream that emits every completed sweep.
    pub fn new(
        sink: impl FnMut(SampleSweep<'_, T, B>) -> GaneshResult<()> + Send + 'static,
    ) -> Self {
        Self {
            warmup: 0,
            stride: NonZeroUsize::MIN,
            sink: Mutex::new(Box::new(sink)),
        }
    }

    /// Omit the first `warmup` completed sweeps from the stream.
    pub const fn with_warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Emit every `stride` sweeps, counting from the first sweep after warmup.
    ///
    /// # Errors
    /// Returns a configuration error if the stride is zero.
    pub fn with_stride(mut self, stride: usize) -> GaneshResult<Self> {
        self.stride = NonZeroUsize::new(stride).ok_or_else(|| {
            GaneshError::ConfigError("sample stream stride must be positive".into())
        })?;
        Ok(self)
    }

    pub(super) fn includes(&self, step: usize, plan: Option<SamplingPlan>) -> bool {
        plan.map_or_else(
            || selects_sweep(step, self.warmup, self.stride),
            |plan| plan.includes(step),
        )
    }

    pub(super) fn emit(
        &self,
        step: usize,
        plan: Option<SamplingPlan>,
        walkers: &[Vector<T, B>],
    ) -> GaneshResult<()> {
        (self.sink.lock())(SampleSweep {
            step,
            warmup: plan.map_or(self.warmup, SamplingPlan::warmup),
            stride: plan.map_or(self.stride, SamplingPlan::stride),
            walkers,
        })
    }
}
