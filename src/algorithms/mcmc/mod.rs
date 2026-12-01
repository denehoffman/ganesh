//! Generic ensemble Markov-chain Monte Carlo algorithms.

use crate::core::{LinearAlgebra, RandomScalar, Vector};
use crate::traits::{Algorithm, Terminator};
use fastrand::Rng;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::{ops::ControlFlow, sync::Arc};

/// Controls how much MCMC chain history is retained in memory.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Default, PartialEq, Eq)]
pub enum ChainStorageMode {
    /// Retain the full chain for every walker.
    #[default]
    Full,
    /// Retain only the most recent samples for every walker.
    Rolling {
        /// The maximum number of samples retained per walker.
        window: usize,
    },
    /// Retain only periodic samples for every walker.
    Sampled {
        /// Retain every `keep_every`th sample after the initial point.
        keep_every: usize,
        /// Optionally cap the number of retained samples per walker.
        max_samples: Option<usize>,
    },
}

impl ChainStorageMode {
    pub(crate) const fn history_limit(self) -> Option<usize> {
        match self {
            Self::Full => None,
            Self::Rolling { window } => Some(window),
            Self::Sampled { max_samples, .. } => max_samples,
        }
    }
}

/// Affine-invariant ensemble sampling.
pub mod aies;
pub use aies::{AIESConfig, AIESInit, AIESMove, EnsembleStatus, AIES};

/// Ensemble slice sampling.
pub mod ess;
pub use ess::{ESSConfig, ESSInit, ESSMove, ESS};

pub use crate::core::mcmc_diagnostics::integrated_autocorrelation_times;

// Move order is independent of walker positions. Smaller groups leave more
// complementary walkers for moves that need them, down to serial updates.
fn ensemble_groups(
    walker_count: usize,
    minimum_complement: usize,
    rng: &mut Rng,
) -> impl Iterator<Item = (Vec<usize>, Vec<usize>)> {
    let group_size = walker_count
        .div_ceil(2)
        .min(walker_count.saturating_sub(minimum_complement))
        .max(1);
    let mut order: Vec<_> = (0..walker_count).collect();
    if group_size > 1 {
        rng.shuffle(&mut order);
    }
    (0..walker_count).step_by(group_size).map(move |start| {
        let end = (start + group_size).min(walker_count);
        let complement = order[..start]
            .iter()
            .chain(&order[end..])
            .copied()
            .collect();
        (order[start..end].to_vec(), complement)
    })
}

fn centered_walkers<T: RandomScalar, B: LinearAlgebra<T>>(
    walkers: &[Vector<T, B>],
    complement: &[usize],
) -> Vec<Vector<T, B>> {
    let mean = complement
        .iter()
        .fold(Vector::zeros(walkers[0].len()), |sum, &index| {
            sum.add(&walkers[index])
        })
        .scale(T::one() / T::literal(complement.len() as f64));
    complement
        .iter()
        .map(|&index| walkers[index].sub(&mean))
        .collect()
}

/// Periodically checks ensemble integrated autocorrelation times and optionally terminates.
#[derive(Clone)]
pub struct AutocorrelationTerminator {
    n_check: usize,
    n_taus_threshold: usize,
    dtau_threshold: f64,
    discard: f64,
    terminate: bool,
    c: Option<f64>,
    verbose: bool,
    /// Recorded mean integrated autocorrelation times.
    pub taus: Vec<f64>,
}

impl AutocorrelationTerminator {
    /// Set the number of steps between checks.
    pub const fn with_n_check(mut self, n_check: usize) -> Self {
        self.n_check = n_check;
        self
    }
    /// Set the minimum number of autocorrelation times required.
    pub const fn with_n_taus_threshold(mut self, value: usize) -> Self {
        self.n_taus_threshold = value;
        self
    }
    /// Set the relative autocorrelation-time stability threshold.
    pub const fn with_dtau_threshold(mut self, value: f64) -> Self {
        self.dtau_threshold = value;
        self
    }
    /// Set the fraction of initial samples discarded for the check.
    pub const fn with_discard(mut self, value: f64) -> Self {
        self.discard = value;
        self
    }
    /// Select whether convergence terminates the run.
    pub const fn with_terminate(mut self, value: bool) -> Self {
        self.terminate = value;
        self
    }
    /// Set Sokal's autocorrelation window parameter.
    pub const fn with_sokal_window(mut self, value: f64) -> Self {
        self.c = Some(value);
        self
    }
    /// Select verbose diagnostic output.
    pub const fn with_verbose(mut self, value: bool) -> Self {
        self.verbose = value;
        self
    }
    /// Wrap the terminator for shared inspection after a run.
    pub fn build(self) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(self))
    }
}

impl Default for AutocorrelationTerminator {
    fn default() -> Self {
        Self {
            n_check: 50,
            n_taus_threshold: 50,
            dtau_threshold: 0.01,
            discard: 0.5,
            terminate: true,
            c: None,
            verbose: false,
            taus: Vec::new(),
        }
    }
}

impl<T, B, A, P, U, E, C> Terminator<A, P, EnsembleStatus<T, B>, U, E, C>
    for AutocorrelationTerminator
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    A: Algorithm<P, EnsembleStatus<T, B>, U, E, Config = C>,
{
    fn check_for_termination(
        &mut self,
        current_step: usize,
        _algorithm: &mut A,
        _problem: &P,
        status: &mut EnsembleStatus<T, B>,
        _args: &U,
        _config: &C,
    ) -> ControlFlow<()> {
        if current_step % self.n_check != 0 || status.chain.is_empty() {
            return ControlFlow::Continue(());
        }
        let discard = (current_step as f64 * self.discard) as usize;
        let samples = status
            .chain
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .skip(discard.min(chain.len()))
                    .filter_map(|sample| {
                        let values = (0..sample.len())
                            .map(|index| sample.get(index).to_f64())
                            .collect::<Option<Vec<_>>>()?;
                        Some(nalgebra::DVector::from_vec(values))
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        if samples.iter().any(Vec::is_empty) {
            return ControlFlow::Continue(());
        }
        let taus = integrated_autocorrelation_times(samples, self.c);
        let tau = taus.iter().sum::<f64>() / taus.len() as f64;
        let enough_steps = tau * (self.n_taus_threshold as f64) < current_step as f64;
        let dtau = self
            .taus
            .last()
            .map_or(f64::NAN, |previous| (previous - tau).abs() / tau);
        let converged = enough_steps && dtau < self.dtau_threshold;
        if self.verbose {
            println!("Integrated Autocorrelation Analysis:");
            println!("τ = \n{taus}");
            println!(
                "Minimum steps to converge = {}",
                (tau * self.n_taus_threshold as f64) as usize
            );
            println!("Steps completed = {current_step}");
            println!("Δτ/τ = {dtau} (converges if < {})", self.dtau_threshold);
            println!("Converged: {converged}\n");
        }
        self.taus.push(tau);
        if converged && self.terminate {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

#[cfg(test)]
mod transition_tests {
    use super::*;
    use crate::core::{utils::sample_standard_normal, Callbacks, MaxSteps};
    use crate::traits::{LogDensity, PeriodicTransform};
    use crate::Bounds;
    use std::convert::Infallible;

    struct StandardNormal;

    impl LogDensity for StandardNormal {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            Ok(-0.5 * x.dot(x))
        }
    }

    struct UniformInterval;

    impl LogDensity for UniformInterval {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            assert!(
                (-1.0..=1.0).contains(&x.get(0)),
                "callback must receive external coordinates"
            );
            Ok(0.0)
        }
    }

    #[test]
    fn transformed_samplers_preserve_a_uniform_density_in_external_coordinates() {
        let mut rng = Rng::with_seed(72);
        let bounds = Bounds::new([(-1.0, 1.0)]).unwrap();
        let trials = 4096;
        let mut moments = [(0.0, 0.0); 2];
        for _ in 0..trials {
            let walkers: Vec<Vector> = (0..5)
                .map(|_| [2.0_f64.mul_add(rng.f64(), -1.0)].into())
                .collect();
            let seed = rng.u64(..);
            let aies = AIES::<f64>::new(Some(seed))
                .process(
                    &UniformInterval,
                    &(),
                    AIESInit::new(walkers.clone()).unwrap(),
                    AIESConfig::default().with_transform(bounds.clone()),
                    Callbacks::empty().with_terminator(MaxSteps(1)),
                )
                .unwrap();
            let ess = ESS::<f64>::new(Some(seed))
                .process(
                    &UniformInterval,
                    &(),
                    ESSInit::new(walkers).unwrap(),
                    ESSConfig::default().with_transform(bounds.clone()),
                    Callbacks::empty().with_terminator(MaxSteps(1)),
                )
                .unwrap();
            for ((sum, squares), summary) in moments.iter_mut().zip([aies, ess]) {
                assert!(summary.message.success(), "{}", summary.message);
                for chain in summary.chain {
                    let x = chain[1].get(0);
                    *sum += x;
                    *squares = x.mul_add(x, *squares);
                }
            }
        }
        let count = f64::from(5 * trials);
        for (name, (sum, squares)) in ["AIES", "ESS"].into_iter().zip(moments) {
            let mean = sum / count;
            let second_moment = squares / count;
            assert!(mean.abs() < 0.02, "{name}: mean {mean}");
            assert!(
                (second_moment - 1.0 / 3.0).abs() < 0.02,
                "{name}: second moment {second_moment}"
            );
        }
    }

    #[test]
    fn samplers_report_an_unsupported_transform_before_evaluating_the_density() {
        let walkers = vec![[-0.25].into(), [0.0].into(), [0.25].into()];
        let periodic = PeriodicTransform::new([Some((-1.0, 1.0))]).unwrap();
        let aies = AIES::<f64>::new(Some(42))
            .process(
                &StandardNormal,
                &(),
                AIESInit::new(walkers.clone()).unwrap(),
                AIESConfig::default().with_transform(periodic.clone()),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        let ess = ESS::<f64>::new(Some(42))
            .process(
                &StandardNormal,
                &(),
                ESSInit::new(walkers).unwrap(),
                ESSConfig::default().with_transform(periodic),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        for summary in [aies, ess] {
            assert_eq!(
                summary.message.text(),
                Some("transform does not support sampling densities")
            );
            assert!(matches!(
                summary.message.status_type,
                crate::traits::StatusType::Failed
            ));
            assert_eq!(summary.evals.f(), 0);
        }
    }

    struct CorrelatedNormal;

    impl LogDensity for CorrelatedNormal {
        fn log_density(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            let u = x.get(0);
            let v = (-0.8_f64).mul_add(u, x.get(1)) / 0.6;
            Ok(-0.5 * v.mul_add(v, u * u))
        }
    }

    fn check_stationary_ensemble(step: impl Fn(u64, Vec<Vector>) -> [[f64; 2]; 5]) {
        let mut rng = Rng::with_seed(294);
        let trials = 8_192;
        let mut sum = [0.0; 2];
        let mut squares = [0.0; 2];
        let mut within_walker = 0.0;
        let mut across_walkers = 0.0;
        for _ in 0..trials {
            let init = (0..5)
                .map(|_| {
                    let u = sample_standard_normal::<f64>(&mut rng);
                    let v = sample_standard_normal::<f64>(&mut rng);
                    [u, 0.8_f64.mul_add(u, 0.6 * v)].into()
                })
                .collect();
            let updated = step(rng.u64(..), init);
            for (i, &[x, y]) in updated.iter().enumerate() {
                sum[0] += x;
                sum[1] += y;
                squares[0] = x.mul_add(x, squares[0]);
                squares[1] = y.mul_add(y, squares[1]);
                within_walker = x.mul_add(y, within_walker);
                across_walkers += updated[..i]
                    .iter()
                    .map(|&[u, v]| y.mul_add(v, x * u))
                    .sum::<f64>();
            }
        }
        let count = (5 * trials) as f64;
        for dimension in 0..2 {
            let mean = sum[dimension] / count;
            let second_moment = squares[dimension] / count;
            assert!(mean.abs() < 0.035, "mean {mean}");
            assert!(
                (second_moment - 1.0).abs() < 0.04,
                "second moment {second_moment}"
            );
        }
        let correlation = within_walker / count;
        let cross_moment = across_walkers / (4.0 * count);
        assert!(
            (correlation - 0.8).abs() < 0.04,
            "within-walker correlation {correlation}"
        );
        assert!(
            cross_moment.abs() < 0.035,
            "cross-walker moment {cross_moment}"
        );
    }

    fn parallel(displacement: &Vector, direction: &Vector) -> bool {
        let scale = displacement.dot(direction) / direction.dot(direction);
        displacement.add_scaled(direction, -scale).norm() < 1e-12
    }

    #[test]
    fn aies_stretch_uses_the_complement_of_each_active_group() {
        let init: Vec<Vector> = vec![
            [0.0, 0.0, 0.0].into(),
            [1.0, 0.0, 0.0].into(),
            [0.0, 1.0, 0.0].into(),
            [0.0, 0.0, 1.0].into(),
        ];
        let seed = 42;
        let mut order = [0, 1, 2, 3];
        Rng::with_seed(seed).shuffle(&mut order);
        let (first, second) = order.split_at(2);
        let result = AIES::<f64>::new(Some(seed))
            .process(
                &StandardNormal,
                &(),
                AIESInit::new(init.clone()).unwrap(),
                AIESConfig::default(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        for (active, passive, passive_step) in [(first, second, 0), (second, first, 1)] {
            assert!(active.iter().any(|&i| result.chain[i][1] != init[i]));
            for &i in active {
                let displacement = result.chain[i][1].sub(&init[i]);
                assert!(
                    passive.iter().any(|&j| {
                        parallel(&displacement, &result.chain[j][passive_step].sub(&init[i]))
                    }),
                    "walker {i} used a partner outside its current complement"
                );
            }
        }
    }

    #[test]
    fn ess_differential_uses_updated_complement_with_three_walkers() {
        let init: Vec<Vector> = vec![[0.0, 0.0].into(), [1.0, 0.0].into(), [0.0, 1.0].into()];
        let result = ESS::<f64>::new(Some(42))
            .process(
                &StandardNormal,
                &(),
                ESSInit::new(init.clone()).unwrap(),
                ESSConfig::default(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let direction =
                result.chain[j][usize::from(j < i)].sub(&result.chain[k][usize::from(k < i)]);
            let displacement = result.chain[i][1].sub(&init[i]);
            assert!(displacement.norm() > 0.0);
            assert!(
                parallel(&displacement, &direction),
                "walker {i} used a stale complement"
            );
        }
    }

    #[test]
    fn aies_sweep_preserves_the_joint_normal_target() {
        for moves in [AIESMove::stretch(1.0), AIESMove::walk(1.0)] {
            check_stationary_ensemble(|seed, walkers| {
                let summary = AIES::<f64>::new(Some(seed))
                    .process(
                        &CorrelatedNormal,
                        &(),
                        AIESInit::new(walkers).unwrap(),
                        AIESConfig::default().with_moves([moves]).unwrap(),
                        Callbacks::empty().with_terminator(MaxSteps(1)),
                    )
                    .unwrap();
                assert!(summary.message.success());
                std::array::from_fn(|i| [summary.chain[i][1].get(0), summary.chain[i][1].get(1)])
            });
        }
    }

    #[test]
    fn ess_sweep_preserves_the_joint_normal_target() {
        for moves in [ESSMove::differential(1.0), ESSMove::gaussian(1.0)] {
            check_stationary_ensemble(|seed, walkers| {
                let summary = ESS::<f64>::new(Some(seed))
                    .process(
                        &CorrelatedNormal,
                        &(),
                        ESSInit::new(walkers).unwrap(),
                        ESSConfig::default().with_moves([moves]).unwrap(),
                        Callbacks::empty().with_terminator(MaxSteps(1)),
                    )
                    .unwrap();
                assert!(summary.message.success());
                std::array::from_fn(|i| [summary.chain[i][1].get(0), summary.chain[i][1].get(1)])
            });
        }
    }
}
