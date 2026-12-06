use crate::{DVector, Float};
use nalgebra::Complex;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

mod independent;
pub use independent::{independent_chain_diagnostics, IndependentChainDiagnostics};

/// Estimate integrated autocorrelation time per parameter, in retained steps.
///
/// Each walker is centered and autocorrelated separately. The normalized
/// autocorrelation functions are averaged before applying the Sokal window
/// (default `c = 7`). Walkers must have equal trace lengths and dimensions.
/// Empty or malformed traces yield an empty vector. Unavailable estimates
/// for a parameter, including constant or nonfinite traces, are NaN.
///
/// See the [emcee autocorrelation analysis](https://emcee.readthedocs.io/en/stable/tutorials/autocorr/).
pub fn integrated_autocorrelation_times(
    samples: Vec<Vec<DVector<Float>>>,
    c: Option<Float>,
) -> DVector<Float> {
    autocorrelation_times(&samples, c)
}

fn chain_shape(chains: &[Vec<DVector<Float>>]) -> Option<(usize, usize)> {
    let first = chains.first()?;
    let steps = first.len();
    let parameters = first.first()?.len();
    chains
        .iter()
        .all(|walker| {
            walker.len() == steps && walker.iter().all(|sample| sample.len() == parameters)
        })
        .then_some((steps, parameters))
}

fn finite_scale(mut values: impl Iterator<Item = Float>) -> Option<Float> {
    values.try_fold(0.0, |scale: Float, value| {
        value.is_finite().then(|| scale.max(value.abs()))
    })
}

struct AutocovarianceFft {
    input: Vec<Complex<Float>>,
    scratch: Vec<Complex<Float>>,
    forward: Arc<dyn Fft<Float>>,
    inverse: Arc<dyn Fft<Float>>,
    steps: usize,
}

impl AutocovarianceFft {
    fn new(steps: usize) -> Option<Self> {
        let len = steps.checked_next_power_of_two()?.checked_mul(2)?;
        let mut planner = FftPlanner::new();
        let forward = planner.plan_fft_forward(len);
        let inverse = planner.plan_fft_inverse(len);
        let scratch_len = forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len());
        let zero = Complex::new(0.0, 0.0);
        Some(Self {
            input: vec![zero; len],
            scratch: vec![zero; scratch_len],
            forward,
            inverse,
            steps,
        })
    }

    // Each lag is scaled by the same FFT length. Callers can normalize by lag zero
    // for autocorrelations or by the FFT length and draw count for autocovariances.
    fn lag_sums(&mut self, centered: impl ExactSizeIterator<Item = Float>) -> &[Complex<Float>] {
        debug_assert_eq!(centered.len(), self.steps);
        for (slot, value) in self.input.iter_mut().zip(centered) {
            *slot = Complex::new(value, 0.0);
        }
        self.input[self.steps..].fill(Complex::new(0.0, 0.0));
        self.forward
            .process_with_scratch(&mut self.input, &mut self.scratch);
        for frequency in &mut self.input {
            *frequency = Complex::new(frequency.norm_sqr(), 0.0);
        }
        self.inverse
            .process_with_scratch(&mut self.input, &mut self.scratch);
        &self.input[..self.steps]
    }
}

fn autocorrelation_times(chains: &[Vec<DVector<Float>>], c: Option<Float>) -> DVector<Float> {
    let Some((steps, parameters)) = chain_shape(chains) else {
        return DVector::zeros(0);
    };
    let c = c.unwrap_or(7.0);
    if steps < 4 || !c.is_finite() || c <= 0.0 {
        return DVector::from_element(parameters, Float::NAN);
    }
    let Some(mut fft) = AutocovarianceFft::new(steps) else {
        return DVector::from_element(parameters, Float::NAN);
    };

    let mut acf = vec![0.0; steps - 1];
    DVector::from_iterator(
        parameters,
        (0..parameters).map(|parameter| {
            acf.fill(0.0);
            for walker in chains {
                let values = || walker.iter().map(|sample| sample[parameter]);
                let first = walker[0][parameter];
                if values().all(|value| value == first) {
                    return Float::NAN;
                }
                let Some(scale) = finite_scale(values()) else {
                    return Float::NAN;
                };
                let mean = values().map(|value| value / scale).sum::<Float>() / steps as Float;
                let lags = fft.lag_sums(values().map(|value| value / scale - mean));

                let variance = lags[0].re;
                if !variance.is_finite() || variance <= 0.0 {
                    return Float::NAN;
                }
                for (sum, covariance) in acf.iter_mut().zip(&lags[1..]) {
                    *sum += covariance.re / variance;
                }
            }
            let mut tau = 1.0;
            let weight = 2.0 / chains.len() as Float;
            // The last lag forces the cumulative sum of a centered series to zero.
            for (index, &sum) in acf[..acf.len() - 1].iter().enumerate() {
                tau = weight.mul_add(sum, tau);
                if !tau.is_finite() || tau <= 0.0 {
                    return Float::NAN;
                }
                if (index + 1) as Float >= c * tau {
                    return tau;
                }
            }
            Float::NAN
        }),
    )
}

/// Diagnostics computed from retained MCMC chains.
///
/// For rank-normalized diagnostics across separate runs, see
/// [`independent_chain_diagnostics`].
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MCMCDiagnostics {
    /// Classical split-`R-hat` for each parameter, floored at one.
    /// Interpret as a convergence diagnostic for independent chains.
    /// Unavailable estimates are NaN. Separated constant chains yield infinity.
    pub r_hat: DVector<Float>,
    /// Retained draw count divided by the average within-walker autocorrelation time.
    /// This estimate does not account for dependence between walkers. An
    /// unavailable autocorrelation time yields NaN.
    pub ess: DVector<Float>,
    /// Acceptance rate inferred from retained transitions for each walker.
    pub acceptance_rates: DVector<Float>,
    /// Mean acceptance rate across walkers.
    pub mean_acceptance_rate: Float,
}

fn mean_and_variance(values: &[Float]) -> (Float, Float) {
    let first = values[0];
    if values.iter().all(|&value| value == first) {
        return (first, 0.0);
    }
    let mean = values.iter().sum::<Float>() / values.len() as Float;
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<Float>()
        / (values.len() - 1) as Float;
    (mean, variance)
}

pub(crate) fn split_r_hat(chains: &[Vec<DVector<Float>>]) -> DVector<Float> {
    let Some((steps, parameters)) = chain_shape(chains) else {
        return DVector::zeros(0);
    };
    let half = steps / 2;
    if half < 2 {
        return DVector::from_element(parameters, Float::NAN);
    }
    let halves = || {
        chains
            .iter()
            .flat_map(|chain| [&chain[..half], &chain[steps - half..]])
    };
    let mut means = Vec::with_capacity(2 * chains.len());
    let mut values = Vec::with_capacity(half);
    DVector::from_iterator(
        parameters,
        (0..parameters).map(|parameter| {
            let Some(scale) = finite_scale(halves().flatten().map(|sample| sample[parameter]))
            else {
                return Float::NAN;
            };
            if scale == 0.0 {
                return Float::NAN;
            }
            means.clear();
            let mut variances = 0.0;
            for chain in halves() {
                values.clear();
                values.extend(chain.iter().map(|sample| sample[parameter] / scale));
                let (mean, variance) = mean_and_variance(&values);
                means.push(mean);
                variances += variance;
            }
            let within = variances / means.len() as Float;
            let (_, between_means) = mean_and_variance(&means);
            if within == 0.0 {
                return if between_means == 0.0 {
                    Float::NAN
                } else {
                    Float::INFINITY
                };
            }
            let var_hat = ((half - 1) as Float / half as Float).mul_add(within, between_means);
            (var_hat / within).sqrt().max(1.0)
        }),
    )
}

pub(crate) fn effective_sample_size(chains: &[Vec<DVector<Float>>]) -> DVector<Float> {
    let total_samples = chains.iter().map(Vec::len).sum::<usize>() as Float;
    autocorrelation_times(chains, None).map(|tau| total_samples / tau)
}

pub(crate) fn acceptance_rates(chains: &[Vec<DVector<Float>>]) -> DVector<Float> {
    DVector::from_iterator(
        chains.len(),
        chains.iter().map(|chain| {
            if chain.len() <= 1 {
                return 0.0;
            }
            let accepted = chain.windows(2).filter(|pair| pair[0] != pair[1]).count();
            accepted as Float / (chain.len() - 1) as Float
        }),
    )
}

pub(crate) fn diagnostics_from_chain(chains: &[Vec<DVector<Float>>]) -> MCMCDiagnostics {
    let acceptance_rates = acceptance_rates(chains);
    let mean_acceptance_rate = if acceptance_rates.is_empty() {
        0.0
    } else {
        acceptance_rates.iter().sum::<Float>() / acceptance_rates.len() as Float
    };
    MCMCDiagnostics {
        r_hat: split_r_hat(chains),
        ess: effective_sample_size(chains),
        acceptance_rates,
        mean_acceptance_rate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::utils::sample_standard_normal;
    use nalgebra::dvector;

    #[test]
    fn test_split_r_hat_is_one_for_identical_split_chains() {
        let chains = vec![
            vec![dvector![0.0], dvector![1.0], dvector![0.0], dvector![1.0]],
            vec![dvector![0.0], dvector![1.0], dvector![0.0], dvector![1.0]],
        ];
        let r_hat = split_r_hat(&chains);
        assert_eq!(r_hat.len(), 1);
        assert!((r_hat[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn stuck_chains_do_not_report_convergence_or_nominal_ess() {
        let same = vec![vec![dvector![0.0]; 32]; 2];
        let separated = vec![vec![dvector![0.0]; 32], vec![dvector![10.0]; 32]];
        assert!(split_r_hat(&same)[0].is_nan());
        assert_eq!(split_r_hat(&separated)[0], Float::INFINITY);
        assert!(effective_sample_size(&same)[0].is_nan());
        assert!(effective_sample_size(&separated)[0].is_nan());
    }

    #[test]
    fn empty_and_nonrectangular_inputs_have_no_iat_estimates() {
        assert!(integrated_autocorrelation_times(Vec::new(), None).is_empty());
        assert!(integrated_autocorrelation_times(vec![vec![]], None).is_empty());
        let ragged = vec![vec![dvector![0.0]; 8], vec![dvector![1.0, 2.0]; 8]];
        assert!(integrated_autocorrelation_times(ragged, None).is_empty());
    }

    #[test]
    fn iat_centers_each_walker_without_mixing_chain_boundaries() {
        let first: Vec<_> = (0..128).map(|i| dvector![Float::from(i % 32)]).collect();
        let second = first
            .iter()
            .map(|value| dvector![value[0] + 1_000.0])
            .collect();
        let single = integrated_autocorrelation_times(vec![first.clone()], Some(2.0));
        let ensemble = integrated_autocorrelation_times(vec![first, second], Some(2.0));
        assert!(single[0].is_finite() && single[0] > 0.0);
        assert!(
            (ensemble[0] - single[0]).abs() < 1e-10,
            "{ensemble} != {single}"
        );
    }

    #[test]
    fn test_acceptance_rates_detect_repeated_samples() {
        let chains = vec![
            vec![dvector![0.0], dvector![0.0], dvector![1.0], dvector![1.0]],
            vec![dvector![0.0], dvector![1.0], dvector![2.0], dvector![3.0]],
        ];
        let rates = acceptance_rates(&chains);
        assert!((rates[0] - (1.0 / 3.0)).abs() < 1e-12);
        assert!((rates[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn alternating_draws_without_a_positive_window_have_no_estimate() {
        let chains = vec![
            vec![dvector![0.0], dvector![1.0], dvector![0.0], dvector![1.0]],
            vec![dvector![1.0], dvector![0.0], dvector![1.0], dvector![0.0]],
        ];
        assert!(effective_sample_size(&chains)[0].is_nan());
    }

    #[test]
    fn autocorrelation_and_ess_match_a_seeded_ar1_reference() {
        let mut rng = fastrand::Rng::with_seed(182);
        let phi = 0.6_f64;
        let steps = 8192;
        let chains = (0..4)
            .map(|_| {
                let mut previous = 0.0;
                (0..steps)
                    .map(|_| {
                        previous = phi.mul_add(previous, sample_standard_normal(&mut rng));
                        dvector![previous]
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let expected_tau = (1.0 + phi) / (1.0 - phi);
        let tau = autocorrelation_times(&chains, None)[0];
        let ess = effective_sample_size(&chains)[0];
        assert!((tau - expected_tau).abs() < 0.5, "tau {tau}");
        assert!(ess.mul_add(tau, -Float::from(4 * steps)).abs() < 1e-9);
    }

    #[test]
    fn nonfinite_samples_only_invalidate_the_affected_parameter() {
        let chain = (0..128)
            .map(|index| {
                dvector![
                    if index == 0 { Float::NAN } else { 1.0 },
                    Float::from(index % 32)
                ]
            })
            .collect();
        let taus = integrated_autocorrelation_times(vec![chain], Some(2.0));
        assert!(taus[0].is_nan());
        assert!(taus[1].is_finite());
    }
}
