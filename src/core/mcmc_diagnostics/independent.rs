use super::{mean_and_variance, AutocovarianceFft};
use crate::{
    error::{GaneshError, GaneshResult},
    Float,
};
use spec_math::NormDist;

/// Convergence and precision estimates for one scalar quantity across independent runs.
///
/// An unavailable estimate is `None`. For example, a constant quantity has no
/// estimable within-chain variation or effective sample size.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndependentChainDiagnostics {
    /// Rank-normalized split R-hat, sensitive to location and drift.
    pub rank_r_hat: Option<Float>,
    /// Rank-normalized split R-hat of absolute deviations from the pooled median.
    pub folded_r_hat: Option<Float>,
    /// Effective sample size of the rank-normalized split draws.
    pub ess_bulk: Option<Float>,
    /// Smaller effective sample size of the 5% and 95% tail indicators.
    pub ess_tail: Option<Float>,
    /// Monte Carlo standard error of the mean, in the units of the original draws.
    pub mcse_mean: Option<Float>,
}

impl IndependentChainDiagnostics {
    /// The larger of the available rank-normalized and folded split R-hat estimates.
    ///
    /// A value can be below one with finite samples. If split chains are constant
    /// at different levels, R-hat is positive infinity.
    pub fn r_hat(&self) -> Option<Float> {
        match (self.rank_r_hat, self.folded_r_hat) {
            (Some(rank), Some(folded)) => Some(rank.max(folded)),
            (rank, folded) => rank.or(folded),
        }
    }
}

/// Compute rank-normalized split R-hat, bulk and tail ESS, and the MCSE of the mean.
///
/// Each input slice contains one scalar quantity in draw order after warmup.
/// For an ensemble sampler, that quantity can be a scalar summary recorded once
/// per sweep of each independently run ensemble. Walkers in one ensemble share
/// information during sampling and cannot serve as independent inputs here.
///
/// Equal-length chains are split in half, dropping the middle draw of each odd
/// length chain from split estimates. The pooled median, tail thresholds, and
/// standard deviation for the MCSE use all draws. The mean MCSE uses the ESS of
/// the original split draws and assumes a finite variance of the target quantity.
/// ESS and MCSE need at least twelve draws per chain to estimate autocorrelation
/// beyond the initial lag pair. With no within-chain variation in the split
/// draws, between-chain differences alone cannot estimate ESS or MCSE.
/// The method follows [Vehtari et al. (2021)](https://arxiv.org/abs/1903.08008).
///
/// # Errors
///
/// Returns a configuration error for fewer than two chains, fewer than four draws
/// per chain, unequal lengths, or a nonfinite draw.
///
/// ```
/// use ganesh::core::independent_chain_diagnostics;
///
/// let draws = [
///     [1.0, 2.0, 3.0, 4.0, 1.5, 3.5],
///     [2.5, 1.0, 3.5, 2.0, 4.0, 3.0],
/// ];
/// let diagnostics = independent_chain_diagnostics(&draws)?;
/// assert!(diagnostics.r_hat().is_some());
/// # Ok::<(), ganesh::error::GaneshError>(())
/// ```
pub fn independent_chain_diagnostics<T: Copy + Into<Float>>(
    chains: &[impl AsRef<[T]>],
) -> GaneshResult<IndependentChainDiagnostics> {
    let chain_len = chains.first().map_or(0, |chain| chain.as_ref().len());
    if chains.len() < 2 || chain_len < 4 {
        return Err(GaneshError::ConfigError(
            "independent-chain diagnostics need two or more chains of at least four draws".into(),
        ));
    }
    if chains.iter().any(|chain| chain.as_ref().len() != chain_len) {
        return Err(GaneshError::ConfigError(
            "independent-chain diagnostics need equal-length chains".into(),
        ));
    }
    let mut draws: Vec<Float> = chains
        .iter()
        .flat_map(|chain| chain.as_ref().iter().copied().map(Into::into))
        .collect();
    if draws.iter().any(|draw| !draw.is_finite()) {
        return Err(GaneshError::ConfigError(
            "independent-chain diagnostics need finite draws".into(),
        ));
    }
    let mut sorted = draws.clone();
    sorted.sort_unstable_by(Float::total_cmp);
    let low = sorted[0];
    let high = sorted[sorted.len() - 1];
    if low == high {
        return Ok(IndependentChainDiagnostics::default());
    }
    let half = chain_len / 2;
    let mut fft = AutocovarianceFft::new(half).ok_or_else(|| {
        GaneshError::ConfigError("chains are too long to compute autocovariances".into())
    })?;

    let split = split_draws(&draws, chain_len, |draw| draw);
    let (rank_r_hat, ess_bulk) = {
        let ranks = normal_scores(&split);
        (r_hat(&ranks, half), effective_sample_size(&ranks, &mut fft))
    };

    let mid = sorted.len() / 2;
    let median = sorted[(sorted.len() - 1) / 2].midpoint(sorted[mid]);
    // Halve before subtracting only when a deviation could overflow.
    let fold_scale = if (high - median).is_finite() && (median - low).is_finite() {
        1.0
    } else {
        0.5
    };
    let scaled_median = fold_scale * median;
    let folded: Vec<_> = split
        .into_iter()
        .map(|draw| fold_scale.mul_add(draw, -scaled_median).abs())
        .collect();
    let folded_r_hat = r_hat(&normal_scores(&folded), half);

    let low_tail = quantile(&sorted, 0.05);
    let high_tail = quantile(&sorted, 0.95);
    let low_ess = effective_sample_size(
        &split_draws(&draws, chain_len, |draw| Float::from(draw <= low_tail)),
        &mut fft,
    );
    let high_ess = effective_sample_size(
        &split_draws(&draws, chain_len, |draw| Float::from(draw >= high_tail)),
        &mut fft,
    );
    let ess_tail = low_ess.zip(high_ess).map(|(low, high)| low.min(high));

    // Center and scale before computing raw moments. The midrange keeps
    // all deviations finite and retains precision when nearby draws have a large offset.
    let center = low.midpoint(high);
    let scale = (high - center).max(center - low);
    for draw in &mut draws {
        *draw = (*draw - center) / scale;
    }
    let (_, variance) = mean_and_variance(&draws);
    let mcse_mean = effective_sample_size(&split_draws(&draws, chain_len, |draw| draw), &mut fft)
        .map(|ess| (variance / ess).sqrt() * scale)
        .filter(|error| error.is_finite());

    Ok(IndependentChainDiagnostics {
        rank_r_hat,
        folded_r_hat,
        ess_bulk,
        ess_tail,
        mcse_mean,
    })
}

fn split_draws(
    draws: &[Float],
    chain_len: usize,
    transform: impl FnMut(Float) -> Float,
) -> Vec<Float> {
    let half = chain_len / 2;
    draws
        .chunks_exact(chain_len)
        .flat_map(|chain| chain[..half].iter().chain(&chain[chain_len - half..]))
        .copied()
        .map(transform)
        .collect()
}

fn quantile(sorted: &[Float], probability: Float) -> Float {
    let position = probability * (sorted.len() - 1) as Float;
    let low = sorted[position.floor() as usize];
    let high = sorted[position.ceil() as usize];
    if low == high {
        return low;
    }
    let fraction = position.fract();
    fraction.mul_add(high, (1.0 - fraction) * low)
}

fn normal_scores(values: &[Float]) -> Vec<Float> {
    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_unstable_by(|&left, &right| values[left].total_cmp(&values[right]));
    let mut scores = vec![0.0; values.len()];
    let mut ranked = 0;
    for tied in order.chunk_by(|&left, &right| values[left] == values[right]) {
        // The 1-based ranks in the tied group share their average.
        let rank = (ranked as Float + 1.0).midpoint((ranked + tied.len()) as Float);
        let score = ((rank - 0.375) / (values.len() as Float + 0.25)).norm_cdf_inv();
        for &index in tied {
            scores[index] = score;
        }
        ranked += tied.len();
    }
    scores
}

fn r_hat(values: &[Float], steps: usize) -> Option<Float> {
    let mut means = Vec::with_capacity(values.len() / steps);
    let mut within = 0.0;
    for chain in values.chunks_exact(steps) {
        let (mean, variance) = mean_and_variance(chain);
        means.push(mean);
        within += variance;
    }
    within /= means.len() as Float;
    let (_, between) = mean_and_variance(&means);
    let variance = ((steps - 1) as Float / steps as Float).mul_add(within, between);
    (variance > 0.0).then(|| (variance / within).sqrt())
}

fn effective_sample_size(values: &[Float], fft: &mut AutocovarianceFft) -> Option<Float> {
    let steps = fft.steps;
    if steps < 6 {
        return None;
    }
    let mut means = Vec::with_capacity(values.len() / steps);
    let mut autocovariance = vec![0.0; steps];
    for chain in values.chunks_exact(steps) {
        let (mean, _) = mean_and_variance(chain);
        means.push(mean);
        let lags = fft.lag_sums(chain.iter().map(|&draw| draw - mean));
        for (sum, lag) in autocovariance.iter_mut().zip(lags) {
            *sum += lag.re;
        }
    }
    let normalization = fft.inverse.len() as Float * values.len() as Float;
    let within = (autocovariance[0] / normalization) * steps as Float / (steps - 1) as Float;
    let (_, between) = mean_and_variance(&means);
    let variance = autocovariance[0] / normalization + between;
    if within <= 0.0 || variance <= 0.0 {
        return None;
    }

    let rho = |lag: usize| 1.0 - (within - autocovariance[lag] / normalization) / variance;
    let mut lag = 0;
    let mut even = 1.0;
    let mut pair = even + rho(1);
    let mut previous_pair = Float::INFINITY;
    let mut sum = 0.0;
    // Use the initial positive sequence of lag pairs, clipped to a decreasing sequence.
    while lag < steps.saturating_sub(5) && pair > 0.0 {
        previous_pair = previous_pair.min(pair);
        sum += previous_pair;
        lag += 2;
        even = rho(lag);
        pair = even + rho(lag + 1);
    }
    // Give the last even lag half weight and cap ESS as in Stan's posterior diagnostics.
    let last = if pair >= 0.0 { even } else { even.max(0.0) };
    let draws = values.len() as Float;
    let tau = (2.0_f64.mul_add(sum, -1.0) + last).max(1.0 / draws.log10());
    Some(draws / tau)
}
