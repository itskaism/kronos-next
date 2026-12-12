//! Forecast path checks and receipt summaries matching `kronos_ops/forecast_checks.py`
//! and `kronos_ops/forecast_receipt.py:summarize_forecast`.
//!
//! Reports only: nothing here filters, repairs or changes a path.

use serde::Serialize;

use crate::error::{request, Result};
use crate::ForecastOutput;

/// Candle-repair fault names in canonical order (`kronos_ops.forecast_checks.REPAIR_REASONS`).
pub const REPAIR_REASONS: [&str; 4] = [
    "high_below_open_or_close",
    "low_above_open_or_close",
    "negative_volume",
    "negative_amount",
];

/// Version of the path-agreement diagnostic rule (`kronos_ops.forecast_checks.AGREEMENT_RULE_VERSION`).
pub const AGREEMENT_RULE_VERSION: u32 = 1;

/// Minimum path count required to judge unanimity and first-bar band exclusion.
pub const MIN_PATHS_FOR_AGREEMENT: usize = 5;

/// Context standard-deviation threshold for the median horizon move trigger.
pub const MEDIAN_MOVE_LIMIT_SD: f64 = 3.0;

/// Maximum number of scalar values accepted by [`summarize_forecast`].
pub const MAX_PATH_VALUES: usize = 2_000_000;

const QUANTILE_CALIBRATION: &str = "uncalibrated";
const VOLATILITY_REQUIRES_POSITIVE_CLOSES: &str =
    "requires at least two positive closes in every path";
const VOLATILITY_NON_FINITE: &str = "non-finite return volatility";

/// Per-reason counts of invalid raw bars before candle repair.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct RepairReasons {
    pub high_below_open_or_close: usize,
    pub low_above_open_or_close: usize,
    pub negative_volume: usize,
    pub negative_amount: usize,
}

/// Plain counts and shares of invalid candles and nonpositive prices before repair.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RepairReport {
    pub paths: usize,
    pub bars: usize,
    pub invalid_bars: usize,
    pub invalid_bar_share: f64,
    pub paths_with_an_invalid_bar: usize,
    pub path_share_with_an_invalid_bar: f64,
    pub invalid_bars_by_reason: RepairReasons,
    pub bars_with_a_price_at_or_below_zero: usize,
    pub paths_with_a_price_at_or_below_zero: usize,
}

/// Path-agreement diagnostic for one series measured against its context closes.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AgreementReport {
    pub rule_version: u32,
    pub paths: usize,
    pub min_paths_for_agreement: usize,
    pub share_of_paths_above_last_close_at_horizon: f64,
    pub share_of_paths_below_last_close_at_horizon: f64,
    pub paths_same_side_at_horizon: Option<bool>,
    pub first_bar_band_excludes_last_close: Option<bool>,
    pub median_move_in_window_sd: Option<f64>,
    pub median_move_limit_sd: f64,
    pub degenerate: bool,
    pub triggers: Vec<&'static str>,
}

/// Uncalibrated empirical quantiles (`0.1`, `0.5`, `0.9`) with shape `[B, H, 6]`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QuantileLevels {
    #[serde(rename = "0.1")]
    pub q10: Vec<Vec<[f64; 6]>>,
    #[serde(rename = "0.5")]
    pub q50: Vec<Vec<[f64; 6]>>,
    #[serde(rename = "0.9")]
    pub q90: Vec<Vec<[f64; 6]>>,
}

/// Path mean and quantiles for one representation (`raw` or `repaired`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PathKindSummary {
    pub mean: Vec<Vec<[f64; 6]>>,
    pub quantiles: QuantileLevels,
}

/// Per-path return volatility summary or the reason it was omitted.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VolatilityAnalytics {
    pub volatility: Option<Vec<Vec<f64>>>,
    pub reason: Option<&'static str>,
}

/// Volatility analytics for both raw and repaired paths.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ForecastAnalytics {
    pub raw: VolatilityAnalytics,
    pub repaired: VolatilityAnalytics,
}

/// Receipt summary matching `kronos_ops.forecast_receipt.summarize_forecast`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ForecastSummary {
    pub shape: [usize; 4],
    pub quantile_calibration: &'static str,
    pub raw: PathKindSummary,
    pub repaired: PathKindSummary,
    pub analytics: ForecastAnalytics,
    pub changed_values: usize,
}

fn validate_shape(shape: [usize; 4], len: usize) -> Result<usize> {
    let [batches, samples, horizon, channels] = shape;
    if batches == 0 || samples == 0 || horizon == 0 || channels != 6 {
        return request("raw_paths must have shape [B,N,H,6] with positive dimensions.");
    }
    let total = batches
        .checked_mul(samples)
        .and_then(|v| v.checked_mul(horizon))
        .and_then(|v| v.checked_mul(channels));
    if total != Some(len) {
        return request("raw_paths length does not match shape [B,N,H,6].");
    }
    Ok(len)
}

fn repair_report_slice<T: Copy + Into<f64>>(
    raw_paths: &[T],
    shape: [usize; 4],
) -> Result<RepairReport> {
    validate_shape(shape, raw_paths.len())?;
    let [batches, samples, horizon, _] = shape;
    let total_paths = batches * samples;
    let total_bars = total_paths * horizon;
    let path_stride = horizon * 6;

    let mut invalid_bars = 0_usize;
    let mut paths_with_an_invalid_bar = 0_usize;
    let mut high_below_open_or_close = 0_usize;
    let mut low_above_open_or_close = 0_usize;
    let mut negative_volume = 0_usize;
    let mut negative_amount = 0_usize;
    let mut bars_with_a_price_at_or_below_zero = 0_usize;
    let mut paths_with_a_price_at_or_below_zero = 0_usize;

    for path in raw_paths.chunks_exact(path_stride) {
        let mut path_invalid = false;
        let mut path_nonpositive = false;
        for bar in path.chunks_exact(6) {
            let o = bar[0].into();
            let h = bar[1].into();
            let l = bar[2].into();
            let c = bar[3].into();
            let v = bar[4].into();
            let a = bar[5].into();
            if !(o.is_finite()
                && h.is_finite()
                && l.is_finite()
                && c.is_finite()
                && v.is_finite()
                && a.is_finite())
            {
                return request("raw_paths must be finite.");
            }
            let r_high = h < o.max(c);
            let r_low = l > o.min(c);
            let r_vol = v < 0.0;
            let r_amt = a < 0.0;
            high_below_open_or_close += usize::from(r_high);
            low_above_open_or_close += usize::from(r_low);
            negative_volume += usize::from(r_vol);
            negative_amount += usize::from(r_amt);
            if r_high || r_low || r_vol || r_amt {
                invalid_bars += 1;
                path_invalid = true;
            }
            if o <= 0.0 || h <= 0.0 || l <= 0.0 || c <= 0.0 {
                bars_with_a_price_at_or_below_zero += 1;
                path_nonpositive = true;
            }
        }
        paths_with_an_invalid_bar += usize::from(path_invalid);
        paths_with_a_price_at_or_below_zero += usize::from(path_nonpositive);
    }

    Ok(RepairReport {
        paths: total_paths,
        bars: total_bars,
        invalid_bars,
        invalid_bar_share: invalid_bars as f64 / total_bars as f64,
        paths_with_an_invalid_bar,
        path_share_with_an_invalid_bar: paths_with_an_invalid_bar as f64 / total_paths as f64,
        invalid_bars_by_reason: RepairReasons {
            high_below_open_or_close,
            low_above_open_or_close,
            negative_volume,
            negative_amount,
        },
        bars_with_a_price_at_or_below_zero,
        paths_with_a_price_at_or_below_zero,
    })
}

/// Share of sampled bars and paths that were not valid candles, by reason, over `[B, N, H, 6]`.
pub fn repair_report(raw_paths: &[f64], shape: [usize; 4]) -> Result<RepairReport> {
    repair_report_slice(raw_paths, shape)
}

/// Single-series `[N, H, 6]` convenience wrapper for [`repair_report`].
pub fn repair_report_series(
    series_paths: &[f64],
    samples: usize,
    horizon: usize,
) -> Result<RepairReport> {
    repair_report_slice(series_paths, [1, samples, horizon, 6])
}

fn population_std(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().copied().sum::<f64>() / n;
    let var = values
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt()
}

fn agreement_report_slice<T: Copy + Into<f64>>(
    series_paths: &[T],
    samples: usize,
    horizon: usize,
    context_close: &[f64],
) -> Result<AgreementReport> {
    validate_shape([1, samples, horizon, 6], series_paths.len())?;
    if !series_paths.iter().all(|&v| v.into().is_finite()) {
        return request("raw_paths must be finite.");
    }
    if context_close.is_empty() || !context_close.iter().all(|v| v.is_finite()) {
        return request("context_close must be a finite, non-empty one-dimensional series.");
    }

    let last = *context_close.last().expect("context_close is non-empty");
    let spread = population_std(context_close);
    if !spread.is_finite() {
        return request("context_close standard deviation overflowed finite numeric range.");
    }

    let path_stride = horizon * 6;
    let last_close_offset = (horizon - 1) * 6 + 3;
    let mut finals = Vec::with_capacity(samples);
    let mut above = 0_usize;
    let mut below = 0_usize;
    let mut span_low = f64::INFINITY;
    let mut span_high = f64::NEG_INFINITY;

    for path in series_paths.chunks_exact(path_stride) {
        let final_close = path[last_close_offset].into();
        finals.push(final_close);
        above += usize::from(final_close > last);
        below += usize::from(final_close < last);

        let first_open = path[0].into();
        let first_close = path[3].into();
        span_low = span_low.min(first_open.min(first_close));
        span_high = span_high.max(first_open.max(first_close));
    }

    let share_up = above as f64 / samples as f64;
    let share_down = below as f64 / samples as f64;
    let judged = samples >= MIN_PATHS_FOR_AGREEMENT;
    let same_side = judged.then_some(above == samples || below == samples);
    let excluded = judged.then_some(last < span_low || last > span_high);

    finals.sort_unstable_by(f64::total_cmp);
    let mid = samples / 2;
    let median = if samples % 2 == 1 {
        finals[mid]
    } else {
        (finals[mid - 1] + finals[mid]) / 2.0
    };
    let median_move_sd = if spread > 0.0 {
        let value = (median - last) / spread;
        if !value.is_finite() {
            return request("median move in window SD overflowed finite numeric range.");
        }
        Some(value)
    } else {
        None
    };

    let mut triggers = Vec::new();
    if same_side == Some(true) {
        triggers.push("paths_same_side_at_horizon");
    }
    if excluded == Some(true) {
        triggers.push("first_bar_band_excludes_last_close");
    }
    if median_move_sd.is_some_and(|v| v.abs() > MEDIAN_MOVE_LIMIT_SD) {
        triggers.push("median_move_beyond_limit");
    }

    Ok(AgreementReport {
        rule_version: AGREEMENT_RULE_VERSION,
        paths: samples,
        min_paths_for_agreement: MIN_PATHS_FOR_AGREEMENT,
        share_of_paths_above_last_close_at_horizon: share_up,
        share_of_paths_below_last_close_at_horizon: share_down,
        paths_same_side_at_horizon: same_side,
        first_bar_band_excludes_last_close: excluded,
        median_move_in_window_sd: median_move_sd,
        median_move_limit_sd: MEDIAN_MOVE_LIMIT_SD,
        degenerate: !triggers.is_empty(),
        triggers,
    })
}

/// Whether the sampled paths `[N, H, 6]` of one series agree, measured against its context closes.
pub fn agreement_report(
    series_paths: &[f64],
    samples: usize,
    horizon: usize,
    context_close: &[f64],
) -> Result<AgreementReport> {
    agreement_report_slice(series_paths, samples, horizon, context_close)
}

/// Matches NumPy's `linear` quantile interpolation (`_lerp` in `numpy.lib.function_base`).
fn linear_quantile(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (pos.ceil() as usize).min(sorted.len() - 1);
    let t = pos - lo as f64;
    let a = sorted[lo];
    let b = sorted[hi];
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

fn summarize_kind<T: Copy + Into<f64>>(
    paths: &[T],
    batches: usize,
    samples: usize,
    horizon: usize,
) -> Result<(PathKindSummary, VolatilityAnalytics)> {
    let path_stride = horizon * 6;
    let batch_stride = samples * path_stride;

    let mut mean = Vec::with_capacity(batches);
    let mut q10 = Vec::with_capacity(batches);
    let mut q50 = Vec::with_capacity(batches);
    let mut q90 = Vec::with_capacity(batches);
    let mut column = Vec::with_capacity(samples);

    for b in 0..batches {
        let batch = &paths[b * batch_stride..(b + 1) * batch_stride];
        let mut batch_mean = vec![[0.0_f64; 6]; horizon];
        let mut batch_q10 = vec![[0.0_f64; 6]; horizon];
        let mut batch_q50 = vec![[0.0_f64; 6]; horizon];
        let mut batch_q90 = vec![[0.0_f64; 6]; horizon];

        for step in 0..horizon {
            for col in 0..6 {
                column.clear();
                let cell = step * 6 + col;
                for s in 0..samples {
                    column.push(batch[s * path_stride + cell].into());
                }
                let avg = column.iter().copied().sum::<f64>() / samples as f64;
                column.sort_unstable_by(f64::total_cmp);
                let v10 = linear_quantile(&column, 0.1);
                let v50 = linear_quantile(&column, 0.5);
                let v90 = linear_quantile(&column, 0.9);
                if !(avg.is_finite() && v10.is_finite() && v50.is_finite() && v90.is_finite()) {
                    return request("forecast summary values overflowed finite numeric range.");
                }
                batch_mean[step][col] = avg;
                batch_q10[step][col] = v10;
                batch_q50[step][col] = v50;
                batch_q90[step][col] = v90;
            }
        }
        mean.push(batch_mean);
        q10.push(batch_q10);
        q50.push(batch_q50);
        q90.push(batch_q90);
    }

    let has_nonpositive_close = paths.chunks_exact(6).any(|bar| bar[3].into() <= 0.0);
    let analytics = if horizon < 2 || has_nonpositive_close {
        VolatilityAnalytics {
            volatility: None,
            reason: Some(VOLATILITY_REQUIRES_POSITIVE_CLOSES),
        }
    } else {
        let mut vols = Vec::with_capacity(batches);
        let mut returns = Vec::with_capacity(horizon - 1);
        let mut all_finite = true;
        'outer: for b in 0..batches {
            let batch = &paths[b * batch_stride..(b + 1) * batch_stride];
            let mut batch_vols = Vec::with_capacity(samples);
            for path in batch.chunks_exact(path_stride) {
                returns.clear();
                let mut prev = path[3].into();
                for bar in path.chunks_exact(6).skip(1) {
                    let close = bar[3].into();
                    returns.push(close / prev - 1.0);
                    prev = close;
                }
                let vol = population_std(&returns);
                if !vol.is_finite() {
                    all_finite = false;
                    break 'outer;
                }
                batch_vols.push(vol);
            }
            vols.push(batch_vols);
        }
        if all_finite {
            VolatilityAnalytics {
                volatility: Some(vols),
                reason: None,
            }
        } else {
            VolatilityAnalytics {
                volatility: None,
                reason: Some(VOLATILITY_NON_FINITE),
            }
        }
    };

    Ok((
        PathKindSummary {
            mean,
            quantiles: QuantileLevels { q10, q50, q90 },
        },
        analytics,
    ))
}

fn summarize_forecast_slice<T: Copy + Into<f64>>(
    raw_paths: &[T],
    repaired_paths: &[T],
    shape: [usize; 4],
) -> Result<ForecastSummary> {
    let total = validate_shape(shape, raw_paths.len())?;
    if repaired_paths.len() != total {
        return request("raw and repaired path lengths differ.");
    }
    if total > MAX_PATH_VALUES {
        return request("forecast exceeds path value limit");
    }
    if !raw_paths
        .iter()
        .chain(repaired_paths)
        .all(|&v| v.into().is_finite())
    {
        return request("forecast paths must be finite.");
    }

    let [batches, samples, horizon, _] = shape;
    let (raw, raw_analytics) = summarize_kind(raw_paths, batches, samples, horizon)?;
    let (repaired, repaired_analytics) = summarize_kind(repaired_paths, batches, samples, horizon)?;
    let changed_values = raw_paths
        .iter()
        .zip(repaired_paths)
        .filter(|(&r, &p)| r.into() != p.into())
        .count();

    Ok(ForecastSummary {
        shape,
        quantile_calibration: QUANTILE_CALIBRATION,
        raw,
        repaired,
        analytics: ForecastAnalytics {
            raw: raw_analytics,
            repaired: repaired_analytics,
        },
        changed_values,
    })
}

/// Summarize raw and repaired `[B, N, H, 6]` forecast paths (`kronos_ops.forecast_receipt.summarize_forecast`).
pub fn summarize_forecast(
    raw_paths: &[f64],
    repaired_paths: &[f64],
    shape: [usize; 4],
) -> Result<ForecastSummary> {
    summarize_forecast_slice(raw_paths, repaired_paths, shape)
}

impl ForecastOutput {
    /// Candle-repair report on this single-series output's raw paths.
    pub fn repair_report(&self) -> Result<RepairReport> {
        self.validate_paths()?;
        repair_report_slice(&self.raw, [1, self.sample_count, self.pred_len, 6])
    }

    /// Path-agreement report on this single-series output's raw paths against `context_close`.
    pub fn agreement_report(&self, context_close: &[f64]) -> Result<AgreementReport> {
        self.validate_paths()?;
        agreement_report_slice(&self.raw, self.sample_count, self.pred_len, context_close)
    }

    /// Receipt-compatible summary of this single-series output's raw and repaired paths.
    pub fn summarize(&self) -> Result<ForecastSummary> {
        self.validate_paths()?;
        summarize_forecast_slice(
            &self.raw,
            &self.repaired,
            [1, self.sample_count, self.pred_len, 6],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forecast::repair;
    use crate::Normalization;

    const VALID_BAR: [f64; 6] = [10.0, 12.0, 9.0, 11.0, 5.0, 50.0];
    const CONTEXT: [f64; 5] = [98.0, 99.0, 101.0, 102.0, 100.0];

    fn tiled_paths(batches: usize, samples: usize, horizon: usize) -> Vec<f64> {
        VALID_BAR
            .iter()
            .copied()
            .cycle()
            .take(batches * samples * horizon * 6)
            .collect()
    }

    fn agreement_paths(first_opens: &[f64], first_closes: &[f64], finals: &[f64]) -> Vec<f64> {
        let n = finals.len();
        let horizon = 3;
        let mut out = vec![0.0; n * horizon * 6];
        for s in 0..n {
            for t in 0..horizon {
                let base = (s * horizon + t) * 6;
                let open = if t == 0 { first_opens[s] } else { 100.0 };
                let close = if t == 0 {
                    first_closes[s]
                } else if t == horizon - 1 {
                    finals[s]
                } else {
                    100.0
                };
                out[base] = open;
                out[base + 1] = open.max(close) + 1.0;
                out[base + 2] = open.min(close) - 1.0;
                out[base + 3] = close;
            }
        }
        out
    }

    fn forecast_output(raw: Vec<f32>, samples: usize, horizon: usize) -> ForecastOutput {
        let repaired = repair(&raw);
        ForecastOutput {
            sample_count: samples,
            pred_len: horizon,
            raw,
            repaired,
            s1_tokens: vec![],
            s2_tokens: vec![],
            normalization: Normalization {
                mean: [0.0; 6],
                std: [1.0; 6],
            },
        }
    }

    #[test]
    fn repair_report_counts_valid_single_multi_and_nonpositive_prices() {
        let valid = tiled_paths(1, 4, 3);
        let report = repair_report(&valid, [1, 4, 3, 6]).unwrap();
        assert_eq!(
            report,
            RepairReport {
                paths: 4,
                bars: 12,
                invalid_bars: 0,
                invalid_bar_share: 0.0,
                paths_with_an_invalid_bar: 0,
                path_share_with_an_invalid_bar: 0.0,
                invalid_bars_by_reason: RepairReasons {
                    high_below_open_or_close: 0,
                    low_above_open_or_close: 0,
                    negative_volume: 0,
                    negative_amount: 0,
                },
                bars_with_a_price_at_or_below_zero: 0,
                paths_with_a_price_at_or_below_zero: 0,
            }
        );

        // Two faults on one bar + one fault on another bar in the same path.
        let mut damaged = tiled_paths(1, 4, 3);
        damaged[1] = 10.5; // high < close (11)
        damaged[4] = -3.0; // negative volume
        damaged[2 * 6 + 2] = 10.5; // low > open (10)
        let rep = repair_report_series(&damaged, 4, 3).unwrap();
        assert_eq!(rep.invalid_bars, 2);
        assert_eq!(rep.paths_with_an_invalid_bar, 1);
        assert_eq!(rep.path_share_with_an_invalid_bar, 0.25);
        assert_eq!(
            rep.invalid_bars_by_reason,
            RepairReasons {
                high_below_open_or_close: 1,
                low_above_open_or_close: 1,
                negative_volume: 1,
                negative_amount: 0,
            }
        );

        // Nonpositive prices counted separately from candle validity; zero volume is not a price.
        let mut nonpos = tiled_paths(2, 3, 4);
        // batch 0, sample 0, bar 0: all 4 prices negative (ordered candle!)
        let b0s0t0 = 0;
        nonpos[b0s0t0..b0s0t0 + 4].copy_from_slice(&[-1.0, -0.5, -2.0, -1.5]);
        // batch 0, sample 0, bar 2: low == 0.0
        nonpos[2 * 6 + 2] = 0.0;
        let offset = |b: usize, s: usize, t: usize| (((b * 3 + s) * 4) + t) * 6;
        // batch 1, sample 2, bar 3: open == 0.0, low == 0.0 to stay ordered
        let b1s2t3 = offset(1, 2, 3);
        nonpos[b1s2t3] = 0.0;
        nonpos[b1s2t3 + 2] = 0.0;
        // batch 1, sample 1, bar 1: volume == 0.0 (not a price)
        let b1s1t1 = offset(1, 1, 1);
        nonpos[b1s1t1 + 4] = 0.0;
        let rep = repair_report(&nonpos, [2, 3, 4, 6]).unwrap();
        assert_eq!(rep.paths, 6);
        assert_eq!(rep.bars, 24);
        assert_eq!(rep.invalid_bars, 0);
        assert_eq!(rep.bars_with_a_price_at_or_below_zero, 3);
        assert_eq!(rep.paths_with_a_price_at_or_below_zero, 2);
    }

    #[test]
    fn repair_report_rejects_bad_shapes_and_nonfinite() {
        assert!(repair_report(&[0.0; 12], [0, 2, 1, 6]).is_err());
        assert!(repair_report(&[0.0; 12], [1, 2, 1, 5]).is_err());
        assert!(repair_report(&[0.0; 10], [1, 2, 1, 6]).is_err());
        let mut nan = tiled_paths(1, 1, 1);
        nan[5] = f64::NAN;
        assert!(repair_report(&nan, [1, 1, 1, 6]).is_err());
        nan[5] = f64::INFINITY;
        assert!(repair_report(&nan, [1, 1, 1, 6]).is_err());
    }

    #[test]
    fn agreement_report_matches_all_triggers_and_edge_cases() {
        let quiet = [99.0, 101.0, 99.5, 100.5, 99.8, 100.2];
        let straddle_o = [99.5; 6];
        let straddle_c = [100.5; 6];

        let rep = agreement_report(
            &agreement_paths(&straddle_o, &straddle_c, &quiet),
            6,
            3,
            &CONTEXT,
        )
        .unwrap();
        assert_eq!(rep.rule_version, AGREEMENT_RULE_VERSION);
        assert_eq!(rep.paths, 6);
        assert_eq!(rep.min_paths_for_agreement, MIN_PATHS_FOR_AGREEMENT);
        assert_eq!(rep.share_of_paths_above_last_close_at_horizon, 0.5);
        assert_eq!(rep.share_of_paths_below_last_close_at_horizon, 0.5);
        assert_eq!(rep.paths_same_side_at_horizon, Some(false));
        assert_eq!(rep.first_bar_band_excludes_last_close, Some(false));
        assert_eq!(rep.median_move_in_window_sd, Some(0.0));
        assert!(!rep.degenerate);
        assert!(rep.triggers.is_empty());

        // All three triggers in canonical order.
        let far = 100.0 + 10.0 * 2.0_f64.sqrt();
        let all_three = agreement_report(
            &agreement_paths(&[101.0; 6], &[102.0; 6], &[far; 6]),
            6,
            3,
            &CONTEXT,
        )
        .unwrap();
        assert!(all_three.degenerate);
        assert_eq!(
            all_three.triggers,
            vec![
                "paths_same_side_at_horizon",
                "first_bar_band_excludes_last_close",
                "median_move_beyond_limit",
            ]
        );

        // Fewer than MIN_PATHS_FOR_AGREEMENT paths leaves agreement booleans null,
        // while median_move_beyond_limit still fires when exceeded.
        let small = agreement_report(
            &agreement_paths(&[101.0; 4], &[102.0; 4], &[100.5; 4]),
            4,
            3,
            &CONTEXT,
        )
        .unwrap();
        assert_eq!(small.paths_same_side_at_horizon, None);
        assert_eq!(small.first_bar_band_excludes_last_close, None);
        assert_eq!(small.share_of_paths_above_last_close_at_horizon, 1.0);
        assert!(!small.degenerate);

        let small_far = agreement_report(
            &agreement_paths(&[101.0; 3], &[102.0; 3], &[far; 3]),
            3,
            3,
            &CONTEXT,
        )
        .unwrap();
        assert_eq!(small_far.paths_same_side_at_horizon, None);
        assert_eq!(small_far.first_bar_band_excludes_last_close, None);
        assert!(small_far.degenerate);
        assert_eq!(small_far.triggers, vec!["median_move_beyond_limit"]);

        // Final closes equal to last close count as neither above nor below.
        let tied = agreement_report(
            &agreement_paths(&[99.5; 5], &[100.5; 5], &[100.0; 5]),
            5,
            3,
            &CONTEXT,
        )
        .unwrap();
        assert_eq!(tied.share_of_paths_above_last_close_at_horizon, 0.0);
        assert_eq!(tied.share_of_paths_below_last_close_at_horizon, 0.0);
        assert_eq!(tied.paths_same_side_at_horizon, Some(false));
        assert!(!tied.degenerate);

        // Exact limit (3.0 SD) does not fire; strictly above does.
        // Context [98.0, 100.0] has exact population SD 1.0 and last close 100.0.
        let unit_context = [98.0, 100.0];
        let at_edge = agreement_report(
            &agreement_paths(
                &straddle_o,
                &straddle_c,
                &[97.0, 97.0, 97.0, 97.0, 100.5, 100.7],
            ),
            6,
            3,
            &unit_context,
        )
        .unwrap();
        assert_eq!(at_edge.median_move_in_window_sd, Some(-3.0));
        assert!(!at_edge.degenerate);

        let past_edge = agreement_report(
            &agreement_paths(
                &straddle_o,
                &straddle_c,
                &[96.99, 96.99, 96.99, 96.99, 100.5, 100.7],
            ),
            6,
            3,
            &unit_context,
        )
        .unwrap();
        assert!(past_edge.degenerate);
        assert_eq!(past_edge.triggers, vec!["median_move_beyond_limit"]);

        // Flat context has zero SD -> median_move_in_window_sd is None.
        let flat = agreement_report(
            &agreement_paths(&straddle_o, &straddle_c, &quiet),
            6,
            3,
            &[100.0; 5],
        )
        .unwrap();
        assert_eq!(flat.median_move_in_window_sd, None);
        assert!(!flat.degenerate);

        // Negative controls: empty or non-finite context, non-finite paths.
        assert!(agreement_report(
            &agreement_paths(&straddle_o, &straddle_c, &quiet),
            6,
            3,
            &[],
        )
        .is_err());
        assert!(agreement_report(
            &agreement_paths(&straddle_o, &straddle_c, &quiet),
            6,
            3,
            &[100.0, f64::NAN],
        )
        .is_err());
        let mut bad_paths = agreement_paths(&straddle_o, &straddle_c, &quiet);
        bad_paths[7] = f64::NEG_INFINITY;
        assert!(agreement_report(&bad_paths, 6, 3, &CONTEXT).is_err());
    }

    #[test]
    fn summarize_forecast_matches_quantiles_volatility_and_limits() {
        // 1 batch, 2 paths, 3 bars: path 0 has closes [11, 11, 11], path 1 has closes [13, 13, 13].
        let mut raw = tiled_paths(1, 2, 3);
        for t in 0..3 {
            let base = (3 + t) * 6;
            for c in 0..4 {
                raw[base + c] += 2.0;
            }
        }
        // Introduce one negative volume so repaired differs by 1 value.
        raw[4] = -5.0;
        let mut repaired = raw.clone();
        repaired[4] = 0.0;

        let summary = summarize_forecast(&raw, &repaired, [1, 2, 3, 6]).unwrap();
        assert_eq!(summary.shape, [1, 2, 3, 6]);
        assert_eq!(summary.quantile_calibration, "uncalibrated");
        assert_eq!(summary.changed_values, 1);
        assert_eq!(summary.raw.mean[0][0][3], 12.0);
        assert!((summary.raw.quantiles.q10[0][0][3] - 11.2).abs() < 1e-12);
        assert_eq!(summary.raw.quantiles.q50[0][0][3], 12.0);
        assert!((summary.raw.quantiles.q90[0][0][3] - 12.8).abs() < 1e-12);
        assert_eq!(summary.analytics.raw.reason, None);
        assert_eq!(summary.analytics.raw.volatility, Some(vec![vec![0.0, 0.0]]));

        // Single-bar horizon disables volatility with the exact Python reason.
        let one_bar = tiled_paths(1, 2, 1);
        let one = summarize_forecast(&one_bar, &one_bar, [1, 2, 1, 6]).unwrap();
        assert_eq!(one.analytics.raw.volatility, None);
        assert_eq!(
            one.analytics.raw.reason,
            Some("requires at least two positive closes in every path")
        );

        // Nonpositive close disables volatility with the exact Python reason.
        let mut zero_close = tiled_paths(1, 2, 3);
        zero_close[3] = 0.0;
        let zero = summarize_forecast(&zero_close, &zero_close, [1, 2, 3, 6]).unwrap();
        assert_eq!(zero.analytics.raw.volatility, None);
        assert_eq!(
            zero.analytics.raw.reason,
            Some("requires at least two positive closes in every path")
        );

        // Overflowing close return yields non-finite volatility reason rather than failing.
        let mut huge = tiled_paths(1, 1, 2);
        huge[3] = 1e-300;
        huge[6 + 3] = 1e300;
        let ovf = summarize_forecast(&huge, &huge, [1, 1, 2, 6]).unwrap();
        assert_eq!(ovf.analytics.raw.volatility, None);
        assert_eq!(
            ovf.analytics.raw.reason,
            Some("non-finite return volatility")
        );

        // Rejects path counts exceeding MAX_PATH_VALUES without allocating outputs.
        let over_horizon = MAX_PATH_VALUES / 6 + 1;
        let too_many = vec![1.0_f64; over_horizon * 6];
        let err = summarize_forecast(&too_many, &too_many, [1, 1, over_horizon, 6]).unwrap_err();
        assert!(err.to_string().contains("path value limit"));
    }

    #[test]
    fn forecast_output_convenience_methods_and_json_keys() {
        let mut raw = [10.0_f32, 12.0, 9.0, 11.0, 5.0, 50.0].repeat(6 * 3);
        raw[1] = 10.5; // triggers repair on bar 0 of path 0
        let out = forecast_output(raw, 6, 3);

        let rep = out.repair_report().unwrap();
        assert_eq!(rep.invalid_bars, 1);
        assert_eq!(rep.invalid_bars_by_reason.high_below_open_or_close, 1);
        let rep_json: serde_json::Value = serde_json::to_value(&rep).unwrap();
        for reason in REPAIR_REASONS {
            assert!(rep_json["invalid_bars_by_reason"][reason].is_u64());
        }

        let agr = out
            .agreement_report(&[10.0, 10.5, 11.0, 10.5, 10.0])
            .unwrap();
        assert_eq!(agr.paths, 6);
        assert_eq!(agr.paths_same_side_at_horizon, Some(true));
        let agr_json: serde_json::Value = serde_json::to_value(&agr).unwrap();
        assert_eq!(agr_json["rule_version"], AGREEMENT_RULE_VERSION);
        assert_eq!(agr_json["degenerate"], true);

        let sum = out.summarize().unwrap();
        assert_eq!(sum.shape, [1, 6, 3, 6]);
        assert_eq!(sum.changed_values, 1);
        let json: serde_json::Value = serde_json::to_value(&sum).unwrap();
        assert_eq!(json["quantile_calibration"], "uncalibrated");
        assert!(json["raw"]["quantiles"]["0.1"].is_array());
        assert!(json["raw"]["quantiles"]["0.5"].is_array());
        assert!(json["raw"]["quantiles"]["0.9"].is_array());
    }
}
