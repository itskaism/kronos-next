//! Empirical path summaries; pointwise quantiles have no calibrated coverage guarantee.
use crate::error::{request, Result};
use crate::ForecastOutput;
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QuantileForecast {
    pub level: f64,
    pub values: Vec<[f64; 6]>,
}

/// Uncalibrated finite-ensemble scores for one observed target.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct EnsembleScore {
    pub crps: f64,
    pub interval_score: f64,
    pub covered: bool,
    pub width: f64,
}

impl ForecastOutput {
    pub fn validate_paths(&self) -> Result<()> {
        let size = self
            .sample_count
            .checked_mul(self.pred_len)
            .and_then(|n| n.checked_mul(6));
        if self.sample_count == 0
            || self.pred_len == 0
            || size != Some(self.raw.len())
            || size != Some(self.repaired.len())
            || !self.raw.iter().chain(&self.repaired).all(|v| v.is_finite())
        {
            return request("forecast paths must have finite nonempty [samples, horizon, 6] shape");
        }
        Ok(())
    }

    /// Score one channel per horizon step. Callers must align observations to
    /// the forecast timestamps before passing them; this is not a keyed join.
    pub fn score_channel(
        &self,
        channel: usize,
        observations: &[f64],
        level: f64,
        repaired: bool,
    ) -> Result<Vec<EnsembleScore>> {
        self.validate_paths()?;
        if channel >= 6
            || observations.len() != self.pred_len
            || !observations.iter().all(|x| x.is_finite())
            || !(0.0 < level && level < 1.0)
        {
            return request(
                "expected a valid channel, finite aligned observations and level in (0,1)",
            );
        }
        let paths = if repaired { &self.repaired } else { &self.raw };
        let n = self.sample_count as f64;
        let alpha = 1.0 - level;
        let mut column = Vec::with_capacity(self.sample_count);
        observations
            .iter()
            .enumerate()
            .map(|(step, &truth)| {
                column.clear();
                column.extend(
                    paths
                        .chunks_exact(self.pred_len * 6)
                        .map(|p| p[step * 6 + channel]),
                );
                column.sort_unstable_by(f32::total_cmp);
                let quantile = |p: f64| {
                    let x = p * (n - 1.0);
                    let lo = f64::from(column[x.floor() as usize]);
                    lo + x.fract() * (f64::from(column[x.ceil() as usize]) - lo)
                };
                let lower = quantile(alpha / 2.0);
                let upper = quantile(1.0 - alpha / 2.0);
                let width = upper - lower;
                let mut absolute = 0.0;
                let mut spread = 0.0;
                for (i, &value) in column.iter().enumerate() {
                    absolute += (f64::from(value) - truth).abs() / n;
                    spread += (2.0 * i as f64 + 1.0 - n) * f64::from(value);
                }
                let crps = absolute - spread / (n * n);
                let interval_score =
                    width + (2.0 / alpha) * (lower - truth).max(truth - upper).max(0.0);
                if !crps.is_finite() || !interval_score.is_finite() {
                    return request("ensemble scores overflowed finite numeric range");
                }
                Ok(EnsembleScore {
                    crps,
                    interval_score,
                    width,
                    covered: (lower..=upper).contains(&truth),
                })
            })
            .collect()
    }

    /// Linear empirical quantiles; raw/repaired choice and level order are explicit.
    pub fn quantiles(&self, levels: &[f64], repaired: bool) -> Result<Vec<QuantileForecast>> {
        self.validate_paths()?;
        if levels.is_empty()
            || levels.len() > 32
            || levels
                .iter()
                .any(|q| !q.is_finite() || !(0.0..=1.0).contains(q))
        {
            return request("quantile levels must contain 1..=32 finite values in [0, 1]");
        }
        let paths = if repaired { &self.repaired } else { &self.raw };
        let width = self.pred_len * 6;
        let mut results: Vec<_> = levels
            .iter()
            .map(|&level| QuantileForecast {
                level,
                values: vec![[0.0; 6]; self.pred_len],
            })
            .collect();
        let mut column = Vec::with_capacity(self.sample_count);
        for index in 0..width {
            column.clear();
            column.extend((0..self.sample_count).map(|sample| paths[sample * width + index]));
            column.sort_unstable_by(f32::total_cmp);
            for result in &mut results {
                let position = result.level * (self.sample_count - 1) as f64;
                let lo = position.floor() as usize;
                let hi = position.ceil() as usize;
                let weight = position - lo as f64;
                result.values[index / 6][index % 6] =
                    f64::from(column[lo]) * (1.0 - weight) + f64::from(column[hi]) * weight;
            }
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Normalization;
    fn output() -> ForecastOutput {
        ForecastOutput {
            sample_count: 3,
            pred_len: 2,
            raw: [0.0, 2.0, 10.0].into_iter().flat_map(|x| [x; 12]).collect(),
            repaired: [1.0, 5.0, 9.0].into_iter().flat_map(|x| [x; 12]).collect(),
            s1_tokens: vec![],
            s2_tokens: vec![],
            normalization: Normalization {
                mean: [0.0; 6],
                std: [1.0; 6],
            },
        }
    }
    #[test]
    fn linear_quantiles_and_path_kind() {
        let out = output();
        for (q, expected) in out
            .quantiles(&[0.0, 0.25, 0.5, 1.0], false)
            .unwrap()
            .iter()
            .zip([0.0, 1.0, 2.0, 10.0])
        {
            assert_eq!(q.values, vec![[expected; 6]; 2]);
        }
        assert_eq!(
            out.quantiles(&[0.25], true).unwrap()[0].values,
            vec![[3.0; 6]; 2]
        );
    }
    #[test]
    fn scores_include_endpoints_and_use_finite_ensemble_denominator() {
        let out = output();
        let scores = out.score_channel(3, &[1., 12.], 0.5, false).unwrap();
        // Sorted members 0,2,10: half the mean pairwise distance is 20/9.
        assert!((scores[0].crps - (11.0 / 3.0 - 20.0 / 9.0)).abs() < 1e-12);
        assert!(scores[0].covered);
        assert_eq!(scores[0].width, 5.);
        assert!(!scores[1].covered);
        assert_eq!(scores[1].interval_score, 29.);
        assert_eq!(
            out.score_channel(3, &[1., 12.], 0.5, true).unwrap()[0].width,
            4.
        );
        for (channel, truth, level) in [
            (6, &[1., 2.][..], 0.9),
            (0, &[1.][..], 0.9),
            (0, &[f64::NAN, 1.][..], 0.9),
            (0, &[1., 2.][..], 1.0),
            (0, &[f64::MAX, 1.][..], 0.9),
        ] {
            assert!(out.score_channel(channel, truth, level, false).is_err());
        }
    }
    #[test]
    fn malformed_distributions_fail() {
        let mut out = output();
        out.raw.pop();
        assert!(out.quantiles(&[0.5], true).is_err());
        let mut out = output();
        out.repaired[0] = f32::NAN;
        assert!(out.quantiles(&[0.5], false).is_err());
        assert!(output().quantiles(&[1.1], true).is_err());
        assert!(output().quantiles(&[f64::NAN], true).is_err());
    }
}
