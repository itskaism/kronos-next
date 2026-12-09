//! Empirical path summaries; pointwise quantiles have no calibrated coverage guarantee.
use crate::error::{request, Result};
use crate::ForecastOutput;
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QuantileForecast {
    pub level: f64,
    pub values: Vec<[f64; 6]>,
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
