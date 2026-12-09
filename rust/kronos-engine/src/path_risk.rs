//! Single-series counterparts of the path statistics on Python's `ForecastResult`.
use crate::error::{request, Result};
use crate::ForecastOutput;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Touch {
    Neither,
    Lower,
    Upper,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstTouch {
    pub outcome: Touch,
    pub step: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Excursion {
    pub favorable: f64,
    pub adverse: f64,
}

impl ForecastOutput {
    fn paths(&self, repaired: bool) -> Result<std::slice::ChunksExact<'_, f32>> {
        self.validate_paths()?;
        let values = if repaired { &self.repaired } else { &self.raw };
        Ok(values.chunks_exact(self.pred_len * 6))
    }

    /// Population standard deviation of adjacent simple close returns within each path.
    /// A single bar has no adjacent return: its volatility is NaN, not zero.
    pub fn volatility(&self, repaired: bool) -> Result<Vec<f64>> {
        self.paths(repaired)?
            .map(|path| {
                let mut previous = None;
                let (mut count, mut mean, mut m2) = (0_usize, 0.0, 0.0);
                for bar in path.chunks_exact(6) {
                    let close = f64::from(bar[3]);
                    if close <= 0.0 {
                        return request("volatility requires strictly positive closes");
                    }
                    if let Some(last) = previous {
                        let r: f64 = close / last - 1.0;
                        count += 1;
                        let delta = r - mean;
                        mean += delta / count as f64;
                        m2 += delta * (r - mean);
                    }
                    previous = Some(close);
                }
                Ok(if count == 0 {
                    f64::NAN
                } else {
                    (m2 / count as f64).sqrt()
                })
            })
            .collect()
    }

    /// First inclusive barrier hit per path. OHLC cannot order two hits on the same bar.
    pub fn first_touch(&self, lower: f64, upper: f64, repaired: bool) -> Result<Vec<FirstTouch>> {
        if !lower.is_finite() || !upper.is_finite() || lower >= upper {
            return request("barriers must be finite and lower must be strictly below upper");
        }
        Ok(self
            .paths(repaired)?
            .map(|path| {
                path.chunks_exact(6)
                    .enumerate()
                    .find_map(|(step, bar)| {
                        let outcome = match (f64::from(bar[2]) <= lower, f64::from(bar[1]) >= upper)
                        {
                            (true, true) => Touch::Both,
                            (true, false) => Touch::Lower,
                            (false, true) => Touch::Upper,
                            _ => return None,
                        };
                        Some(FirstTouch {
                            outcome,
                            step: Some(step),
                        })
                    })
                    .unwrap_or(FirstTouch {
                        outcome: Touch::Neither,
                        step: None,
                    })
            })
            .collect())
    }

    /// Most favorable and adverse fractional move from a positive long-entry reference.
    pub fn excursions(&self, reference: f64, repaired: bool) -> Result<Vec<Excursion>> {
        if !reference.is_finite() || reference <= 0.0 {
            return request("reference must be finite and strictly positive");
        }
        Ok(self
            .paths(repaired)?
            .map(|path| {
                let (mut high, mut low) = (reference, reference);
                for bar in path.chunks_exact(6) {
                    high = high.max(f64::from(bar[1]));
                    low = low.min(f64::from(bar[2]));
                }
                Excursion {
                    favorable: high / reference - 1.0,
                    adverse: low / reference - 1.0,
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Normalization;

    fn paths(bars: &[[f32; 3]], horizon: usize) -> ForecastOutput {
        let raw: Vec<_> = bars
            .iter()
            .flat_map(|&[high, low, close]| [close, high, low, close, 0., 0.])
            .collect();
        ForecastOutput {
            sample_count: bars.len() / horizon,
            pred_len: horizon,
            repaired: raw.clone(),
            raw,
            s1_tokens: vec![],
            s2_tokens: vec![],
            normalization: Normalization {
                mean: [0.; 6],
                std: [1.; 6],
            },
        }
    }

    #[test]
    fn inclusive_barriers_keep_first_step_and_both_outcome() {
        let p = paths(
            &[
                [10., 9., 9.],
                [11., 8., 10.],
                [11., 9., 10.],
                [10., 8., 9.],
                [10., 9., 9.],
                [10., 9., 9.],
                [10., 8., 9.],
                [11., 8., 10.],
            ],
            2,
        );
        let hits: Vec<_> = p
            .first_touch(8., 11., true)
            .unwrap()
            .into_iter()
            .map(|h| (h.outcome, h.step))
            .collect();
        assert_eq!(
            hits,
            [
                (Touch::Both, Some(1)),
                (Touch::Upper, Some(0)),
                (Touch::Neither, None),
                (Touch::Lower, Some(0))
            ]
        );
        assert!(p.first_touch(11., 11., true).is_err());
        assert!(p.first_touch(f64::NAN, 11., true).is_err());
    }

    #[test]
    fn volatility_and_excursions_use_selected_paths_only() {
        let mut p = paths(&[[4., 2., 2.], [4., 3., 4.], [3., 2., 2.]], 3);
        assert_eq!(p.volatility(false).unwrap(), [0.75]);
        p.repaired[3] = 0.;
        assert!(p.volatility(true).is_err());
        let one = paths(&[[12., 11., 11.]], 1);
        assert!(one.volatility(false).unwrap()[0].is_nan());
        assert_eq!(
            one.excursions(8., true).unwrap(),
            [Excursion {
                favorable: 0.5,
                adverse: 0.0
            }]
        );
        assert_eq!(
            one.excursions(16., true).unwrap(),
            [Excursion {
                favorable: 0.0,
                adverse: -0.3125
            }]
        );
        assert!(one.excursions(0., true).is_err());
        assert!(one.excursions(f64::INFINITY, true).is_err());
        p.raw.pop();
        assert!(p.volatility(false).is_err());
    }
}
