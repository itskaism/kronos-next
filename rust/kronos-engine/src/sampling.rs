//! Sampling of token ids from logits: temperature, then top-k and top-p together, then a draw.
//!
//! The filter follows `top_k_top_p_filtering` and `sample_from_logits` in `model/kronos.py`: logits
//! are divided by the temperature, top-k keeps every logit not below the k-th largest, top-p keeps
//! the smallest prefix of the sorted distribution whose mass reaches `top_p` (always at least one
//! token), and both apply when both are set.
//!
//! The draw differs from Python by design: Python calls `torch.multinomial` with a torch generator;
//! here each row takes one uniform number `u` in (0, 1] and picks the first token whose cumulative
//! probability reaches `u` times the total mass (inverse CDF). The uniforms come from a
//! [`UniformSource`], so a test can feed the same numbers to both implementations.

use tch::{Device, Kind, Tensor};

use crate::error::{request, Result};

/// Sampling settings of one request; `top_k = 0` and `top_p = 1.0` disable the filters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
}

impl SamplingParams {
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return request("T must be finite and positive.");
        }
        if self.top_k < 0 {
            return request("top_k must be a nonnegative integer.");
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return request("top_p must be in (0, 1].");
        }
        Ok(())
    }
}

/// `top_k_top_p_filtering` with `filter_value = -inf` and `min_tokens_to_keep = 1` on `[N, V]` logits.
pub fn filter_logits(logits: &Tensor, top_k: i64, top_p: f64) -> Tensor {
    let vocab = logits.size()[1];
    let mut filtered = logits.copy();
    if top_k > 0 {
        let k = top_k.max(1).min(vocab);
        let (values, _) = filtered.topk(k, -1, true, true);
        let threshold = values.narrow(-1, k - 1, 1);
        filtered = filtered.masked_fill(&filtered.lt_tensor(&threshold), f64::NEG_INFINITY);
    }
    if top_p < 1.0 {
        let (sorted, indices) = filtered.sort(-1, true);
        let cumulative = sorted.softmax(-1, None::<Kind>).cumsum(-1, None::<Kind>);
        let above = cumulative.gt(top_p);
        // Shift right by one so that the first token above the threshold is kept as well.
        let keep_first = Tensor::zeros([above.size()[0], 1], (Kind::Bool, above.device()));
        let remove_sorted = Tensor::cat(&[keep_first, above.narrow(-1, 0, vocab - 1)], -1);
        let remove = remove_sorted.scatter(1, &indices, &remove_sorted);
        filtered = filtered.masked_fill(&remove, f64::NEG_INFINITY);
    }
    filtered
}

/// Probabilities `[N, V]` after temperature and filtering, as `sample_from_logits` computes them.
pub fn probabilities(logits: &Tensor, params: &SamplingParams) -> Tensor {
    let mut scaled = logits / params.temperature;
    if params.top_k > 0 || params.top_p < 1.0 {
        scaled = filter_logits(&scaled, params.top_k, params.top_p);
    }
    scaled.softmax(-1, None::<Kind>)
}

/// Inverse-CDF draw: for each row of `probs` `[N, V]` and uniform `u` in (0, 1] of `uniforms` `[N]`,
/// the index of the first token whose cumulative probability is at least `u` times the row's total.
/// A token of probability zero is never chosen.
pub fn draw(probs: &Tensor, uniforms: &Tensor) -> Tensor {
    let vocab = probs.size()[1];
    let cdf = probs.cumsum(-1, None::<Kind>);
    let threshold = uniforms.unsqueeze(1) * cdf.narrow(1, vocab - 1, 1);
    cdf.lt_tensor(&threshold)
        .sum_dim_intlist(-1, false, Kind::Int64)
        .clamp_max(vocab - 1)
}

/// Takes `shape.iter().product()` uniforms from `source` as one float32 tensor on `device`.
///
/// A forecast takes all of its uniforms up front: one host-to-device copy instead of one per draw,
/// each of which would make the host wait for the device.
pub fn uniform_tensor(
    source: &mut (impl UniformSource + ?Sized),
    shape: &[i64],
    device: Device,
) -> Result<Tensor> {
    let count = shape.iter().product::<i64>() as usize;
    Ok(Tensor::from_slice(&source.next(count)?)
        .view(shape)
        .to_device(device))
}

/// A stream of uniform numbers in (0, 1].
pub trait UniformSource {
    fn next(&mut self, count: usize) -> Result<Vec<f32>>;
}

/// SplitMix64 (Steele, Lea and Flood, 2014): a small, seedable generator, the same on every device.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl UniformSource for SplitMix64 {
    fn next(&mut self, count: usize) -> Result<Vec<f32>> {
        // 1 - k / 2^24 for a uniform 24-bit k: exactly representable in float32, in (0, 1].
        Ok((0..count)
            .map(|_| 1.0 - (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32)
            .collect())
    }
}

/// Uniform numbers given in advance, consumed in order; running out is an error.
#[derive(Clone, Debug)]
pub struct FixedUniforms {
    values: Vec<f32>,
    position: usize,
}

impl FixedUniforms {
    pub fn new(values: Vec<f32>) -> Self {
        Self {
            values,
            position: 0,
        }
    }

    pub fn remaining(&self) -> usize {
        self.values.len() - self.position
    }
}

impl UniformSource for FixedUniforms {
    fn next(&mut self, count: usize) -> Result<Vec<f32>> {
        if count > self.remaining() {
            return request("fixed uniform stream exhausted");
        }
        let start = self.position;
        self.position += count;
        Ok(self.values[start..self.position].to_vec())
    }
}

/// Copies a tensor of any device into a host vector of `f32`.
pub fn to_f32_vec(t: &Tensor) -> Vec<f32> {
    let flat = t
        .to_device(Device::Cpu)
        .to_kind(Kind::Float)
        .contiguous()
        .view([-1]);
    Vec::<f32>::try_from(&flat).expect("float tensor converts to Vec<f32>")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits_row(vocab: i64) -> Tensor {
        // A smooth, uneven distribution with a few dominant tokens.
        let x = Tensor::arange(vocab, (Kind::Float, Device::Cpu));
        ((x.shallow_clone() * 0.37).sin() * 3.0 - x / vocab as f64).unsqueeze(0)
    }

    #[test]
    fn top_k_and_top_p_compose() {
        let logits = Tensor::from_slice(&[4.0f32, 3.0, 2.0, 1.0, 0.0]).unsqueeze(0);
        let only_k = to_f32_vec(&filter_logits(&logits, 3, 1.0));
        assert!(only_k[..3].iter().all(|v| v.is_finite()));
        assert!(only_k[3..].iter().all(|v| v.is_infinite()));
        // softmax([4, 3, 2]) = [0.665, 0.245, 0.090]; top_p 0.7 keeps the first two.
        let both = to_f32_vec(&filter_logits(&logits, 3, 0.7));
        assert!(both[..2].iter().all(|v| v.is_finite()));
        assert!(both[2..].iter().all(|v| v.is_infinite()));
        // A tiny top_p keeps exactly the most likely token.
        let tiny = to_f32_vec(&filter_logits(&logits, 0, 1e-6));
        assert!(tiny[0].is_finite() && tiny[1..].iter().all(|v| v.is_infinite()));
    }

    #[test]
    fn top_k_keeps_ties_at_the_threshold() {
        let logits = Tensor::from_slice(&[1.0f32, 2.0, 2.0, 0.0]).unsqueeze(0);
        let kept = to_f32_vec(&filter_logits(&logits, 1, 1.0));
        assert_eq!(kept.iter().filter(|v| v.is_finite()).count(), 2);
    }

    #[test]
    fn inverse_cdf_never_picks_filtered_tokens() {
        let probs = Tensor::from_slice(&[0.0f32, 0.5, 0.0, 0.5, 0.0])
            .unsqueeze(0)
            .repeat([4, 1]);
        let u = Tensor::from_slice(&[1e-7f32, 0.5, 0.500001, 1.0]);
        let ids = Vec::<i64>::try_from(&draw(&probs, &u)).unwrap();
        assert_eq!(ids, vec![1, 1, 3, 3]);
    }

    #[test]
    fn fixed_uniforms_run_out() {
        let mut fixed = FixedUniforms::new(vec![0.5, 0.25]);
        assert_eq!(fixed.next(2).unwrap(), vec![0.5, 0.25]);
        assert!(fixed.next(1).is_err());
    }

    /// Pearson chi-square of `counts` against `expected` probabilities over cells with an expected
    /// count of at least 5, and the number of such cells.
    fn chi_square(counts: &[u64], probs: &[f32], draws: u64) -> (f64, usize) {
        let mut stat = 0.0;
        let mut cells = 0;
        for (&count, &p) in counts.iter().zip(probs) {
            let expected = p as f64 * draws as f64;
            if expected >= 5.0 {
                stat += (count as f64 - expected).powi(2) / expected;
                cells += 1;
            }
        }
        (stat, cells)
    }

    /// Statistical check of the sampler: 200,000 draws with SplitMix64 follow the filtered
    /// probabilities (chi-square below the 1e-6 upper quantile bound), and the same draws reject a
    /// distribution with a slightly different temperature (negative control).
    #[test]
    fn sampled_frequencies_follow_filtered_probabilities() {
        let vocab = 64;
        let draws = 200_000u64;
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 40,
            top_p: 0.95,
        };
        let row = logits_row(vocab);
        let probs = to_f32_vec(&probabilities(&row, &params));
        let logits = row.repeat([draws as i64, 1]);
        let mut rng = SplitMix64::new(7);
        let u = uniform_tensor(&mut rng, &[draws as i64], Device::Cpu).unwrap();
        let ids = Vec::<i64>::try_from(&draw(&probabilities(&logits, &params), &u)).unwrap();
        let mut counts = vec![0u64; vocab as usize];
        for id in ids {
            assert!(probs[id as usize] > 0.0, "drew a filtered token {id}");
            counts[id as usize] += 1;
        }
        let (stat, cells) = chi_square(&counts, &probs, draws);
        // Wilson-Hilferty bound of the chi-square upper 1e-6 quantile (z = 4.753).
        let dof = (cells - 1) as f64;
        let bound = dof * (1.0 - 2.0 / (9.0 * dof) + 4.753 * (2.0 / (9.0 * dof)).sqrt()).powi(3);
        assert!(
            stat < bound,
            "chi-square {stat:.1} >= {bound:.1} with {cells} cells"
        );

        let other = SamplingParams {
            temperature: 1.1,
            ..params
        };
        let other_probs = to_f32_vec(&probabilities(&row, &other));
        let (other_stat, _) = chi_square(&counts, &other_probs, draws);
        println!(
            "chi-square {stat:.1} over {cells} cells, bound {bound:.1}; \
             negative control (T = 1.1) {other_stat:.1}"
        );
        assert!(
            other_stat > bound,
            "negative control passed: {other_stat:.1} <= {bound:.1}"
        );
    }
}
