//! `KronosPredictor.forecast` for one series: history cut, normalisation, autoregressive decode with
//! the optional KV cache, de-normalisation and per-path candle repair (`model/kronos.py`).

use std::path::Path;

use tch::{Device, Kind, Tensor};

use crate::calendar;
use crate::error::{request, Result};
use crate::predictor::{Kronos, KvCache};
use crate::sampling::{
    draw, probabilities, to_f32_vec, uniform_tensor, SamplingParams, UniformSource,
};
use crate::tokenizer::KronosTokenizer;

/// Feature columns, in model order.
pub const COLUMNS: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
const EPSILON: f32 = 1e-5;
/// `_validate_request`: batch * samples * (history + horizon + context) token slots at most.
const TOKEN_SLOT_BOUND: i64 = 2_000_000;
/// `FORECAST_WORKSPACE_BOUND`, 1 GiB of estimated workspace.
const WORKSPACE_BOUND: i64 = 1 << 30;

/// One series of bars: wall-clock seconds (see [`calendar`]) and the six feature values.
#[derive(Clone, Debug)]
pub struct Series {
    pub wall_seconds: Vec<i64>,
    pub values: Vec<[f64; 6]>,
}

impl Series {
    /// Builds the six columns from OHLC and optional volume and amount, imputing like
    /// `forecast_batch`: volume 0 when missing, amount `volume * mean(open, high, low, close)`.
    pub fn from_columns(
        wall_seconds: Vec<i64>,
        ohlc: &[[f64; 4]],
        volume: Option<&[f64]>,
        amount: Option<&[f64]>,
    ) -> Self {
        let values = ohlc
            .iter()
            .enumerate()
            .map(|(i, &[o, h, l, c])| {
                let v = volume.map_or(0.0, |v| v[i]);
                let a = amount.map_or_else(|| v * ((o + h + l + c) / 4.0), |a| a[i]);
                [o, h, l, c, v, a]
            })
            .collect();
        Self {
            wall_seconds,
            values,
        }
    }
}

/// A forecast request; defaults match `KronosPredictor(max_context=512, clip=5)` and `forecast`.
#[derive(Clone, Debug)]
pub struct ForecastRequest {
    pub pred_len: i64,
    pub sample_count: i64,
    pub sampling: SamplingParams,
    /// Wall-clock seconds of the `pred_len` forecast bars.
    pub future_wall_seconds: Vec<i64>,
    /// `use_cache`: append-only KV cache until the window slides, then full recomputation. Off by
    /// default, as in Python; in exact arithmetic the forecast does not depend on it.
    pub use_cache: bool,
}

/// Explicit semantic conditioning; cache behavior remains in `ForecastRequest::use_cache`.
#[derive(Clone, Copy, Debug, Default)]
pub struct InferenceOptions<'a> {
    pub timeframe: Option<&'a str>,
}

/// Normalisation statistics: float32 mean and population std per column.
#[derive(Clone, Debug, PartialEq)]
pub struct Normalization {
    pub mean: [f32; 6],
    pub std: [f32; 6],
}

/// Forecast paths `[sample_count, pred_len, 6]` in row-major order, and the sampled token ids
/// `[pred_len, sample_count]` of each step.
#[derive(Clone, Debug)]
pub struct ForecastOutput {
    pub sample_count: usize,
    pub pred_len: usize,
    pub raw: Vec<f32>,
    pub repaired: Vec<f32>,
    pub s1_tokens: Vec<i64>,
    pub s2_tokens: Vec<i64>,
    pub normalization: Normalization,
}

impl ForecastOutput {
    /// Mean over paths of the repaired values, `[pred_len, 6]` (`ForecastResult.mean_frame`).
    pub fn mean(&self) -> Vec<f32> {
        let width = self.pred_len * 6;
        let mut sum = vec![0f32; width];
        for path in self.repaired.chunks_exact(width) {
            for (acc, v) in sum.iter_mut().zip(path) {
                *acc += v;
            }
        }
        sum.iter().map(|v| v / self.sample_count as f32).collect()
    }
}

/// numpy's float32 `pairwise_sum` (`loops_utils.h`): sequential below 8 values, eight running sums
/// up to 128 values, otherwise split near the middle at a multiple of 8.
fn pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        a.iter().fold(0.0, |acc, v| acc + v)
    } else if n <= 128 {
        let mut r = [0f32; 8];
        r.copy_from_slice(&a[..8]);
        let whole = n - n % 8;
        for block in a[8..whole].chunks_exact(8) {
            for (acc, v) in r.iter_mut().zip(block) {
                *acc += v;
            }
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        a[whole..].iter().fold(head, |acc, v| acc + v)
    } else {
        let half = n / 2;
        let half = half - half % 8;
        pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
    }
}

/// Mean and population std per column as `x.mean(axis=0)` and `x.std(axis=0)` compute them for the
/// float32 array of `forecast_batch`. pandas hands over that array column-contiguous, so numpy
/// reduces each column with its pairwise sum; the result is float32 throughout.
pub fn normalization(x: &[[f32; 6]]) -> Normalization {
    let n = x.len() as f32;
    let column =
        |j: usize, f: &dyn Fn(f32) -> f32| x.iter().map(|row| f(row[j])).collect::<Vec<_>>();
    let mean: [f32; 6] = std::array::from_fn(|j| pairwise_sum(&column(j, &|v| v)) / n);
    let std = std::array::from_fn(|j| {
        let squares = column(j, &|v| {
            let d = v - mean[j];
            d * d
        });
        (pairwise_sum(&squares) / n).sqrt()
    });
    Normalization { mean, std }
}

/// `clip((x - mean) / (std + 1e-5), -clip, clip)` in float32.
pub fn normalize(x: &[[f32; 6]], stats: &Normalization, clip: f32) -> Vec<f32> {
    x.iter()
        .flat_map(|row| {
            (0..6).map(move |j| {
                ((row[j] - stats.mean[j]) / (stats.std[j] + EPSILON)).clamp(-clip, clip)
            })
        })
        .collect()
}

/// `enforce_ohlc_invariants` on rows of six values.
pub fn repair(values: &[f32]) -> Vec<f32> {
    let mut out = values.to_vec();
    for row in out.chunks_exact_mut(6) {
        let (open, close) = (row[0], row[3]);
        row[1] = row[1].max(open).max(close);
        row[2] = row[2].min(open).min(close);
        row[4] = row[4].max(0.0);
        row[5] = row[5].max(0.0);
    }
    out
}

fn stamps(wall_seconds: &[i64], device: Device, timeframe: Option<i64>) -> Tensor {
    let flat: Vec<i64> = wall_seconds
        .iter()
        .flat_map(|&s| calendar::stamp(s).into_iter().chain(timeframe))
        .collect();
    let width = if timeframe.is_some() { 6 } else { 5 };
    Tensor::from_slice(&flat)
        .view([1, wall_seconds.len() as i64, width])
        .to_device(device)
}

/// Tokenizer and predictor on one device, with the predictor's `max_context` and `clip`.
pub struct Engine {
    pub tokenizer: KronosTokenizer,
    pub model: Kronos,
    pub max_context: i64,
    pub clip: f32,
}

impl Engine {
    pub fn load(model_dir: &Path, tokenizer_dir: &Path, device: Device) -> Result<Self> {
        Self::load_observed(model_dir, tokenizer_dir, device, |_, _, _| {})
    }

    /// Observe the exact artifact bytes used for decoding, without a second read of either file.
    pub fn load_observed(
        model_dir: &Path,
        tokenizer_dir: &Path,
        device: Device,
        mut observe: impl FnMut(&str, &str, &[u8]),
    ) -> Result<Self> {
        let tokenizer =
            KronosTokenizer::load_observed(tokenizer_dir, device, &mut |file, bytes| {
                observe("tokenizer", file, bytes)
            })?;
        let model = Kronos::load_observed(model_dir, device, &mut |file, bytes| {
            observe("model", file, bytes)
        })?;
        let widths = (tokenizer.config.s1_bits, tokenizer.config.s2_bits);
        if widths != (model.config.s1_bits, model.config.s2_bits) {
            return Err(crate::Error::Checkpoint {
                path: model_dir.to_path_buf(),
                message: format!("token widths {widths:?} of the tokenizer do not match the model"),
            });
        }
        Ok(Self {
            tokenizer,
            model,
            max_context: 512,
            clip: 5.0,
        })
    }

    pub fn device(&self) -> Device {
        self.model.device()
    }

    fn validate(&self, series: &Series, req: &ForecastRequest) -> Result<i64> {
        req.sampling.validate()?;
        let history = series.values.len().min(self.max_context as usize) as i64;
        if history == 0 || req.pred_len <= 0 || req.sample_count <= 0 || self.max_context <= 0 {
            return request("history, pred_len, sample_count and max_context must be positive.");
        }
        if !(self.clip.is_finite() && self.clip > 0.0) {
            return request("clip must be finite and positive.");
        }
        if series.wall_seconds.len() != series.values.len() {
            return request("timestamps and values must have the same length.");
        }
        if req.future_wall_seconds.len() as i64 != req.pred_len {
            return request(format!(
                "y_timestamp length should equal pred_len={}.",
                req.pred_len
            ));
        }
        let increasing = |t: &[i64]| t.windows(2).all(|w| w[0] < w[1]);
        let (last, first_future) = (series.wall_seconds.last(), req.future_wall_seconds.first());
        if !increasing(&series.wall_seconds)
            || !increasing(&req.future_wall_seconds)
            || first_future <= last
        {
            return request(
                "Timestamps must be unique and increasing, the forecast after the context.",
            );
        }
        let (slots, workspace) = self.sample_limits(history, req.pred_len);
        if req.sample_count as u128 > slots {
            return request("Forecast request exceeds the 2,000,000 token-slot allocation bound.");
        }
        if req.sample_count as u128 > workspace {
            return request("Forecast request exceeds the 1 GiB estimated workspace bound.");
        }
        Ok(history)
    }

    pub(crate) fn sample_limits(&self, history: i64, horizon: i64) -> (u128, u128) {
        let context = self.max_context as u128;
        let slots = TOKEN_SLOT_BOUND as u128 / (history as u128 + horizon as u128 + context);
        let fixed = (history as u128)
            .saturating_mul(self.tokenizer.config.d_model as u128)
            .saturating_mul(32);
        let per_path = context
            .saturating_mul(self.model.config.d_model as u128)
            .saturating_mul(2 * self.model.config.n_layers as u128 + 8)
            .saturating_mul(4);
        (
            slots,
            (WORKSPACE_BOUND as u128).saturating_sub(fixed) / per_path,
        )
    }

    /// Forecasts `req.sample_count` paths of one series, drawing uniforms from `uniforms` in the order
    /// of the Python loop: per step, one per path for s1, then one per path for s2.
    pub fn forecast(
        &self,
        series: &Series,
        req: &ForecastRequest,
        uniforms: &mut dyn UniformSource,
    ) -> Result<ForecastOutput> {
        self.forecast_with_options(series, req, uniforms, InferenceOptions::default())
    }

    /// Forecast with an explicit supported timeframe for a conditioned checkpoint.
    pub fn forecast_with_options(
        &self,
        series: &Series,
        req: &ForecastRequest,
        uniforms: &mut dyn UniformSource,
        options: InferenceOptions<'_>,
    ) -> Result<ForecastOutput> {
        let timeframe = self.model.timeframe_id(options.timeframe)?;
        let history = self.validate(series, req)?;
        // Rows older than the last max_context are never consumed.
        let start = series.values.len() - history as usize;
        let values = &series.values[start..];
        let mut x = Vec::with_capacity(values.len());
        for row in values {
            if !row.iter().all(|v| v.is_finite()) {
                return request("Input DataFrame contains NaN or infinite price/volume values.");
            }
            let row32 = row.map(|v| v as f32);
            if !row32.iter().all(|v| v.is_finite()) {
                return request("Input values exceed float32 inference range.");
            }
            x.push(row32);
        }
        let stats = normalization(&x);
        let device = self.device();
        let x_norm = Tensor::from_slice(&normalize(&x, &stats, self.clip))
            .view([1, history, 6])
            .to_device(device);
        let x_stamp = stamps(&series.wall_seconds[start..], device, timeframe);
        let y_stamp = stamps(&req.future_wall_seconds, device, timeframe);
        let generated =
            self.generate_with_options(&x_norm, &x_stamp, &y_stamp, req, uniforms, options)?;

        let paths = to_f32_vec(&generated.paths);
        let raw: Vec<f32> = paths
            .chunks_exact(6)
            .flat_map(|row| (0..6).map(move |j| row[j] * (stats.std[j] + EPSILON) + stats.mean[j]))
            .collect();
        Ok(ForecastOutput {
            sample_count: req.sample_count as usize,
            pred_len: req.pred_len as usize,
            repaired: repair(&raw),
            raw,
            s1_tokens: Vec::<i64>::try_from(&generated.s1.to_device(Device::Cpu).view([-1]))?,
            s2_tokens: Vec::<i64>::try_from(&generated.s2.to_device(Device::Cpu).view([-1]))?,
            normalization: stats,
        })
    }

    /// `auto_regressive_inference` for one series: normalised context `[1, L, 6]`, stamps `[1, L, 5]`
    /// and `[1, H, 5]` (int64). Returns paths `[N, H, 6]` in normalised units.
    ///
    /// With `req.use_cache`, the first step prefills a cache of `max_context` positions with the
    /// history window of the single series and repeats it to every path; each later step appends the
    /// previous step's tokens as one row. Once the window would pass `max_context`, the cache is
    /// dropped for good and every remaining step recomputes the window, as without the cache.
    pub fn generate(
        &self,
        x_norm: &Tensor,
        x_stamp: &Tensor,
        y_stamp: &Tensor,
        req: &ForecastRequest,
        uniforms: &mut dyn UniformSource,
    ) -> Result<Generated> {
        self.generate_with_options(
            x_norm,
            x_stamp,
            y_stamp,
            req,
            uniforms,
            InferenceOptions::default(),
        )
    }

    /// Normalized-input inference with explicit conditioning. History/future canonical IDs must
    /// match the requested name. `req.use_cache` remains the only cache switch.
    pub fn generate_with_options(
        &self,
        x_norm: &Tensor,
        x_stamp: &Tensor,
        y_stamp: &Tensor,
        req: &ForecastRequest,
        uniforms: &mut dyn UniformSource,
        options: InferenceOptions<'_>,
    ) -> Result<Generated> {
        let _guard = tch::no_grad_guard();
        let timeframe = self.model.timeframe_id(options.timeframe)?;
        req.sampling.validate()?;
        let size = x_norm.size();
        if size.len() != 3
            || size[0] != 1
            || size[1] <= 0
            || size[2] != 6
            || req.pred_len <= 0
            || req.sample_count <= 0
            || self.max_context <= 0
        {
            return request(
                "expected one nonempty normalized series [1,L,6] and positive request sizes",
            );
        }
        let width = if timeframe.is_some() { 6 } else { 5 };
        if x_stamp.size() != [1, size[1], width] || y_stamp.size() != [1, req.pred_len, width] {
            return request(format!(
                "expected history/future stamps [1,L,{width}] and [1,H,{width}]"
            ));
        }
        if x_norm.kind() != Kind::Float
            || x_stamp.kind() != Kind::Int64
            || y_stamp.kind() != Kind::Int64
            || x_norm.device() != self.device()
            || x_stamp.device() != self.device()
            || y_stamp.device() != self.device()
        {
            return request(
                "normalized values must be float32 and stamps int64 on the model device",
            );
        }
        if let Some(id) = timeframe {
            if x_stamp.select(2, 5).eq(id).all().int64_value(&[]) != 1
                || y_stamp.select(2, 5).eq(id).all().int64_value(&[]) != 1
            {
                return request(
                    "context and forecast timeframe stamps must match the requested identity",
                );
            }
        }
        let n = req.sample_count;
        let horizon = req.pred_len;
        let history = x_norm.size()[1];
        let total = history + horizon;
        let device = x_norm.device();

        // Encoding is identical across samples in eval mode: encode once, then repeat per path.
        let (pre, post) = self
            .tokenizer
            .encode(&x_norm.clamp(-f64::from(self.clip), f64::from(self.clip)));
        let full_pre = Tensor::zeros([n, total], (Kind::Int64, device));
        let full_post = Tensor::zeros([n, total], (Kind::Int64, device));
        full_pre
            .narrow(1, 0, history)
            .copy_(&pre.repeat_interleave_self_int(n, 0, None));
        full_post
            .narrow(1, 0, history)
            .copy_(&post.repeat_interleave_self_int(n, 0, None));
        let stamps = Tensor::cat(&[x_stamp, y_stamp], 1).repeat_interleave_self_int(n, 0, None);
        self.model.check_inputs(&full_pre, &full_post, &stamps)?;

        // Uniforms in the order of the Python loop: per step, one per path for s1, then for s2.
        let u = uniform_tensor(uniforms, &[horizon, 2, n], device)?;
        let s1_steps = Tensor::zeros([horizon, n], (Kind::Int64, device));
        let s2_steps = Tensor::zeros([horizon, n], (Kind::Int64, device));
        let mut cache: Option<KvCache> = None;
        let mut tables = None;
        for i in 0..horizon {
            let end = history + i;
            let start = (end - self.max_context).max(0);
            let len = end - start;
            let (logits, context) = if req.use_cache && i == 0 {
                let mut prefill = self.model.new_cache(1, self.max_context);
                let (logits, _) = self.model.decode_s1_cached(
                    &pre.narrow(1, start, len),
                    &post.narrow(1, start, len),
                    &x_stamp.narrow(1, start, len),
                    &mut prefill,
                )?;
                self.model.prepare_s2_cache(&mut prefill)?;
                tables = Some(self.model.cache_tables(&prefill));
                if n > 1 {
                    prefill.repeat_interleave(n);
                }
                let context = prefill.context();
                cache = Some(prefill);
                (logits.repeat_interleave_self_int(n, 0, None), context)
            } else if let Some(c) = cache.as_mut().filter(|_| end <= self.max_context) {
                self.model.decode_s1_cached(
                    &full_pre.narrow(1, end - 1, 1),
                    &full_post.narrow(1, end - 1, 1),
                    &stamps.narrow(1, end - 1, 1),
                    c,
                )?
            } else {
                // A slid window changes every hidden state and rotary origin: never reuse the cache.
                cache = None;
                let ids = full_pre.narrow(1, start, len);
                let post_ids = full_post.narrow(1, start, len);
                let stamp = stamps.narrow(1, start, len);
                match &tables {
                    Some(tables) => self
                        .model
                        .decode_s1_with_tables(&ids, &post_ids, &stamp, tables),
                    None => self.model.decode_s1_last(&ids, &post_ids, &stamp),
                }
            };
            let s1 = draw(
                &probabilities(&logits.select(1, -1), &req.sampling),
                &u.get(i).get(0),
            );
            let query = s1.unsqueeze(1);
            let logits_post = match (&mut cache, &tables) {
                (Some(cache), _) => self.model.decode_s2_cached(cache, &query)?,
                (None, Some(tables)) => self.model.decode_s2_with_tables(&context, &query, tables),
                (None, None) => self.model.decode_s2(&context, &query),
            };
            let s2 = draw(
                &probabilities(&logits_post.select(1, -1), &req.sampling),
                &u.get(i).get(1),
            );
            full_pre.select(1, end).copy_(&s1);
            full_post.select(1, end).copy_(&s2);
            s1_steps.select(0, i).copy_(&s1);
            s2_steps.select(0, i).copy_(&s2);
        }

        let paths = if horizon <= self.max_context {
            let start = (total - self.max_context).max(0);
            let decoded = self.tokenizer.decode(
                &full_pre.narrow(1, start, total - start),
                &full_post.narrow(1, start, total - start),
            );
            decoded.narrow(1, decoded.size()[1] - horizon, horizon)
        } else {
            let rows: Vec<Tensor> = (0..horizon)
                .map(|i| {
                    let end = history + i + 1;
                    let start = (end - self.max_context).max(0);
                    let decoded = self.tokenizer.decode(
                        &full_pre.narrow(1, start, end - start),
                        &full_post.narrow(1, start, end - start),
                    );
                    decoded.select(1, -1)
                })
                .collect();
            Tensor::stack(&rows, 1)
        };
        Ok(Generated {
            paths,
            s1: s1_steps,
            s2: s2_steps,
        })
    }
}

/// Output of [`Engine::generate`]: normalised paths `[N, H, 6]` and token ids `[H, N]`.
pub struct Generated {
    pub paths: Tensor,
    pub s1: Tensor,
    pub s2: Tensor,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditioned_generation_matches_cache_and_rejects_changed_future_identity() {
        let engine = crate::test_support::tiny_engine_with_timeframes(&["H1", "M5"], None).unwrap();
        let x = Tensor::arange(30, (Kind::Float, Device::Cpu)).view([1, 5, 6]) / 10.0;
        let history_wall: Vec<i64> = (0..5).map(|i| 1_700_000_000 + i * 60).collect();
        let future_wall: Vec<i64> = (5..14).map(|i| 1_700_000_000 + i * 60).collect();
        let req = ForecastRequest {
            pred_len: 9,
            use_cache: true,
            sample_count: 3,
            sampling: SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.9,
            },
            future_wall_seconds: future_wall.clone(),
        };
        for (name, id) in [("H1", 4), ("M5", 1)] {
            let history = stamps(&history_wall, Device::Cpu, Some(id));
            let future = stamps(&future_wall, Device::Cpu, Some(id));
            let run = |cached| {
                let mut req = req.clone();
                req.use_cache = cached;
                engine
                    .generate_with_options(
                        &x,
                        &history,
                        &future,
                        &req,
                        &mut crate::SplitMix64::new(77),
                        InferenceOptions {
                            timeframe: Some(name),
                        },
                    )
                    .unwrap()
            };
            let oracle = run(false);
            let cached = run(true);
            assert!(oracle.s1.equal(&cached.s1));
            assert!(oracle.s2.equal(&cached.s2));
            assert!(oracle.paths.equal(&cached.paths));
            let _ = future
                .narrow(1, 4, 1)
                .narrow(2, 5, 1)
                .fill_(if id == 4 { 1 } else { 4 });
            let failed = engine.generate_with_options(
                &x,
                &history,
                &future,
                &req,
                &mut crate::SplitMix64::new(77),
                InferenceOptions {
                    timeframe: Some(name),
                },
            );
            assert!(failed.is_err());
        }
        let series = Series {
            wall_seconds: history_wall,
            values: vec![[1.0; 6]; 5],
        };
        assert!(engine
            .forecast(&series, &req, &mut crate::SplitMix64::new(7))
            .is_err());
        let output = engine
            .forecast_with_options(
                &series,
                &req,
                &mut crate::SplitMix64::new(7),
                InferenceOptions {
                    timeframe: Some("H1"),
                },
            )
            .unwrap();
        assert_eq!(output.raw.len(), 3 * 9 * 6);
    }

    #[test]
    fn dependency_cached_forecasts_match_oracle_for_shared_prefill_and_slides() {
        let engine = crate::test_support::tiny_engine();
        for (history, horizon) in [(1, 1), (5, 3), (5, 9), (8, 4), (12, 4)] {
            let series = Series {
                wall_seconds: (0..history).map(|i| 1_700_000_000 + i * 60).collect(),
                values: (0..history)
                    .map(|i| {
                        let price = 100.0 + (i as f64).sin();
                        [
                            price,
                            price + 1.0,
                            price - 1.0,
                            price + 0.1,
                            10.0 + i as f64,
                            1200.0,
                        ]
                    })
                    .collect(),
            };
            for paths in [1, 4] {
                let mut req = ForecastRequest {
                    pred_len: horizon,
                    sample_count: paths,
                    use_cache: false,
                    sampling: SamplingParams {
                        temperature: 0.9,
                        top_k: 0,
                        top_p: 0.9,
                    },
                    future_wall_seconds: (history..history + horizon)
                        .map(|i| 1_700_000_000 + i * 60)
                        .collect(),
                };
                for seed in [7, 901] {
                    req.use_cache = false;
                    let oracle = engine
                        .forecast(&series, &req, &mut crate::SplitMix64::new(seed))
                        .unwrap();
                    req.use_cache = true;
                    let cached = engine
                        .forecast(&series, &req, &mut crate::SplitMix64::new(seed))
                        .unwrap();
                    assert_eq!(cached.s1_tokens, oracle.s1_tokens);
                    assert_eq!(cached.s2_tokens, oracle.s2_tokens);
                    assert_eq!(cached.raw, oracle.raw);
                    assert_eq!(cached.repaired, oracle.repaired);
                }
            }
        }
    }

    #[test]
    fn repair_encloses_open_and_close() {
        let row = [10.0f32, 9.0, 11.0, 12.0, -1.0, -2.0];
        assert_eq!(repair(&row), vec![10.0, 12.0, 10.0, 12.0, 0.0, 0.0]);
    }

    #[test]
    fn normalization_is_population_std() {
        let x = [[1.0f32; 6], [3.0; 6]];
        let stats = normalization(&x);
        assert_eq!(stats.mean, [2.0; 6]);
        assert_eq!(stats.std, [1.0; 6]);
        let norm = normalize(&x, &stats, 5.0);
        assert!((norm[0] + 1.0 / (1.0 + EPSILON)).abs() < 1e-7);
    }

    #[test]
    fn missing_volume_and_amount_are_imputed() {
        let s = Series::from_columns(vec![0], &[[1.0, 4.0, 1.0, 2.0]], None, None);
        assert_eq!(s.values[0], [1.0, 4.0, 1.0, 2.0, 0.0, 0.0]);
        let s = Series::from_columns(vec![0], &[[1.0, 4.0, 1.0, 2.0]], Some(&[2.0]), None);
        assert_eq!(s.values[0][5], 4.0);
    }
}
