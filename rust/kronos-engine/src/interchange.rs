//! Small JSON batch adapter. The engine owns forecast validation and allocation bounds.
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::calendar::parse_timestamp;
use crate::error::{request, Error, Result};
use crate::token_draws::{GeneratorKind, Seeded};
use crate::{Engine, ForecastRequest, SamplingParams, Series};

pub const MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_RESPONSE_BYTES: usize = 128 * 1024 * 1024;
const MAX_RESULT_CELLS: usize = 2_000_000;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingInput {
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
    pub generator: GeneratorKind,
}
impl Default for SamplingInput {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.9,
            generator: GeneratorKind::default(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SeriesInput {
    pub id: String,
    pub timestamps: Vec<String>,
    /// Consistent OHLC, OHLCV or OHLCVA rows. Missing channels use Series::from_columns.
    pub values: Vec<Vec<f64>>,
    pub future_timestamps: Vec<String>,
    pub sample_count: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_size: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeframe: Option<String>,
    #[serde(default)]
    pub sampling: SamplingInput,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BatchRequest {
    pub schema_version: u32,
    pub request_id: String,
    pub series: Vec<SeriesInput>,
    #[serde(default)]
    pub use_cache: bool,
}

#[derive(Debug, Serialize)]
pub struct SeriesResponse {
    pub id: String,
    pub timestamps: Vec<String>,
    pub mean: Vec<[f32; 6]>,
    pub raw_paths: Vec<Vec<[f32; 6]>>,
    pub repaired_paths: Vec<Vec<[f32; 6]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunks: Option<Vec<crate::chunks::ChunkInfo>>,
}

#[derive(Debug, Serialize)]
pub struct BatchResponse {
    pub schema_version: u32,
    pub request_id: String,
    pub columns: [&'static str; 6],
    pub series: Vec<SeriesResponse>,
}

impl SeriesInput {
    fn engine_input(&self, use_cache: bool) -> Result<(Series, ForecastRequest)> {
        let width = self.values.first().map_or(0, Vec::len);
        if !(4..=6).contains(&width) || self.values.iter().any(|row| row.len() != width) {
            return request(
                "values must contain consistently 4 (OHLC), 5 (OHLCV) or 6 (OHLCVA) columns",
            );
        }
        let stamps = self
            .timestamps
            .iter()
            .chain(&self.future_timestamps)
            .map(|value| {
                parse_timestamp(value).ok_or_else(|| {
                    Error::Request(format!(
                        "invalid whole-second naive/UTC timestamp {value:?}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if stamps.is_empty()
            || stamps
                .iter()
                .any(|stamp| stamp.clock_kind != stamps[0].clock_kind)
        {
            return request("timestamps must share one naive or UTC clock");
        }
        let history: Vec<_> = stamps[..self.timestamps.len()]
            .iter()
            .map(|stamp| stamp.wall_seconds)
            .collect();
        let future: Vec<_> = stamps[self.timestamps.len()..]
            .iter()
            .map(|stamp| stamp.wall_seconds)
            .collect();
        let ohlc: Vec<[f64; 4]> = self
            .values
            .iter()
            .map(|row| row[..4].try_into().unwrap())
            .collect();
        let volume: Vec<_> = self
            .values
            .iter()
            .filter_map(|row| row.get(4).copied())
            .collect();
        let amount: Vec<_> = self
            .values
            .iter()
            .filter_map(|row| row.get(5).copied())
            .collect();
        let series = Series::from_columns(
            history,
            &ohlc,
            (width >= 5).then_some(volume.as_slice()),
            (width == 6).then_some(amount.as_slice()),
        );
        let req = ForecastRequest {
            pred_len: i64::try_from(future.len())
                .map_err(|_| Error::Request("horizon too large".into()))?,
            sample_count: i64::try_from(self.sample_count)
                .map_err(|_| Error::Request("sample count too large".into()))?,
            sampling: SamplingParams {
                temperature: self.sampling.temperature,
                top_k: self.sampling.top_k,
                top_p: self.sampling.top_p,
            },
            future_wall_seconds: future,
            use_cache,
        };
        Ok((series, req))
    }
}

pub fn parse_request(bytes: &[u8]) -> Result<BatchRequest> {
    if bytes.len() > MAX_REQUEST_BYTES {
        return request("JSON request exceeds 32 MiB");
    }
    serde_json::from_slice(bytes).map_err(|error| Error::Request(error.to_string()))
}

fn paths(values: &[f32], horizon: usize) -> impl Iterator<Item = Vec<[f32; 6]>> + '_ {
    values.chunks_exact(horizon * 6).map(|path| {
        path.chunks_exact(6)
            .map(|row| row.try_into().unwrap())
            .collect()
    })
}

/// Load the engine once, then execute each independent series with its own seed.
/// The adapter adds only wire-format and aggregate response bounds; no second
/// workspace formula, chunk policy, checkpoint receipt or forecast semantics.
pub fn forecast_batch(engine: &Engine, batch: &BatchRequest) -> Result<BatchResponse> {
    if batch.schema_version != 1
        || batch.request_id.is_empty()
        || batch.request_id.len() > 128
        || batch.series.is_empty()
        || batch.series.len() > 64
    {
        return request("schema 1, a request id and 1..=64 series are required");
    }
    let mut ids = BTreeSet::new();
    let mut cells = 0usize;
    for item in &batch.series {
        if item.id.is_empty() || item.id.len() > 128 || !ids.insert(&item.id) {
            return request("series ids must be nonempty and unique");
        }
        cells = item
            .sample_count
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(item.future_timestamps.len()))
            .and_then(|n| n.checked_mul(6))
            .and_then(|n| n.checked_add(cells))
            .filter(|n| *n <= MAX_RESULT_CELLS)
            .ok_or_else(|| Error::Request("batch exceeds 2,000,000 output cells".into()))?;
    }
    let mut results = Vec::with_capacity(batch.series.len());
    for item in &batch.series {
        let (series, req) = item.engine_input(batch.use_cache)?;
        let options = crate::InferenceOptions {
            timeframe: item.timeframe.as_deref(),
        };
        let mut response = SeriesResponse {
            id: item.id.clone(),
            timestamps: item.future_timestamps.clone(),
            mean: Vec::new(),
            raw_paths: Vec::new(),
            repaired_paths: Vec::new(),
            chunks: item.chunk_size.map(|_| Vec::new()),
        };
        let mut append = |info: crate::chunks::ChunkInfo, out: crate::ForecastOutput| {
            out.validate_paths()?;
            response.mean.resize(out.pred_len, [0.0; 6]);
            for path in out.repaired.chunks_exact(out.pred_len * 6) {
                for (acc, row) in response.mean.iter_mut().zip(path.chunks_exact(6)) {
                    for (a, v) in acc.iter_mut().zip(row) {
                        *a += v;
                    }
                }
            }
            response.raw_paths.extend(paths(&out.raw, out.pred_len));
            response
                .repaired_paths
                .extend(paths(&out.repaired, out.pred_len));
            if let Some(chunks) = &mut response.chunks {
                chunks.push(info);
            }
            Ok(())
        };
        if let Some(size) = item.chunk_size {
            engine.visit_chunks(
                &series,
                &req,
                options,
                Seeded(item.sampling.generator, item.seed),
                size,
                &mut append,
            )?;
        } else {
            let out = engine.forecast_with_options(
                &series,
                &req,
                &mut Seeded(item.sampling.generator, item.seed),
                options,
            )?;
            append(
                crate::chunks::ChunkInfo {
                    offset: 0,
                    count: req.sample_count,
                    seed: item.seed,
                },
                out,
            )?;
        }
        for value in response.mean.iter_mut().flatten() {
            *value /= item.sample_count as f32;
            if !value.is_finite() {
                return request("forecast mean contains a nonfinite value");
            }
        }
        results.push(response);
    }
    Ok(BatchResponse {
        schema_version: 1,
        request_id: batch.request_id.clone(),
        columns: crate::forecast::COLUMNS,
        series: results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn batch() -> BatchRequest {
        parse_request(
            &serde_json::to_vec(&json!({"schema_version":1,"request_id":"fixture",
            "series":[{"id":"first","timestamps":["2024-01-01T00:00:00Z","2024-01-01T00:01:00Z"],
                "values":[[100,102,99,101],[101,103,100,102]],
                "future_timestamps":["2024-01-01T00:02:00Z"],"sample_count":3,"seed":7}]}))
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn optional_channels_use_the_engine_imputation() {
        let mut b = batch();
        let (series, _) = b.series[0].engine_input(false).unwrap();
        assert_eq!(&series.values[0][4..], &[0.0, 0.0]);
        for row in &mut b.series[0].values {
            row.push(2.0);
        }
        let (series, _) = b.series[0].engine_input(false).unwrap();
        assert_eq!(&series.values[0][4..], &[2.0, 201.0]);
    }

    #[test]
    fn batch_matches_individual_engine_calls_and_order_is_independent() {
        let engine = crate::test_support::tiny_engine();
        let mut b = batch();
        let mut second = b.series[0].clone();
        second.id = "second".into();
        second.seed = 42;
        b.series.push(second);
        for use_cache in [false, true] {
            b.use_cache = use_cache;
            let response = forecast_batch(&engine, &b).unwrap();
            for (item, result) in b.series.iter().zip(response.series) {
                let (series, req) = item.engine_input(use_cache).unwrap();
                let single = engine
                    .forecast(&series, &req, &mut crate::SplitMix64::new(item.seed))
                    .unwrap();
                assert!(paths(&single.raw, single.pred_len).eq(result.raw_paths.iter().cloned()));
                assert!(paths(&single.repaired, single.pred_len)
                    .eq(result.repaired_paths.iter().cloned()));
                assert_eq!(
                    result.mean.iter().flatten().copied().collect::<Vec<_>>(),
                    single.mean()
                );
            }
            b.series.reverse();
        }
    }

    #[test]
    fn malformed_input_and_engine_bounds_are_preserved() {
        let mut engine = crate::test_support::tiny_engine();
        let mut b = batch();
        b.series[0].timestamps.pop();
        assert!(forecast_batch(&engine, &b).is_err());
        let mut b = batch();
        b.series[0].values[0].push(1.0);
        assert!(forecast_batch(&engine, &b).is_err());
        let mut b = batch();
        b.series[0].sample_count = usize::MAX;
        assert!(forecast_batch(&engine, &b).is_err());
        let mut b = batch();
        b.series[0].future_timestamps[0] = "2024-01-01".into();
        assert!(forecast_batch(&engine, &b).is_err());
        let mut b = batch();
        b.series[0].sampling.top_p = -1.0;
        assert!(forecast_batch(&engine, &b).is_err());
        engine.max_context = i64::MAX;
        assert!(forecast_batch(&engine, &batch()).is_err());
    }
}
