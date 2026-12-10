//! Bounded workspace, independent per-chunk draws. See `kronos_ops/forecast_chunks.py`.
use crate::error::{request, Result};
use crate::token_draws::Seeded;
use crate::{Engine, ForecastOutput, ForecastRequest, InferenceOptions, Series};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ChunkInfo {
    pub offset: i64,
    pub count: i64,
    pub seed: u64,
}

// NumPy SeedSequence([seed, index]).generate_state(1, uint64)[0] >> 1.
// See rust/THIRD_PARTY_NOTICES.md for the SeedSequence license.
pub fn chunk_seed(seed: u64, index: u64) -> u64 {
    fn hash(x: u32, key: &mut u32, multiplier: u32) -> u32 {
        let value = x ^ *key;
        *key = key.wrapping_mul(multiplier);
        let value = value.wrapping_mul(*key);
        value ^ (value >> 16)
    }
    let mut words = [0; 4];
    let mut pos = 0;
    for v in [seed, index] {
        words[pos] = v as u32;
        pos += 1;
        if v > u32::MAX as u64 {
            words[pos] = (v >> 32) as u32;
            pos += 1;
        }
    }
    let mut key = 0x43b0d7e5;
    let mut pool = words.map(|w| hash(w, &mut key, 0x931e8875));
    for src in 0..4 {
        let x = pool[src];
        for (dst, v) in pool.iter_mut().enumerate() {
            if dst != src {
                let mixed = v
                    .wrapping_mul(0xca01f9dd)
                    .wrapping_sub(hash(x, &mut key, 0x931e8875).wrapping_mul(0x4973f715));
                *v = mixed ^ (mixed >> 16);
            }
        }
    }
    let mut key = 0x8b51f9dd;
    let lo = hash(pool[0], &mut key, 0x58f38ded) as u64;
    let hi = hash(pool[1], &mut key, 0x58f38ded) as u64;
    ((hi << 32) | lo) >> 1
}

impl Engine {
    /// Calls `visit` once per completed chunk; an error stops before the next draw.
    /// One fitting chunk uses the ordinary native seed unchanged.
    pub fn visit_chunks(
        &self,
        series: &Series,
        req: &ForecastRequest,
        options: InferenceOptions<'_>,
        source: impl Into<Seeded>,
        chunk_size: i64,
        mut visit: impl FnMut(ChunkInfo, ForecastOutput) -> Result<()>,
    ) -> Result<()> {
        let Seeded(algorithm, seed) = source.into();
        if req.sample_count <= 0
            || chunk_size <= 0
            || req.pred_len <= 0
            || self.max_context <= 0
            || series.values.is_empty()
        {
            return request(
                "chunk size, sample count, horizon, history and context must be positive",
            );
        }
        let history = series.values.len().min(self.max_context as usize) as i64;
        let (slots, workspace) = self.sample_limits(history, req.pred_len);
        let limit = chunk_size.min(slots.min(workspace) as i64);
        if limit == 0 {
            return request("one sample exceeds the forecast allocation bounds");
        }
        let mut part = req.clone();
        let mut offset = 0;
        while offset < req.sample_count {
            part.sample_count = limit.min(req.sample_count - offset);
            let s = if req.sample_count <= limit {
                seed
            } else {
                chunk_seed(seed, (offset / limit) as u64)
            };
            let out =
                self.forecast_with_options(series, &part, &mut Seeded(algorithm, s), options)?;
            visit(
                ChunkInfo {
                    offset,
                    count: part.sample_count,
                    seed: s,
                },
                out,
            )?;
            offset += part.sample_count;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numpy_seed_sequence_vectors() {
        for (seed, index, expected) in [
            (0, 0, 7896617691693857887),
            (17, 1, 5847078302414191957),
            (1 << 32, 3, 5276725955892761082),
            (u64::MAX, (1 << 32) + 7, 26485468112454709),
        ] {
            assert_eq!(chunk_seed(seed, index), expected);
        }
    }
}
