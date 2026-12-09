//! The `Kronos` predictor in eval mode: `decode_s1`, `decode_s1_last`, `decode_s1_cached` and
//! `decode_s2` (`model/kronos.py`), including explicit timeframe conditioning.

use std::path::Path;

use tch::{Device, Kind, Tensor};

use crate::checkpoint::{read_config_observed, PredictorConfig, Weights};
use crate::error::{Error, Result};
use crate::nn::{
    repeat_rows, BlockStack, CrossAttention, CrossCache, Embedding, Linear, RmsNorm, RopeTable,
    StackCache,
};

/// Heads of `DependencyAwareLayer`: the model builds it with its default of 4, not with `n_heads`.
const DEPENDENCY_HEADS: i64 = 4;

/// Stable identities of `model/timeframes.py`; checkpoint subsets never renumber these rows.
pub const TIMEFRAME_NAMES: [&str; 9] = ["M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"];

/// Calendar embedding tables, in the column order of `calc_time_stamps`.
const CALENDAR: [(&str, i64); 5] = [
    ("minute", 60),
    ("hour", 24),
    ("weekday", 7),
    ("day", 32),
    ("month", 13),
];

/// Request-local, append-only KV cache of [`Kronos::decode_s1_cached`]: per block the rotated keys
/// and values `[B, H, capacity, d / H]`, the normed context `[B, capacity, d]`, and the number of
/// filled positions. It never slides: once the window would pass `capacity`, the caller drops it and
/// recomputes the context.
pub struct KvCache {
    stack: StackCache,
    context: Tensor,
    length: i64,
    capacity: i64,
    dependency: Option<CrossCache>,
    timeframe_ids: Option<Tensor>,
}

/// Read-only table handles survive cache disposal at a slide, without retaining K/V buffers.
pub(crate) struct InferenceTables {
    trunk: Option<RopeTable>,
    dependency: RopeTable,
}

impl KvCache {
    /// Context rows of the filled positions, `[B, len, d]`.
    pub fn context(&self) -> Tensor {
        self.context.narrow(1, 0, self.length)
    }

    /// Repeats each batch row `n` times, as the forecast loop expands the shared prefill of one
    /// series to its sample paths.
    pub fn repeat_interleave(&mut self, n: i64) {
        self.stack.repeat_interleave(n, self.length);
        self.context = repeat_rows(&self.context, 1, self.length, n);
        if let Some(dependency) = &mut self.dependency {
            dependency.repeat_interleave(n);
        }
        if let Some(ids) = &mut self.timeframe_ids {
            *ids = ids.repeat_interleave_self_int(n, 0, None);
        }
    }
}

pub struct Kronos {
    pub config: PredictorConfig,
    emb_s1: Embedding,
    emb_s2: Embedding,
    fusion_proj: Linear,
    time_emb: Vec<Embedding>,
    timeframe_embedding: Option<Embedding>,
    transformer: BlockStack,
    norm: RmsNorm,
    dep_attn: CrossAttention,
    dep_norm: RmsNorm,
    proj_s1: Linear,
    proj_s2: Linear,
    device: Device,
}

impl Kronos {
    /// Loads `config.json` and `model.safetensors` from `dir` strictly onto `device`.
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        Self::load_observed(dir, device, &mut |_, _| {})
    }

    pub(crate) fn load_observed(
        dir: &Path,
        device: Device,
        observe: &mut dyn FnMut(&str, &[u8]),
    ) -> Result<Self> {
        let c: PredictorConfig = read_config_observed(dir, observe)?;
        if c.timeframes
            .iter()
            .any(|name| !TIMEFRAME_NAMES.contains(&name.as_str()))
            || c.timeframes
                .iter()
                .enumerate()
                .any(|(i, name)| c.timeframes[..i].contains(name))
        {
            return Err(Error::Checkpoint {
                path: dir.to_path_buf(),
                message: "timeframes must be unique canonical names from M1 through MN1".into(),
            });
        }
        let mut w = Weights::open_observed(dir, device, observe)?;
        let d = c.d_model;
        let (vocab_s1, vocab_s2) = (1i64 << c.s1_bits, 1i64 << c.s2_bits);
        let time_emb = CALENDAR
            .iter()
            .map(|(name, rows)| {
                let key = if c.learn_te {
                    format!("time_emb.{name}_embed.weight")
                } else {
                    format!("time_emb.{name}_embed.emb.weight")
                };
                Embedding::load(&mut w, &key, *rows, d)
            })
            .collect::<Result<Vec<_>>>()?;
        let model = Self {
            emb_s1: Embedding::load(&mut w, "embedding.emb_s1.weight", vocab_s1, d)?,
            emb_s2: Embedding::load(&mut w, "embedding.emb_s2.weight", vocab_s2, d)?,
            fusion_proj: Linear::load(&mut w, "embedding.fusion_proj", 2 * d, d, true)?,
            time_emb,
            timeframe_embedding: if c.timeframes.is_empty() {
                None
            } else {
                Some(Embedding::load(
                    &mut w,
                    "timeframe_embedding.weight",
                    TIMEFRAME_NAMES.len() as i64,
                    d,
                )?)
            },
            transformer: BlockStack::load(
                &mut w,
                "transformer",
                c.n_layers,
                d,
                c.n_heads,
                c.ff_dim,
                dir,
            )?,
            norm: RmsNorm::load(&mut w, "norm", d)?,
            dep_attn: CrossAttention::load(&mut w, "dep_layer.cross_attn", d, DEPENDENCY_HEADS)?,
            dep_norm: RmsNorm::load(&mut w, "dep_layer.norm", d)?,
            proj_s1: Linear::load(&mut w, "head.proj_s1", d, vocab_s1, true)?,
            proj_s2: Linear::load(&mut w, "head.proj_s2", d, vocab_s2, true)?,
            device,
            config: c,
        };
        w.finish()?;
        Ok(model)
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Resolve an explicit request condition. No timeframe is inferred from timestamp spacing.
    pub fn timeframe_id(&self, name: Option<&str>) -> Result<Option<i64>> {
        match (self.config.timeframes.is_empty(), name) {
            (true, None) => Ok(None),
            (true, Some(_)) => Err(Error::Request(
                "legacy model does not accept timeframe conditioning".into(),
            )),
            (false, None) => Err(Error::Request(
                "conditioned model requires an explicit timeframe".into(),
            )),
            (false, Some(name)) => {
                if !self.config.timeframes.iter().any(|value| value == name) {
                    return Err(Error::Request(format!(
                        "unsupported timeframe {name:?} for this checkpoint"
                    )));
                }
                let id = TIMEFRAME_NAMES
                    .iter()
                    .position(|&value| value == name)
                    .ok_or_else(|| {
                        Error::Request("checkpoint timeframe registry was modified".into())
                    })?;
                Ok(Some(id as i64))
            }
        }
    }

    /// `HierarchicalEmbedding` plus `TemporalEmbedding`: ids `[B, L]` int64 and calendar stamps
    /// `[B, L, 5]` int64 (minute, hour, weekday, day, month).
    fn embed(&self, s1_ids: &Tensor, s2_ids: &Tensor, stamp: &Tensor) -> Tensor {
        let scale = (self.config.d_model as f64).sqrt();
        let s1 = self.emb_s1.forward(s1_ids) * scale;
        let s2 = self.emb_s2.forward(s2_ids) * scale;
        let x = self.fusion_proj.forward(&Tensor::cat(&[s1, s2], -1));
        // Python sums hour + weekday + day + month + minute, in that order.
        let field = |i: usize| self.time_emb[i].forward(&stamp.select(2, i as i64));
        let temporal = field(1) + field(2) + field(3) + field(4) + field(0);
        let x = x + temporal;
        match &self.timeframe_embedding {
            Some(embedding) => x + embedding.forward(&stamp.select(2, 5)),
            None => x,
        }
    }

    /// Transformer trunk and final norm: the context `[B, L, d_model]`.
    fn context(&self, s1_ids: &Tensor, s2_ids: &Tensor, stamp: &Tensor) -> Tensor {
        self.norm
            .forward(&self.transformer.forward(&self.embed(s1_ids, s2_ids, stamp)))
    }

    /// `decode_s1`: s1 logits for every position `[B, L, 2^s1_bits]` and the context.
    pub fn decode_s1(&self, s1_ids: &Tensor, s2_ids: &Tensor, stamp: &Tensor) -> (Tensor, Tensor) {
        let context = self.context(s1_ids, s2_ids, stamp);
        (self.proj_s1.forward(&context), context)
    }

    /// `decode_s1_last`: s1 logits of the last position `[B, 1, 2^s1_bits]` and the full context.
    pub fn decode_s1_last(
        &self,
        s1_ids: &Tensor,
        s2_ids: &Tensor,
        stamp: &Tensor,
    ) -> (Tensor, Tensor) {
        let context = self.context(s1_ids, s2_ids, stamp);
        let last = context.narrow(1, context.size()[1] - 1, 1);
        (self.proj_s1.forward(&last), context)
    }

    /// An empty KV cache of `capacity` positions for `batch` rows.
    pub fn new_cache(&self, batch: i64, capacity: i64) -> KvCache {
        KvCache {
            stack: self.transformer.new_cache(batch, capacity, self.device),
            context: Tensor::empty(
                [batch, capacity, self.config.d_model],
                (Kind::Float, self.device),
            ),
            length: 0,
            capacity,
            dependency: None,
            timeframe_ids: None,
        }
    }

    /// `decode_s1_cached`: prefill (empty cache) or append the rows `[B, L]` that follow the cached
    /// positions. Returns the s1 logits of the last appended row `[B, 1, 2^s1_bits]` and the context
    /// of every cached position `[B, len, d_model]`.
    pub fn decode_s1_cached(
        &self,
        s1_ids: &Tensor,
        s2_ids: &Tensor,
        stamp: &Tensor,
        cache: &mut KvCache,
    ) -> Result<(Tensor, Tensor)> {
        if self.timeframe_embedding.is_some() {
            self.check_inputs(s1_ids, s2_ids, stamp)?;
        }
        let (batch, len) = (s1_ids.size()[0], s1_ids.size()[1]);
        let start = cache.length;
        let end = start + len;
        if end > cache.capacity {
            return Err(Error::Request(
                "KV cache cannot slide; recompute the context.".into(),
            ));
        }
        if batch != cache.context.size()[0] {
            return Err(Error::Request(format!(
                "KV cache holds {} rows, got {batch}",
                cache.context.size()[0]
            )));
        }
        if self.timeframe_embedding.is_some() {
            let ids = stamp.select(2, 5).select(1, 0);
            if start == 0 {
                cache.timeframe_ids = Some(ids.copy());
            } else if !cache
                .timeframe_ids
                .as_ref()
                .is_some_and(|previous| previous.equal(&ids))
            {
                return Err(Error::Request(
                    "KV cache timeframe identity mismatch".into(),
                ));
            }
        }
        let x = self.transformer.forward_cached(
            &self.embed(s1_ids, s2_ids, stamp),
            &mut cache.stack,
            start,
        );
        let x = self.norm.forward(&x);
        cache.context.narrow(1, start, len).copy_(&x);
        cache.length = end;
        Ok((
            self.proj_s1.forward(&x.narrow(1, len - 1, 1)),
            cache.context(),
        ))
    }

    /// Prepare dependency keys/values before a shared prefix expands to sample paths. Later calls
    /// project only the newly appended normalized context rows. S1-only users pay no S2 cost.
    pub fn prepare_s2_cache(&self, cache: &mut KvCache) -> Result<()> {
        if cache.length == 0 {
            return Err(Error::Request(
                "dependency cache needs a nonempty trunk context".into(),
            ));
        }
        let dependency = cache.dependency.get_or_insert_with(|| {
            self.dep_attn
                .new_cache(cache.context.size()[0], cache.capacity, self.device)
        });
        let missing = cache.length - dependency.length;
        if missing > 0 {
            self.dep_attn.append_context(
                &cache.context.narrow(1, dependency.length, missing),
                dependency,
            );
        }
        Ok(())
    }

    pub(crate) fn cache_tables(&self, cache: &KvCache) -> InferenceTables {
        InferenceTables {
            trunk: cache.stack.rope(),
            dependency: cache
                .dependency
                .as_ref()
                .expect("prepared dependency")
                .rope
                .shallow_clone(),
        }
    }

    pub(crate) fn decode_s1_with_tables(
        &self,
        s1: &Tensor,
        s2: &Tensor,
        stamp: &Tensor,
        tables: &InferenceTables,
    ) -> (Tensor, Tensor) {
        let context = self.norm.forward(
            &self
                .transformer
                .forward_with_rope(&self.embed(s1, s2, stamp), tables.trunk.as_ref()),
        );
        (
            self.proj_s1
                .forward(&context.narrow(1, context.size()[1] - 1, 1)),
            context,
        )
    }

    /// `decode_s2`: s2 logits `[B, Q, 2^s2_bits]` for s1 ids `[B, Q]` that stand for the last `Q`
    /// context positions (`DependencyAwareLayer` with causal cross-attention, then `proj_s2`).
    pub fn decode_s2(&self, context: &Tensor, s1_ids: &Tensor) -> Tensor {
        let sibling = self.emb_s1.forward(s1_ids);
        let attn = self.dep_attn.forward(&sibling, context);
        let q_len = sibling.size()[1];
        let suffix = context.narrow(1, context.size()[1] - q_len, q_len);
        self.proj_s2
            .forward(&self.dep_norm.forward(&(suffix + attn)))
    }

    /// Cached dependency attention for a suffix query. Its key/value prefix grows with the trunk;
    /// the caller must discard the entire `KvCache` when any earlier context token changes.
    pub fn decode_s2_cached(&self, cache: &mut KvCache, s1_ids: &Tensor) -> Result<Tensor> {
        let size = s1_ids.size();
        if size.len() != 2
            || size[0] != cache.context.size()[0]
            || size[1] <= 0
            || size[1] > cache.length
        {
            return Err(Error::Request(
                "S2 query must be a nonempty suffix of the cached context".into(),
            ));
        }
        self.prepare_s2_cache(cache)?;
        let sibling = self.emb_s1.forward(s1_ids);
        let attn = self.dep_attn.forward_cached(
            &sibling,
            cache.dependency.as_ref().expect("prepared dependency"),
        );
        let suffix = cache.context.narrow(1, cache.length - size[1], size[1]);
        Ok(self
            .proj_s2
            .forward(&self.dep_norm.forward(&(suffix + attn))))
    }

    pub(crate) fn decode_s2_with_tables(
        &self,
        context: &Tensor,
        s1_ids: &Tensor,
        tables: &InferenceTables,
    ) -> Tensor {
        let sibling = self.emb_s1.forward(s1_ids);
        let attn = self
            .dep_attn
            .forward_with_rope(&sibling, context, &tables.dependency);
        let suffix = context.narrow(1, context.size()[1] - sibling.size()[1], sibling.size()[1]);
        self.proj_s2
            .forward(&self.dep_norm.forward(&(suffix + attn)))
    }

    /// Checks token ids and stamps before they reach an embedding lookup.
    pub fn check_inputs(&self, s1_ids: &Tensor, s2_ids: &Tensor, stamp: &Tensor) -> Result<()> {
        let size = s1_ids.size();
        let width = if self.timeframe_embedding.is_some() {
            6
        } else {
            5
        };
        if size.len() != 2
            || size[0] == 0
            || size[1] == 0
            || s2_ids.size() != size
            || stamp.size() != [size[0], size[1], width]
        {
            return Err(Error::Request(format!(
                "expected nonempty ids [B, L] and stamps [B, L, {width}], got {size:?}, {:?}, {:?}",
                s2_ids.size(),
                stamp.size()
            )));
        }
        if s1_ids.kind() != Kind::Int64
            || s2_ids.kind() != Kind::Int64
            || stamp.kind() != Kind::Int64
        {
            return Err(Error::Request("ids and stamps must be int64".into()));
        }
        let within =
            |t: &Tensor, rows: i64| t.ge(0).logical_and(&t.lt(rows)).all().int64_value(&[]) == 1;
        let vocab_s1 = 1i64 << self.config.s1_bits;
        let vocab_s2 = 1i64 << self.config.s2_bits;
        if !within(s1_ids, vocab_s1) || !within(s2_ids, vocab_s2) {
            return Err(Error::Request("token id out of range".into()));
        }
        for (i, (name, rows)) in CALENDAR.iter().enumerate() {
            if !within(&stamp.select(2, i as i64), *rows) {
                return Err(Error::Request(format!("{name} stamp out of range")));
            }
        }
        if width == 6 {
            let ids = stamp.select(2, 5);
            let mut supported = Tensor::zeros_like(&ids).to_kind(Kind::Bool);
            for name in &self.config.timeframes {
                let id = self
                    .timeframe_id(Some(name))?
                    .expect("conditioned identity");
                supported = supported.logical_or(&ids.eq(id));
            }
            if supported.all().int64_value(&[]) != 1 {
                return Err(Error::Request(
                    "timeframe stamp is not supported by this checkpoint".into(),
                ));
            }
            if ids.eq_tensor(&ids.narrow(1, 0, 1)).all().int64_value(&[]) != 1 {
                return Err(Error::Request(
                    "each series must contain one consistent timeframe identity".into(),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditioned_cache_refuses_identity_switch_before_mutating_prefix() {
        let engine = crate::test_support::tiny_engine_with_timeframes(&["H1", "M5"], None).unwrap();
        let ids = Tensor::zeros([1, 2], (Kind::Int64, Device::Cpu));
        let stamp = Tensor::zeros([1, 2, 6], (Kind::Int64, Device::Cpu));
        let _ = stamp.narrow(2, 3, 2).fill_(1);
        let _ = stamp.narrow(2, 5, 1).fill_(4);
        let mut cache = engine.model.new_cache(1, 8);
        let _ = engine
            .model
            .decode_s1_cached(&ids, &ids, &stamp, &mut cache)
            .unwrap();
        let next_ids = ids.narrow(1, 0, 1);
        let next_stamp = stamp.narrow(1, 0, 1).copy();
        let _ = next_stamp.narrow(2, 5, 1).fill_(1);
        assert!(engine
            .model
            .decode_s1_cached(&next_ids, &next_ids, &next_stamp, &mut cache)
            .is_err());
        assert_eq!(cache.context().size()[1], 2);
        let _ = next_stamp.narrow(2, 5, 1).fill_(4);
        let (_, context) = engine
            .model
            .decode_s1_cached(&next_ids, &next_ids, &next_stamp, &mut cache)
            .unwrap();
        assert_eq!(context.size()[1], 3);
        cache.repeat_interleave(2);
        let repeated = next_ids.repeat([2, 1]);
        assert!(engine
            .model
            .decode_s1_cached(
                &repeated,
                &repeated,
                &next_stamp.repeat([2, 1, 1]),
                &mut cache
            )
            .is_ok());
    }

    #[test]
    fn conditioned_registry_is_canonical_and_stamps_must_be_consistent() {
        let engine = crate::test_support::tiny_engine_with_timeframes(&["H1", "M5"], None).unwrap();
        assert_eq!(engine.model.timeframe_id(Some("H1")).unwrap(), Some(4));
        assert_eq!(engine.model.timeframe_id(Some("M5")).unwrap(), Some(1));
        assert!(engine.model.timeframe_id(None).is_err());
        assert!(engine.model.timeframe_id(Some("m5")).is_err());
        assert!(engine.model.timeframe_id(Some("D1")).is_err());
        let ids = Tensor::zeros([1, 4], (Kind::Int64, Device::Cpu));
        let stamp = Tensor::zeros([1, 4, 6], (Kind::Int64, Device::Cpu));
        let _ = stamp.narrow(2, 3, 2).fill_(1);
        let _ = stamp.narrow(2, 5, 1).fill_(4);
        engine.model.check_inputs(&ids, &ids, &stamp).unwrap();
        let (h1, _) = engine.model.decode_s1(&ids, &ids, &stamp);
        let _ = stamp.narrow(2, 5, 1).fill_(1);
        let (m5, _) = engine.model.decode_s1(&ids, &ids, &stamp);
        assert!(
            !h1.allclose(&m5, 1e-5, 1e-6, false),
            "distinct nonzero condition rows must change logits"
        );
        let _ = stamp.narrow(1, 1, 1).narrow(2, 5, 1).fill_(4);
        assert!(engine.model.check_inputs(&ids, &ids, &stamp).is_err());
        let _ = stamp.narrow(2, 5, 1).fill_(0);
        assert!(engine.model.check_inputs(&ids, &ids, &stamp).is_err());
        assert!(engine
            .model
            .check_inputs(&ids, &ids, &stamp.to_kind(Kind::Float))
            .is_err());
        assert!(engine
            .model
            .check_inputs(&ids, &ids, &stamp.narrow(2, 0, 5))
            .is_err());
        let legacy = crate::test_support::tiny_engine();
        assert!(legacy.model.timeframe_id(Some("H1")).is_err());
    }

    #[test]
    fn malformed_conditioned_checkpoints_are_rejected_at_load() {
        for names in [vec!["H1", "H1"], vec!["h1"], vec!["H2"]] {
            assert!(crate::test_support::tiny_engine_with_timeframes(&names, None).is_err());
        }
        assert!(crate::test_support::tiny_engine_with_timeframes(&["H1"], Some(1)).is_err());
    }

    #[test]
    fn dependency_cache_matches_oracle_for_multirow_appends_and_suffix_queries() {
        let _guard = tch::no_grad_guard();
        let engine = crate::test_support::tiny_engine();
        let model = &engine.model;
        let s1 = Tensor::from_slice(&[0i64, 1, 2, 3, 2, 1, 3, 1, 0, 2, 0, 3, 1, 2]).view([2, 7]);
        let s2 = (&s1 + 1).remainder(4);
        let stamp = Tensor::zeros([2, 7, 5], (Kind::Int64, Device::Cpu));
        let _ = stamp.narrow(2, 3, 2).fill_(1);
        let mut cache = model.new_cache(2, 9);
        let mut start = 0;
        for length in [3, 2, 1, 1] {
            let end = start + length;
            let (_, context) = model
                .decode_s1_cached(
                    &s1.narrow(1, start, length),
                    &s2.narrow(1, start, length),
                    &stamp.narrow(1, start, length),
                    &mut cache,
                )
                .unwrap();
            let (_, oracle) = model.decode_s1_last(
                &s1.narrow(1, 0, end),
                &s2.narrow(1, 0, end),
                &stamp.narrow(1, 0, end),
            );
            assert!(context.allclose(&oracle, 1e-5, 1e-6, false));
            for query_len in [1, 2] {
                let query = s1.narrow(1, end - query_len, query_len);
                let actual = model.decode_s2_cached(&mut cache, &query).unwrap();
                let expected = model.decode_s2(&oracle, &query);
                assert!(actual.allclose(&expected, 1e-5, 1e-6, false));
            }
            start = end;
        }
    }
}
