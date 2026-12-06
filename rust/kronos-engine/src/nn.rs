//! Layers of `model/module.py` in eval mode (dropout is the identity and is left out).
//!
//! Each layer issues the same libtorch operations, in the same order, as its Python counterpart, so
//! that float32 results agree to rounding.

use tch::{Device, Kind, Tensor};

use crate::checkpoint::Weights;
use crate::error::{Error, Result};

/// `nn.Linear`: `F.linear(x, weight, bias)`.
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    pub fn load(
        w: &mut Weights,
        prefix: &str,
        input: i64,
        output: i64,
        bias: bool,
    ) -> Result<Self> {
        let weight = w.take(&format!("{prefix}.weight"), &[output, input])?;
        let bias = if bias {
            Some(w.take(&format!("{prefix}.bias"), &[output])?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.linear(&self.weight, self.bias.as_ref())
    }
}

/// `nn.Embedding` lookup without padding index.
pub struct Embedding {
    weight: Tensor,
}

impl Embedding {
    pub fn load(w: &mut Weights, name: &str, rows: i64, dim: i64) -> Result<Self> {
        Ok(Self {
            weight: w.take(name, &[rows, dim])?,
        })
    }

    pub fn forward(&self, ids: &Tensor) -> Tensor {
        Tensor::embedding(&self.weight, ids, -1, false, false)
    }
}

/// `RMSNorm`: `x * rsqrt(mean(x * x, -1) + eps) * weight` with eps = 1e-5.
pub struct RmsNorm {
    weight: Tensor,
}

impl RmsNorm {
    pub fn load(w: &mut Weights, prefix: &str, dim: i64) -> Result<Self> {
        Ok(Self {
            weight: w.take(&format!("{prefix}.weight"), &[dim])?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let mean_square = (x * x).mean_dim(-1, true, None::<Kind>);
        x * (mean_square + 1e-5).rsqrt() * &self.weight
    }
}

/// `FeedForward`: `w2(silu(w1(x)) * w3(x))`, all without bias.
pub struct FeedForward {
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

impl FeedForward {
    pub fn load(w: &mut Weights, prefix: &str, d_model: i64, ff_dim: i64) -> Result<Self> {
        Ok(Self {
            w1: Linear::load(w, &format!("{prefix}.w1"), d_model, ff_dim, false)?,
            w2: Linear::load(w, &format!("{prefix}.w2"), ff_dim, d_model, false)?,
            w3: Linear::load(w, &format!("{prefix}.w3"), d_model, ff_dim, false)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.w2
            .forward(&(self.w1.forward(x).silu() * self.w3.forward(x)))
    }
}

/// Rotary frequencies of one attention module (`rotary.inv_freq`, read from the checkpoint).
pub struct Rotary {
    inv_freq: Tensor,
}

/// Cosine and sine tables `[1, 1, len, head_dim]` for positions `0..len`.
pub struct RopeTable {
    cos: Tensor,
    sin: Tensor,
}

impl Rotary {
    pub fn load(w: &mut Weights, prefix: &str, head_dim: i64) -> Result<Self> {
        Ok(Self {
            inv_freq: w.take(&format!("{prefix}.rotary.inv_freq"), &[head_dim / 2])?,
        })
    }

    /// Fails unless `other` carries bitwise the same frequencies, so one table can serve both.
    pub fn ensure_same(&self, other: &Rotary, path: &std::path::Path) -> Result<()> {
        if self.inv_freq.equal(&other.inv_freq) {
            Ok(())
        } else {
            Err(Error::Checkpoint {
                path: path.to_path_buf(),
                message: "rotary frequencies differ between layers".into(),
            })
        }
    }

    /// Builds the tables for `len` positions the way `_update_cos_sin_cache` does: float32
    /// `outer(arange(len), inv_freq)`, duplicated along the last axis.
    pub fn table(&self, len: i64, device: Device) -> RopeTable {
        let positions = Tensor::arange(len, (Kind::Float, device));
        let freqs = positions.outer(&self.inv_freq);
        let angles = Tensor::cat(&[&freqs, &freqs], -1);
        RopeTable {
            cos: angles.cos().unsqueeze(0).unsqueeze(0),
            sin: angles.sin().unsqueeze(0).unsqueeze(0),
        }
    }
}

fn rotate_half(x: &Tensor) -> Tensor {
    let halves = x.chunk(2, -1);
    Tensor::cat(&[&(-&halves[1]), &halves[0]], -1)
}

impl RopeTable {
    /// `RotaryPositionalEmbedding.forward`: keys take positions `0..k_len`; queries take the positions
    /// of the key suffix, `k_len - q_len..k_len`. The table must cover at least `k_len` positions.
    pub fn apply(&self, q: &Tensor, k: &Tensor) -> (Tensor, Tensor) {
        let q_len = q.size()[2];
        let k_len = k.size()[2];
        assert!(self.cos.size()[2] >= k_len, "rotary table length");
        assert!(
            q_len <= k_len,
            "RoPE query length must not exceed key length"
        );
        let q_cos = self.cos.narrow(2, k_len - q_len, q_len);
        let q_sin = self.sin.narrow(2, k_len - q_len, q_len);
        (q * q_cos + rotate_half(q) * q_sin, self.rotate_rows(k, 0))
    }

    /// Share immutable table storage inside one request without copying the rows.
    pub(crate) fn shallow_clone(&self) -> Self {
        Self {
            cos: self.cos.shallow_clone(),
            sin: self.sin.shallow_clone(),
        }
    }

    /// Rotates `x` `[B, H, L, d]` at the absolute positions `start..start + L`, as
    /// `forward_cached` rotates the rows it appends to a KV cache.
    pub fn rotate_rows(&self, x: &Tensor, start: i64) -> Tensor {
        let len = x.size()[2];
        let cos = self.cos.narrow(2, start, len);
        let sin = self.sin.narrow(2, start, len);
        x * cos + rotate_half(x) * sin
    }
}

struct Projections {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    n_heads: i64,
    head_dim: i64,
}

impl Projections {
    fn load(w: &mut Weights, prefix: &str, d_model: i64, n_heads: i64) -> Result<Self> {
        Ok(Self {
            q: Linear::load(w, &format!("{prefix}.q_proj"), d_model, d_model, true)?,
            k: Linear::load(w, &format!("{prefix}.k_proj"), d_model, d_model, true)?,
            v: Linear::load(w, &format!("{prefix}.v_proj"), d_model, d_model, true)?,
            out: Linear::load(w, &format!("{prefix}.out_proj"), d_model, d_model, true)?,
            n_heads,
            head_dim: d_model / n_heads,
        })
    }

    /// `[B, L, d] -> [B, H, L, d / H]`.
    fn heads(&self, x: &Tensor) -> Tensor {
        let size = x.size();
        x.view([size[0], size[1], self.n_heads, self.head_dim])
            .transpose(1, 2)
    }

    /// `[B, H, L, d / H] -> [B, L, d]` followed by the output projection.
    fn merge(&self, x: &Tensor) -> Tensor {
        let size = x.size();
        let merged =
            x.transpose(1, 2)
                .contiguous()
                .view([size[0], size[2], self.n_heads * self.head_dim]);
        self.out.forward(&merged)
    }
}

/// `MultiHeadAttentionWithRoPE` without padding mask: causal SDPA (`is_causal=True`).
pub struct SelfAttention {
    proj: Projections,
    pub rotary: Rotary,
}

impl SelfAttention {
    pub fn load(w: &mut Weights, prefix: &str, d_model: i64, n_heads: i64) -> Result<Self> {
        Ok(Self {
            proj: Projections::load(w, prefix, d_model, n_heads)?,
            rotary: Rotary::load(w, prefix, d_model / n_heads)?,
        })
    }

    pub fn forward(&self, x: &Tensor, rope: &RopeTable) -> Tensor {
        let q = self.proj.heads(&self.proj.q.forward(x));
        let k = self.proj.heads(&self.proj.k.forward(x));
        let v = self.proj.heads(&self.proj.v.forward(x));
        let (q, k) = rope.apply(&q, &k);
        let out = Tensor::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            None::<Tensor>,
            0.0,
            true,
            None,
            false,
        );
        self.proj.merge(&out)
    }

    /// An empty cache of `capacity` positions for `batch` rows.
    pub fn new_cache(&self, batch: i64, capacity: i64, device: Device) -> LayerCache {
        let size = [batch, self.proj.n_heads, capacity, self.proj.head_dim];
        LayerCache {
            key: Tensor::empty(size, (Kind::Float, device)),
            value: Tensor::empty(size, (Kind::Float, device)),
        }
    }

    /// `forward_cached`: projects the appended rows `x` `[B, L, d]`, rotates their queries and keys
    /// at positions `start..start + L`, writes keys and values into `cache` and attends over every
    /// cached key. A prefill (`start == 0`) is causal; a single appended row is the last position and
    /// sees every key, so it takes no mask (float32, no dropout); a longer append takes the aligned
    /// causal mask.
    pub fn forward_cached(
        &self,
        x: &Tensor,
        cache: &mut LayerCache,
        start: i64,
        rope: &RopeTable,
    ) -> Tensor {
        let len = x.size()[1];
        let end = start + len;
        let q = rope.rotate_rows(&self.proj.heads(&self.proj.q.forward(x)), start);
        let k = rope.rotate_rows(&self.proj.heads(&self.proj.k.forward(x)), start);
        let v = self.proj.heads(&self.proj.v.forward(x));
        cache.key.narrow(2, start, len).copy_(&k);
        cache.value.narrow(2, start, len).copy_(&v);
        let mask = (start > 0 && len > 1).then(|| causal_allow_mask(len, end, x.device()));
        let out = Tensor::scaled_dot_product_attention(
            &q,
            &cache.key.narrow(2, 0, end),
            &cache.value.narrow(2, 0, end),
            mask,
            0.0,
            start == 0,
            None,
            false,
        );
        self.proj.merge(&out)
    }
}

/// Rotated keys and values of one attention layer, `[B, H, capacity, d / H]` each.
pub struct LayerCache {
    key: Tensor,
    value: Tensor,
}

/// A buffer `[B * n, ...]` whose entries `0..length` along `dim` repeat each batch row of `old` `n`
/// times; the remaining entries are left uninitialised, as `new_empty` leaves them in Python.
pub fn repeat_rows(old: &Tensor, dim: i64, length: i64, n: i64) -> Tensor {
    let mut size = old.size();
    size[0] *= n;
    let out = Tensor::empty(size.as_slice(), (old.kind(), old.device()));
    let prefix = old.narrow(dim, 0, length);
    if old.size()[0] == 1 {
        // The forecast prefill has batch one; copy_ broadcasts it without a repeated temporary.
        out.narrow(dim, 0, length).copy_(&prefix);
    } else {
        out.narrow(dim, 0, length)
            .copy_(&prefix.repeat_interleave_self_int(n, 0, None));
    }
    out
}

/// `_causal_allow_mask`: query row `i` stands for key position `k_len - q_len + i` and may attend to
/// keys up to and including it.
pub fn causal_allow_mask(q_len: i64, k_len: i64, device: Device) -> Tensor {
    let queries = (Tensor::arange(q_len, (Kind::Int64, device)) + (k_len - q_len)).unsqueeze(1);
    let keys = Tensor::arange(k_len, (Kind::Int64, device)).unsqueeze(0);
    keys.le_tensor(&queries)
}

/// `MultiHeadCrossAttentionWithRoPE` without padding mask: the causal allow-mask is applied in eval
/// mode too.
pub struct CrossAttention {
    proj: Projections,
    rotary: Rotary,
}

/// Dependency-layer projected keys/values and its independent request-owned rotary table.
pub struct CrossCache {
    key: Tensor,
    value: Tensor,
    pub(crate) rope: RopeTable,
    pub(crate) length: i64,
}

impl CrossCache {
    pub(crate) fn repeat_interleave(&mut self, n: i64) {
        self.key = repeat_rows(&self.key, 2, self.length, n);
        self.value = repeat_rows(&self.value, 2, self.length, n);
    }
}

impl CrossAttention {
    pub fn load(w: &mut Weights, prefix: &str, d_model: i64, n_heads: i64) -> Result<Self> {
        Ok(Self {
            proj: Projections::load(w, prefix, d_model, n_heads)?,
            rotary: Rotary::load(w, prefix, d_model / n_heads)?,
        })
    }

    pub fn forward(&self, query: &Tensor, key_value: &Tensor) -> Tensor {
        let rope = self.rotary.table(key_value.size()[1], key_value.device());
        self.forward_with_rope(query, key_value, &rope)
    }

    pub(crate) fn forward_with_rope(
        &self,
        query: &Tensor,
        key_value: &Tensor,
        rope: &RopeTable,
    ) -> Tensor {
        let q = self.proj.heads(&self.proj.q.forward(query));
        let k = self.proj.heads(&self.proj.k.forward(key_value));
        let v = self.proj.heads(&self.proj.v.forward(key_value));
        let (batch, q_len, k_len) = (q.size()[0], q.size()[2], k.size()[2]);
        let (q, k) = rope.apply(&q, &k);
        let mask = causal_allow_mask(q_len, k_len, query.device())
            .unsqueeze(0)
            .unsqueeze(0)
            .expand([batch, self.proj.n_heads, q_len, k_len], false);
        let out =
            Tensor::scaled_dot_product_attention(&q, &k, &v, Some(&mask), 0.0, false, None, false);
        self.proj.merge(&out)
    }

    pub(crate) fn new_cache(&self, batch: i64, capacity: i64, device: Device) -> CrossCache {
        let size = [batch, self.proj.n_heads, capacity, self.proj.head_dim];
        CrossCache {
            key: Tensor::empty(size, (Kind::Float, device)),
            value: Tensor::empty(size, (Kind::Float, device)),
            rope: self.rotary.table(capacity, device),
            length: 0,
        }
    }

    pub(crate) fn append_context(&self, context: &Tensor, cache: &mut CrossCache) {
        let start = cache.length;
        let length = context.size()[1];
        let k = cache
            .rope
            .rotate_rows(&self.proj.heads(&self.proj.k.forward(context)), start);
        let v = self.proj.heads(&self.proj.v.forward(context));
        cache.key.narrow(2, start, length).copy_(&k);
        cache.value.narrow(2, start, length).copy_(&v);
        cache.length += length;
    }

    pub(crate) fn forward_cached(&self, query: &Tensor, cache: &CrossCache) -> Tensor {
        let q_len = query.size()[1];
        let q = cache.rope.rotate_rows(
            &self.proj.heads(&self.proj.q.forward(query)),
            cache.length - q_len,
        );
        let mask = causal_allow_mask(q_len, cache.length, query.device());
        let out = Tensor::scaled_dot_product_attention(
            &q,
            &cache.key.narrow(2, 0, cache.length),
            &cache.value.narrow(2, 0, cache.length),
            Some(&mask),
            0.0,
            false,
            None,
            false,
        );
        self.proj.merge(&out)
    }
}

/// Pre-norm `TransformerBlock`: `x + attn(norm1(x))`, then `x + ffn(norm2(x))`.
pub struct TransformerBlock {
    norm1: RmsNorm,
    pub attn: SelfAttention,
    norm2: RmsNorm,
    ffn: FeedForward,
}

impl TransformerBlock {
    pub fn load(
        w: &mut Weights,
        prefix: &str,
        d_model: i64,
        n_heads: i64,
        ff_dim: i64,
    ) -> Result<Self> {
        Ok(Self {
            norm1: RmsNorm::load(w, &format!("{prefix}.norm1"), d_model)?,
            attn: SelfAttention::load(w, &format!("{prefix}.self_attn"), d_model, n_heads)?,
            norm2: RmsNorm::load(w, &format!("{prefix}.norm2"), d_model)?,
            ffn: FeedForward::load(w, &format!("{prefix}.ffn"), d_model, ff_dim)?,
        })
    }

    pub fn forward(&self, x: &Tensor, rope: &RopeTable) -> Tensor {
        let x = x + self.attn.forward(&self.norm1.forward(x), rope);
        &x + self.ffn.forward(&self.norm2.forward(&x))
    }

    /// `TransformerBlock.forward_cached`.
    pub fn forward_cached(
        &self,
        x: &Tensor,
        cache: &mut LayerCache,
        start: i64,
        rope: &RopeTable,
    ) -> Tensor {
        let x = x + self
            .attn
            .forward_cached(&self.norm1.forward(x), cache, start, rope);
        &x + self.ffn.forward(&self.norm2.forward(&x))
    }
}

/// The append-only caches of every block of a [`BlockStack`] and the rotary tables of all
/// `capacity` positions (a row depends only on its position).
pub struct StackCache {
    layers: Vec<LayerCache>,
    rope: Option<RopeTable>,
}

impl StackCache {
    pub(crate) fn rope(&self) -> Option<RopeTable> {
        self.rope.as_ref().map(RopeTable::shallow_clone)
    }
    /// Repeats each batch row `n` times, copying positions `0..length`.
    pub fn repeat_interleave(&mut self, n: i64, length: i64) {
        for layer in &mut self.layers {
            layer.key = repeat_rows(&layer.key, 2, length, n);
            layer.value = repeat_rows(&layer.value, 2, length, n);
        }
    }
}

/// A stack of blocks whose rotary frequencies are identical, so one table per length serves all.
pub struct BlockStack {
    blocks: Vec<TransformerBlock>,
}

impl BlockStack {
    pub fn load(
        w: &mut Weights,
        prefix: &str,
        count: i64,
        d_model: i64,
        n_heads: i64,
        ff_dim: i64,
        path: &std::path::Path,
    ) -> Result<Self> {
        let blocks = (0..count)
            .map(|i| TransformerBlock::load(w, &format!("{prefix}.{i}"), d_model, n_heads, ff_dim))
            .collect::<Result<Vec<_>>>()?;
        for block in blocks.iter().skip(1) {
            blocks[0]
                .attn
                .rotary
                .ensure_same(&block.attn.rotary, path)?;
        }
        Ok(Self { blocks })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let Some(first) = self.blocks.first() else {
            return x.shallow_clone();
        };
        let rope = first.attn.rotary.table(x.size()[1], x.device());
        self.forward_with_rope(x, Some(&rope))
    }

    pub(crate) fn forward_with_rope(&self, x: &Tensor, rope: Option<&RopeTable>) -> Tensor {
        let Some(rope) = rope else {
            return x.shallow_clone();
        };
        self.blocks
            .iter()
            .fold(x.shallow_clone(), |x, block| block.forward(&x, rope))
    }

    /// Empty caches of `capacity` positions for `batch` rows.
    pub fn new_cache(&self, batch: i64, capacity: i64, device: Device) -> StackCache {
        StackCache {
            layers: self
                .blocks
                .iter()
                .map(|block| block.attn.new_cache(batch, capacity, device))
                .collect(),
            rope: self
                .blocks
                .first()
                .map(|block| block.attn.rotary.table(capacity, device)),
        }
    }

    /// Runs rows `x` `[B, L, d]` that stand for positions `start..start + L` through every block,
    /// appending their keys and values to `cache`.
    pub fn forward_cached(&self, x: &Tensor, cache: &mut StackCache, start: i64) -> Tensor {
        let Some(rope) = &cache.rope else {
            return x.shallow_clone();
        };
        self.blocks
            .iter()
            .zip(cache.layers.iter_mut())
            .fold(x.shallow_clone(), |x, (block, layer)| {
                block.forward_cached(&x, layer, start, rope)
            })
    }
}
