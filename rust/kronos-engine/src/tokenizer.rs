//! `KronosTokenizer` encode and decode with `half=True` (`model/kronos.py`, `model/module.py`).

use std::path::Path;

use tch::{Device, Kind, Tensor};

use crate::checkpoint::{read_config_observed, TokenizerConfig, Weights};
use crate::error::{Error, Result};
use crate::nn::{BlockStack, Linear};

pub struct KronosTokenizer {
    pub config: TokenizerConfig,
    embed: Linear,
    encoder: BlockStack,
    quant_embed: Linear,
    post_quant_embed: Linear,
    decoder: BlockStack,
    head: Linear,
    device: Device,
}

impl KronosTokenizer {
    /// Loads `config.json` and `model.safetensors` from `dir` strictly onto `device`.
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        Self::load_observed(dir, device, &mut |_, _| {})
    }

    pub(crate) fn load_observed(
        dir: &Path,
        device: Device,
        observe: &mut dyn FnMut(&str, &[u8]),
    ) -> Result<Self> {
        let c: TokenizerConfig = read_config_observed(dir, observe)?;
        if c.d_in != 6 {
            return Err(Error::Checkpoint {
                path: dir.to_path_buf(),
                message: format!("d_in is {}, the engine expects 6 features", c.d_in),
            });
        }
        let mut w = Weights::open_observed(dir, device, observe)?;
        let codebook = c.s1_bits + c.s2_bits;
        let (d, h, ff) = (c.d_model, c.n_heads, c.ff_dim);
        let tokenizer = Self {
            embed: Linear::load(&mut w, "embed", c.d_in, d, true)?,
            encoder: BlockStack::load(&mut w, "encoder", c.n_enc_layers - 1, d, h, ff, dir)?,
            quant_embed: Linear::load(&mut w, "quant_embed", d, codebook, true)?,
            post_quant_embed: Linear::load(&mut w, "post_quant_embed", codebook, d, true)?,
            decoder: BlockStack::load(&mut w, "decoder", c.n_dec_layers - 1, d, h, ff, dir)?,
            head: Linear::load(&mut w, "head", d, c.d_in, true)?,
            device,
            config: c,
        };
        // Used by training (s1-only reconstruction and quantizer metrics), not by encode or decode;
        // taken so that the strict check accepts a complete checkpoint.
        let _unused = (
            Linear::load(
                &mut w,
                "post_quant_embed_pre",
                tokenizer.config.s1_bits,
                d,
                true,
            )?,
            w.take_kind("tokenizer.bsq.basis", &[codebook], Kind::Int64)?,
            w.take_kind(
                "tokenizer.bsq.group_basis",
                &[tokenizer.config.group_size],
                Kind::Int64,
            )?,
        );
        w.finish()?;
        Ok(tokenizer)
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// `encode(x, half=True)`: `[B, L, 6]` float32 to `(s1_ids, s2_ids)`, each `[B, L]` int64.
    ///
    /// The BSQ code bit `i` is `normalize(z)[..., i] > 0` (zero maps to -1); the s1 index packs bits
    /// `0..s1_bits` and the s2 index the remaining bits, least significant bit first.
    pub fn encode(&self, x: &Tensor) -> (Tensor, Tensor) {
        let z = self
            .quant_embed
            .forward(&self.encoder.forward(&self.embed.forward(x)));
        let norm = z
            .norm_scalaropt_dim(2, [-1i64].as_slice(), true)
            .clamp_min(1e-12);
        let bits = (z / norm).gt(0.0).to_kind(Kind::Int64);
        let s1 = self.config.s1_bits;
        let s2 = self.config.s2_bits;
        (
            pack_bits(&bits.narrow(-1, 0, s1)),
            pack_bits(&bits.narrow(-1, s1, s2)),
        )
    }

    /// `decode([s1_ids, s2_ids], half=True)`: token ids `[B, L]` to `[B, L, 6]` float32.
    pub fn decode(&self, s1_ids: &Tensor, s2_ids: &Tensor) -> Tensor {
        let c = &self.config;
        let bits = Tensor::cat(
            &[
                unpack_bits(s1_ids, c.s1_bits),
                unpack_bits(s2_ids, c.s2_bits),
            ],
            -1,
        );
        let q_scale = 1.0 / ((c.s1_bits + c.s2_bits) as f64).sqrt();
        let quantized = (bits.to_kind(Kind::Float) * 2.0 - 1.0) * q_scale;
        let z = self
            .decoder
            .forward(&self.post_quant_embed.forward(&quantized));
        self.head.forward(&z)
    }
}

fn powers_of_two(bits: i64, device: Device) -> Tensor {
    Tensor::from_slice(&(0..bits).map(|i| 1i64 << i).collect::<Vec<_>>()).to_device(device)
}

/// `sum(bits[..., i] * 2**i)` over the last axis.
fn pack_bits(bits: &Tensor) -> Tensor {
    let n = bits.size()[bits.dim() - 1];
    (bits * powers_of_two(n, bits.device())).sum_dim_intlist(-1, false, Kind::Int64)
}

/// `(ids[..., None] & 2**arange(bits)) != 0`.
fn unpack_bits(ids: &Tensor, bits: i64) -> Tensor {
    ids.unsqueeze(-1)
        .bitwise_and_tensor(&powers_of_two(bits, ids.device()))
        .ne(0)
}
